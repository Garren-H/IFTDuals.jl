function solve_and_restructure(BK_buff::Union{T,AbstractArray{T}}, neg_J::T) where {T<:Number}
    return if ismutable(BK_buff)
        BK_buff ./= neg_J
        BK_buff
    else
        BK_buff / neg_J
    end
end

solve_and_restructure(BK_buff::AbstractVector{T}, neg_J::LU{T}) where {T<:Number} =
    ldiv!(neg_J, BK_buff) # all parts is 1, so we just solve
function solve_and_restructure(BK_buff::AbstractArray{T}, neg_J::LU{T}) where {T<:Number}
    s = size(BK_buff)
    BK_reshape = transpose(reshape(BK_buff, (prod(Base.front(s)), Base.last(s)))) # reshape into Nparts × N_funcs and then transpose
    ldiv!(neg_J, BK_reshape)
    return BK_buff # since this is an Array type, mutations of BK_reshape mutates BK_buff, so no need to reshape back
end

"""
```julia
    solve_ift(IFTObj::IFTObject,BNi::Union{Number,AbstractArray{<:Number}})
```
Solves the implicit function theorem system for directional derivatives. For vector `y`, `neg_J` is an LU factorization and the solve uses left-division. For scalar `y`, `neg_J` is scalar: multiple partials use `BK_buff`, while a single partial is divided directly. Mutable buffers are updated in place; immutable StaticArray buffers return the divided result.
"""
function solve_ift(IFTObj::IFTObject, BNi::Union{Number,AbstractArray{<:Number}})
    neg_J = IFTObj.neg_J
    BK_buff = get_subarr(IFTObj, BNi) # copies BNi into the Array IFTObj.BK_buff trimmed to the same dimensions, or copies to SArray
    return solve_and_restructure(BK_buff, neg_J)
end

getBNi(IFTObj::IFTObject, args, fB::FB) where {FB} = getBNi(IFTObj.y, IFTObj.f, args, fB)
# handle both in-place and out-of-place functions
function getBNi(y::IFTStruct, f!::F, args, fB::FB) where {F,FB}
    FF = fB(y.F)
    f!(FF, fB(y.y), args)
    return FF
end
getBNi(y::Union{<:Dual,AbstractVector{<:Dual}}, f::F, args, fB::FB) where {F,FB} = f(fB(y), args)

"""
```julia
    solve_partials_value(IFTObj::IFTObject,args,BNi::Union{<:Dual,AbstractArray{<:Dual}},fY::FY,fB::FB) where {FY,FB}
```
Solves for the `partials.value` field of the Dual in the mixed-tag case. First checks for symmetric layers via `seed_mixed` to avoid redundant solves, then computes and solves the remaining `partials.value` fields when needed. Updates `y` inplace in `IFTObject` and returns the new function chain `fB` from where solves should continue.
"""
# same as above, but BNi needs to be computed. 
function solve_partials_value(IFTObj::IFTObject, args, fY::FY, fB::FB) where {FY,FB}
    IFTObj, fB, needs_solve, DT = seed_mixed(IFTObj, fY, fB)
    if !needs_solve
        return IFTObj, fB, DT
    end
    return solve_partials(IFTObj, args, fY, fB), extract_partials ∘ fB, pvalue(DT)
end
"""
```julia
    solve_partials(IFTObj::IFTObject, BNi::Union{Dual,AbstractArray{<:Dual}}, fB::Function, fE::Function=extract_partials)
```
Extracts the current right-hand side with `fE(BNi)`, solves the IFT system using `IFTObj.neg_J`, and updates the appropriate partials field of `IFTObj.y` via `update_dual`. `fB` tracks the nested field to update.
"""
function solve_partials(IFTObj::IFTObject, args, fY::FY, fB::FB) where {FY,FB}
    fB = extract_partials ∘ fB
    BNi = fB(getBNi(IFTObj, args, fY))
    dyy = solve_ift(IFTObj, nested_pvalue(BNi)) # solve for partials field
    return update_dual(IFTObj, dyy, fB ∘ fY)
end

"""
```julia
    ift_(IFTObj::IFTObject{true}, args, ::Type{V<:Dual}, fY::Function, fB::Function)
```
For a given differentiation order with mixed tags, recursively computes directional derivatives using the implicit function theorem. First recurses into `partials.value` fields (via `pvalue`), then solves the `partials.value` level via `solve_partials_value`, and finally recurses into `partials.partials` fields (via `extract_partials`). At each level, `solve_partials_value` checks for symmetric layers to avoid redundant solves.
"""
ift_(IFTObj::IFTObject, args, ::Type{<:Dual}, fY::FY, fB::FB) where {FY,FB} =
    solve_partials(IFTObj, args, fY, fB) # base case
ift_(
    IFTObj::IFTObject{false},
    args,
    ::Type{<:Dual{<:Any,V}},
    fY::FY,
    fB::FB,
) where {V<:Dual,FY,FB} = ift_(IFTObj, args, V, fY, extract_partials ∘ fB) # symmetric partials case; only build path to update final partials
function ift_(
    IFTObj::IFTObject{true},
    args,
    ::Type{<:Dual{<:Any,V}},
    fY::FY,
    fB::FB,
) where {V<:Dual,FB,FY}
    IFTObj = ift_(IFTObj, args, V, fY, pvalue ∘ fB) # solves partials.value.value field 
    IFTObj, fB, DT = solve_partials_value(IFTObj, args, fY, fB) # solves partials.value.partials field  
    return ift_(IFTObj, args, DT, fY, fB) # solves partials.partials fields
end # mixed partials, computes inner values first and builds to path to later solves 

"""
```julia
    ift_recursive(IFTObj::IFTObject{false}, args, ::Type{DT}, fY::FY=identity) where {DT<:Dual,FY}
```
Recursively applies the implicit function theorem for the symmetric-tag case to compute higher-order derivatives. Starting from the innermost Dual level, it evaluates `f` at the current `y`, solves for the directional derivatives using `ift_`, seeds `y` symmetrically via `seed_symm`, and promotes to the next Dual order. `fY` is a composed function chain that extracts the current nesting level from `y` and `args` before evaluation.
"""
ift_recursive(IFTObj::IFTObject, args, ::Type{<:Dual}, fY::FY) where {FY} =
    return solve_partials(IFTObj, args, fY, identity) # first order IFT and return Dual
function ift_recursive(
    IFTObj::IFTObject{false},
    args,
    ::Type{<:Dual{<:Any,V}},
    fY::FY,
) where {V<:Dual,FY}
    IFTObj = ift_recursive(IFTObj, pvalue(args), V, pvalue ∘ fY) # recursive make_dual
    IFTObj = seed_symm(IFTObj, fY) # seed symmetrically
    return ift_(IFTObj, args, V, fY, extract_partials) # next order IFT and return Dual
end
function ift_recursive(
    IFTObj::IFTObject{true},
    args,
    ::Type{<:Dual{<:Any,V}},
    fY::FY,
) where {V<:Dual,FY}
    IFTObj = ift_recursive(IFTObj, pvalue(args), V, pvalue ∘ fY) # solves value field
    IFTObj, fB, DT = solve_partials_value(IFTObj, args, fY, identity) # solves partials.value fields
    return ift_(IFTObj, args, DT, fY, fB) # solves partials.partials fields
end
"""
```julia
    ift(y::Union{V, AbstractVector{V}}, f::Function, args; DT=nothing, tag_is_mixed=Val(nothing), args_needs_promotion=true, neg_J=nothing, Fbuff=nothing, inplace=Val(false), use_static=Val(false), check_args=Val(true)) where {V<:Real}
    ift(y::Union{V, AbstractVector{V}}, f::Function, args, args_primal; DT=nothing, tag_is_mixed=Val(nothing), args_needs_promotion=true, neg_J=nothing, Fbuff=nothing, inplace=Val(false), use_static=Val(false), check_args=Val(true)) where {V<:Real}
    ift(IFTObj::IFTObject, args; args_needs_promotion=true)
```
Compute higher-order derivatives using the implicit function theorem (IFT) and (nested) Dual numbers. 
Input:
- `y`            : primal input solution to the root finding problem (scalar or `AbstractVector`)
- `f`            : function handle that takes `y` and `args` as inputs. `f(y, args) = 0` is assumed to define the implicit relationship between `y` and `args`. When `inplace=Val(true)`, use the in-place signature `f!(F, y, args)` instead.
- `args`         : tuple or data structure containing Dual numbers indicating the differentiation structure
- `args_primal`  : primal values of `args`. If not provided, computed internally via `nested_pvalue(args)`.
Optional Input:
- `DT`                   : Target Dual type for the output. If not provided, it is inferred from `args`.
- `tag_is_mixed`         : `Val(Bool)` indicating if mixed tags are present in `args`. If not provided, it is inferred from `args`.
- `args_needs_promotion` : Boolean indicating if `args` need to be promoted to a common Dual type.
- `neg_J`                : Optional negative Jacobian `-∂f/∂y`. An `AbstractMatrix` is factorized internally; a scalar or existing LU factorization is reused.
- `Fbuff`                : Primal `AbstractVector` work buffer for an in-place function. Used to compute the primal Jacobian, and only needed if `neg_J` is not supplied. Supplying `Fbuff` selects inplace mode.
- `inplace`              : `Val(Bool)` indicating if an in-place version of `f` is being used. If `Val(true)`, the function signature `f!(F, y, args)` is expected. `F` is allocated with primal element types for the Jacobian and with target-Dual element types for differentiation.
- `use_static`           : `Val(Bool)` enabling StaticArrays for solve steps. It requires static-compatible `y`; inplace functions require compatible static `y` and `F` structures.
- `check_args`           : `Val(Bool)` controlling constructor argument validation. `Val(false)` skips validation and may cause unintended behavior.

The direct-reuse form `ift(IFTObj::IFTObject, args)` uses the primal solution, factorization, and buffers stored in `IFTObj`. It is intended for custom ForwardDiff gradient, Jacobian, or Hessian configurations that update `args` across chunk evaluations but should construct the object only once.
Output:
- Returns differentiated `y` as a Dual number with the appropriate order and partial derivatives when `args` contains Duals. Returns primal `y` unchanged when no differentiation is needed.
The function works by first determining the order of differentiation and whether mixed tags are present.

!!! note
    Even when tags are mixed, the implementation checks for partial symmetry at each nesting level. If some nested Dual layers share the same tag, those layers are seeded symmetrically (copying `value.partials` into `partials.value`), avoiding redundant IFT solves for those levels.

!!! warning
    `tag_is_mixed=Val(false)` requires the user to guarantee symmetry of the partial structure. The implementation does not check whether mixed tags or partial derivatives are symmetric. Inconsistent tags or partial counts may produce unintended behavior or incorrect results without an error.

!!! warning
    If `args_needs_promotion=false` is provided, it is the user's responsibility to ensure that all Dual types in `args` are of the same type. If the Dual type differs, unexpected behavior may occur.
"""
function ift(
    y::Union{Number,AbstractVector{<:Number}},
    f,
    args;
    args_needs_promotion::Bool = true,
    neg_J = nothing,
    Fbuff = nothing,
    DT = nothing,
    tag_is_mixed::Val = Val(nothing),
    inplace::Val = Val(false),
    use_static::Val = Val(false),
    check_args::Val = Val(true),
)
    args_primal = nested_pvalue(args)
    ift(
        y,
        f,
        args,
        args_primal;
        args_needs_promotion = args_needs_promotion,
        neg_J = neg_J,
        Fbuff = Fbuff,
        DT = DT,
        tag_is_mixed = tag_is_mixed,
        inplace = inplace,
        use_static = use_static,
        check_args = check_args,
    )
end

function ift(
    y::Union{Number,AbstractVector{<:Number}},
    f,
    args,
    args_primal;
    args_needs_promotion::Bool = true,
    neg_J = nothing,
    Fbuff = nothing,
    DT = nothing,
    tag_is_mixed::Val = Val(nothing),
    inplace::Val = Val(false),
    use_static::Val = Val(false),
    check_args::Val = Val(true),
)
    IFTObj = IFTObject(
        y,
        f,
        args,
        args_primal;
        neg_J = neg_J,
        Fbuff = Fbuff,
        DT = DT,
        tag_is_mixed = tag_is_mixed,
        inplace = inplace,
        use_static = use_static,
        check_args = check_args,
    )
    IFTObj === y && return y # no duals
    return ift(IFTObj, args; args_needs_promotion = args_needs_promotion)
end

function ift(IFTObj::IFTObject{<:Any,DT}, args; args_needs_promotion::Bool = true) where {DT<:Dual}
    IFTObj = ift_recursive(
        IFTObj,
        args_needs_promotion ? promote_common_dual_type(args, DT) : args,
        DT,
        identity,
    )
    return extract_y(IFTObj)
end

export ift
