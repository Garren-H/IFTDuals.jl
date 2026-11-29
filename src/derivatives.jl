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
Solves the implicit function theorem system for the directional derivatives. It solves one of three cases for efficiency. When the
type of `y` is an `AbstractVector`, `neg_A` is an LU factorization hence we solve by left-division. When `y` is a scalar, then `neg_A` 
is a scalar as well and we have two cases, `BNi` being a vector (indicating multiple partials) or a scalar (indicating a single partial).
When `BNi` is a vector and mutable, we perform in-place division for efficiency. When `neg_A` is a scalar we simply divide.
"""
function solve_ift(IFTObj::IFTObject, BNi::Union{Number,AbstractArray{<:Number}})
    neg_J = IFTObj.neg_J
    BK_buff = get_subarr(IFTObj, BNi) # copies BNi into the Array IFTObj.BK_buff trimmed to the same dimensions, or copies to SArray
    return solve_and_restructure(BK_buff, neg_J)
end

"""
```julia
    ift_(IFTObj::IFTObject, BNi::Union{Dual{<:Any,V},AbstractArray{<:Dual{<:Any,V}}}, fB::FB) where {V,FB}
```
For a given order of differentiation, recursively extracts partials from `BNi`, solves for the directional derivatives using the implicit function theorem, and reconstructs the appropriate `ForwardDiff.Dual` structure. `fB` is a composed function chain tracking the current nesting level of partials extraction.
"""
function ift_(
    IFTObj::IFTObject{false},
    BNi::Union{Dual{<:Any,V},AbstractArray{<:Dual{<:Any,V}}},
    fB::FB,
) where {V,FB}
    if V <: Dual # recursion
        return ift_(IFTObj, extract_partials(BNi), extract_partials ∘ fB)
    end
    return solve_partials(IFTObj, BNi, fB)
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
    ift_recursive(y::Y, f::F, args, neg_A, ::Type{DT}, fY::FY=identity) where {Y, F<:Function, T, V, N, DT<:Dual{T,V,N}, FY<:Function}
```
Recursively applies the implicit function theorem for the symmetric-tag case to compute higher-order derivatives. Starting from the innermost Dual level, it evaluates `f` at the current `y`, solves for the directional derivatives using `ift_`, seeds `y` symmetrically via `seed_symm`, and promotes to the next Dual order. `fY` is a composed function chain that extracts the current nesting level from `y` and `args` before evaluation.
"""
function ift_recursive(
    IFTObj::IFTObject{false},
    args,
    ::Type{<:Dual{<:Any,V}},
    fY::FY = identity,
) where {V,FY}
    if V <: Dual # recursion
        IFTObj = ift_recursive(IFTObj, pvalue(args), V, pvalue ∘ fY) # recursive make_dual
        IFTObj = seed_symm(IFTObj, fY) # seed symmetrically
        BNi = getBNi(IFTObj, args, fY)
        return ift_(IFTObj, BNi, fY) # next order IFT and return Dual
    end
    BNi = getBNi(IFTObj, args, fY)
    return ift_(IFTObj, BNi, fY) # first order IFT and return Dual
end

"""
```julia
    solve_partials_value(IFTObj::IFTObject,args,BNi::Union{<:Dual,AbstractArray{<:Dual}},fY::FY,fB::FB) where {FY,FB}
```
Solves for the `partials.value` field of the Dual in the mixed-tag case. First checks for symmetric layers via `seed_mixed` to avoid redundant solves, then computes and solves the remaining `partials.value` fields when needed. Updates `y` inplace in `IFTObject` and returns the new function chain `fB` from where solves should continue.
"""
function solve_partials_value(
    IFTObj::IFTObject,
    args,
    BNi::Union{<:Dual,AbstractArray{<:Dual}},
    fY::FY,
    fB::FB,
) where {FY,FB}
    IFTObj, (fB_, seeded, needs_solve) = seed_mixed(IFTObj, fB ∘ fY)
    if seeded
        fB = fB_ ∘ fB
        if !needs_solve
            return IFTObj, fB
        end
        # If we are here we have symmetrically seeded some levels but not until an inner most value field, so we need to adjust.
        # We may have something like Dual{T1,Dual{T1,Dual{T2,Dual{T2}}}} (outer 2 layers and inner 2 layers are symmetric). In this case
        # value.partials == partials.value, but partials.partials (a 2nd order dual of type Dual{T2,Dual{T2}}) is unseeded. We hence need to 
        # solve the partials.partials.value.value before we can continue. If we end up here, we are solving this partials.partials.value.value field
        fB = extract_partials ∘ fB
        BNi = fB(getBNi(IFTObj, args, fY)) # previous BNi is irrelevant since we have seeded some levels previous BNi does not account for these additional seeds added 
    end
    fE = nested_pvalue ∘ extract_partials
    return solve_partials(IFTObj, BNi, fB ∘ fY, fE), fB
end
# same as above, but BNi needs to be computed. 
function solve_partials_value(IFTObj::IFTObject, args, fY::FY, fB::FB) where {FY,FB}
    IFTObj, (fB_, seeded, needs_solve) = seed_mixed(IFTObj, fB ∘ fY)
    if seeded
        fB = fB_ ∘ fB
        if !needs_solve
            return IFTObj, fB
        end
        fB = extract_partials ∘ fB
    end
    BNi = fB(getBNi(IFTObj, args, fY))
    fE = nested_pvalue ∘ extract_partials
    return solve_partials(IFTObj, BNi, fB ∘ fY, fE), fB
end
"""
```julia
    solve_partials(y::Dual, BNi::Dual{T,V,1}, fB::Function, neg_A, fE::Function=extract_partials) where {T,V}
    solve_partials(y::Union{<:Dual, AbstractVector{<:Dual}}, BNi::Union{<:Dual, AbstractArray{<:Dual}}, fB::Function, neg_A, fE::Function=extract_partials)
    solve_partials(y::IFTStruct, BNi::Union{<:Dual, AbstractArray{<:Dual}}, fB::Function, neg_A, fE::Function=extract_partials)
```
Solves for the directional derivatives at the current Dual level by extracting the RHS via `fE(BNi)`, solving the IFT system with `neg_A`, and updating the partials field of `y` via `update_dual`. `fB` tracks the nesting level for updating. The `IFTStruct` variant delegates to the vector case and returns the struct.
"""
function solve_partials(
    IFTObj::IFTObject,
    BNi::Union{Dual,AbstractArray{<:Dual}},
    fB::FB,
    fE::FE = extract_partials,
) where {FB,FE}
    dyy = solve_ift(IFTObj, fE(BNi)) # solve for partials field
    return update_dual(IFTObj, dyy, extract_partials ∘ fB)
end

"""
```julia
    ift_mixed_(BNi::B, fB::FB, y::Y, f::F, fY::FY, args, neg_A) where {T, V, N, VB<:Dual{T,V,N}, F<:Function, FB<:Function, FY<:Function, Y, B<:Union{VB, AbstractArray{VB}}}
```
For a given order of differentiation with mixed tags, recursively computes all directional derivatives using the implicit function theorem. First recurses into `partials.value` fields (via `pvalue`), then solves the `partials.value` level via `solve_partials_value`, and finally recurses into `partials.partials` fields (via `extract_partials`). At each level, `solve_partials_value` checks for symmetric layers to avoid redundant solves.
"""
function ift_(
    IFTObj::IFTObject{true},
    args,
    BNi::Union{Dual{<:Any,V},AbstractArray{<:Dual{<:Any,V}}},
    fY::FY,
    fB::FB,
) where {V,FB,FY}
    if V <: Dual # Recursion
        IFTObj = ift_(IFTObj, pvalue(args), pvalue(BNi), fY, pvalue ∘ fB) # solves partials.value field 
        IFTObj, fB = solve_partials_value(IFTObj, args, BNi, fY, fB) # solves partials.value field  
        BNi = fB(getBNi(IFTObj, args, fY)) # Evaluate at the new dual and perform
        return ift_(IFTObj, args, extract_partials(BNi), fY, extract_partials ∘ fB) # solves partials.partials fields
    end
    return solve_partials(IFTObj, BNi, fB ∘ fY)
end
function ift_recursive(
    IFTObj::IFTObject{true},
    args,
    ::Type{<:Dual{<:Any,V}},
    fY::FY = identity,
) where {V,FY}
    if V <: Dual # recursion
        IFTObj = ift_recursive(IFTObj, pvalue(args), V, pvalue ∘ fY) # solves value field
        IFTObj, fB = solve_partials_value(IFTObj, args, fY, identity) # solves partials.value fields
        BNi = fB(getBNi(IFTObj, args, fY))
        return ift_(IFTObj, args, extract_partials(BNi), fY, extract_partials ∘ fB) # solves partials.partials fields
    end
    # First order dual
    BNi = getBNi(IFTObj, args, fY)
    return solve_partials(IFTObj, BNi, fY)
end
"""
```julia
    ift(y::Union{V, AbstractVector{V}}, f::Function, args; DT=nothing, tag_is_mixed=nothing, args_needs_promotion=true, Fbuff=nothing, inplace=false) where {V<:Real}
    ift(y::Union{V, AbstractVector{V}}, f::Function, args, args_primal; DT=nothing, tag_is_mixed=nothing, args_needs_promotion=true, Fbuff=nothing, inplace=false) where {V<:Real}
```
Compute higher-order derivatives using the implicit function theorem (IFT) and (nested) Dual numbers. 
Input:
- `y`            : primal input solution to the root finding problem (scalar or `AbstractVector`)
- `f`            : function handle that takes `y` and `args` as inputs. `f(y, args) = 0` is assumed to define the implicit relationship between `y` and values given as `args`. When `inplace=true`, the in-place signature `f!(F, y, args)` is expected instead.
- `args`         : tuple or data structure containing Dual numbers indicating the differentiation structure
- `args_primal`  : primal values of `args`. If not provided, computed internally via `nested_pvalue(args)`.
Optional Input:
- `DT`                   : Target Dual type for the output. If not provided, it is inferred from `args`.
- `tag_is_mixed`         : Boolean indicating if mixed tags are present in `args`. If not provided, it is inferred from `args`.
- `args_needs_promotion` : Boolean indicating if `args` need to be promoted to a common Dual type.
- `Fbuff`                : Pre-allocated buffer (`AbstractVector`) for in-place function evaluation. Must have the same size as `y`. If `nothing` (default), a buffer is allocated internally when `inplace=true`. Providing `Fbuff` automatically sets `inplace=true`.
- `inplace`              : Boolean indicating if an in-place version of `f` is being used. If `true`, the function signature `f!(F, y, args)` is expected, where `F` is the output vector to be mutated. `F` is allocated internally (once with primal element types to compute the Jacobian, and once with Dual element types when evaluating the Duals). The Dual buffer is created with `similar(y, DT)` and reused for each differentiation order. Lower order duals are hence always promoted to the target Dual type.
Output:
- Returns `y` as a Dual number with the appropriate order and partial derivatives computed using the IFT.
The function works by first determining the order of differentiation and whether mixed tags are present.

!!! note
    Even when tags are mixed, the implementation checks for partial symmetry at each nesting level. If some nested Dual layers share the same tag, those layers are seeded symmetrically (copying `value.partials` into `partials.value`), avoiding redundant IFT solves for those levels.

!!! warning
    When mixed tags are detected, but `tag_is_mixed=false` is provided, a check is performed to ensure that the number of partials are consistent across the Dual types in `args`. If inconsistencies are found, an error is thrown. No other checks are performed and it is the user's responsibility to ensure symmetry of partial derivatives in this case.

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
    DT_ = eltype(IFTObj)
    args_ = args_needs_promotion ? promote_common_dual_type(args, DT_) : args
    IFTObj = ift_recursive(IFTObj, args_, DT_)
    return extract_y(IFTObj)
end

export ift
