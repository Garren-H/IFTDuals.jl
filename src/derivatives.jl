
solve_and_restructure(
    BK_buff::Tuple{Vararg{Union{T,AbstractArray{T},SolveMat},M}},
    negJ,
) where {M,T<:Number} = ntuple_stable(Val(M), solve_and_restructure, BK_buff, negJ)
function solve_and_restructure(
    i::Int,
    BK_buff::Tuple{Vararg{Union{T,AbstractArray{T}}}},
    neg_J::T,
) where {T<:Number}
    return if ismutable(BK_buff[i])
        BK_buff[i] ./= neg_J
        BK_buff[i]
    else
        BK_buff[i] / neg_J
    end
end

# solve_and_restructure(BK_buff::AbstractVector{T}, neg_J::LU{T}) where {T<:Number} =
#     (ldiv!(neg_J, BK_buff); BK_buff) # all parts is 1, so we just solve
function solve_and_restructure(
    i::Int,
    BK_buff::Tuple{Vararg{SolveMat{<:Any,<:AbstractMatrix{T}}}},
    neg_J::LU{T},
) where {T<:Number}
    ldiv!(neg_J, BK_buff[i]) # we solve specialized tranpose logic
    return parent(BK_buff[i])
end

"""
```julia
    solve_ift(IFTObj::IFTObject,BNi::Union{Number,AbstractArray{<:Number}})
```
Solves the implicit function theorem system for directional derivatives. For vector `y`, `neg_J` is an LU factorization and the solve uses left-division. For scalar `y`, `neg_J` is scalar: multiple partials use `BK_buff`, while a single partial is divided directly. Mutable buffers are updated in place; immutable StaticArray buffers return the divided result.
"""
function solve_ift(IFTObj::IFTObject, BNis::Tuple{Vararg{Union{Number,AbstractArray{<:Number}}}})
    neg_J = IFTObj.neg_J
    BK_buff = @inbounds get_subarr(IFTObj, BNis) # copies BNi into the Array IFTObj.BK_buff trimmed to the same dimensions, or copies to SArray
    return solve_and_restructure(BK_buff, neg_J)
end

getBNi(IFTObj::IFTObject, args, fY::FY) where {FY} = getBNi(IFTObj.y, IFTObj.f, args, fY)
# handle both in-place and out-of-place functions
function getBNi(y::IFTStruct, f!::F, args, fY::FY) where {F,FY}
    FF = fY(y.F)
    f!(FF, fY(y.y), args)
    return FF
end
getBNi(y::Union{<:Dual,AbstractVector{<:Dual}}, f::F, args, fY::FY) where {F,FY} = f(fY(y), args)

# extract each BNi for the ders to solve
extract_each_BNi(
    BNi::Union{AbstractArray{<:Number},Number},
    paths_to_solve::Tuple{Vararg{ComposedF}},
) = Base.first(paths_to_solve)(BNi)
extract_each_BNi(
    BNi::Union{AbstractArray{<:Number},Number},
    paths_to_solve::Tuple{Vararg{Tuple{Vararg{ComposedF}}}},
) = (
    extract_each_BNi(BNi, Base.first(paths_to_solve)),
    extract_each_BNi(BNi, Base.tail(paths_to_solve))...,
)
extract_each_BNi(::Union{AbstractArray{<:Number},Number}, ::Tuple{}) = ()

@inline function get_fY_fB(::IFTObject{false,DT}, ::Val{N}) where {DT<:Dual,N}
    Dorder = order(DT)
    if Dorder === 1 && N === 1
        (identity, extract_partials)
    elseif Dorder === N
        (identity, ComposedF(ntuple(_ -> extract_partials, Val(Dorder))))
    else
        (
            ComposedF(ntuple(_ -> pvalue, Val(Dorder - N))),
            ComposedF(ntuple(_ -> extract_partials, Val(N))),
        )
    end
end

function SolveOrder(IFTObj::IFTObject{true,DT}, args, ::Val{N}) where {DT<:Dual,N} # entry
    BNi = getBNi(IFTObj, args, identity) # single eval per der order
    paths = paths_mixed(DT, Val(N)) # first entry is a Tuple{Vararg{ComposedF}} of paths to solve. Second is a Tuple{Vararg{Tuple{ComposedF}}} of paths to seed
    ders = solve_ift(IFTObj, extract_each_BNi(BNi, paths)) # solves a larger system and return an AbstractArray which can be thought of as a collecction of solved arrays
    return update_dual(IFTObj, ders, paths) # updates all solved and mixed paths in a single go
end
function SolveOrder(IFTObj::IFTObject{false,DT}, args, ::Val{N}) where {DT<:Dual,N}
    fY, fB = get_fY_fB(IFTObj, Val(N))
    paths = paths_mixed(DT, Val(N))
    ders = solve_ift(IFTObj, (fB(getBNi(IFTObj, args, fY)),)) # always a single tuple 
    return update_dual(IFTObj, ders, paths)
end

# Below unrolls the loop with Val args
@inline SolveOrders(::Val{1}, IFTObj::IFTObject{true}, args) = SolveOrder(IFTObj, args, Val(1))
@inline SolveOrders(::Val{1}, IFTObj::IFTObject{false}, args) = SolveOrder(IFTObj, args, Val(1)) # method ambiguity
SolveOrders(::Val{N}, IFTObj::IFTObject{true}, args) where {N} =
    SolveOrder(SolveOrders(Val(N - 1), IFTObj, args), args, Val(N))
SolveOrders(::Val{N}, IFTObj::IFTObject{false}, args) where {N} =
    SolveOrder(SolveOrders(Val(N - 1), IFTObj, pvalue(args)), args, Val(N))

"""
```julia
    ift_recursive(IFTObj::IFTObject{<:Any,DT}, args) where DT<:Dual
```
Recursively applies the implicit function theorem for the symmetric-tag case to compute higher-order derivatives. Starting from the innermost Dual level, it evaluates `f` at the current `y`, solves for the directional derivatives using `ift_`, seeds `y` symmetrically via `seed_symm`, and promotes to the next Dual order. `fY` is a composed function chain that extracts the current nesting level from `y` and `args` before evaluation.
"""
ift_recursive(IFTObj::IFTObject{<:Any,DT}, args) where {DT<:Dual} =
    SolveOrders(Val(order(DT)), IFTObj, args)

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

function ift(
    IFTObj::IFTObject{tag_is_mixed,DT},
    args;
    args_needs_promotion::Bool = true,
) where {tag_is_mixed,DT<:Dual}
    IFTObj =
        (tag_is_mixed || (order(DT) === 1)) ? ift_recursive(IFTObj, args) :
        ift_recursive(IFTObj, args_needs_promotion ? promote_common_dual_type(args, DT) : args) # mixed partials and first order does not need promotion
    return extract_y(IFTObj)
end

export ift
