function solve_and_restructure(BK_buff::Union{T,AbstractArray{T}}, neg_J::T) where {T<:Number}
    return if ismutable(BK_buff)
        BK_buff ./= neg_J
        BK_buff
    else
        BK_buff / neg_J
    end
end

solve_and_restructure(BK_buff::AbstractVector{T}, neg_J::LU{T}) where {T<:Number} =
    (ldiv!(neg_J, BK_buff); BK_buff) # all parts is 1, so we just solve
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
    BK_buff = @inbounds get_subarr(IFTObj, BNi) # copies BNi into the Array IFTObj.BK_buff trimmed to the same dimensions, or copies to SArray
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

"""
```julia
    ift_recursive(IFTObj::IFTObject{<:Any,DT}, args) where DT<:Dual
```
Recursively applies the implicit function theorem for the symmetric-tag case to compute higher-order derivatives. Starting from the innermost Dual level, it evaluates `f` at the current `y`, solves for the directional derivatives using `ift_`, seeds `y` symmetrically via `seed_symm`, and promotes to the next Dual order. `fY` is a composed function chain that extracts the current nesting level from `y` and `args` before evaluation.
"""
ift_recursive(IFTObj::IFTObject{<:Any,DT}, args) where {DT<:Dual} =
    @inline SolveEachDer(IFTObj, args, DT) # first order IFT and return Dual
function ift_recursive(IFTObj::IFTObject{false,DT}, args) where {V<:Dual,DT<:Dual{<:Any,V}} # Entry, solve previous ders, then final der
    IFTObj = SolveEachDer(IFTObj, pvalue(args), V) # recursive make_dual
    IFTObj = seed_symm(IFTObj, identity) # seed symmetrically
    fB = ComposedF(ntuple(_ -> extract_partials, Val(order(DT))))
    ders = solve_ift(IFTObj, fB(getBNi(IFTObj, args, identity)))
    return update_dual(IFTObj, ders, fB)
end
function SolveEachDer(
    IFTObj::IFTObject{false,DT},
    args,
    ::Type{V},
) where {DT<:Dual{<:Any,<:Dual},V<:Dual{<:Any,<:Dual}} # recursion - solve previous order first
    IFTObj = SolveEachDer(IFTObj, pvalue(args), pvalue(V))
    fY, fB = if pvalue(DT) === V
        pvalue, ComposedF(ntuple(_ -> extract_partials, Val(order(DT) - 1)))
    else
        orderV = order(V)
        ComposedF(ntuple(_ -> pvalue, Val(order(DT) - orderV))),
        ComposedF(ntuple(_ -> extract_partials, Val(orderV)))
    end
    IFTObj = seed_symm(IFTObj, fY)
    @inline ders = solve_ift(IFTObj, fB(getBNi(IFTObj, args, fY)))
    return update_dual(IFTObj, ders, fB ∘ fY)
end
function SolveEachDer(IFTObj::IFTObject{<:Any,DT}, args, ::Type{V}) where {DT<:Dual,V<:Dual} # first order from recursion
    DerOrder = order(DT)
    fY = if DT === V
        identity
    elseif DerOrder === 2
        pvalue
    else
        ComposedF(ntuple(_ -> pvalue, Val(DerOrder - 1)))
    end# handle both first order and that from recursion
    fB = extract_partials
    @inline ders = solve_ift(IFTObj, fB(getBNi(IFTObj, args, fY)))
    return update_dual(IFTObj, ders, fB ∘ fY)
end

# Checks if the path has a seed_mixed, and if so we need to seed
@inline needs_seed(f::ComposedF) = needs_seed(f.f)
@inline needs_seed(::Tuple{}) = false
@inline needs_seed(::Tuple{typeof(seed_mixed),Vararg}) = true
@inline needs_seed(t::Tuple) = needs_seed(Base.tail(t))

# Only the symmetric case changes.
@inline _append_partial(::Val{false}, prefix::Tuple) = (prefix..., extract_partials)
@inline _append_partial(::Val{true}, ::Tuple{}) = (extract_partials,)   # D = 1: no level below
@inline _append_partial(::Val{true}, prefix::Tuple) = _append_sym(Val(needs_seed(prefix)), prefix)
# A seed already exists earlier in the path: this entry is just a partial.
@inline _append_sym(::Val{true}, prefix::Tuple) = (prefix..., extract_partials)
# No seed yet: seed if the previous entry is pvalue.
@inline _append_sym(::Val{false}, prefix::Tuple)     = _append_sym(prefix, last(prefix))
@inline _append_sym(prefix::Tuple, ::typeof(pvalue)) = (prefix..., seed_mixed)
@inline _append_sym(prefix::Tuple, ::Any)            = (prefix..., extract_partials)

@inline paths_mixed_(::Type{DT}, ::Val{D}, ::Val{0}) where {DT<:Dual,D} = (ntuple(_ -> pvalue, D),)
# @inline paths_mixed_(::Type{DT}, ::Val{0}, ::Val{0}) where {DT<:Dual} = ((),)
@inline paths_mixed_(::Type{DT}, ::Val{D}, ::Val{D}) where {DT<:Dual,D} =
    (ntuple(_ -> extract_partials, D),)
@inline function paths_mixed_(::Type{DT}, ::Val{D}, ::Val{N}) where {DT<:Dual,D,N}
    V = pvalue(DT)
    sym = Val(is_symm(DT))
    value_paths = map(p -> (p..., pvalue), paths_mixed_(V, Val(D - 1), Val(N)))
    partial_paths = map(p -> _append_partial(sym, p), paths_mixed_(V, Val(D - 1), Val(N - 1)))
    return (value_paths..., partial_paths...)
end

"""
This gets the different combinations of partials and value fields which we need to solve for. 
"""
@inline paths_mixed(::Type{DT}, ::Val{N}) where {DT<:Dual,N} =
    map(ComposedF, paths_mixed_(DT, Val(order(DT)), Val(N)))

function SolveEachDer(
    IFTObj::IFTObject{true},
    BNi::Union{Number,AbstractArray{<:Number}},
    f::ComposedF,
)
    if needs_seed(f) # here we seed.
        seed_mixed(IFTObj, f)
    else
        ders = solve_ift(IFTObj, f(BNi))
        update_dual(IFTObj, ders, f)
    end
end
@inline SolveEachDer(
    IFTObj::IFTObject{true},
    BNi::Union{Number,AbstractArray{<:Number}},
    f::Tuple{ComposedF},
) = SolveEachDer(IFTObj, BNi, Base.first(f))
SolveEachDer(
    IFTObj::IFTObject{true},
    BNi::Union{Number,AbstractArray{<:Number}},
    f::Tuple{Vararg{ComposedF}},
) = SolveEachDer(SolveEachDer(IFTObj, BNi, Base.first(f)), BNi, Base.tail(f))

function SolveOrder(IFTObj::IFTObject{true,DT}, args, ::Val{N}) where {DT,N} # entry
    BNi = getBNi(IFTObj, args, identity) # single eval per loop
    paths = paths_mixed(DT, Val(N))
    return SolveEachDer(IFTObj, BNi, paths) # recurse to avoid type instability on runtime for loop on paths
end

ift_recursive(IFTObj::IFTObject{true,DT}, args) where {DT<:Dual{<:Any,<:Dual}} =
    SolveOrders(IFTObj, args, Val(order(DT)))
# Below unrolls the loop with Val args
@inline SolveOrders(IFTObj::IFTObject{true}, args, ::Val{1}) = SolveOrder(IFTObj, args, Val(1))
SolveOrders(IFTObj::IFTObject{true}, args, ::Val{N}) where {N} =
    SolveOrder(SolveOrders(IFTObj, args, Val(N - 1)), args, Val(N))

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
