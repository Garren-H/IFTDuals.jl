"""
```julia
    IFTStruct{Y<:AbstractVector{<:Dual},F<:AbstractVector{<:Dual}}
```
Stores `y` and `F` for an in-place implicit function `f!(F, y, args)`. `y` and `F` use the target Dual type and are reused throughout differentiation.
"""
struct IFTStruct{Y<:AbstractVector{<:Dual},TF<:AbstractVector{<:Dual}}
    y::Y
    F::TF
    IFTStruct{Y,TF}(y::Y, F::TF) where {T<:Dual,Y<:AbstractVector{T},TF<:AbstractVector{T}} =
        new{Y,TF}(y, F)
end
function IFTStruct(y::AbstractVector, ::Type{DT}) where {DT<:Dual}
    ynew = DT.(y)
    Fnew = similar(ynew)
    return IFTStruct(ynew, Fnew)
end
IFTStruct(y::Y, F::TF) where {T<:Dual,Y<:AbstractVector{T},TF<:AbstractVector{T}} =
    IFTStruct{Y,TF}(y, F)
Base.length(y::IFTStruct) = length(y.y)
ismutable(y::IFTStruct) = ismutable(y.y)

const ValidYIFT{DT<:Dual} = Union{DT,AbstractVector{DT},IFTStruct{<:AbstractVector{DT}}}

validate_args(::Val{false}, y, f, neg_J, BK_buff) = nothing
function validate_args(
    ::Val{true},
    y::TY,
    f::TF,
    neg_J::TJ,
    BK_buff::TB,
) where {DT<:Dual,TY<:ValidYIFT{DT},TF,TJ,TB}
    is_valid_BK(BK_buff) || throw(
        ArgumentError(
            "Valid BK_buff types as Union{Nothing,Array,Val{:Static}}. Found $(red(TJ)) instead.",
        ),
    )
    TB <: AbstractArray &&
        eltype(TB) <: Dual &&
        throw(
            ArgumentError(
                "The buffer for solves is expected to have non-dual eltype. Found $(red(TB))",
            ),
        )
    ty, tj = TY <: Number ? ("scalar", "scalar") : ("vector", "LinearAlgebra.LU or StaticArrays.LU")
    (TY <: Number && TJ <: Number) ||
        ((TY <: AbstractVector || TY <: IFTStruct) && is_lu(neg_J)) ||
        throw(
            ArgumentError(
                "With `y` a $ty, expected `neg_J` to be a $(green(tj)). Found $(red(TJ)) instead.",
            ),
        )
    partials_dims = get_partials_dims(DT)
    all_parts_is_one = isempty(partials_dims)
    l = prod(partials_dims)
    if TY <: Number
        all_parts_is_one && (
            TB <: Nothing || throw(
                ArgumentError(
                    "With scalar `y` and all partials of size 1 a storage buffer is expected to be $(green(Nothing)). Found $(red(TB)).",
                ),
            )
        )
        TB <: AbstractArray && (
            length(BK_buff) < l && throw(
                DimensionMismatch(
                    "Incompatable dimensions of the solve array. Expected length $(green(l)) but got $(red(length(BK_buff)))",
                ),
            )
        )
    else
        if TB <: Nothing
            throw(ArgumentError("Expected a buffer for solves. Found nothing"))
        elseif TB <: AbstractArray
            l *= length(y)
            length(BK_buff) < l && throw(
                DimensionMismatch(
                    "Incompatable dimensions of the solve array. Expected length $(green(l)) but got $(red(length(BK_buff)))",
                ),
            )
        end
    end
end

"""
```julia
    IFTObject(y, f, args, args_primal; neg_J=nothing, Fbuff=nothing, DT=nothing,
              tag_is_mixed=Val(nothing), inplace=Val(false), use_static=Val(false),
              check_args=Val(true))
    IFTObject(Val(tag_is_mixed), y, f, neg_J, BK_buff, check_args=Val(true))
```
Stores reusable primal, target-Dual, Jacobian, and work-buffer data for repeated implicit differentiation calls. Construct once, then call `ift(IFTObj, args)` as the public direct-reuse interface.

The convenience constructor accepts:
- `y::Union{Number,AbstractVector{<:Number}}`: primal solution of `f(y, args_primal) = 0`.
- `f`: out-of-place `f(y, args)` or in-place `f!(F, y, args)` implicit function.
- `args`: differentiated arguments used to detect the target Dual type and differentiation structure.
- `args_primal`: primal values of `args`, normally obtained once with `nested_pvalue(args)`.
- `neg_J=nothing`: optionally supply `-∂f/∂y`. An `AbstractMatrix` is factorized internally; a scalar or existing LU factorization is reused.
- `Fbuff=nothing`: primal in-place work buffer. Used only to compute the Jacobian for an in-place function. Supplying it automatically selects inplace mode. If `neg_J` is supplied, `Fbuff` is not needed, but `inplace=Val(true)` must be set explicitly for an in-place `f`.
- `DT=nothing`: target Dual type. If omitted, inferred from `args`.
- `tag_is_mixed=Val(nothing)`: differentiation-tag structure. Use `Val(false)` only if partial symmetry is guaranteed; otherwise unexpected behavior may result without an error.
- `inplace=Val(false)`: use `Val(true)` for `f!(F, y, args)`.
- `use_static=Val(false)`: request StaticArrays-compatible Dual buffer construction.
- `check_args=Val(true)`: validate constructor inputs against supported types and sizes. `Val(false)` skips validation and may cause unintended behavior.

The low-level constructor accepts the precomputed `y`, `f`, `neg_J`, and solve buffer `BK_buff`. A `Val`-wrapped mixed-tag flag is first and `check_args` is last. For vector `y`, `BK_buff` is a vector of length `length(y)` if all partial dimensions have size 1; otherwise it is an `Array` with dimensions `(N_inner..., N_outer..., length(y))`, omitting partial dimensions of size 1. For scalar `y`, `BK_buff` is `nothing` if all partial dimensions have size 1; otherwise it is an `Array` with dimensions `(N_inner..., N_outer...)`. For `use_static=Val(true)`, `BK_buff` is expected to be a compatible StaticArray.

StaticArrays are used for solve steps only when `use_static=Val(true)`. This requires static-compatible `y`; for inplace functions, `y` and `F` must also be static-compatible.
"""
struct IFTObject{
    tag_is_mixed,
    DT<:Dual, # resulting dual
    TY<:ValidYIFT{DT}, # in scalar case we may build each time instead of preallocated vector. 
    TF,
    TJ,
    TB<:Union{Nothing,AbstractArray,Val{:Static}}, # we use Val(:Static) if static arrays is requested. Otherwise nothing if all scalars and 1 partials in all directions. Otherwise an AbstractArray
}
    y::TY # resulting dual; needs mutable update for scalars and SVector
    f::TF # f(y,args) or f!(F,y,args)
    neg_J::TJ # factorization of (-J) or scalar
    BK_buff::TB # storage container for solves
    function IFTObject{tag_is_mixed,DT,TY,TF,TJ,TB}(
        y::TY,
        f::TF,
        neg_J::TJ,
        BK_buff::TB,
        check_args::Val,
    ) where {tag_is_mixed,DT,TY,TF,TJ,TB}
        validate_args(check_args, y, f, neg_J, BK_buff)
        tag_is_mixed isa Bool || throw(ArgumentError("tag_is_mixed is expected to be a Bool"))
        #always use tag_is_mixed = false if first order even if user says otherwise
        new{tag_is_mixed,DT,TY,TF,TJ,TB}(y, f, neg_J, BK_buff)
    end
    function IFTObject{tag_is_mixed,DT,TY,TF,TJ,TB}(
        IFTObj::IFTObject{tag_is_mixed,DT,TY,TF,TJ,TB},
        y::TY,
    ) where {tag_is_mixed,DT,TY,TF,TJ,TB}
        if ismutable(y)
            IFTObj
        else
            new{tag_is_mixed,DT,TY,TF,TJ,TB}(y, IFTObj.f, IFTObj.neg_J, IFTObj.BK_buff)
        end
    end
end
eltype(::IFTObject{<:Any,DT}) where {DT} = DT
IFTObject(
    ::Val{tag_is_mixed},
    y::TY,
    f::TF,
    neg_J::TJ,
    BK_buff::TB,
    check_args::Val = Val(true),
) where {tag_is_mixed,DT,TY<:ValidYIFT{DT},TF,TJ,TB} =
    IFTObject{tag_is_mixed,DT,TY,TF,TJ,TB}(y, f, neg_J, BK_buff, check_args)

function IFTObject(
    y::Union{Number,AbstractVector{<:Number}},
    f,
    args,
    args_primal;
    neg_J = nothing,
    Fbuff = nothing,
    DT = nothing,
    tag_is_mixed::Val = Val(nothing),
    inplace::Val = Val(false),
    use_static::Val = Val(false),
    check_args::Val = Val(true),
)
    eltype(y) isa Dual && throw(ArgumentError("Input y cannot be a Dual.")) # pre-empt
    # perform some check first
    der_order, DT, tag_is_mixed_ = check_tags(tag_is_mixed, DT, args)
    # Now diff
    der_order == 0 && return y # No differentiation needed
    inplace_ = (is_inplace(inplace) || !isnothing(Fbuff)) ? Val(true) : Val(false)  # in case a buffer is provided, but user did not set inplace to true
    neg_J = get_neg_J(inplace_, use_static, neg_J, y, f, args_primal, Fbuff)
    BK_buff = construct_BK_buff(use_static, DT, neg_J)
    IFTObject(
        tag_is_mixed_,
        is_inplace(inplace_) ? IFTStruct(y, DT) : y isa AbstractVector ? DT.(y) : DT(y),
        f,
        neg_J,
        BK_buff,
        check_args,
    )
end

function prep_negJ_(use_static::Val, neg_J::AbstractMatrix)
    _1 = -one(eltype(neg_J))
    if ismutable(neg_J)
        neg_J .*= _1
    else
        neg_J = _1 * neg_J
    end
    return factor_lu(use_static, neg_J)
end

factor_lu(::Val{false}, neg_J::AbstractMatrix) =
    (checksquare(neg_J); (ismutable(neg_J) ? lu! : lu)(neg_J))
factor_lu(::Val{true}, neg_J::AbstractMatrix) =
    throw(MethodError(factor_lu, Tuple{Val{true},typeof(neg_J)})) # will result in type instability or large allocs. So mark as unimplemented 
factor_lu(::Val, neg_J::Number) = neg_J

get_neg_J(::Val{false}, use_static::Val, ::Nothing, y::Number, f, args_primal, ::Nothing) =
    -derivative(WrapperDerJac{false}(f, args_primal), y) #DT(y)
# we use jacobian! instead of jacobian here. Both internally rely on ForwardDiff.Chunk(x), where x is a runtime variable resulting in runtime ForwardDiff.Chunk struct and hence type instability. jacobian! curbs the type instability to the internals of ForwardDiff - J is mutated inplace and the return type is known at compile time.
function get_neg_J(
    ::Val{false},
    use_static::Val,
    ::Nothing,
    y::AbstractVector,
    f,
    args_primal,
    ::Nothing,
)
    J = getJac(use_static, y, f, args_primal)
    prep_negJ_(use_static, J)
end
function get_neg_J(
    ::Val{true},
    use_static::Val,
    ::Nothing,
    y::AbstractVector{T},
    f,
    args_primal,
    Fbuff::Union{Nothing,AbstractVector{T}},
) where {T<:Number}
    Fbuff_ =
        Fbuff === nothing ? similar(y) :
        (
            size(Fbuff) == size(y) || throw(
                DimensionMismatch(
                    "Provided buffer Fbuff must have the same size as y. Expected $(green(size(y))) but found $(red(size(Fbuff)))",
                ),
            );
            Fbuff
        )
    J = getJac(use_static, y, f, args_primal, Fbuff_)
    prep_negJ_(use_static, J)
end
get_neg_J(::Val, use_static::Val, neg_J::AbstractMatrix, y, f, args_primal, Fbuff) =
    factor_lu(use_static, neg_J)
get_neg_J(::Val, ::Val, neg_J, y, f, args_primal, Fbuff) = neg_J # either a number or LU from LinearAlgebra or StaticArrays

# function barriers to overload StaticArrays.jl
function getJac(::Val{false}, y::AbstractVector{<:Number}, f, args_primal) # out of place function with non-static
    ly = length(y)
    J = similar(y, (ly, ly))
    jacobian!(J, WrapperDerJac{false}(f, args_primal), y)
    return J
end
function getJac(
    ::Val{false},
    y::AbstractVector{T},
    f,
    args_primal,
    Fbuff::AbstractVector{T},
) where {T<:Number} # inplace function with non-static
    ly = length(y)
    J = similar(y, (ly, ly))
    jacobian!(J, WrapperDerJac{true}(f, args_primal), Fbuff, y)
    return J
end

function construct_BK_buff(
    ::Val{false},
    ::Type{DT},
    neg_J::TJ,
) where {DT<:Dual,TJ<:Union{Number,LU}} # final arg is wether or not static arrays should be used
    primal_type = nested_pvalue(DT)
    partials_dims = get_partials_dims(DT)
    if TJ <: Number && isempty(partials_dims)
        nothing
    else
        Vector{primal_type}(undef, prod(partials_dims) * size(neg_J, 1))
    end
end

@noinline _buff_too_small(l, n) =
    n < l && throw(
        DimensionMismatch(
            "Partial-array length exceeds solve-buffer length, $(green(l)) > $(red(n))",
        ),
    )
function get_subarr(::Y, BK_buff::Array{T}, parts_arr::AbstractArray{T}) where {Y,T}
    s = size(parts_arr)
    Nders = prod(Base.front(s))
    Nfuncs = Base.last(s)
    l = Nders * Nfuncs
    @boundscheck _buff_too_small(l, length(BK_buff))
    # @inbounds copyto!(BK_buff, 1, parts_arr, 1, l)
    _copy_parts!(BK_buff, parts_arr)
    @inbounds if Y <: Number # if y is a scalar we just do inplace divide
        reshape(view(BK_buff, Base.OneTo(l)), s)
    else # dispatches to similar ldiv! path as Duals 
        SolveMat{Nders}(reshape(view(BK_buff, Base.OneTo(l)), (Nders, Nfuncs)))
    end
end

function _copy_parts!(buf::AbstractArray{T}, parts::AbstractArray{T,N}) where {T,N}
    lead = CartesianIndices(Base.front(axes(parts)))   # leading dims
    Nd = length(lead)
    @inbounds for f in axes(parts, N)
        off = (f - 1) * Nd
        for k in 1:Nd
            buf[off + k] = parts[lead[k], f]
        end
    end
    return nothing
end

Base.@propagate_inbounds get_subarr(IFTObj::IFTObject, parts::AbstractArray{<:Number}) =
    get_subarr(IFTObj.y, IFTObj.BK_buff, parts)
get_subarr(::IFTObject, parts::Number) = parts # no need to store in arr

extract_y(IFTObj::IFTObject) = extract_y(IFTObj.y)
extract_y(y::IFTStruct) = y.y
extract_y(y) = y

export IFTObject
