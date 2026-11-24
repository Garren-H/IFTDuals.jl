"""
```julia
    IFTStruct{Y<:AbstractVector{<:Dual},F<:AbstractVector{<:Dual}}
```
Struct to help identify cases of inplace functions and store this buffer to be reused across evaluations. 
"""
struct IFTStruct{Y<:AbstractVector{<:Dual},F<:AbstractVector{<:Dual}}
    y::Y
    F::F
end
IFTStruct(y::AbstractVector, ::Type{DT}) where {DT<:Dual} = IFTStruct(init_y(y, DT), similar(y, DT))

const ValidYIFT{DT<:Dual} = Union{DT,AbstractVector{DT},IFTStruct{<:AbstractVector{DT}}}

validate_args(::Val{false}, y, f, args, neg_J, BK_buff) = nothing
function validate_args(
    ::Val{true},
    y::TY,
    f::TF,
    args::TA,
    neg_J::TJ,
    BK_buff::TB,
) where {DT<:Dual,TY<:ValidYIFT{DT},TF,TA,TJ,TB}
    # 
    TB <: AbstractArray &&
        eltype(TB) <: Dual &&
        throw(ArgumentError("The buffer for solves is expected to have non-dual eltype. Found $TB"))
    ty, tj = TY <: Number ? ("scalar", "scalar") : ("vector", "factorization")
    (TY <: Number && TJ <: Number) ||
        ((TY <: AbstractVector || TY <: IFTStruct) && (TJ <: LU)) ||
        throw(ArgumentError("With `y` a $ty, expected `neg_J` to be a $tj. Found $TJ instead."))
    partials_dims = get_partials_dims(DT)
    all_parts_is_one = all(Base.Fix1(===, 1), partials_dims)
    if TY <: Number
        (all_parts_is_one && TB <: Nothing) || throw(
            ArgumentError(
                "With scalar `y` and all partials of size 1 a storage buffer is not used. Found $TB but expected nothing",
            ),
        )
        TB <: AbstractArray && (
            size(BK_buff) == partials_dims || throw(
                ArgumentError(
                    "With scalar `y` expected size of the buffer for solves to be (N_inner...,N_outer...,1). Expected $(partials_dims) but got $(size(BK_buff))",
                ),
            )
        )
    else
        TB <: Nothing && throw(ArgumentError("Expected a buffer for solves. Found nothing"))
        if all_parts_is_one
            TB <: AbstractVector || throw(
                ArgumentError(
                    "With vector `y` and all partials 1 a vector storage buffer is expected. Found $TB instead",
                ),
            )
        else
            TB <: AbstractArray && (
                size(BK_buff) == (partials_dims..., length(y)) || throw(
                    ArgumentError(
                        "Expected the buffer for solves to have size $((partials_dims...,length(y))). Found $(size(BK_buff)) instead",
                    ),
                )
            )
        end
    end
end

struct IFTObject{
    DT<:Dual, # resulting dual
    TY<:ValidYIFT{DT}, # in scalar case we may build each time instead of preallocated vector. 
    TF,
    TA,
    TJ,
    TB<:Union{Nothing,AbstractArray,Val}, # we use Val{SArray}/Val{MArray} if static arrays is requested. Otherwise nothing if all scalars and 1 partials in all directions. Otherwise an AbstractArray
}
    y::TY # resulting dual
    f::TF # f(y,args) or f!(F,y,args)
    args::TA # need to store this? Might not want to
    neg_J::TJ # factorization of (-J) or scalar
    BK_buff::TB # storage container for solves
    function IFTObject{DT,TY,TF,TA,TJ,TB}(
        y::TY,
        f::TF,
        args::TA,
        neg_J::TJ,
        BK_buff::TB,
        check_args::Val,
    ) where {DT,TY,TF,TA,TJ,TB}
        validate_args(check_args, y, f, args, neg_J, BK_buff)
        new{DT,TY,TF,TA,TJ,TB}(y, f, args, neg_J, BK_buff)
    end
end
IFTObject(
    y::TY,
    f::TF,
    args::TA,
    neg_J::TJ,
    BK_buff::TB,
    check_args::Val = Val(true),
) where {DT,TY<:ValidYIFT{DT},TF,TA,TJ,TB} =
    IFTObject{DT,TY,TF,TA,TJ,TB}(y, f, args, neg_J, BK_buff, check_args)

function IFTObject(
    y::Union{Number,AbstractVector{<:Number}},
    f,
    args;
    neg_J = nothing,
    Fbuff = nothing,
    DT = nothing,
    args_needs_promotion::Bool = true,
    tag_is_mixed::Val = Val(nothing),
    inplace::Val = Val(false),
    use_static::Val = Val(false),
    check_args::Val = Val(true),
)
    args_primal = nested_pvalue(args)
    IFTObject(
        y,
        f,
        args,
        args_primal;
        neg_J = neg_J,
        Fbuff = Fbuff,
        DT = DT,
        args_needs_promotion = args_needs_promotion,
        tag_is_mixed = tag_is_mixed,
        inplace = inplace,
        use_static = use_static,
        check_args = check_args,
    )
end

function IFTObject(
    y::Union{Number,AbstractVector{<:Number}},
    f,
    args,
    args_primal;
    neg_J::TJ = nothing,
    Fbuff = nothing,
    DT = nothing,
    args_needs_promotion::Bool = true,
    tag_is_mixed::Val = Val(nothing),
    inplace::Val = Val(false),
    use_static::Val = Val(false),
    check_args::Val = Val(true),
) where {TJ}
    eltype(y) isa Dual && throw(ArgumentError("Input y cannot be a Dual.")) # pre-empt
    # perform some check first
    der_order, DT, tag_is_mixed = check_tags(tag_is_mixed, DT, args)
    # Now diff
    der_order == 0 && return y # No differentiation needed
    is_inplace(inplace) || (isnothing(Fbuff) || (inplace = Val(true))) # in case a buffer is provided, but user did not set inplace to true
    neg_J = if TJ <: Nothing
        get_neg_J(inplace, y, f, args_primal, Fbuff)
    elseif TJ <: AbstractMatrix
        checksquare(neg_J)
        ismutable(neg_J) ? lu!(neg_J) : lu(neg_J)
    else
        neg_J
    end
    args_ = args_needs_promotion ? promote_common_dual_type(args, DT) : args # promote to common dual type if needed
    BK_buff = construct_BK_buff(use_static, DT, neg_J)
    IFTObject(
        is_inplace(inplace) ? IFTStruct(y, DT) : y isa AbstractVector ? init_y(y, DT) : DT(y),
        f,
        args_,
        neg_J,
        BK_buff,
        check_args,
    )
end

function prep_negA_(neg_A::AbstractMatrix)
    checksquare(neg_A) # Ensure square matrix
    _1 = -one(eltype(neg_A))
    if ismutable(neg_A)
        neg_A .*= _1
        neg_A = lu!(neg_A)
    else
        neg_A = _1 * neg_A
        neg_A = lu(neg_A) # LU factorization for later solves
    end
    return neg_A
end

get_neg_J(::Val{false}, y::Number, f, args_primal, ::Nothing) =
    -derivative(WrapperDerJac{false}(f, args_primal), y) #DT(y)
function get_neg_J(::Val{false}, y::AbstractVector, f, args_primal, ::Nothing)
    ff = WrapperDerJac{false}(f, args_primal)
    ly = length(y)
    J = similar(y, (ly, ly))
    jacobian!(J, ff, y)
    prep_negA_(J) #init_y
end
function get_neg_J(::Val{true}, y::AbstractVector, f, args_primal, F_buff)
    Fbuff =
        Fbuff === nothing ? similar(y) :
        (
            size(Fbuff) == size(y) || throw(
                DimensionMismatch(
                    "Provided buffer Fbuff must have the same size as y. Found size(Fbuff) = $(size(Fbuff)) and size(y) = $(size(y))",
                ),
            );
            Fbuff
        )
    ff = WrapperDerJac{true}(f, args_primal)
    ly = length(y)
    J = similar(y, (ly, ly))
    jacobian!(ff, Fbuff, y)
    prep_negA_(J) #IFTStruct
end

function construct_BK_buff(
    ::Val{false},
    ::Type{DT},
    neg_J::TJ,
) where {DT<:Dual,TJ<:Union{Number,LU}} # final arg is wether or not static arrays should be used
    primal_type = pvalue(DT)
    partials_dims = get_partials_dims(DT)
    if all(Base.Fix1(===, 1), partials_dims)
        TJ <: Number && return nothing
    end
    resulting_dims = TJ <: Number ? partials_dims : (partials_dims..., size(neg_J, 1))
    return Array{primal_type}(undef, resulting_dims)
end

get_subarr(::Nothing, parts_val::Number) = parts_val

function get_subarr(BK_buff::Array{T,N}, parts_arr::AbstractArray{T,NP}) where {T,N,NP}
    N < NP && throw(error("Oops"))
    s = size(parts_arr)
    BK = Base.unsafe_wrap(Array{T,NP}, pointer(BK_buff), s; own = false) # basically @view BK_buff[relevant_size...] but without intermediate objects. 
    Base.copyto!(BK, parts_arr)
    return BK
end
