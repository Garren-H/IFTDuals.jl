module IFTDualsStaticArraysExt

import IFTDuals:
    WrapperDerJac,
    is_valid_BK,
    is_lu,
    ismutable,
    pvalue,
    nested_pvalue,
    promote_common_dual_type,
    getJac,
    construct_BK_buff,
    get_partials_dims,
    get_subarr,
    factor_lu,
    checksquare,
    lu,
    lu!,
    update_dual,
    update_dual_,
    _update_dual!,
    seed_symm,
    seed_symm_,
    seed_mixed,
    seed_mixed_,
    IFTStruct,
    IFTObject,
    Dual,
    jacobian!,
    solve_and_restructure,
    NewtonIFT,
    leftdiv
import StaticArrays: SArray, StaticVector, Size, StaticArray, LU, StaticMatrix, MMatrix, \
import LinearAlgebra: LowerTriangular
import ForwardDiff: jacobian, order

#checks.jl overloads
is_valid_BK(::Type{SArray}) = true
is_lu(::LU) = true

# utils.jl overloads
ismutable(::StaticVector) = false # always reassign IFTObj.y if StaticArrays are used
pvalue(x::StaticArray{<:Any,<:Dual}) = pvalue.(x) # handle with broadcasting, ensures that we return the same type of StaticArray
nested_pvalue(x::StaticArray{<:Any,<:Dual}) = nested_pvalue.(x) # handle with broadcasting, ensures that we return the same type of StaticArray
promote_common_dual_type(x::StaticArray{<:Any,T}, DT::Type{<:Dual}) where {T<:Real} =
    T === DT ? x : DT.(x)

# api.jl overloads
function getJac(::Val{true}, y::StaticVector{S,<:Number}, f, args_primal) where {S} # out of place function with static
    jacobian(WrapperDerJac{false}(f, args_primal), y)
end

function getJac(
    ::Val{true},
    y::StaticVector{S,T},
    f,
    args_primal,
    Fbuff::StaticVector{S,T},
) where {S,T<:Number} # inplace function with static
    return jacobian(WrapperDerJac{true}(f, args_primal), Fbuff, y)
end

function construct_BK_buff(::Val{true}, ::Type{DT}, neg_J::TJ) where {DT<:Dual,TJ<:Union{Number,LU}} # first arg is wether or not static arrays should be used
    partials_dims = get_partials_dims(DT)
    (isempty(partials_dims) && TJ <: Number) ? nothing : SArray # We do not know the size here yet. SArrays are constructed as needed. 
end

function get_subarr(::Type{SArray}, parts_arr::AbstractArray{T}) where {T}
    S = Tuple{size(parts_arr)...}
    BK = SArray{S,T}(parts_arr)
    return BK
end

# first arg is whether to use static arrays for solves
factor_lu(::Val{true}, neg_J::StaticMatrix) = (checksquare(neg_J); lu(neg_J)) # lu with StaticArray yields StaticArrays.LU
factor_lu(::Val{false}, neg_J::StaticMatrix) = (checksquare(neg_J); lu!(MMatrix(neg_J))) # lu! gives LinearAlgebra.LU

# derivatives.jl overloads
solve_and_restructure(
    BK_buff::StaticVector{<:Any,T},
    neg_J::LU{<:LowerTriangular{T}},
) where {T<:Number} = neg_J \ BK_buff
function solve_and_restructure(
    BK_buff::StaticArray{<:Any,T},
    neg_J::LU{<:LowerTriangular{T}},
) where {T<:Number} # could be made slightly more efficient by storing the reshape(...) directly
    s = size(BK_buff)
    BK_reshape = transpose(reshape(BK_buff, (prod(Base.front(s)), Base.last(s)))) # reshape into Nparts × N_funcs and then transpose
    BK_reshape = neg_J \ BK_reshape
    return reshape(BK_reshape, s)
end

# update_dual.jl overloads
Base.@propagate_inbounds update_dual(
    y::IFTStruct{<:StaticVector},
    val::AbstractArray{<:Number},
    f::F,
) where {F} = IFTStruct(update_dual(y.y, val, f), y.F) # remake struct
Base.@inline _update_dual!(y::S, val::AbstractVector{<:Number}, f::F) where {S<:StaticVector,F} =
    @inbounds S(update_dual_(y[i], val[i], f, ()) for i in eachindex(y))
Base.@propagate_inbounds Base.@inline _update_dual!(
    y::S,
    val::AbstractArray{<:Number},
    f::F,
) where {S<:StaticVector,F} = S(update_dual_(y[i], val, f, (i,)) for i in eachindex(y))
Base.@propagate_inbounds seed_symm(y::IFTStruct{<:StaticVector}, f::F) where {F} =
    IFTStruct(seed_symm(y.y, f), y.F) # remake struct
Base.@propagate_inbounds seed_symm(y::S, f::F) where {S<:StaticVector,F} =
    S(seed_symm_(yy, f) for yy in y)
Base.@propagate_inbounds seed_mixed(y::IFTStruct{<:StaticVector}, f::F) where {F} =
    IFTStruct(seed_mixed(y.y, f), y.F) # remake struct
Base.@propagate_inbounds seed_mixed(y::S, f::F) where {S<:StaticVector,F} =
    S(seed_mixed_(yy, f) for yy in y)

leftdiv(negJ::LU, F::StaticVector{<:Any,<:Dual}) = negJ \ F
function NewtonIFT(
    f!,
    y::AbstractVector{DT},
    F::AbstractVector{DT},
    args,
    negJ::LU,
) where {DT<:Dual}
    for _ in 1:order(DT)
        f!(F, y, args)
        # Newton step
        negΔy = leftdiv(negJ, F)
        y = y .+ negΔy
    end
end
function NewtonIFT(f, y::StaticVector{DT}, negJ::LU, args) where {DT<:Dual}
    for _ in 1:order(DT)
        F = f(y, args)
        # Newton step
        negΔy = leftdiv(negJ, F)
        y = y .+ negΔy
    end
    y
end

end
