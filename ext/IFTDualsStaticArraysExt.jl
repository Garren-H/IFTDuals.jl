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
    leftdiv,
    SolveMat
import StaticArrays:
    SArray, SMatrix, StaticVector, Size, StaticArray, LU, StaticMatrix, MMatrix, StaticULT, similar_type
import LinearAlgebra:
    UnitLowerTriangular, LowerTriangular, UnitUpperTriangular, UpperTriangular, parent, checksquare
import ForwardDiff: jacobian, order
import Base: \

#checks.jl overloads
is_valid_BK(::Type{SArray}) = true
is_lu(::LU) = true

# utils.jl overloads
ismutable(::StaticVector) = false # always reassign IFTObj.y if StaticArrays are used
pvalue(x::StaticArray{<:Any,<:Dual}) = pvalue.(x) # handle with broadcasting, ensures that we return the same type of StaticArray
nested_pvalue(x::StaticArray{<:Any,<:Dual}) = nested_pvalue.(x) # handle with broadcasting, ensures that we return the same type of StaticArray
promote_common_dual_type(x::StaticArray{<:Any,T}, DT::Type{<:Dual}) where {T<:Real} =
    T === DT ? x : DT.(x)

# \ overload. Handles A\B where B is a transpose without multiple writes
# --- LU: permute the columns of the parent, then L, then U ---------------------------
\(A::LU, B::SolveMat{M,<:StaticMatrix{M,N}}) where {M,N} =
    A.U \ (A.L \ SolveMat{M}(parent(B)[:, A.p]))

# --- triangular solves ---------------------------------------------------------------
@inline \(A::StaticULT, B::SolveMat) = _A_ldiv_SolveMat(Size(A), A, B)

@generated function _A_ldiv_SolveMat(
    ::Size{sa},
    A::StaticULT{TA},
    B::SolveMat{M,<:StaticMatrix{M,N,TB}},
) where {sa,TA,TB,M,N}
    if sa[1] != N
        throw(DimensionMismatch("triangular factor has size $(sa[1]), right hand side has $N rows"))
    end

    isunitdiag = A <: Union{UnitUpperTriangular,UnitLowerTriangular}
    isupper    = A <: Union{UnitUpperTriangular,UpperTriangular}
    j_range    = isupper ? (N:-1:1) : (1:N)

    X    = [Symbol("X_$(k)_$(i)") for k = 1:M, i = 1:N]   # X[k,i] == P[k,i] == B[i,k]
    linP = LinearIndices((M, N))
    linA = LinearIndices(sa)

    code = Expr(:block)
    for i = 1:N, k = 1:M
        push!(code.args, :($(X[k, i]) = P[$(linP[k, i])]))
    end
    for j in j_range
        ajj = :(A.data[$(linA[j, j])])
        if isunitdiag
            for k = 1:M
                push!(code.args, :($(X[k, j]) = oneunit(TA) \ $(X[k, j])))
            end
        else
            push!(code.args, :($ajj == zero($ajj) && throw(LinearAlgebra.SingularException($j))))
            for k = 1:M
                push!(code.args, :($(X[k, j]) = $ajj \ $(X[k, j])))
            end
        end
        i_range = isupper ? ((j - 1):-1:1) : ((j + 1):N)
        for i in i_range
            aij = :(A.data[$(linA[i, j])])
            for k = 1:M
                push!(code.args, :($(X[k, i]) -= $aij * $(X[k, j])))
            end
        end
    end

    return quote
        $(Expr(:meta, :inline))
        P = parent(B)
        @inbounds $code
        TAB = typeof((zero(TA) * zero(TB) + zero(TA) * zero(TB)) / one(TA))
        @inbounds return SolveMat{M}(similar_type(P, TAB)(tuple($(X...))))
    end
end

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

function get_subarr(::Y, ::Type{SArray}, parts_arr::AbstractArray{T,N}) where {Y,T,N}
    s = size(parts_arr)
    @inbounds if Y <: Number
        S = Tuple{s...}
        SArray{S,T}(parts_arr)
    else
        Nders = prod(Base.front(s))
        Nfuncs = Base.last(s)
        SolveMat{Nders}(SMatrix{Nders,Nfuncs,T}(parts_arr)) # transpose here
    end
end

# first arg is whether to use static arrays for solves
factor_lu(::Val{true}, neg_J::StaticMatrix) = (checksquare(neg_J); lu(neg_J)) # lu with StaticArray yields StaticArrays.LU
factor_lu(::Val{false}, neg_J::StaticMatrix) = (checksquare(neg_J); lu!(MMatrix(neg_J))) # lu! gives LinearAlgebra.LU

# derivatives.jl overloads
solve_and_restructure(
    BK_buff::SolveMat{<:Any,<:StaticMatrix{<:Any,<:Any,T}},
    neg_J::LU{<:LowerTriangular{T}},
) where {T<:Number} = parent(neg_J \ BK_buff)

# update_dual.jl overloads
Base.@propagate_inbounds update_dual(
    y::IFTStruct{<:StaticVector},
    val::AbstractArray{<:Number},
    f::F,
) where {F} = IFTStruct(update_dual(y.y, val, f), y.F) # remake struct
Base.@inline _update_dual!(y::S, val::AbstractVector{<:Number}, f::F) where {S<:StaticVector,F} =
    @inbounds S(update_dual_(y[i], val[i], f, 1) for i in eachindex(y))
Base.@propagate_inbounds Base.@inline _update_dual!(
    y::S,
    val::AbstractArray{<:Number},
    f::F,
) where {S<:StaticVector,F} = S(update_dual_(y[i], val, f, i) for i in eachindex(y))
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
function NewtonIFT(f, y::AbstractVector{DT}, negJ::LU, args) where {DT<:Dual}
    for _ in 1:order(DT)
        F = f(y, args)
        # Newton step
        negΔy = leftdiv(negJ, F)
        y = y .+ negΔy
    end
    y
end

end
