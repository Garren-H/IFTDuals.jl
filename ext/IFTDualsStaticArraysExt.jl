module IFTDualsStaticArraysExt

import IFTDuals:
    WrapperDerJac,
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
    update_dual_,
    _update_dual!,
    IFTStruct,
    IFTObject,
    Dual,
    jacobian!,
    solve_and_restructure,
    NewtonIFT,
    leftdiv,
    SolveMat,
    ntuple_stable,
    ValTups,
    ValIndTups,
    ThreeTups,
    __init_vector_val,
    _same_ncols
import StaticArrays:
    SArray,
    SMatrix,
    StaticVector,
    Size,
    StaticArray,
    LU,
    StaticMatrix,
    MMatrix,
    StaticULT,
    similar_type
import LinearAlgebra:
    UnitLowerTriangular,
    LowerTriangular,
    UnitUpperTriangular,
    UpperTriangular,
    parent,
    checksquare,
    SingularException
import ForwardDiff: jacobian, order
import Base: \

#checks.jl overloads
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
            push!(code.args, :($ajj == zero($ajj) && throw(SingularException($j))))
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
    (isempty(partials_dims) && TJ <: Number) ? nothing : Val(:Static) # We do not know the size here yet. SArrays are constructed as needed. 
end

function get_subarr(
    ::Union{StaticVector{Nfuncs},IFTStruct{<:StaticVector{<:Nfuncs}}},
    ::Val{:Static},
    parts_arr::Tuple{Vararg{AbstractArray{T},M}},
) where {T,M,Nfuncs}
    ders_sizes = map(prod ∘ Base.front ∘ size, parts_arr)
    @boundscheck _same_ncols(Nfuncs, parts_arr)
    @inbounds return ntuple(
        i -> SolveMat{ders_sizes[i]}(SMatrix{ders_sizes[i],Nfuncs,T}(parts_arr[i])),
        Val(M),
    )
end

function get_subarr(
    ::Number,
    ::Val{:Static},
    parts_arr::Tuple{Vararg{Union{T,AbstractArray{T}},M}},
) where {T,M}
    ders_sizes = map(length, parts_arr)
    @inbounds return ntuple(i -> SVector{ders_sizes[i],T}(parts_arr[i]), Val(M))
end

# first arg is whether to use static arrays for solves
factor_lu(::Val{true}, neg_J::StaticMatrix) = (checksquare(neg_J); lu(neg_J)) # lu with StaticArray yields StaticArrays.LU
factor_lu(::Val{false}, neg_J::StaticMatrix) = (checksquare(neg_J); lu!(MMatrix(neg_J))) # lu! gives LinearAlgebra.LU

# derivatives.jl overloads
solve_and_restructure(
    i::Int,
    BK_buff::Tuple{Vararg{SolveMat{<:Any,<:StaticMatrix{<:Any,<:Any,T}}}},
    neg_J::LU{<:LowerTriangular{T}},
) where {T<:Number} = parent(neg_J \ @inbounds(BK_buff[i]))

# update_dual.jl overloads
ntuple_updatedual(i::Int, y::StaticVector, val::ValTups{M}, f::ThreeTups{M,Function}) where {M} =
    update_dual_(@inbounds(y[i]), __init_vector_val(val, i), f)
Base.@inline Base.@propagate_inbounds _update_dual!(
    y::S,
    val::ValTups{M},
    f::ThreeTups{M,Function},
) where {N,S<:StaticVector{N},M} = @inbounds S(ntuple_stable(Val(N), ntuple_updatedual, y, val, f))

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
