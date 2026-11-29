# Wrapper for Arrays of Duals, to extract primal values without allocating new arrays.
"""
```julia
    PValueArray{T,N,V} <: AbstractArray{T,N}
```
Wrapper for Array of Duals to extract the value field without allocating new arrays.
"""
struct PValueArray{T,N,V<:AbstractArray{<:Any,N}} <: AbstractArray{T,N}
    vec::V
end
function PValueArray(vec::V) where {T,N,V<:AbstractArray{T,N}}
    TT = pvalue(T)
    return PValueArray{TT,N,V}(vec)
end
Base.size(A::PValueArray) = size(A.vec)
Base.@propagate_inbounds Base.getindex(A::PValueArray, I...) = pvalue(getindex(A.vec, I...))
Base.@propagate_inbounds Base.setindex!(
    A::PValueArray{T,N,<:AbstractArray{DT,N}},
    val::T,
    inds::Vararg{Integer,N},
) where {T<:Number,N,DT<:Dual{<:Any,T}} =
    Base.setindex!(A.vec, DT(val, A.vec[inds...].partials), inds...) # maintain partials, only adjust value

# Wrapper for Arrays of Duals, to extract nested primal values without allocating new arrays.
"""
```julia
    NestedPValueArray{T,N,V} <: AbstractArray{T,N}
```
Wrapper for Array of Duals to (recursively) extract the primal value without allocating new arrays.
"""
struct NestedPValueArray{T,N,V} <: AbstractArray{T,N}
    vec::V
end
function NestedPValueArray(vec::V) where {T,N,V<:AbstractArray{T,N}}
    TT = nested_pvalue(T)
    return NestedPValueArray{TT,N,V}(vec)
end
Base.size(A::NestedPValueArray) = size(A.vec)
Base.@propagate_inbounds Base.getindex(A::NestedPValueArray, I...) =
    nested_pvalue(getindex(A.vec, I...))
Base.@propagate_inbounds Base.setindex!(
    A::NestedPValueArray{T,N,<:AbstractArray{<:Dual}},
    val::T,
    inds::Vararg{Integer,N},
) where {T<:Number,N} = Base.setindex!(A.vec, _setindex_nestedpvalue(A.vec[inds...], val), inds...)
_setindex_nestedpvalue(x::DT, val::T) where {T<:Number,DT<:Dual{<:Any,T}} = DT(val, x.partials) # maintain partials
_setindex_nestedpvalue(x::DT, val) where {DT<:Dual} =
    DT(_setindex_nestedpvalue(pvalue(x), val), x.partials) # maintain partials

# Wrapper type to extract partials fields from Dual numbers without allocating new arrays. Acts as AbstractVecOrMat{T}.
"""
```julia
    PartialsArray{T,N,V} <: AbstractArray{T,N}
```
Wrapper for Duals (Scalar with multiple partials) or AbstractVector of Duals (one or multiple partials) to extract the partials fields as 
an AbstractArray without allocating new arrays. For the Scalar case, we return a AbstractVector, where each entry corresponds to a partial.
For a Vector of Duals with a single partial we return an AbstractVector. For a Vector of Duals with multiple partials we return an AbstractMatrix, where each row corresponds to a Dual and each column to a partial.
"""
struct PartialsArray{T,N,V} <: AbstractArray{T,N} # <: AbstractVecOrMat{T}
    vec::V
    function PartialsArray{T,N,V}(
        vec::V,
    ) where {T,N,V<:Union{Dual{<:Any,T},AbstractArray{<:Dual{<:Any,T}}}} # function barier to ensure this is type T for vec eltype Dual{<:Any,T}
        new{T,N,V}(vec)
    end
end
function PartialsArray(vec::V) where {VV,NN,N,V<:AbstractArray{<:Dual{<:Any,VV,NN},N}}
    NV = N
    NN === 1 || (NV += 1) # if multiple partials, add one dimension to accommodate them in the output array
    return PartialsArray{VV,NV,V}(vec)
end
PartialsArray(vec::V) where {VV,V<:Dual{<:Any,VV}} = PartialsArray{VV,1,V}(vec) # for scalar Duals, return a vector of partials. 
PartialsArray(vec::Dual{<:Any,<:Any,1}) = extract_partials(vec) # If npartials is 1 extract_partials_ is used, just added here for completeness but not used
Base.size(::PartialsArray{<:Any,1,<:Dual{<:Any,<:Any,NN}}) where {NN} = (NN,)
Base.size(x::PartialsArray{<:Any,<:Any,<:AbstractArray{<:Dual{<:Any,<:Any,1}}}) = size(x.vec)
Base.size(x::PartialsArray{<:Any,<:Any,<:AbstractArray{<:Dual{<:Any,<:Any,NN}}}) where {NN} =
    (NN, size(x.vec)...)
Base.@propagate_inbounds Base.getindex(x::PartialsArray{<:Any,1,<:Dual}, i) =
    extract_partials(x.vec, i) # extract i-th partial from single dual
Base.@propagate_inbounds Base.getindex(
    x::PartialsArray{<:Any,N,<:AbstractArray},
    inds::Vararg{Integer,N},
) where {N} = extract_partials(x.vec[Base.tail(inds)...], Base.first(inds))
Base.@propagate_inbounds Base.getindex(
    x::PartialsArray{<:Any,N,<:AbstractArray{<:Dual{<:Any,<:Any,1}}},
    inds::Vararg{Integer,N},
) where {N} = extract_partials(x.vec[inds...])

# Wrapper for conversion of Arrays{Any},to Arrays of Duals without allocating new arrays.
"""
```julia
    PromoteToDualArray{T,N,V,DT<:Dual} <: AbstractArray{T,N}
```
Wrapper for Array{Any} to convert to Array of Duals without allocating new arrays.
"""
struct PromoteToDualArray{T,N,V,DT<:Dual} <: AbstractArray{T,N}
    vec::V
end
function PromoteToDualArray(vec::VV, DT::Type{<:Dual}) where {N,V,VV<:AbstractArray{V,N}}
    V === DT && return vec # already of desired Dual type
    has_dual(vec) || return vec # elements do not contain duals
    T = V <: Dual ? DT : V # if V is a Dual, the eltype is the promoted DT otherwise maintain eltype, such as Any
    return PromoteToDualArray{T,N,VV,DT}(vec)
end
Base.size(A::PromoteToDualArray) = size(A.vec)
Base.@propagate_inbounds Base.getindex(x::PromoteToDualArray{T,N,V,DT}, I...) where {T,N,V,DT} =
    promote_common_dual_type(getindex(x.vec, I...), DT)
