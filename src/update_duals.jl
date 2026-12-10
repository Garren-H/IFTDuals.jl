# Contains utils to update Duals number in-place
# When extracting val we formulate the linear index

_function_partition_update(fs::TwoTups{<:Any,Function}) =
    _function_partition_update(inner_f(fs), outer_f(fs))
_function_partition_update(::Tuple{}, ::Tuple{}) = ((), ())
function _function_partition_update(
    finner::OneTups{M,Function},
    fouter::TwoTups{M,Function},
) where {M}
    vals, parts = _function_partition_update(Base.tail(finner), Base.tail(fouter))

    f = first(finner)
    fs = first(fouter)

    if f === pvalue
        ((fs, vals...), parts)
    else
        (vals, (fs, parts...))
    end
end

partition_update(::Tuple{}, ::Tuple{}) = (((), ()), ((), ()))
function partition_update(ValAndInds::ValIndTups{M}, fs::ThreeTups{M,Function}) where {M}
    (vals_out, vals_desc), (parts_out, parts_desc) =
        partition_update(Base.tail(ValAndInds), Base.tail(fs))

    fvals, fparts = _function_partition_update(first(fs))
    v, idx = first(ValAndInds)

    if !isempty(fvals)
        vals_out = ((v, idx), vals_out...)
        vals_desc = (fvals, vals_desc...)
    end

    if !isempty(fparts)
        parts_out = ((v, idx), parts_out...)
        parts_desc = (fparts, parts_desc...)
    end

    ((vals_out, vals_desc), (parts_out, parts_desc))
end

__init_scalar_val(val::ValTups{M}) where {M} = map(v -> (v, 1), val)
__init_vector_val(val::ValTups{M}, i::Int) where {M} = ntuple_stable(Val(M), _init_ind, val, i)
_init_ind(m::Int, val::ValTups, i::Int) = _init_ind(@inbounds(val[m]), i)
_init_ind(v::Number, ::Int) = (v, 1)                            # scalar: no index needed
_init_ind(v::AbstractVector, i::Int) = (@inbounds(v[i]), 1)     # one entry per Dual: extract it, scalar from here
_init_ind(v::AbstractArray, i::Int) = (v, i)                    # (partials × Dual) array: keep it, index = Dual index

@inline update_val_(y::DT, val::T) where {T,DT<:Dual{<:Any,T}} = DT(val, y.partials)
@inline update_parts_(y::DT, val::T, ::Int) where {T,DT<:Dual{<:Any,T,1}} =
    DT(y.value, Partials{1,T}((val,)))
@inline Base.@propagate_inbounds update_parts_(
    y::DT,
    val::AbstractArray{T},
    idx::Int,
) where {T,DT<:Dual{<:Any,T,1}} = DT(y.value, Partials{1,T}((val[idx],)))
@inline Base.@propagate_inbounds function update_parts_(
    y::DT,
    val::AbstractArray{T},
    idx::Int,
) where {T,N,DT<:Dual{<:Any,T,N}}
    DT(y.value, Partials{N,T}(ntuple_stable(Val(N), tuple_update_parts, val, N * (idx - 1))))
end
Base.@propagate_inbounds tuple_update_parts(i::Int, val::AbstractArray, offs::Int) = val[i + offs]
"""
```julia
    update_dual(IFTObj::IFTObject,val::Union{Number,AbstractArray{<:Number}},f::F) where {F}
```
Updates the appropriate field of the stored Dual structure by assigning solved directional derivatives. The composed function chain `f` determines the nested field. Mutable solution arrays are updated in place; immutable scalar and StaticArray cases return a reconstructed Dual or object.
"""
function update_dual(IFTObj::T, vals::ValTups{M}, fs::TwoTups{M,ComposedF}) where {T<:IFTObject,M}
    ff = unwrap_function(fs)
    y = update_dual(IFTObj.y, vals, ff)
    T(IFTObj, y)
end
Base.@propagate_inbounds update_dual(y::Dual, val::ValTups{M}, f::ThreeTups{M,Function}) where {M} =
    update_dual_(y, __init_scalar_val(val), f)
Base.@propagate_inbounds update_dual(
    y::IFTStruct,
    val::ValTups{M},
    f::ThreeTups{M,Function},
) where {M} = IFTStruct(update_dual(y.y, val, f), y.F)
Base.@propagate_inbounds function update_dual(
    y::AbstractVector{<:Dual},
    val::ValTups{M},
    f::ThreeTups{M,Function},
) where {M}
    return _update_dual!(y, val, f)
end

Base.@propagate_inbounds Base.@inline function _update_dual!(
    y::AbstractVector{<:Dual},
    val::ValTups{M},
    f::ThreeTups{M,Function},
) where {M}
    for i in eachindex(y)
        y[i] = update_dual_(y[i], __init_vector_val(val, i), f)
    end
    return y
end

update_dual_(y::Dual, ::Tuple{}, ::Tuple{}) = y # nothing to do on this branch
update_dual_(
    y::Dual{<:Any,T},
    ((val, idx),)::Tuple{Tuple{Union{T,AbstractArray{T}},Int}},
    ::Tuple{Tuple{Tuple{typeof(extract_partials)}}},
) where {T<:Number} = update_parts_(y, val, idx)
update_dual_(
    y::Dual{<:Any,T},
    ((val, idx),)::Tuple{Tuple{Union{T,AbstractArray{T}},Int}},
    ::Tuple{Tuple{Tuple{typeof(pvalue)}}},
) where {T<:Number} = update_val_(y, val[idx])
function update_dual_(
    y::DT,
    ValAndInds::ValIndTups{M},
    f::ThreeTups{M,Function},
) where {V,N,M,DT<:Dual{<:Any,V,N}}
    VN = Val(N)
    vals, parts = partition_update(ValAndInds, f)
    DT(
        update_dual_(y.value, vals...), # updates the value fields in a single pass
        Partials{N,V}(ntuple_stable(VN, tuple_update_parts, VN, y.partials, parts...)), # updates the partials field in a single pass
    )
end

# used with ntuple_stable 
tuple_update_parts(
    ::Int,
    ::Val{1},
    parts::Partials,
    ValAndInds::ValIndTups{M},
    f::ThreeTups{M,Function},
) where {M} = update_dual_(@inbounds(parts[1]), ValAndInds, f) # single partial, no index update
tuple_update_parts(
    i::Int,
    ::Val{N},
    parts::Partials,
    ValAndInds::ValIndTups{M},
    f::ThreeTups{M,Function},
) where {N,M} =
    update_dual_(@inbounds(parts[i]), ntuple_stable(Val(M), add_inds_offs, ValAndInds, i, N), f)
add_inds_offs(m::Int, ValAndInds::ValIndTups{M}, i::Int, N::Int) where {M} =
    add_inds_offs(@inbounds(ValAndInds[m]), i, N) # used for ntuple dispatch
add_inds_offs(ValAndInds::Tuple{Number,Int}, ::Int, ::Int) = ValAndInds # no-op, the value is a scalar
add_inds_offs((val, idx)::Tuple{AbstractArray{<:Number},Int}, i::Int, N::Int) =
    (val, N * (idx - 1) + i)
add_inds_offs(::Tuple{}, ::Int, ::Int) = () #nothing to do here. 
