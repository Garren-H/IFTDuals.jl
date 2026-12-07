# Contains utils to update Duals number in-place and seed symmetrically when possible to avoid redundant IFT solves.

# Inplace update of Duals
# when updating the dual, we maintain the partials of nested fields. 
@inline update_val_(y::DT, val::T) where {T,DT<:Dual{<:Any,T}} = DT(val, y.partials)
@inline update_val_(y::DT, val::Number) where {DT<:Dual{<:Any,<:Dual}} =
    DT(update_val_(y.value, val), y.partials)
@inline update_parts_(y::DT, val::T, ::Tuple{}) where {T,DT<:Dual{<:Any,T,1}} =
    DT(y.value, Partials{1,T}((val,)))
@inline update_parts_(y::DT, val::Number, ::Tuple{}) where {T<:Dual,DT<:Dual{<:Any,T,1}} =
    DT(y.value, Partials{1,T}((update_val_(Base.first(y.partials), val),)))
@inline update_parts_(y::DT, val::AbstractArray{T}, idx::Tuple) where {T,DT<:Dual{<:Any,T,1}} =
    @inbounds DT(y.value, Partials{1,T}((val[Base.first(idx)],)))
@inline update_parts_(y::DT, val::AbstractArray, idx::Tuple) where {T<:Dual,DT<:Dual{<:Any,T,1}} =
    @inbounds DT(
        y.value,
        Partials{1,T}((update_val_(Base.first(y.partials), val[Base.first(idx)]),)),
    )
@inline function update_parts_(
    y::DT,
    val::AbstractArray{T},
    idx::Tuple,
) where {T,N,DT<:Dual{<:Any,T,N}}
    # @boundscheck check_partials_seed_dims(N, idx, val, :Partials)
    f(i, val, offs, s) = val[(i - 1) * s + offs]
    DT(y.value, Partials{N,T}(ntuple_stable(Val(N), f, val, Base.first(idx), Base.last(idx) ÷ N)))
end
@inline function update_parts_(
    y::DT,
    val::AbstractArray,
    idx::Tuple,
) where {T<:Dual,N,DT<:Dual{<:Any,T,N}}
    # @boundscheck check_partials_seed_dims(N, idx, val, :Partials)
    f(i, parts, val, offs, s) = update_val_(parts[i], val[(i - 1) * s + offs])
    DT(
        y.value,
        Partials{N,T}(
            ntuple_stable(Val(N), f, y.partials.values, val, Base.first(idx), Base.last(idx) ÷ N),
        ),
    )
end
"""
```julia
    update_dual(IFTObj::IFTObject,val::Union{Number,AbstractArray{<:Number}},f::F) where {F}
```
Updates the appropriate field of the stored Dual structure by assigning solved directional derivatives. The composed function chain `f` determines the nested field. Mutable solution arrays are updated in place; immutable scalar and StaticArray cases return a reconstructed Dual or object.
"""
Base.@propagate_inbounds function update_dual(
    IFTObj::T,
    val::Union{Number,AbstractArray{<:Number}},
    f::F,
) where {F,T<:IFTObject}
    ff = unwrap_function(f)
    y = update_dual(IFTObj.y, val, ff)
    return T(IFTObj, y)
end
Base.@propagate_inbounds update_dual(y::Dual, val::Number, f::F) where {F} =
    update_dual_(y, val, f, ())
Base.@propagate_inbounds update_dual(y::Dual, val::AbstractArray{<:Number}, f::F) where {F} =
    update_dual_(y, val, f, (1, prod(size(val))))
Base.@propagate_inbounds update_dual(y::IFTStruct, val::AbstractArray{<:Number}, f::F) where {F} =
    IFTStruct(update_dual(y.y, val, f), y.F)
Base.@propagate_inbounds function update_dual(
    y::AbstractVector{<:Dual},
    val::AbstractArray{<:Number},
    f::F,
) where {F}
    @boundscheck (
        length(y) === Base.last(size(val)) ||
        throw(DimensionMismatch("Incompatable dimensions off dual vector and solve array"))
    )
    return _update_dual!(y, val, f)
end

Base.@inline function _update_dual!(
    y::AbstractVector{<:Dual},
    val::AbstractVector{<:Number},
    f::F,
) where {F}
    @inbounds for i in eachindex(y)
        y[i] = update_dual_(y[i], val[i], f, ())
    end
    return y
end

Base.@propagate_inbounds Base.@inline function _update_dual!(
    y::AbstractVector{<:Dual},
    val::AbstractArray{<:Number},
    f::F,
) where {F}
    P = prod(Base.front(size(val)))
    for i in eachindex(y)
        y[i] = update_dual_(y[i], val, f, ((i - 1) * P + 1, P))
    end
    return y
end

# Base case for updating Dual
@inline update_dual_(y::Dual, val::Number, ::typeof(pvalue), ::Tuple{}) = update_val_(y, val) # Base case
@inline update_dual_(y::Dual, val::AbstractArray, ::typeof(pvalue), idx::Tuple) =
    @inbounds update_val_(y, val[Base.first(idx)]) # Base case; bounds checks should have performs previously
@inline update_dual_(
    y::Dual,
    val::Union{Number,AbstractArray{<:Number}},
    ::typeof(extract_partials),
    idx::Tuple,
) = update_parts_(y, val, idx) # Base case
# Recursion to follow function chain
Base.@propagate_inbounds update_dual_(
    y::Dual,
    val::Union{Number,AbstractArray{<:Number}},
    f::Tuple,
    idx::Tuple,
) = update_dual_(y, val, f, inner_f(f), idx)
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::Union{Number,AbstractArray{<:Number}},
    f::Tuple,
    ::typeof(pvalue),
    idx::Tuple,
) where {DT<:Dual{<:Any,<:Dual}} = DT(update_dual_(y.value, val, outer_f(f), idx), y.partials)
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::Number,
    f::Tuple,
    ::typeof(extract_partials),
    idx::Tuple{},
) where {V<:Dual,DT<:Dual{<:Any,V,1}} =
    DT(y.value, Partials{1,V}((update_dual_(y.partials[1], val, outer_f(f), idx),)))
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::AbstractArray{<:Number},
    f::Tuple,
    ::typeof(extract_partials),
    idx::Tuple,
) where {V<:Dual,DT<:Dual{<:Any,V,1}} =
    DT(y.value, Partials{1,V}((update_dual_(y.partials[1], val, outer_f(f), idx),))) # avoids method ambiguity, so we split from above case. Ideally this would use val::Union{<:Number,AbstractArray{<:Number}} for N === 1
Base.@propagate_inbounds function update_dual_(
    y::DT,
    val::AbstractArray{<:Number},
    f::Tuple,
    ::typeof(extract_partials),
    idx::Tuple,
) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    # @boundscheck check_partials_seed_dims(N, idx, val, :Partials)
    f_(i, parts, val, f, offs, s) =
        update_dual_(@inbounds(parts[i]), val, f, ((i - 1) * s + offs, s))
    DT(
        y.value,
        Partials{N,V}(
            ntuple_stable(
                Val(N),
                f_,
                y.partials,
                val,
                outer_f(f),
                Base.first(idx),
                Base.last(idx) ÷ N,
            ),
        ),
    )
end
# seed symmetric case 
"""
```julia
    seed_symm(IFTObj::IFTObject,f::F) where {F}
```
Seed duals in-place for the symmetric-tag case by copying `value.partials` into `partials.value`. The function `f` determines the current nesting level to seed at. This avoids redundant IFT solves when tags are identical across Dual layers.
"""
function seed_symm(IFTObj::T, f::F) where {F,T<:IFTObject}
    ff = unwrap_function(f)
    y = seed_symm(IFTObj.y, ff)
    return T(IFTObj, y)
end
seed_symm(y::Dual, f::F) where {F} = seed_symm_(y, f)
seed_symm(y::IFTStruct, f::F) where {F} = IFTStruct(seed_symm(y.y, f), y.F)
function seed_symm(y::AbstractVector{<:Dual}, f::F) where {F}
    @inbounds for i in eachindex(y)
        y[i] = seed_symm_(y[i], f)
    end
    return y
end

@inline seed_symm_(val::V, parts::DT) where {V<:Real,N,DT<:Dual{<:Any,V,N}} =
    DT(val, parts.partials) # Base case
@inline function seed_symm_(val::V, parts::DT) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    f(i, val_parts, parts_parts) = @inbounds seed_symm_(val_parts[i], parts_parts[i])
    DT(val, Partials{N,V}(ntuple_stable(Val(N), f, val.partials, parts.partials)))
end# recursion
@inline function seed_symm_(y::DT) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    f(i, val_parts, parts) = @inbounds seed_symm_(val_parts[i], parts[i])
    DT(y.value, Partials{N,V}(ntuple_stable(Val(N), f, y.value.partials, y.partials)))
end # entry for recursion
# below is to get the appropriate nested dual level at which seeding needs to occur, carying existing partials where appropriate and saving on work 
@inline seed_symm_(y::Dual, ::typeof(identity)) = seed_symm_(y)
@inline seed_symm_(y::DT, ::typeof(pvalue)) where {V<:Dual,DT<:Dual{<:Any,V}} =
    DT(V(seed_symm_(y.value)), y.partials) # symmetric seed dual
@inline seed_symm_(y::Dual, f::Tuple) = seed_symm_(y, f, inner_f(f))
seed_symm_(y::DT, f::Tuple, ::typeof(pvalue)) where {V<:Dual,DT<:Dual{<:Any,V}} =
    DT(V(seed_symm_(y.value, outer_f(f))), y.partials)

"""
```julia
    seed_mixed(x::Union{DT, AbstractVector{DT}, IFTStruct}, f::Function) where {DT<:Dual}
```
Check for and apply symmetric seeding of mixed-tag duals. Walks the nested Dual layers using `is_symm` to find consecutive layers with matching tags (e.g. `Dual{T1,Dual{T2,Dual{T3,V,N3},N2},N1}` where `T1` and `T2` share a tag). Symmetric layers are seeded by copying `value.partials` into `partials.value`, avoiding redundant IFT solves for those levels.

Returns `(x, new_f, seeded::Bool, needs_solve::Bool)` where `seeded` indicates if any symmetric seeding was applied and `needs_solve` indicates if further `partials.value` solves are still needed at deeper levels.
"""
function seed_mixed(IFTObj::T, f::ComposedF) where {T<:IFTObject} # entry point
    y = seed_mixed(IFTObj.y, unwrap_function(f))
    T(IFTObj, y)
end
seed_mixed(y::Dual, f::F) where {F} = seed_mixed_(y, f)
seed_mixed(y::IFTStruct, f::F) where {F} = IFTStruct(seed_mixed(y.y, f), y.F)
function seed_mixed(y::AbstractVector{<:Dual}, f::F) where {F}
    @inbounds for i in eachindex(y)
        y[i] = seed_mixed_(y[i], f)
    end
    return y
end

# --- Plain swap (no path after the seed) --------------------------------------
# source y.value.partials[i] replaces target y.partials[i].value;
# y.partials[i].partials stays the same.
@inline function seed_mixed_(y::DT, ::typeof(seed_mixed)) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    f(i, val_parts, parts) = @inbounds V(val_parts[i], parts[i].partials)
    DT(y.value, Partials{N,V}(ntuple_stable(Val(N), f, y.value.partials, y.partials)))
end

# --- Walking the path down to the seed -----------------------------------------
@inline seed_mixed_(y::Dual{<:Any,<:Dual}, f::Tuple) = seed_mixed_(y, f, inner_f(f))

@inline seed_mixed_(y::DT, f::Tuple, ::typeof(pvalue)) where {DT<:Dual{<:Any,<:Dual}} =
    DT(seed_mixed_(y.value, outer_f(f)), y.partials)

@inline function seed_mixed_(
    y::DT,
    f::Tuple,
    ::typeof(extract_partials),
) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    f_(i, parts, f) = @inbounds seed_mixed_(parts[i], f)
    DT(y.value, Partials{N,V}(ntuple_stable(Val(N), f_, y.partials, outer_f(f))))
end

# --- Seed reached ---------------------------------------------------------------
# Seed is the last entry: nothing says where to update, so use the plain swap.
@inline seed_mixed_(y::DT, ::Function, ::typeof(seed_mixed)) where {DT<:Dual{<:Any,<:Dual}} =
    seed_mixed_(y, seed_mixed)

# Seed followed by more entries: the rest of the path says where to update.
@inline seed_mixed_(y::DT, f::Tuple, ::typeof(seed_mixed)) where {DT<:Dual{<:Any,<:Dual}} =
    _seed_swap(y, outer_f(f))

@inline function _seed_swap(y::DT, ::typeof(pvalue)) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    f(i, value_parts, parts) = V(value_parts[i], parts[i].partials)
    DT(y.value, Partials{N,V}(ntuple_stable(Val(N), f, y.value.partials, y.partials)))
end
@inline _seed_swap(y::Dual, f::Tuple) = _seed_swap(y, inner_f(f), outer_f(f)) # allows for dipatch to throw error as below 
@inline function _seed_swap(
    y::DT,
    ::typeof(pvalue),
    rest::Union{Function,Tuple},
) where {V<:Dual,N,DT<:Dual{<:Any,V,N}}
    f(i, y, rest) = @inbounds V(
        seed_update_(y.value.partials[i], y.partials[i].value, rest),
        y.partials[i].partials,
    )
    DT(y.value, Partials{N,V}(ntuple_stable(Val(N), f, y, rest)))
end #pvalue should always follow seed_mixed; if seed extract_partials follows something is wrong

# --- Walk source and target together along the remaining path -------------------
@inline seed_update_(src, tgt, f::Tuple) = seed_update_(src, tgt, inner_f(f), f)

# Last accessor: overwrite that field of the target with the source's.
@inline seed_update_(src::DT, tgt::DT, ::typeof(pvalue)) where {DT<:Dual} =
    DT(src.value, tgt.partials)
@inline seed_update_(src::DT, tgt::DT, ::typeof(extract_partials)) where {DT<:Dual} =
    DT(tgt.value, src.partials)
# Accessor with more path after it: descend in both.
@inline seed_update_(src::DT, tgt::DT, ::typeof(pvalue), f::Tuple) where {DT<:Dual} =
    DT(seed_update_(src.value, tgt.value, outer_f(f)), tgt.partials)
@inline function seed_update_(
    src::DT,
    tgt::DT,
    ::typeof(extract_partials),
    f::Tuple,
) where {V,N,DT<:Dual{<:Any,V,N}}
    f_(i, src_parts, tgt_parts, f) = @inbounds seed_update_(src_parts[i], tgt_parts[i], f)
    DT(tgt.value, Partials{N,V}(ntuple_stable(Val(N), f_, src.partials, tgt.partials, outer_f(f))))
end
