# Contains utils to update Duals number in-place and seed symmetrically when possible to avoid redundant IFT solves.

# Inplace update of Duals
"""
```julia
    update_dual(IFTObj::IFTObject,val::Union{Number,AbstractArray{<:Number}},f::F) where {F}
```
Update duals in-place by assigning solved directional derivatives into the appropriate field of the Dual structure. The function `f` (composed chain of `pvalue`/`extract_partials`) determines which nested field to update. Removes the need to allocate new arrays or create wrapper type arrays to store these entries.
"""
Base.@propagate_inbounds function update_dual(
    IFTObj::IFTObject,
    val::Union{Number,AbstractArray{<:Number}},
    f::F,
) where {F}
    ff = unwrap_function(f)
    y = update_dual(IFTObj.y, val, ff)
    if !ismutable(y) # scalars, static arrays and other immutable types
        IFTObj.y = y
    end
    nothing
end
Base.@propagate_inbounds update_dual(
    y::Dual,
    val::Union{Number,AbstractArray{<:Number}},
    f::F,
) where {F} = update_dual_(y, val, f, ())
Base.@propagate_inbounds update_dual(y::IFTStruct, val::AbstractArray{<:Number}, f::F) where {F} =
    update_dual(y.y, val, f)
Base.@propagate_inbounds function update_dual(
    y::AbstractVector{<:Dual},
    val::AbstractArray{<:Number},
    f::F,
) where {F} # in-place assignment
    @boundscheck check_partials_seed_dims(length(y), (), val, Symbol("Input Vector"))
    for i in eachindex(y)
        y[i] = update_dual_(y[i], val, f, (i,))
    end
    return y
end
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::Number,
    ::typeof(pvalue),
    ::Tuple{},
) where {V,DT<:Dual{<:Any,V}} = DT(V(val), y.partials); #update value field
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::Number,
    ::typeof(pvalue),
    idx::Tuple,
) where {V,DT<:Dual{<:Any,V}} = DT(V(val[idx...]), y.partials); #update value field; we set the inner most value field, equivalent to setting partials to zero
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::AbstractArray{<:Number},
    ::typeof(extract_partials),
    idx::Tuple,
) where {V,N,DT<:Dual{<:Any,V,N}} = (@boundscheck check_partials_seed_dims(N, idx, val, :Partials);
DT(y.value, Partials{N,V}(ntuple(i -> V(val[i, idx...]), Val(N))))); #update partials field
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::AbstractArray{<:Number},
    ::typeof(extract_partials),
    idx::Tuple,
) where {V,DT<:Dual{<:Any,V,1}} = DT(y.value, Partials{1,V}((V(val[idx...]),))); #update partials field, check has already been done
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::VV,
    ::typeof(extract_partials),
    ::Tuple{},
) where {V,DT<:Dual{<:Any,V,1},VV<:Union{<:Real,AbstractArray{<:Real,0}}} =
    DT(y.value, Partials{1,V}((V(VV <: AbstractArray ? val[] : val),))); #update partials field
# Recursion below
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
    val::Union{Number,AbstractArray{<:Number}},
    f::Tuple,
    ::typeof(extract_partials),
    idx::Tuple,
) where {V<:Dual,DT<:Dual{<:Any,V,1}} =
    DT(y.value, Partials{1,V}((update_dual_(y.partials[1], val, outer_f(f), idx),)))
Base.@propagate_inbounds update_dual_(
    y::DT,
    val::Union{Number,AbstractArray{<:Number}},
    f::Tuple,
    ::typeof(extract_partials),
    idx::Tuple,
) where {V<:Dual,N,DT<:Dual{<:Any,V,N}} = DT(
    y.value,
    Partials{N,V}(ntuple(i -> update_dual_(y.partials[i], val, outer_f(f), (i, idx...)), Val(N))),
)

# seed symmetric case 
"""
```julia
    seed_symm(IFTObj::IFTObject,f::F) where {F}
```
Seed duals in-place for the symmetric-tag case by copying `value.partials` into `partials.value`. The function `f` determines the current nesting level to seed at. This avoids redundant IFT solves when tags are identical across Dual layers.
"""
Base.@propagate_inbounds function seed_symm(IFTObj::IFTObject, f::F) where {F}
    ff = unwrap_function(f)
    y = seed_symm(IFTObj.y, ff)
    if !ismutable(y) # scalars staticarrays and other immutable objects
        IFTObj.y = y
    end
    return nothing
end
Base.@propagate_inbounds seed_symm(y::Dual, f::F) where {F} = seed_symm_(y, f)
Base.@propagate_inbounds seed_symm(y::IFTStruct, f::F) where {F} = seed_symm(y.y, f)
Base.@propagate_inbounds function seed_symm(y::AbstractVector{<:Dual}, f::F) where {F}
    for i in eachindex(y)
        y[i] = seed_symm_(y[i], f)
    end
    return y
end

Base.@propagate_inbounds seed_symm_(val::V, parts::DT) where {V<:Real,N,DT<:Dual{<:Any,V,N}} =
    DT(val, parts.partials) # Base case
Base.@propagate_inbounds seed_symm_(val::V, parts::DT) where {V<:Dual,N,DT<:Dual{<:Any,V,N}} =
    DT(val, Partials{N,V}(ntuple(i -> seed_symm_(val.partials[i], parts.partials[i]), Val(N)))) # recursion
Base.@propagate_inbounds seed_symm_(y::DT) where {V<:Dual,N,DT<:Dual{<:Any,V,N}} =
    DT(y.value, Partials{N,V}(ntuple(i -> seed_symm_(y.value.partials[i], y.partials[i]), Val(N)))) # entry for recursion
# below is to get the appropriate nested dual level at which seeding needs to occur, carying existing partials where appropriate and saving on work 
Base.@propagate_inbounds seed_symm_(y::Dual, ::typeof(identity)) = seed_symm_(y)
Base.@propagate_inbounds seed_symm_(y::DT, ::typeof(pvalue)) where {V<:Dual,DT<:Dual{<:Any,V}} =
    DT(V(seed_symm_(y.value)), y.partials) # symmetric seed dual
Base.@propagate_inbounds seed_symm_(y::Dual, f::Tuple) = seed_symm_(y, f, inner_f(f))
Base.@propagate_inbounds seed_symm_(
    y::DT,
    f::Tuple,
    ::typeof(pvalue),
) where {V<:Dual,DT<:Dual{<:Any,V}} = DT(V(seed_symm_(y.value, outer_f(f))), y.partials)

"""
```julia
    get_correct_type(::Type{DT}, f)::Type{<:Dual} where {DT<:Dual}
```
Determine the Dual type at the nesting level corresponding to the composed function chain `f`. Since the main IFT logic applies chains of `extract_partials ∘ pvalue ∘ ...`, this function mirrors that by applying `pvalue` to the type once per function in the chain, returning the Dual type at the level where symmetry checks should be performed.
"""
get_correct_type(::Type{DT}, ::typeof(identity)) where {DT<:Dual} = DT
get_correct_type(::Type{DT}, f::F) where {DT<:Dual,F<:Function} = pvalue(DT)
get_correct_type(::Type{DT}, f::F) where {DT<:Dual,F<:Tuple} = get_correct_type(pvalue(DT),outer_f(f))

"""
```julia
    seed_mixed(x::Union{DT, AbstractVector{DT}, IFTStruct}, f::Function) where {DT<:Dual}
```
Check for and apply symmetric seeding of mixed-tag duals. Walks the nested Dual layers using `is_symm` to find consecutive layers with matching tags (e.g. `Dual{T1,Dual{T2,Dual{T3,V,N3},N2},N1}` where `T1` and `T2` share a tag). Symmetric layers are seeded by copying `value.partials` into `partials.value`, avoiding redundant IFT solves for those levels.

Returns `(x, new_f, seeded::Bool, needs_solve::Bool)` where `seeded` indicates if any symmetric seeding was applied and `needs_solve` indicates if further `partials.value` solves are still needed at deeper levels.
"""
Base.@propagate_inbounds function seed_mixed(IFTObj::IFTObject{<:Any,DT}, f::F) where {DT<:Dual,F} # entry point
    ff = unwrap_function(f)
    V = get_correct_type(DT, ff)
    counter = 0
    new_f = identity
    cond_ = is_symm(V)
    while cond_
        counter += 1
        V = pvalue(V)
        (cond_ = is_symm(V)) || break #break before assigning new_f
        new_f = extract_partials ∘ new_f
    end
    counter === 0 && return f, false, false # no symmetry at this level
    y = seed_mixed(IFTObj.y, ff, counter)
    if !ismutable(y) # scalars staticarrays and other immutable objects
        IFTObj.y = y
    end
    return new_f, true, order_greater_than_one(V) # if final level of symmetry is not a single dual, we still need to solve partials.value field again.
end
Base.@propagate_inbounds seed_mixed(y::Dual, f::F, counter) where {F} = seed_mixed_(y, f, counter)
Base.@propagate_inbounds seed_mixed(y::IFTStruct, f::F, counter) where {F} =
    seed_mixed(y.y, f, counter)
Base.@propagate_inbounds function seed_mixed(y::AbstractVector{<:Dual}, f::F, counter) where {F}
    for i in eachindex(y)
        y[i] = seed_mixed_(y[i], f, counter)
    end
    return y
end
# Recursion. Actual work. Carry partials from initial construction to save some compute. Similar to seed_symm_(val,parts), but may not recurse until non-dual type
Base.@propagate_inbounds function seed_mixed_(
    val::V,
    parts::DT,
    counter,
) where {V,N,DT<:Dual{<:Any,V,N}}
    if counter === 1 # base case
        DT(val, parts.partials)
    else # recursion
        DT(
            val,
            Partials{N,V}(
                ntuple(i -> seed_mixed_(val.partials[i], parts.partials[i], counter - 1), Val(N)),
            ),
        )
    end
end
Base.@propagate_inbounds seed_mixed_(y::DT, counter) where {V,N,DT<:Dual{<:Any,V,N}} = DT( y.value,Partials{N,V}(ntuple(i -> seed_mixed_(y.value.partials[i], y.partials[i], counter), Val(N)),),) # entry point
# get appropriate nested dual level at which seeding should occur
Base.@propagate_inbounds seed_mixed_(y::Dual{<:Any,<:Dual}, ::typeof(identity), counter) =
    seed_mixed_(y, counter)
Base.@propagate_inbounds seed_mixed_(
    y::DT,
    ::typeof(pvalue),
    counter,
) where {DT<:Dual{<:Any,<:Dual}} = DT(seed_mixed_(y.value, counter), y.partials) # mixed seed dual
Base.@propagate_inbounds seed_mixed_(
    y::DT,
    ::typeof(extract_partials),
    counter,
) where {V<:Dual,N,DT<:Dual{<:Any,V,N}} =
    DT(y.value, Partials{N,V}(ntuple(i -> seed_mixed_(y.partials[i], counter), Val(N))))
Base.@propagate_inbounds seed_mixed_(y::Dual{<:Any,<:Dual}, f::Tuple, counter) =
    seed_mixed_(y, f, inner_f(f), counter)
Base.@propagate_inbounds seed_mixed_(
    y::DT,
    f::Tuple,
    ::typeof(pvalue),
    counter,
) where {DT<:Dual{<:Any,<:Dual}} = DT(seed_mixed_(y.value, outer_f(f), counter), y.partials)
Base.@propagate_inbounds seed_mixed_(
    y::DT,
    f::Tuple,
    ::typeof(extract_partials),
    counter,
) where {V<:Dual,N,DT<:Dual{<:Any,V,N}} =
    DT(y.value, Partials{N,V}(ntuple(i -> seed_mixed_(y.partials[i], outer_f(f), counter), Val(N))))

