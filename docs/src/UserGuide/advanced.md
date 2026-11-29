# Advanced Usage
The `ift` function accepts several keyword arguments that can improve performance by providing additional information about your differentiation setup. By default, these parameters are auto-detected, but specifying them explicitly can avoid redundant computations.

## Reusing an `IFTObject`

The standard `ift(y, f, args, args_primal)` path constructs reusable solve data for each call. An `IFTObject` can instead be constructed once and reused through a direct `ift(IFTObj, args)` call:

```julia
# Solve the primal equation once.
y_primal = solve_for_y(f, args_primal)

# Construct reusable target-Dual state, Jacobian factorization, and solve buffers.
IFTObj = IFTObject(y_primal, f, args, args_primal)

# Reuse IFTObj with arguments from each differentiation evaluation.
y_dual = ift(IFTObj, args)
```

`args_primal` should normally be computed once with `nested_pvalue(args)`. The convenience constructor accepts `neg_J`, `Fbuff`, `DT`, `tag_is_mixed`, `inplace`, `use_static`, and `check_args`.

For out-of-place functions, `neg_J=nothing` computes `-∂f/∂y` and constructs the factorization. For in-place functions, `Fbuff` is a primal work buffer used only to compute the Jacobian. Supplying `Fbuff` selects inplace mode. If `neg_J` is supplied and `f` is in-place, set `inplace=Val(true)` explicitly.

`check_args=Val(true)` validates constructor inputs and sizes. `Val(false)` skips validation and may cause unintended behavior. `tag_is_mixed=Val(false)` requires guaranteed partial symmetry; inconsistent tags or partial counts may not produce an error.

### Custom ForwardDiff.jl configurations

ForwardDiff gradient, Jacobian, and Hessian configurations construct differentiated `args` internally. Chunk mode may call the implicit function several times, once per chunk, with a different Dual argument set each time.

Do not construct a new `IFTObject` inside each chunk call. Solve the primal and construct one object outside repeated AD evaluations:

```julia
args_primal = nested_pvalue(args_template)
y_primal = solve_for_y(f, args_primal)
IFTObj = IFTObject(y_primal, f, args_template, args_primal)

# ForwardDiff supplies the updated args_dual for each chunk.
y_dual_chunk = ift(IFTObj, args_dual_chunk)
```

ForwardDiff updates or replaces the Dual arguments for every chunk or vector-mode evaluation. Each direct `ift(IFTObj, args)` call reuses the primal solution, primal Jacobian factorization, target-Dual state, and solve buffers stored in `IFTObj`. The custom configuration should cache `IFTObj` and invoke only `ift(IFTObj, args)` for subsequent evaluations.

Set `use_static=Val(true)` to use StaticArrays for solve steps. It requires static-compatible `y`; for inplace functions, the output/work structure must also be static-compatible.

## Keyword Arguments

```julia
ift(y, f, args; DT=nothing, tag_is_mixed=Val(nothing), args_needs_promotion=true,
    neg_J=nothing, Fbuff=nothing, inplace=Val(false), use_static=Val(false),
    check_args=Val(true))
ift(y, f, args, args_primal; DT=nothing, tag_is_mixed=Val(nothing),
    args_needs_promotion=true, neg_J=nothing, Fbuff=nothing,
    inplace=Val(false), use_static=Val(false), check_args=Val(true))
ift(IFTObj::IFTObject, args; args_needs_promotion=true)
```

### `args_primal` - Primal value of args (positional argument)

The `ift` function can accept the primal value of `args` as a second positional argument. This is particularly useful because you typically need to compute `nested_pvalue(args)` to solve for the primal solution `y` anyway. By passing it to `ift`, you avoid recomputing it internally:

```julia
function solve_y(θ)
    θ_primal = nested_pvalue(θ)  # Compute once
    y = solve_for_y(θ_primal)     # Use to solve for y
    return ift(y, f, θ, θ_primal) # Pass to ift to avoid recomputation
end
```

**Performance benefit**: This eliminates the overhead of calling `nested_pvalue(args)` inside `ift`, which can be significant for complex nested structures.

### `DT::Union{Nothing,Type{<:Dual}}` - Target dual type (default: `nothing`)

By default, `ift` automatically detects the dual type from `args`. If you already know the target dual type, you can specify it to skip the type detection step. This is useful in cases where several variables are passed to `args` for which only one is of Dual type and the type is known.

### `tag_is_mixed::Val{Union{Nothing,Bool}}` - Whether tags are mixed (default: `Val(nothing)`)
This is only applicable when computing derivatives of order 2 or higher.

Two IFT implementations exist for symmetric and mixed Dual tag structures. Symmetric tags, as used for Hessians or higher derivatives with respect to one variable or a vector, have matching `value.partials` and `partials.value` information. Set `tag_is_mixed=Val(false)` only when this symmetry is guaranteed. AD may create apparently differing tags internally, and the implementation does not verify that partial derivatives are symmetric. Inconsistent tags or partial counts may produce unintended behavior or incorrect results without an error.

If the variables in `args` have different Duals Tags, i.e. having multiple variables to differentiate with respect to, the dual structure is not symmetric. A simple use case here is computing cross-derivatives, e.g. having a function `g(x1, x2)` and wanting to compute `d²g/dx1dx2`. In this case the `value.partials` and `partials.value` fields are asymmetric and both need to be computed separately. In most cases this will be the default due to the mixed tag creation mentioned above. 

**Note**: Even in the mixed-tag case, the implementation checks for partial symmetry at each nesting level. If some consecutive Dual layers happen to share the same tag (e.g. `Dual{T1,Dual{T1,Dual{T2,...},...},...}`), those layers are seeded symmetrically, avoiding redundant IFT solves for those levels.

### `args_needs_promotion::Bool` - Whether args need promotion to common Dual type (default: `true`)
Internally, `pvalue` is used to extract the `value` field from dual numbers and hence build the Dual from the inner most Dual outwards. This requires that all dual numbers in `args` are of the same type. By default, `ift` will promote all Dual numbers (in all elements of an Array/tuple and/or fields and nested fields in structs) to type `DT`. If you have already ensured that all dual numbers in `args` are of the same type, you can set this parameter to `false` to skip the promotion step and improve performance. This functionality should be used with caution, as providing for instance dual numbers of different tags will lead to incorrect results or errors.

### `neg_J` - Supplied negative Jacobian (default: `nothing`)
Supplies `-∂f/∂y` directly. An `AbstractMatrix` is negated and factorized; a scalar or existing LU factorization is reused. Supplying `neg_J` avoids primal Jacobian computation, so `Fbuff` is unnecessary.

### `Fbuff::Union{Nothing,AbstractVector}` - Primal Jacobian buffer (default: `nothing`)
For inplace functions, `Fbuff` is a primal `AbstractVector` used only for Jacobian evaluations. It must have the same size and eltype as primal `y`. If `nothing` (default), a buffer is allocated internally when `inplace=Val(true)`. Supplying `Fbuff` automatically sets inplace mode. If `neg_J` is supplied, `Fbuff` is not needed.

### `inplace::Val{Bool}` - Whether the function is in-place (default: `Val(false)`)

Indicates that an in-place version of `f` is being used. When `Val(true)`, the function signature `f!(F, y, args)` is expected, where `F` is the output vector to be mutated. Internally, `F` is allocated once with primal element types to compute the Jacobian (if Fbuff not provided), and once with the target Dual type when evaluating the Duals. The Dual buffer is created with `similar(y, DT)` and reused for each differentiation order. Lower order duals are hence always promoted to the target Dual type.

```julia
function f!(F::AbstractVector{DT},y::AbstractVector{V},θ) where {DT,V}
    F[1] = ... # some in-place functions. Always promotes to type DT. DT === V may yield false for lower orders of differentiation
    return F
end
function solve_y_inplace(θ)
    θ_primal = nested_pvalue(θ)
    F = ... #initialize the in-place buffer for primal types (Float64?)
    y = solve_y(F,y_init,θ) # solve y using in-place F
    
    # In-place function: f!(F, y, args) mutates F
    
    return ift(y, f!, θ, θ_primal; inplace=Val(true), Fbuff=F) # supply primal buffer to avoid repeated Jacobian allocations
end
```

### `use_static::Val{Bool}` - StaticArrays for solves (default: `Val(false)`)
Set `Val(true)` to use StaticArrays for solve steps. Static solving requires static-compatible `y`; for inplace functions, the output/work structure must also be static-compatible.

### `check_args::Val{Bool}` - Constructor validation (default: `Val(true)`)
Validates constructor inputs, Jacobian types, and buffer sizes. `Val(false)` skips validation and may cause unintended behavior or incorrect results.
