# IFTDuals.jl v0.3.0

## Highlights

- Added a reusable `IFTObject` API for repeated implicit differentiation calls (`ift(IFTObj, args)`), with centralized constructor/validation logic in `src/api.jl`.
- `PValueArray` and `NestedPValueArray` now support mutation via `setindex!` for efficiency and solve-buffer reuse. **Caution:** this is intended for intermediate buffer updates (and in-place evaluation paths). Unintended writes can overwrite wrapped Dual-backed data and lead to unintended behavior.
- Added `max_length_buff(y, DT)` utility to estimate maximum solve-buffer length and help decide StaticArrays usage.
- Refined mixed/symmetric tag handling logic for nested Dual structures.
- Continued internal performance/efficiency refactors - specifically improved StaticArrays handling (`#11`), inplace function evaluations and a single preallocated buffer for all internal solves.
- To use static arrays for solves the kwarg `use_static=Val(true)` has to be specified
- If the negative jacobian is known (from the primal solves in cases where Newton solvers are used), the `LU` factorization, `Matrix` or scalar can be passed directly as `negJ`. 

## Breaking
- Removed several private functions, including `ift_recursive_mixed` and `ift_mixed_`. These were replaced by `ift_recursive` and `ift_` which now dispatches on `IFTObject{true}` in the mixed tag case or `IFTObject{false}` in the symmetric case. 
- Most kwargs to `ift` now uses `Val` for compile time dispatch instead of runtime checks as previously used. 
