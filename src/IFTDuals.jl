module IFTDuals

import ForwardDiff:
    Tag, Dual, Partials, partials, value, order, tagtype, valtype, npartials, derivative, jacobian!
import LinearAlgebra: lu!, lu, LU, checksquare, ldiv!, UpperTriangular, UnitLowerTriangular, SingularException, parent, checksquare, _apply_ipiv_cols!
import Base: eltype
# import DifferentiationInterface: derivative, jacobian, AutoForwardDiff, Constant

# const AFD = AutoForwardDiff() # Alias for AutoForwardDiff
const ScalarOrAbstractVec{T} = Union{T,AbstractVector{T}}
const ScalarOrAbstractVecOrMat{T} = Union{T,AbstractVecOrMat{T}}
const IDX = ScalarOrAbstractVec{<:Union{Int,CartesianIndex{1}}} # Alias for valid index types for 1D arrays (scalars and vectors)

red(s) = "\e[91;1m$s\e[0m"
green(s) = "\e[92;1m$s\e[0m"

include("errors.jl")
include("checks.jl")
include("utils.jl")
include("abstractarrays.jl")
include("linearalgebra.jl")
include("api.jl")
include("update_duals.jl")
include("derivatives.jl")
include("newtonIFT.jl")

end
