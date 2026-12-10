module IFTDuals

import ForwardDiff:
    Tag, Dual, Partials, partials, value, order, tagtype, valtype, npartials, derivative, jacobian!
import LinearAlgebra: lu!, lu, LU, checksquare, ldiv!, UpperTriangular, UnitLowerTriangular, SingularException, parent, checksquare, _apply_ipiv_cols!
import Base: eltype

const OneTups{M,F} = Tuple{Vararg{F,M}}
const TwoTups{M,F} = Tuple{Vararg{Tuple{Vararg{F}},M}}
const ThreeTups{M,F} = Tuple{Vararg{Tuple{Vararg{Tuple{Vararg{F}}}},M}}
const OneValIndTups = Tuple{Union{Number,AbstractArray{<:Number}},Int} 
const ValTups{M} = Tuple{Vararg{Union{Number,AbstractArray{<:Number}},M}}
const ValIndTups{M} = Tuple{Vararg{Tuple{Union{Number,AbstractArray{<:Number}},Int},M}}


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
