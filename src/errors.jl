struct RealTypeError <: Exception
    msg::String
end
RealTypeError() =
    RealTypeError("The input contains elements of Real type, cannot extract eltypes uniquely.")
Base.showerror(io::IO, e::RealTypeError) = print(io, "RealTypeError: ", e.msg)

struct AnyTypeError <: Exception
    msg::String
end
AnyTypeError() =
    AnyTypeError("The input contains elements of Any type, cannot extract eltypes uniquely.")
Base.showerror(io::IO, e::AnyTypeError) = print(io, "AnyTypeError: ", e.msg)

struct PartialsSeedDimensionMismatchError <: Exception
    msg::String
end
PartialsSeedDimensionMismatchError(N::Int, idx::Int, s::Tuple, t::Symbol) =
    PartialsSeedDimensionMismatchError(
        "Dimensions of $t and seed array at index $idx do not match. Got size of $t: $N and size of seed array: (" *
        join([i == idx ? "\e[1;91m$(s[i])\e[0m" : "$(s[i])" for i in eachindex(s)], ", ") *
        ").",
    )
PartialsSeedDimensionMismatchError(ndx::Int, l_idx::Int) = PartialsSeedDimensionMismatchError(
    "Dimensions of seed array are incompatible with the dimensions of the attempted assignment of the dual. Seed array has ndims=\e[1;91m$ndx\e[0m but attempted assignment tries to access seed array with \e[1;91m$(l_idx+1)\e[0m indices.",
)
Base.showerror(io::IO, e::PartialsSeedDimensionMismatchError) =
    print(io, "PartialsSeedDimensionMismatchError: ", e.msg)
check_partials_seed_dims(N::Int, idx::Tuple, x::AbstractArray, t::Symbol) = begin
    ndx = ndims(x)
    l_idx = length(idx)
    idx_ = ndx - l_idx
    sx = size(x)
    @inbounds if idx_ < 1 # incompatible dimensions of seed array
        throw(PartialsSeedDimensionMismatchError(ndx, l_idx))
    elseif N !== sx[idx_] # Partials and dims of seed array do not match 
        throw(PartialsSeedDimensionMismatchError(N, idx_, sx, t))
    end
end
