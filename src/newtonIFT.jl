NewtonIFT(IFTObj::IFTObject{<:Any,DT}, args) where {DT<:Dual} =
    NewtonIFT(IFTObj.f, IFTObj.y, IFTObj.negJ, args)
NewtonIFT(f::F, y::IFTStruct, negJ, args) where {F} = NewtonIFT(f, y.y, y.F, negJ, args)

function NewtonIFT(f, y::DT, negJ::Number, args) where {DT<:Dual}
    for _ in 1:order(DT)
        F = f(y, args)
        # Newton step
        negΔy = leftdiv(negJ, F)
        y = y + negΔy
    end
    return y
end
function NewtonIFT(f, y::AbstractVector{DT}, negJ::LU, args) where {DT<:Dual}
    for _ in 1:order(DT)
        F = f(y, args)
        # Newton step
        negΔy = leftdiv(negJ, F)
        y = __update_y(y, negΔy)
    end
    return y
end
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
        y = __update_y(y, negΔy)
    end
    return y
end
function __update_y(y::AbstractVector{DT}, negΔy::AbstractVector{DT}) where {DT<:Dual}
    if ismutable(y)
        y .+= negΔy
        y
    else
        y .+ negΔy
    end
end
function leftdiv(negJ::LU, F::AbstractVector{<:Dual})
    if ismutable(F)
        ldiv!(negJ, F)
    else
        negJ \ F
    end
end
leftdiv(negJ::Number, F::Dual) = F / negJ
