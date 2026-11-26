function get_der_order_and_dual_type(x)
    et = get_common_dual_type(x) # get common supertype, should be Dual
    der_order = order(et)
    return der_order, et
end

function check_mixed_tags_and_return_order(x)
    der_order, et = get_der_order_and_dual_type(x)
    tag_is_mixed = der_order < 2 ? Val(false) : check_if_mixed_tag(et)
    return der_order, et, tag_is_mixed
end

function check_if_mixed_tag(et::Type{<:Dual})
    N = npartials(et)
    Tf = tagtype(et).parameters[1] # function signature in tag type
    tag_is_mixed = Val(false)
    while et <: Dual
        N === npartials(et) || (tag_is_mixed = Val(true); break)
        Tf === tagtype(et).parameters[1] || (tag_is_mixed = Val(true); break) # Only check if function signature in tag types differ. Second argument is value type, which may differ in nested duals
        et = valtype(et)
    end
    return tag_is_mixed
end

check_tags(::Val{nothing}, ::Nothing, args) = check_mixed_tags_and_return_order(args)
check_tags(::Val{nothing}, ::Type{DT}, args) where {DT<:Dual} =
    order(DT), DT, check_if_mixed_tag(DT)
function check_tags(::Val{true}, ::Nothing, args)
    der_order, DT = get_der_order_and_dual_type(args)
    return der_order, DT, Val(true)
end
check_tags(::Val{true}, ::Type{DT}, args) where {DT<:Dual} = order(DT), DT, Val{true}
# if user specifies false for mixed information, onus is on themeselves to ensure correctness.
function check_tags(::Val{false}, ::Nothing, args)
    der_order, DT = get_der_order_and_dual_type(args)
    return der_order, DT, Val(false)
end
check_tags(::Val{false}, ::Type{DT}, args) where {DT<:Dual} = order(DT), DT, Val(false)

is_inplace(::Val{true}) = true
is_inplace(::Val{false}) = false

is_valid_BK(::Nothing) = true
is_valid_BK(::Array) = true
is_valid_BK(BK_buff) = false

is_lu(::LU) = true # needed to overload StaticArrays.LU without having StaticArrays as direct dep
is_lu(negJ) = false
