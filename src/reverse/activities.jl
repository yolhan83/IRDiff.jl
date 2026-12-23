#=============================================================================
 Activity Normalization & Shadow Allocation Helpers
=============================================================================#

@inline _unwrap_arg(x) = x
@inline _unwrap_arg(x::EnzymeCore.Const) = x.val
@inline _unwrap_arg(x::EnzymeCore.Active) = x.val
@inline _unwrap_arg(x::EnzymeCore.Duplicated) = x.val
@inline _unwrap_arg(x::EnzymeCore.DuplicatedNoNeed) = x.val
@inline _unwrap_arg(x::EnzymeCore.MixedDuplicated) = x.val

@inline _arg_activity(x) = classify_type(Core.Typeof(x))

# An integer has no derivative: its zeros would pass for a result
_check_input(x) = nothing
function _check_input(x::Union{
        Integer,Complex{<:Integer},AbstractArray{<:Union{Integer,Complex{<:Integer}}}})
    throw(ArgumentError(
        "IRDiff cannot differentiate with respect to an argument of type `$(typeof(x))`: integers have no derivative. \
        Pass floating point numbers, such as `3.0` or `float(x)`."))
end

# Activity of the argument to differentiate, asked when the derivative is prepared
function _input_activity(@nospecialize(x))::ActivityKind
    _check_input(x)
    T = Core.Typeof(x)
    _hides_activity(TypeRef(T)) &&
        throw(ArgumentError("IRDiff reverse mode cannot differentiate \
$(_hidden_message(TypeRef(T))). Give concrete types to the fields of the argument, for example with type parameters."))
    return classify_type(T)
end
@inline _arg_activity(::EnzymeCore.Const) = ACT_CONST
@inline _arg_activity(::EnzymeCore.Active) = ACT_ACTIVE
@inline _arg_activity(::EnzymeCore.Duplicated) = ACT_DUPLICATED
@inline _arg_activity(::EnzymeCore.DuplicatedNoNeed) = ACT_DUPLICATED
@inline _arg_activity(::EnzymeCore.MixedDuplicated) = ACT_MIXED

@inline _make_arg_shadow(x, act::ActivityKind) = act == ACT_DUPLICATED ? make_shadow(x) :
                                                 (act == ACT_MIXED ? extract_fshadow(x) :
                                                  nothing)

@inline _make_arg_shadow(x::EnzymeCore.Duplicated, ::ActivityKind) = x.dval
@inline _make_arg_shadow(x::EnzymeCore.DuplicatedNoNeed, ::ActivityKind) = x.dval
@inline _make_arg_shadow(x::EnzymeCore.MixedDuplicated, ::ActivityKind) = x.dval[]

function _without_inactive(
        @nospecialize(argtypes::Type{<:Tuple}), activities::Tuple, first_arg::Int)
    return ntuple(length(activities)) do k
        k > first_arg && is_inactive_type(argtypes.parameters[k - first_arg]) ?
        ACT_CONST : activities[k]
    end
end
function _normalize_activities(
        @nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}), activities::Tuple)
    n_user = length(argtypes.parameters)
    # An array of integers given as a `DI.Cache` has no shadow: its content is restored as that of a constant
    if length(activities) in (n_user, n_user + 1)
        activities = _without_inactive(argtypes, activities, length(activities) - n_user)
    end
    if length(activities) == n_user
        f_act = classify_type(Core.Typeof(f))
        return (f_act, activities...)
    elseif length(activities) == n_user + 1
        return activities
    else
        throw(ArgumentError(
            "Expected $(n_user) or $(n_user + 1) activities for $(f) with $(n_user) arguments, got $(length(activities))"
        ))
    end
end
