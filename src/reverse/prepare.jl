#=============================================================================
 Preparation (ADPrep)
=============================================================================#

# Set by `static_prep(prepare, args...)`
const _STATIC_PREPARATION = Base.ScopedValues.ScopedValue(false)

"""
    prepare_ad(f, args...; activities=nothing, config=IRDiffConfig())::ADPrep

Compile (or retrieve from cache) the AD plan for `f(args...)` and preallocate
shadows and a reusable typed `Tape`.
"""
function prepare_ad(
        @nospecialize(f),
        args...;
        activities = nothing,
        config::IRDiffConfig = IRDiffConfig(),
        inplace::Bool = config.discard_result
)::ADPrep
    acts = activities === nothing ? (_arg_activity(f), map(_arg_activity, args)...) :
           Tuple(activities)
    prep = _prepare_reverse(f, args, acts, config, inplace)
    return _STATIC_PREPARATION[] ? static_prep(prep) : prep
end

# A nested lookup that survives inference runs in the caller's world. Its tape
# and closures were compiled together and must agree even after redefinition.
@noinline _reverse_plan(@nospecialize(f), @nospecialize(tt), acts::Tuple,
config::IRDiffConfig) = get_or_compile_plan(
    f, tt, acts, config; world = Base.tls_world_age())

# DI converts the completed preparation recursively for static execution. The inner
# plan must stay visible to inference while differentiating a call without a prep.
@inline function _prepare_reverse(f, args::Tuple, acts::Tuple, config::IRDiffConfig,
        inplace::Bool = false)
    raw = map(_unwrap_arg, args)
    plan = _reverse_plan(_unwrap_arg(f), Tuple{map(Core.Typeof, raw)...}, acts, config)
    shadows = map(_make_arg_shadow, (f, args...), plan.activities)
    tape = _empty_tape(plan.tape_type.type)
    return inplace ? ADPrep(plan, shadows, tape, Val(true)) :
           ADPrep(plan, shadows, tape, Val(false))
end
