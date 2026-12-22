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
    raw_args = map(_unwrap_arg, args)
    raw_f = _unwrap_arg(f)
    all_raw = (raw_f, raw_args...)
    N = length(all_raw)

    full_acts = if activities === nothing
        (_arg_activity(f), map(_arg_activity, args)...)
    else
        _normalize_activities(
            raw_f, Tuple{map(Core.Typeof, raw_args)...}, Tuple(activities))
    end

    argtypes = Tuple{map(Core.Typeof, raw_args)...}
    plan = get_or_compile_plan(raw_f, argtypes, full_acts, config)
    all_wrapped = (f, args...)
    shadows = ntuple(i -> _make_arg_shadow(all_wrapped[i], plan.activities[i]), N)
    tape = _empty_tape(plan.tape_type.type)
    prep = inplace ? ADPrep(plan, shadows, tape, Val(true)) :
           ADPrep(plan, shadows, tape, Val(false))
    return _STATIC_PREPARATION[] ? static_prep(prep) : prep
end
