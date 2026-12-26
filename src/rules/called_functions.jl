#=============================================================================
 Functions called by a function that has a rule

 The rule of a function such as `tmap(f, x)` must differentiate `f`, which it receives. These tools run the two passes of a
 function of the rule, that calls `f`, as often as the rule needs and in any task: each run has a tape of its own.

 `f` runs once, in the forward pass: its effects are not repeated, and a function that draws random numbers has the derivative
 of what it returned.

 The forward mode around the reverse mode, for second derivatives, runs the same rule on several `lanes`: the values, then their
 derivative in each direction. Everything that a rule does with a value, it does with each lane. A lane is `nothing` when it
 has no derivative. Without this outer mode there is one lane, and `outer` is `nothing`.
=============================================================================#

const _Outer = Union{Nothing,IRDiffConfig}

"`op` on each lane of `xs`."
_each_lane(op::F, xs::Tuple...) where {F} = ntuple(
    k -> op(map(x -> x[k], xs)...), length(xs[1]))

"""
    called_plan(config, f, args, activities; aliased = false, restore = false)

The two passes of `f(args...)`. `aliased`: two arguments may share memory. `restore`: the reverse gives back their content to
the arguments that `f` modifies.
"""
function called_plan(config::ReverseConfig, f, args::Tuple, activities::Tuple;
        aliased::Bool = false, restore::Bool = false)
    return get_or_compile_plan(f, Tuple{map(Core.Typeof, args)...}, activities,
        _child_config(config.ad, aliased, restore))
end

"What the reverse pass of one run needs. `xs` and `shadows` have one tuple of arguments per lane."
struct CalledRecord{T<:Tuple,X<:Tuple,S<:Tuple,Y<:Tuple}
    tapes::T
    xs::X
    shadows::S
    ys::Y
end

"""
    record_call(outer, plan, f, xs, shadows)::CalledRecord

Forward pass of `f(xs[1]...)`.
"""
function record_call(outer::_Outer, plan::CompiledADPlan, f, xs::Tuple, shadows::Tuple)
    # Read in the type of the pass, which the compiler knows
    T = _first_argument(plan.fwds_mc)
    tapes = map(_ -> _empty_tape(T), xs)
    ys = _run_lanes(outer, plan.fwds_mc,
        _each_lane(
            (tape, x, dx) -> (tape, f, x..., nothing, dx...), tapes, xs, shadows))
    return CalledRecord(tapes, xs, shadows, ys)
end

"""
    replay_call(outer, plan, f, record, dys) -> one tuple per lane

Reverse pass: `dys` is the cotangent of the result, `nothing` for zero. Gives the cotangents of the arguments passed by value.
"""
function replay_call(
        outer::_Outer, plan::CompiledADPlan, f, r::CalledRecord, dys::Tuple)
    rev = plan.rev_mc
    seeds = _each_lane(r.ys, dys) do y, dy
        dy === nothing && plan.ret_activity != ACT_MIXED &&
            return _fit_dret(
                rev, plan.ret_activity == ACT_DUPLICATED ? make_shadow(r.ys[1]) : nothing)
        return _fit_dret(rev,
            plan.ret_activity == ACT_MIXED ? mixed_cotangent(r.ys[1], dy) :
            _structural(dy))
    end
    grads = _run_lanes(outer,
        rev,
        _each_lane(
            (tape, dy, x, dx) -> (tape, dy, f, x..., nothing, dx...), r.tapes, seeds, r.xs,
            r.shadows))
    # Without the function of the rule
    return map(g -> g === nothing ? nothing : Base.tail(g), grads)
end

_first_argument(::MistyClosure{<:Core.OpaqueClosure{A}}) where {A} = fieldtype(A, 1)
_run_lanes(::Nothing, mc::MistyClosure, lanes::Tuple{Tuple}) = (_call_ad(mc, lanes[1]...),)
function _run_lanes(outer::IRDiffConfig, mc::MistyClosure, lanes::Tuple)
    xs = lanes[1]
    dxs = ntuple(
        i -> _joined_lanes(outer, xs[i], map(l -> l[i], Base.tail(lanes))), length(xs))
    plan = _opaque_plan(
        mc.oc, (false, map(!isnothing, dxs)...), _with_discarded_result(outer, false))
    y, dy = plan.closure(mc.oc, xs..., nothing, dxs...)
    return (y, _separate_lanes(outer, y, dy)...)
end
"The tangent of `x` that forward mode expects, from the lanes that hold it."
function _joined_lanes(outer::IRDiffConfig, x, ds::Tuple)
    (_is_fwd_inactive(Core.Typeof(x)) || all(isnothing, ds)) && return nothing
    full = map(d -> d === nothing ? zero_tangent(x) : to_tangent(x, d), ds)
    return outer.width == 1 ? full[1] : TangentBatch(full)
end
function _separate_lanes(outer::IRDiffConfig, y, dy)
    dy === nothing && return ntuple(_ -> nothing, outer.width)
    outer.width == 1 && return (to_tangent(y, dy),)
    return to_tangent_batch(Val(outer.width), y, dy).vals
end

#=
 The derivative of an argument, for a rule that runs a function several times at once
=#

"Activity of the argument `x`, whose shadow is `dx`, in a call that receives it as the rule does."
function argument_activity(value::Bool, x, dx)::ActivityKind
    value && return ACT_ACTIVE
    dx === nothing && return ACT_CONST
    act = classify_type(Core.Typeof(x))
    return act == ACT_CONST ? ACT_CONST : act == ACT_MIXED ? ACT_MIXED : ACT_DUPLICATED
end
"The shadow that the passes of a function expect, from the one that a rule receives."
passed_shadow(::Nothing, act::ActivityKind) = nothing
function passed_shadow(dx, act::ActivityKind)
    act == ACT_MIXED ? _fshadow_part(dx[], dx[]) :
    act == ACT_DUPLICATED ? _as_shadow(dx, Val(ACT_DUPLICATED)) : nothing
end
"A new one, full of zeros."
private_shadow(x, act::ActivityKind) = _make_arg_shadow(x, act)
"Adds the content of a private shadow to the shadow of the argument."
function add_shadow!(dx, private, act::ActivityKind)
    (dx === nothing || private === nothing) && return nothing
    accumulate_tangent!(passed_shadow(dx, act), private)
    return nothing
end
add_cotangent(::Nothing, b) = b
add_cotangent(a, ::Nothing) = a
add_cotangent(::Nothing, ::Nothing) = nothing
add_cotangent(a, b) = accumulate_tangent(a, b)

#=
 What the function called does
=#

const _CalledEffects = @NamedTuple{written::Vector{Int}, in_turn::Bool}
const _CALLED_EFFECTS = Dict{_Key,_CalledEffects}()
_clear_called_effects!() = (empty!(_CALLED_EFFECTS); nothing)

"""
    called_effects(config, signature) -> (; written, in_turn)

`written`: positions of the arguments that a call of this signature modifies, that of its function being 0. `in_turn`: it uses `threadid()`, so that
several tasks may use the same memory one after the other. Refuses what the reverse of a parallel program cannot follow, such
as a lock.
"""
function called_effects(config::ReverseConfig, signature::Type{<:Tuple})::_CalledEffects
    world = get_world_counter()
    key = _Key((signature, world, config.ad))
    known = lock(() -> get(_CALLED_EFFECTS, key, nothing), _PLAN_CACHE_LOCK)
    known === nothing || return known
    Base.isdispatchtuple(signature) || return (
        written = collect(0:(fieldcount(signature) - 1)), in_turn = true)
    inspection = _LoopInspection(config.ad, world, TypeRef[], Ref(false))
    _inspect_function!(inspection, TypeRef(signature))
    mutated = _call_params(TypeRef(signature), config.ad, world).mutated
    effects = (written = mutated .- 1, in_turn = inspection.reused[])
    lock(() -> (_CALLED_EFFECTS[key] = effects), _PLAN_CACHE_LOCK)
    return effects
end

#=
 Forward mode
=#

"""
    called_derivative(config, f, df, signature, active) -> d

`d(xs, dxs)` gives the value and the derivative of `f(xs...)`. `signature` is the `Tuple` type of the arguments, and `active`
tells which ones have a derivative.
"""
function called_derivative(
        config::IRDiffConfig, f, df, signature::Type{<:Tuple}, active::Tuple)
    Base.isdispatchtuple(signature) || return _CalledAtRunTime(config, f, df)
    tt = Tuple{typeof(_nested_apply),Core.Typeof(f),signature.parameters...}
    mask = (false, df !== nothing, active...)
    plan = _forward_plan(tt, mask, _with_discarded_result(config, false))
    return _CalledDerivative(plan.closure, f, df)
end
struct _CalledDerivative{C,F,D}
    closure::C
    f::F
    df::D
end
@inline (d::_CalledDerivative)(xs::Tuple, dxs::Tuple) = d.closure(
    _nested_apply, d.f, xs..., nothing, d.df, dxs...)
struct _CalledAtRunTime{F,D}
    config::IRDiffConfig
    f::F
    df::D
end
(d::_CalledAtRunTime)(xs::Tuple, dxs::Tuple) = forward_call(d.config, d.f, d.df, xs, dxs)

"The directions that a rule with `config` receives, each of the type of its argument."
full_tangents(config::IRDiffConfig, xs::Tuple, dxs::Tuple) = map(
    (x, d) -> full_tangent(config, x, d), xs, dxs)
function full_tangent(config::IRDiffConfig, x, d)
    (d === nothing || _is_fwd_inactive(Core.Typeof(x))) && return nothing
    return config.width == 1 ? to_tangent(x, d) : to_tangent_batch(Val(config.width), x, d)
end
"One direction after the other, as a tuple."
directions(config::IRDiffConfig, ::Nothing) = ntuple(_ -> nothing, config.width)
directions(config::IRDiffConfig, d) = config.width == 1 ? (d,) : d.vals
"The other way."
from_directions(config::IRDiffConfig, ds::Tuple) = all(isnothing, ds) ? nothing :
                                                   config.width == 1 ? ds[1] :
                                                   TangentBatch(ds)
