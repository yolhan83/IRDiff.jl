#=============================================================================
 Run-time rule resolution (dynamic dispatch)
=============================================================================#

@inline _entry_rule(f::F, xs::Tuple, dxs::Tuple) where {F} = forward_rule(
    f, xs, _entry_tangents(f, dxs))

const _FWD_RULE_CACHE = Dict{Tuple{Type,IRDiffConfig},Tuple{Symbol,UInt}}()
_clear_forward_rules!() = (empty!(_FWD_RULE_CACHE); nothing)

@inline _to_tangent_or_nothing_batch(::Val{B}, x, ::Nothing) where {B} = nothing
@inline _to_tangent_or_nothing_batch(w::Val{B}, x, dx) where {B} = to_tangent_batch(
    w, x, dx)

function _forward_call_rule(config::IRDiffConfig, f, xs::Tuple, d::Tuple)
    _forward_rule_takes_config(FuncRef(f), TypeRef(Tuple{map(Core.Typeof, xs)...})) &&
        return forward_rule(config, f, xs, d)
    config.width == 1 ? forward_rule(f, xs, _entry_tangents(f, d)) :
    _entry_rule_batch(Val(config.width), f, xs, d)
end
function _forward_call_enzyme(
        config::IRDiffConfig, f, dfm, R, xs::Tuple, d::Tuple, world::UInt)
    rule = _select_enzyme_forward(f, Tuple{map(Core.Typeof, xs)...},
        R, (dfm !== nothing, map(!isnothing, d)...), config.width, world)
    rule === :enzyme_scalar &&
        return _enzyme_forward_lanes(Val(config.width), f, dfm, R, xs, d)
    config.width == 1 ? enzyme_forward(f, dfm, R, xs, d) :
    enzyme_forward_batch(Val(config.width), f, dfm, R, xs, d)
end
function _forward_call_chainrule(config::IRDiffConfig, f, dfm, xs::Tuple, d::Tuple)
    rcfg = IRDiffForwardRuleConfig(config)
    modified = _modified_arguments(FuncRef(f), TypeRef(Tuple{map(Core.Typeof, xs)...}),
        config, get_world_counter())
    if !isempty(modified)
        k = Tuple(modified)
        return config.width == 1 ?
               chainrule_forward_modifying(rcfg, k, f, dfm, xs, d) :
               chainrule_forward_restored(Val(config.width), rcfg, k, f, dfm, xs, d)
    end
    config.width == 1 ? chainrule_forward(rcfg, f, dfm, xs, d) :
    chainrule_forward_batch(Val(config.width), rcfg, f, dfm, xs, d)
end

# The plans of a call whose argument types are a small `Union`: its concrete signatures (`Val`s), which of the function and
# the arguments are active (`Val`s), and one closure for each signature. `forward_split` chooses one with `isa` in
# code that the compiler sees, as `@unionsplit` of WrappedUnions does for a wrapped type
struct _SplitPlans{S<:Tuple,M<:Tuple,C<:Tuple}
    sigs::S
    mask::M
    closures::C
end

const _SPLIT_ARGS = Tuple{_SplitPlans,Val,Any,Any,Tuple,Tuple}

function _split_plans(
        sigs::Vector{TypeRef}, active::Vector{Bool}, closures::Vector{Operand})
    return _SplitPlans(Tuple(Val(s.type) for s in sigs), Tuple(Val(a) for a in active),
        Tuple(_raw(c) for c in closures))
end

@noinline _throw_split() = throw(ArgumentError(
    "IRDiff: the run-time types of a call are none of those it was compiled for"))

@inline _split_tangent(::Val{false}, w, x, d) = nothing
@inline _split_tangent(::Val{true}, ::Val{1}, x, d) = to_tangent(x, d)
@inline _split_tangent(::Val{true}, w::Val, x, d) = to_tangent_batch(w, x, d)

# Tuple construction widens type objects. T isa Type{T} holds even when
# (T,) isa Tuple{Type{T}} does not, so check and narrow each argument.
@inline _split_matches(t, ::Val{S}) where {S} = all(map(isa, t, fieldtypes(S)))
@inline function _split_call(c, ::Val{S}, mask, w, t, dt) where {S}
    u = map(Core.typeassert, t, fieldtypes(S))
    return c(u..., map((m, x, dx) -> _split_tangent(m, w, x, dx), mask, u, dt)...)
end
# Without recursion, which the types of the closures would make too deep for inference (at most 4 signatures)
@inline function forward_split(p::_SplitPlans, w::Val, f, df, xs::Tuple, dxs::Tuple)
    t, dt = (f, xs...), (df, dxs...)
    s, c = p.sigs, p.closures
    n = length(s)
    _split_matches(t, s[1]) && return _split_call(c[1], s[1], p.mask, w, t, dt)
    n >= 2 && _split_matches(t, s[2]) && return _split_call(c[2], s[2], p.mask, w, t, dt)
    n >= 3 && _split_matches(t, s[3]) && return _split_call(c[3], s[3], p.mask, w, t, dt)
    n >= 4 && _split_matches(t, s[4]) && return _split_call(c[4], s[4], p.mask, w, t, dt)
    return _throw_split()
end

"""
    forward_call(config, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Differentiate `f(xs...)` with the rule or plan selected from the run-time types. Used when the argument types
are not known at compile time.
"""
function forward_call(config::IRDiffConfig, f, df, xs::Tuple, dxs::Tuple)
    B = config.width
    d = B == 1 ? map(to_tangent_or_nothing, xs, dxs) :
        map((x, dx) -> _to_tangent_or_nothing_batch(Val(B), x, dx), xs, dxs)
    if f isa Core.OpaqueClosure
        return _call_opaque(
            config, Val((false, map(!isnothing, d)...)), Val(B), f, xs..., nothing, d...)
    end
    dfm = B == 1 ? to_tangent_or_nothing(f, df) :
          _to_tangent_or_nothing_batch(Val(B), f, df)
    if dfm === nothing && all(isnothing, d)
        y = f(xs...)
        return (y, B == 1 ? zero_tangent(y) : zero_tangent_batch(Val(B), y))
    end
    tt = Tuple{Core.Typeof(f),map(Core.Typeof, xs)...}
    world = get_world_counter()
    rule = lock(_PLAN_CACHE_LOCK) do
        rule_world = _latest_rule_world_locked(world)
        entry = get(_FWD_RULE_CACHE, (tt, config), nothing)
        if entry !== nothing && entry[2] >= rule_world
            return entry[1]
        end
        r = resolve_forward_rule(FuncRef(f), Tuple{map(Core.Typeof, xs)...}, config)
        _FWD_RULE_CACHE[(tt, config)] = (r, world)
        return r
    end
    if rule === :inactive
        return (f(xs...), nothing)
    elseif rule === :rule
        return Base.invokelatest(_forward_call_rule, config, f, xs, d)
    elseif rule === :enzyme || rule === :enzyme_scalar
        R = infer_return_type(FuncRef(f), Tuple{map(Core.Typeof, xs)...}, world)
        return Base.invokelatest(_forward_call_enzyme, config, f, dfm, R, xs, d, world)
    elseif rule === :chainrule
        return Base.invokelatest(_forward_call_chainrule, config, f, dfm, xs, d)
    end
    plan = _forward_plan(tt, (dfm !== nothing, map(!isnothing, d)...), config)
    return plan.closure(f, xs..., dfm, d...)
end

@inline to_tangent_or_nothing(x, ::Nothing) = nothing
@inline to_tangent_or_nothing(x, dx) = to_tangent(x, dx)

_component_tangents(t::Tuple, ::Nothing) = map(Returns(nothing), t)
_component_tangents(t::Tuple, dc) = map(_component_tangent, t, Tuple(dc))
function _component_tangents_batch(::Val{B}, t::Tuple, ::Nothing) where {B}
    map(Returns(nothing), t)
end
function _component_tangents_batch(w::Val{B}, t::Tuple, dc::TangentBatch{B}) where {B}
    lanes = map(Tuple, dc.vals)
    return ntuple(length(t)) do j
        _is_fwd_inactive(typeof(t[j])) ? nothing :
        TangentBatch(ntuple(b -> lanes[b][j], w))
    end
end

# A second forward pass must differentiate the selected computation, never cache
# lookup (locks, world ages, atomic slots). Specializing this call on the runtime
# types lets the ordinary transform select the inner rule, including custom JVPs.
# The arguments are written one by one: beyond 32, Julia does not infer `f(xs...)`, and the plan would hold the same call again.
@generated _nested_apply(f, xs::Vararg{Any,N}) where {N} = Expr(
    :call, :f, (:(getfield(xs, $i)) for i in 1:N)...)

function _nested_forward(w::Val{B}, ::typeof(forward_call), args, ds) where {B}
    config, f, df, xs, dxs = args
    tt = Tuple{typeof(_nested_apply),Core.Typeof(f),map(Core.Typeof, xs)...}
    mask = (false, df !== nothing, map(!isnothing, dxs)...)
    plan = _forward_plan(tt, mask, config)
    d = B == 1 ? _component_tangents(xs, ds[4]) : _component_tangents_batch(w, xs, ds[4])
    dd = B == 1 ? _component_tangents(dxs, ds[5]) : _component_tangents_batch(w, dxs, ds[5])
    return _pushforward_plan(
        w, config, plan, (_nested_apply, f, xs..., nothing, df, dxs...),
        (nothing, ds[2], d..., nothing, ds[3], dd...))
end

function _nested_forward(w::Val, ::typeof(_call_opaque), args, ds)
    config, mask, _, oc = args
    plan = _opaque_call_plan(oc, mask, config, args[5:end])
    return _pushforward_plan(w, config, plan, args[4:end], ds[4:end])
end
_opaque_mask(::Val{M}) where {M} = M

function _pushforward_plan(::Val{B}, config, plan, xs, ds) where {B}
    # The inner plan has already handled discarded results. The outer width
    # is independent of the inner one. Include _ForwardClosure's trailing flag.
    outer = _with_discarded_result(_with_width(config, B), false)
    return forward_call(
        outer, _opaque_closure(plan), nothing, (xs..., true), (ds..., nothing))
end

for f in (forward_call, _call_opaque)
    @eval forward_rule(::typeof($f), args::Tuple, ds::Tuple) = _nested_forward(
        Val(1), $f, args, ds)
    @eval forward_rule(w::Val, ::typeof($f), args::Tuple, ds::Tuple) = _nested_forward(
        w, $f, args, ds)
end

# `f(conts[1]..., conts[2]..., ...)`
function forward_apply(config::IRDiffConfig, f, df, conts::Tuple, dconts::Tuple)
    xs, dxs = (), ()
    B = config.width
    for (c, dc) in zip(conts, dconts)
        t = Tuple(c)
        xs = (xs..., t...)
        if dc === nothing
            dxs = (dxs..., map(Returns(nothing), t)...)
        elseif B == 1
            dxs = (dxs..., _component_tangents(t, to_tangent(c, dc))...)
        else
            dxs = (dxs...,
                _component_tangents_batch(Val(B), t, to_tangent_batch(Val(B), c, dc))...)
        end
    end
    return forward_call(config, f, df, xs, dxs)
end
