#=============================================================================
 Calls of an `OpaqueClosure` in reverse mode

 Its type gives its arguments and its result, not its code: two of them may have the same type. The plan is that of the
 object, found when the call runs.
=============================================================================#

_run_opaque(oc::Core.OpaqueClosure, args...) = oc(args...)
# Its code is not read before it runs: it may modify any memory that it receives
function modifies(::typeof(_run_opaque), argtypes)
    Tuple(k
    for (k, T) in enumerate(_params_from(argtypes, 1)) if k > 1 && _reaches_memory(T))
end

# The caller did not see the body of `oc` at compile time, so any active write into a global, capture or constant argument
# could be read back afterwards without a derivative.
function _check_opaque_writes(tt::TypeRef, acts::Tuple, config::IRDiffConfig, world::UInt)
    active = BitSet(k + 1 for (k, a) in enumerate(acts) if a != ACT_CONST)
    isempty(active) && return nothing
    summary = _memory_summary(tt, config, world)
    arg_types = _params_from(tt.type, 1)
    for a in summary.accesses
        _loses_derivative(a, active) &&
            _throw_constant_write(a.site, summary.objects, arg_types, "reverse")
    end
    return nothing
end

# As `_call_opaque`: the last plan, for closures with the same code, capture type and creation world, in the current world
# (so rule additions invalidate the slot).
@generated function _plan_of_run(config::IRDiffConfig, ::Val{Acts},
        oc::Core.OpaqueClosure, xs::Tuple) where {Acts}
    cache = _new_opaque_fast_cache(CompiledADPlan)
    return quote
        s = @atomic $(cache).slot
        w = Base.get_world_counter()
        oc_world = UInt(oc.world)
        caps = typeof(oc.captures)
        s !== nothing && s.source === oc.source && s.captures === caps &&
            s.oc_world == oc_world && s.config === config && s.world == w &&
            return s.closure
        argt = Tuple{map(Core.Typeof, xs)...}
        _check_opaque_signature(TypeRef(typeof(oc)), TypeRef(argt))
        of = _opaque_function(FuncRef(oc)).f
        _is_derivative_code(TypeRef(typeof(of))) ||
            _check_opaque_writes(
                TypeRef(Tuple{typeof(of),argt.parameters...}), Acts, config, oc_world)
        plan = get_or_compile_plan(of, argt, Acts, config; world = w)
        @atomic $(cache).slot = _OpaqueSlot{CompiledADPlan}(
            oc.source::Method, caps, oc_world, config, w, plan)
        return plan
    end
end

# The first argument of its passes, without looking for the number of its code again
function _function_of(plan::CompiledADPlan, oc::Core.OpaqueClosure)
    _params(plan.mi.specTypes)[1](oc)
end
@inline _opaque_cotangent(::Type{T}, ::Nothing) where {T} = zero_rgrad(T)
@inline _opaque_cotangent(::Type{T}, g) where {T} = g::cotangent_type(T)

function _opaque_return_shadows(config::ReverseConfig, plan::CompiledADPlan,
        record::CalledRecord, outer::_Outer)
    slot = _return_shadow_slot(plan.tape_layout)
    if slot !== nothing
        return map(t -> _return_shadow(t, Val(slot)), record.tapes)
    end
    dy = result_shadow(config, record.ys[1])
    outer === nothing && return (dy,)
    return (dy, ntuple(_ -> dy === nothing ? nothing : zero_tangent(dy), outer.width)...)
end
@generated function _opaque_return_shadow(::Type{R}, dy) where {R}
    if Base.isconcretetype(R) && classify_type(R) in (ACT_CONST, ACT_ACTIVE)
        return :(dy::Nothing)
    end
    return :dy
end
@generated function _opaque_arg_grads(
        config::ReverseConfig{RBV,BVs}, ::Type{A}, ::Val{N}, xs::Tuple, dxs::Tuple,
        grads) where {RBV,BVs,A<:Tuple,N}
    ex = Expr(:tuple, :nothing)
    for k in 1:N
        T = Base.isdispatchtuple(A) && k <= fieldcount(A) ? fieldtype(A, k) :
            (!Base.isvatuple(xs) && k <= fieldcount(xs) ? fieldtype(xs, k) : Any)
        bv = k + 1 <= length(BVs) && BVs[k + 1]
        dT = !Base.isvatuple(dxs) && k <= fieldcount(dxs) ? fieldtype(dxs, k) : Any
        if Base.isconcretetype(T)
            act = classify_type(T)
            if bv || (act == ACT_MIXED && !(Nothing <: dT))
                push!(ex.args,
                    :(grads === nothing ? zero_rgrad($T) :
                      _opaque_cotangent($T, grads[$k])))
            elseif act == ACT_MIXED && dT !== Nothing
                push!(ex.args,
                    :(dxs[$k] === nothing ? nothing :
                      (grads === nothing ? zero_rgrad($T) :
                       _opaque_cotangent($T, grads[$k]))))
            else
                push!(ex.args, :nothing)
            end
        else
            push!(ex.args,
                quote
                    Tk = Core.Typeof(xs[$k])
                    if $bv || (dxs[$k] !== nothing && classify_type(Tk) == ACT_MIXED)
                        grads === nothing ? zero_rgrad(Tk) : _opaque_cotangent(Tk, grads[$k])
                    else
                        nothing
                    end
                end)
        end
    end
    return ex
end

# Non-parameterized wrapper so the tape slot `Stack{_OpaqueRecord}` holds both 1-lane records (first order),
# multi-lane records (forward-over-reverse), and outer reverse shadow state (reverse-over-reverse).
# Fields are wrapped in `Constant` so the struct keeps concrete field types (`test/static.jl`).
struct _OpaqueRecord
    plan::Constant
    record::Constant
    dtape::Constant
    outer_xs_sh::Constant
    outer_dxs_sh::Constant
    d_xs::Base.RefValue{Constant}
end
function _OpaqueRecord(plan::CompiledADPlan, record::CalledRecord)
    _OpaqueRecord(
        Constant(plan), Constant(record), Constant(nothing), Constant(nothing),
        Constant(nothing), Ref(Constant(nothing)))
end
function _OpaqueRecord(plan::CompiledADPlan, record::CalledRecord, dtape, outer_xs_sh,
        outer_dxs_sh, d_xs::Base.RefValue{Constant})
    _OpaqueRecord(
        Constant(plan), Constant(record), Constant(dtape), Constant(outer_xs_sh),
        Constant(outer_dxs_sh), d_xs)
end
EnzymeCore.EnzymeRules.inactive_type(::Type{_OpaqueRecord}) = true

# An opaque record has no structural shadow. Its paired rules communicate
# cotangents through the record itself, including on a child tape.
function _carries_opaque_record(T::TypeRef)::Bool
    T.type === _OpaqueRecord && return true
    T.type isa DataType && T.type <: Tape || return false
    for slot in _type_params(TypeRef(_params(T.type)[1]))
        slot.type isa DataType && slot.type <: Stack || continue
        _carries_opaque_record(TypeRef(_params(slot.type)[1])) && return true
    end
    return false
end

function augmented_rule(config::ReverseConfig, ::typeof(_run_opaque),
        (oc, xs...)::Tuple{Core.OpaqueClosure{A,R},Vararg}, (_, dxs...)::Tuple) where {A,R}
    acts = ntuple(
        k -> argument_activity(by_value(config, k + 1), xs[k], dxs[k]), length(xs))
    plan = _plan_of_run(
        _child_config(config.ad, true, must_restore(config)), Val(acts), oc, xs)
    record = record_call(
        nothing, plan, _function_of(plan, oc), (xs,), (map(passed_shadow, dxs, acts),))
    dy = _opaque_return_shadow(R, _opaque_return_shadows(config, plan, record, nothing)[1])
    return (record.ys[1]::R, dy, _OpaqueRecord(plan, record))
end
function reverse_rule(
        config::ReverseConfig, ::typeof(_run_opaque), dy, kept::_OpaqueRecord,
        args::Tuple{Core.OpaqueClosure{A},Vararg{Any,N}}, (_, dxs...)::Tuple) where {A,N}
    plan, record = kept.plan.value::CompiledADPlan, kept.record.value::CalledRecord
    grads = replay_call(nothing, plan, _function_of(plan, args[1]), record, (dy,))[1]
    return _opaque_arg_grads(config, A, Val(N), Base.tail(args), dxs, grads)
end

# Reverse mode around `_call_opaque` (e.g. `rev/fwd` on an opaque closure passed as argument, or `RFR` at order 3)
is_opaque(::typeof(_call_opaque), argtypes) = true
function modifies(::typeof(_call_opaque), argtypes)
    Tuple(k
    for (k, T) in enumerate(_params_from(argtypes, 1)) if k >= 5 && _reaches_memory(T))
end
function _call_opaque_subconfig(config::ReverseConfig, ::Val{N}) where {N}
    bvs = (false, ntuple(k -> by_value(config, k + 3), Val(N))..., false)
    return ReverseConfig{result_by_value(config),bvs,must_restore(config)}(config.ad)
end
function augmented_rule(config::ReverseConfig, ::typeof(_call_opaque),
        xs::Tuple{IRDiffConfig,Val,Val,Core.OpaqueClosure,Vararg{Any,M}},
        dxs::Tuple) where {M}
    cfg, mask, _, oc = xs[1], xs[2], xs[3], xs[4]
    plan = _opaque_call_plan(oc, mask, cfg, xs[5:end])
    cl_oc = _opaque_closure(plan)
    sub_cfg = _call_opaque_subconfig(config, Val(M + 1))
    call_xs = (cl_oc, xs[4:end]..., true)
    call_dxs = (nothing, dxs[4:end]..., nothing)
    y, dy, kept = augmented_rule(sub_cfg, _run_opaque, call_xs, call_dxs)
    return (y, dy, (sub_cfg, cl_oc, kept))
end
function reverse_rule(config::ReverseConfig, ::typeof(_call_opaque), dy,
        (sub_cfg, cl_oc, kept),
        xs::Tuple{IRDiffConfig,Val,Val,Core.OpaqueClosure,Vararg{Any,M}},
        dxs::Tuple) where {M}
    call_xs = (cl_oc, xs[4:end]..., true)
    call_dxs = (nothing, dxs[4:end]..., nothing)
    grads = reverse_rule(sub_cfg, _run_opaque, dy, kept, call_xs, call_dxs)
    return (nothing, nothing, nothing, nothing,
        ntuple(k -> grads[k + 2], Val(M))...)
end

# Reverse mode around `_run_opaque`'s passes (e.g. `rev/rev` on an opaque closure passed as argument, or `RRR` at order 3)
const _RunOpaqueAugArgs = Tuple{
    ReverseConfig,typeof(_run_opaque),Tuple{Core.OpaqueClosure,Vararg},Tuple}
const _RunOpaqueRevArgs = Tuple{ReverseConfig,typeof(_run_opaque),Any,_OpaqueRecord,
    Tuple{Core.OpaqueClosure,Vararg},Tuple}
is_opaque(::typeof(augmented_rule), ::Type{<:_RunOpaqueAugArgs}) = true
is_opaque(::typeof(reverse_rule), ::Type{<:_RunOpaqueRevArgs}) = true
modifies(::typeof(augmented_rule), ::Type{<:_RunOpaqueAugArgs}) = (3, 4)
modifies(::typeof(reverse_rule), ::Type{<:_RunOpaqueRevArgs}) = (5, 6)

@inline _unpack_tuple_shadow(xs::Tuple, ::Nothing) = map(_ -> nothing, xs)
@inline _unpack_tuple_shadow(xs::Tuple, r::Base.RefValue) = _fshadow_part(r[], r[])
@inline _unpack_tuple_shadow(xs::Tuple, dxs::Tuple) = dxs

@inline function _add_cotangent_tuples(::Nothing, b::Tuple)
    return b
end
@inline function _add_cotangent_tuples(a::Tuple, ::Nothing)
    return a
end
@inline function _add_cotangent_tuples(::Nothing, ::Nothing)
    return nothing
end
@inline function _add_cotangent_tuples(a::Tuple, b::Tuple)
    return map(add_cotangent, a, b)
end

function augmented_rule(outer::ReverseConfig, ::typeof(augmented_rule),
        xs::Tuple{ReverseConfig,typeof(_run_opaque),
            Tuple{Core.OpaqueClosure,Vararg{Any,N}},Tuple},
        dxs::Tuple) where {N}
    inner, _, args, shadows = xs
    oc = args[1]
    vals, dvals = Base.tail(args), Base.tail(shadows)
    acts = ntuple(
        k -> argument_activity(by_value(inner, k + 1), vals[k], dvals[k]), Val(N))
    plan = _plan_of_run(
        _child_config(inner.ad, true, must_restore(inner)), Val(acts), oc, vals)
    T_tape = _first_argument(plan.fwds_mc)
    tape = _empty_tape(T_tape)
    dtape = is_inactive_type(T_tape) ? nothing : make_shadow(tape)
    outer_xs_sh = Base.tail(_unpack_tuple_shadow(args, dxs[3]))
    outer_dxs_sh = Base.tail(_unpack_tuple_shadow(shadows, dxs[4]))
    of = _function_of(plan, oc)
    passed = map(passed_shadow, dvals, acts)
    outer_passed = map(passed_shadow, outer_dxs_sh, acts)
    fwd_xs = (plan.fwds_mc.oc, tape, of, vals..., nothing, passed...)
    fwd_dxs = (nothing, dtape, nothing, outer_xs_sh..., nothing, outer_passed...)
    res_bv = classify_type(plan.ret_type.type) == ACT_ACTIVE
    fwd_bvs = (false, false, false,
        ntuple(
            k -> outer_xs_sh[k] === nothing &&
                classify_type(Core.Typeof(vals[k])) == ACT_ACTIVE,
            Val(N))...,
        false, ntuple(_ -> false, Val(N))...)
    fwd_cfg = ReverseConfig{res_bv,fwd_bvs,true}(outer.ad)
    y, outer_dy, fwd_kept = augmented_rule(fwd_cfg, _run_opaque, fwd_xs, fwd_dxs)
    record = CalledRecord((tape,), (vals,), (passed,), (y,))
    slot = _return_shadow_slot(plan.tape_layout)
    dy = slot !== nothing ? _return_shadow(tape, Val(slot)) : result_shadow(inner, y)
    outer_ddy = slot !== nothing ?
                (dtape === nothing ? nothing : _return_shadow(dtape, Val(slot))) :
                (dy === nothing ? nothing : make_shadow(dy))
    kept = _OpaqueRecord(
        plan, record, dtape, outer_xs_sh, outer_dxs_sh, Ref(Constant(nothing)))
    out_sh = result_shadow(outer, (y, dy, kept)) === nothing ? nothing :
             (outer_dy, outer_ddy, nothing)
    return (y, dy, kept), out_sh, (fwd_cfg, fwd_kept, fwd_xs, fwd_dxs, kept)
end
function reverse_rule(outer::ReverseConfig, ::typeof(augmented_rule), d_out,
        (fwd_cfg, fwd_kept, fwd_xs, fwd_dxs, kept),
        xs::Tuple{ReverseConfig,typeof(_run_opaque),
            Tuple{Core.OpaqueClosure,Vararg{Any,N}},Tuple},
        ::Tuple) where {N}
    outer_dy = d_out === nothing ? nothing :
               d_out isa MixedCotangent ? d_out.value[1] : d_out[1]
    fwd_back = reverse_rule(fwd_cfg, _run_opaque, outer_dy, fwd_kept, fwd_xs, fwd_dxs)
    fwd_xs_grads = ntuple(k -> fwd_back[k + 3], Val(N))
    rev_xs_grads = kept.d_xs[].value
    total_xs = _add_cotangent_tuples(fwd_xs_grads, rev_xs_grads)
    d_args = (nothing, total_xs...)
    return (nothing, nothing, all(isnothing, d_args) ? nothing : d_args, nothing)
end

function augmented_rule(outer::ReverseConfig, ::typeof(reverse_rule),
        xs::Tuple{ReverseConfig,typeof(_run_opaque),Any,_OpaqueRecord,
            Tuple{Core.OpaqueClosure{A},Vararg{Any,N}},Tuple},
        dxs::Tuple) where {A,N}
    inner, _, dret, kept, args, shadows = xs
    plan, record, dtape = kept.plan.value::CompiledADPlan, kept.record.value::CalledRecord,
    kept.dtape.value
    oc = args[1]
    vals = record.xs[1]
    dvals = Base.tail(shadows)
    of = _function_of(plan, oc)
    tape = record.tapes[1]
    passed = record.shadows[1]
    outer_xs_sh = kept.outer_xs_sh.value === nothing ? map(_ -> nothing, vals) :
                  kept.outer_xs_sh.value
    acts = ntuple(
        k -> argument_activity(by_value(inner, k + 1), vals[k], dvals[k]), Val(N))
    outer_dxs_sh = kept.outer_dxs_sh.value === nothing ? map(_ -> nothing, dvals) :
                   kept.outer_dxs_sh.value
    outer_passed = map(passed_shadow, outer_dxs_sh, acts)
    seed = if dret === nothing && plan.ret_activity != ACT_MIXED
        _fit_dret(plan.rev_mc,
            plan.ret_activity == ACT_DUPLICATED ? make_shadow(record.ys[1]) : nothing)
    else
        _fit_dret(plan.rev_mc,
            plan.ret_activity == ACT_MIXED ? mixed_cotangent(record.ys[1], dret) :
            _structural(dret))
    end
    outer_dseed = dxs[3]
    want_dret = by_value(outer, 3) ||
                (outer_dseed !== nothing &&
                 classify_type(Core.Typeof(dret)) != ACT_DUPLICATED)
    seed_bv = want_dret && seed !== nothing &&
              classify_type(Core.Typeof(seed)) == ACT_ACTIVE
    rev_xs = (plan.rev_mc.oc, tape, seed, of, vals..., nothing, passed...)
    rev_dxs = (nothing, dtape, seed_bv ? nothing : outer_dseed,
        nothing, outer_xs_sh..., nothing, outer_passed...)
    rev_bvs = (false, false, seed_bv, false,
        ntuple(
            k -> outer_xs_sh[k] === nothing &&
                classify_type(Core.Typeof(vals[k])) == ACT_ACTIVE,
            Val(N))...,
        false, ntuple(_ -> false, Val(N))...)
    rev_cfg = ReverseConfig{result_by_value(outer),rev_bvs,true}(outer.ad)
    raw_grads, _, rev_kept = augmented_rule(rev_cfg, _run_opaque, rev_xs, rev_dxs)
    grads = _opaque_arg_grads(
        inner, A, Val(N), Base.tail(args), dvals,
        raw_grads === nothing ? nothing : Base.tail(raw_grads))
    return grads, nothing, (rev_cfg, rev_kept, rev_xs, rev_dxs, kept)
end
function reverse_rule(outer::ReverseConfig, ::typeof(reverse_rule), d_out,
        (rev_cfg, rev_kept, rev_xs, rev_dxs, kept),
        xs::Tuple{ReverseConfig,typeof(_run_opaque),Any,_OpaqueRecord,
            Tuple{Core.OpaqueClosure,Vararg{Any,N}},Tuple},
        dxs::Tuple) where {N}
    raw_dgrads = d_out === nothing ? nothing : d_out
    rev_back = reverse_rule(rev_cfg, _run_opaque, raw_dgrads, rev_kept, rev_xs, rev_dxs)
    # Accumulate value cotangents for `record.xs[1]` into `kept.d_xs` so outer `reverse_rule(augmented_rule)` returns them
    rev_xs_grads = ntuple(k -> rev_back[k + 4], Val(N))
    kept.d_xs[] = Constant(_add_cotangent_tuples(kept.d_xs[].value, rev_xs_grads))
    want_dret = by_value(outer, 3) ||
                (dxs[3] !== nothing && classify_type(Core.Typeof(xs[3])) != ACT_DUPLICATED)
    d_dret = if want_dret
        g = rev_back[3]
        g === nothing ? zero_rgrad(Core.Typeof(xs[3])) : g
    else
        nothing
    end
    return (nothing, nothing, d_dret, nothing, nothing, nothing)
end

# Forward mode around `_run_opaque` (e.g. `fwd/rev` on an opaque closure passed as argument, or `FRR` at order 3)
function _opaque_lanes(outer::IRDiffConfig, xs::Tuple, dxs)
    dxs === nothing && return (xs, ntuple(_ -> map(_ -> nothing, xs), outer.width)...)
    parts = outer.width == 1 || !(dxs isa TangentBatch) ? dxs :
            ntuple(k -> from_directions(outer, map(lane -> lane[k], dxs.vals)), length(xs))
    ds = map(d -> directions(outer, d), full_tangents(outer, xs, Tuple(parts)))
    return (xs, ntuple(b -> map(d -> d[b], ds), outer.width)...)
end
function _opaque_result_tangent(outer::IRDiffConfig, lanes::Tuple)
    return ntuple(
        k -> from_directions(outer, map(lane -> lane[k], lanes)), length(lanes[1]))
end
function forward_rule(outer::IRDiffConfig, ::typeof(augmented_rule),
        xs::Tuple{ReverseConfig,typeof(_run_opaque),Tuple{Core.OpaqueClosure,Vararg},Tuple},
        dxs::Tuple)
    config, _, args, shadows = xs
    oc = args[1]
    vals, dvals = Base.tail(args), Base.tail(shadows)
    acts = ntuple(
        k -> argument_activity(by_value(config, k + 1), vals[k], dvals[k]), length(vals))
    plan = _plan_of_run(
        _child_config(config.ad, true, must_restore(config)), Val(acts), oc, vals)
    val_lanes = map(Base.tail, _opaque_lanes(outer, args, dxs[3]))
    sh_lanes = map(
        lane -> map(passed_shadow, Base.tail(lane), acts),
        _opaque_lanes(outer, shadows, dxs[4]))
    record = record_call(outer, plan, _function_of(plan, oc), val_lanes, sh_lanes)
    dys = _opaque_return_shadows(config, plan, record, outer)
    lanes = map((a, b) -> (a, b, nothing), Base.tail(record.ys), Base.tail(dys))
    return (record.ys[1], dys[1], _OpaqueRecord(plan, record)),
    _opaque_result_tangent(outer, lanes)
end
function forward_rule(outer::IRDiffConfig, ::typeof(reverse_rule),
        xs::Tuple{ReverseConfig,typeof(_run_opaque),Any,_OpaqueRecord,
            Tuple{Core.OpaqueClosure{A},Vararg{Any,N}},Tuple},
        dxs::Tuple) where {A,N}
    config, _, dy, kept, args, shadows = xs
    plan, record = kept.plan.value::CompiledADPlan, kept.record.value::CalledRecord
    oc = args[1]
    dvals = Base.tail(shadows)
    ddy = full_tangents(outer, (dy,), (dxs[3],))[1]
    grads = replay_call(
        outer, plan, _function_of(plan, oc), record, (dy, directions(outer, ddy)...))
    all_grads = map(
        g -> _opaque_arg_grads(config, A, Val(N), Base.tail(args), dvals, g), grads)
    return all_grads[1], _opaque_result_tangent(outer, Base.tail(all_grads))
end
