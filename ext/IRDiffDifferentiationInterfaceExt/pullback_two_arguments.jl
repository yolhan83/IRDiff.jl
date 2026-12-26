#=============================================================================
 Two-Arg Pullback: f!(y, x, contexts...)
=============================================================================#

struct IRDiffTwoArgPullbackPrep{SIG,P<:IRDiff.ADPrep,DY} <: DI.PullbackPrep{SIG}
    _sig::Val{SIG}
    adprep::P
    y_buf::DY
end

function DI.prepare_pullback_nokwarg(
        strict::Val,
        f!::F,
        y,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    _sig = DI.signature(f!, y, backend, x, ty, contexts...; strict)
    ctx_vals = _unwrap_contexts(contexts...)
    ctx_acts = _context_activities(contexts...)
    x_act = IRDiff._input_activity(x)
    acts = (IRDiff.ACT_CONST, IRDiff.ACT_DUPLICATED, x_act, ctx_acts...)
    cfg = IRDiff._with_discarded_result(IRDiff.IRDiffConfig(backend), true)
    adprep = IRDiff.prepare_ad(f!, y, x, ctx_vals...; activities = acts, config = cfg)
    y_buf = IRDiff.make_shadow(y)
    return IRDiffTwoArgPullbackPrep(_sig, adprep, y_buf)
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    f!(y, x, _unwrap_contexts(contexts...)...)
    return (y, ())
end

@inline function _run_twoarg_single!(
        adprep::IRDiff.ADPrep, y_buf, dy, f!::F, y, x, ctx_vals::Tuple) where {F}
    plan = adprep.plan
    input = (f!, y, x, dy, ctx_vals...)
    buffers, tape = IRDiff._reverse_workspace(adprep, input)
    IRDiff.reset!(tape)
    shadows = IRDiff._start_shadows!(plan, buffers, f!, y, x, ctx_vals...)
    IRDiff._call_ad(plan.fwds_mc, tape, f!, y, x, ctx_vals..., shadows...)
    if plan.has_overwrites
        y_buf = IRDiff._reverse_buffer(y_buf, input)
        # Prepared for another size
        IRDiff._fits(y_buf, y) || (y_buf = _copy_tangent(y))
        _write_tangent!(y_buf, y)
    end
    _write_seed!(shadows[2], dy)
    rgrads = IRDiff._call_ad(
        plan.rev_mc, tape, IRDiff._fit_dret(plan.rev_mc, nothing),
        f!, y, x, ctx_vals..., shadows...)
    if plan.has_overwrites
        _write_tangent!(y, y_buf)
    end
    return rgrads, shadows
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    rgrads, shadows = _run_twoarg_single!(
        prep.adprep, prep.y_buf, ty[1], f!, y, x, ctx_vals)
    dx = IRDiff._extract_arg_grad(rgrads[3], shadows[3], x)
    return (y, (dx,))
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    return _twoarg_batch!(prep, f!, y, x, ty, nothing, _unwrap_contexts(contexts...))
end

@inline _batch_gradient(::Nothing, i, grads, shadows, x) = IRDiff._extract_arg_grad(
    grads[3], shadows[3], x)
@inline _batch_gradient(tx::Tuple, i, grads, shadows, x) = IRDiff._store_grad!(
    tx[i], grads[3], shadows[3])

@inline function _replay_seed!(
        i, dy, tx, rev, tape, ptrs, shadows, f!::F, y, x, ctx) where {F}
    i > 1 && IRDiff.restore_ptrs!(tape, ptrs)
    IRDiff.zero_shadow!(shadows)
    _write_seed!(shadows[2], dy)
    grads = IRDiff._call_ad(
        rev, tape, IRDiff._fit_dret(rev, nothing), f!, y, x, ctx..., shadows...)
    return _batch_gradient(tx, i, grads, shadows, x)
end

@inline function _rerun_seed!(i, dy, tx, ad, buf, init, f!::F, y, x, ctx) where {F}
    i > 1 && _write_tangent!(y, init)
    grads, shadows = _run_twoarg_single!(ad, buf, dy, f!, y, x, ctx)
    return _batch_gradient(tx, i, grads, shadows, x)
end

@inline function _twoarg_batch!(prep, f!::F, y, x, ty, tx, ctx) where {F}
    ad = prep.adprep
    plan = ad.plan
    results = if IRDiff._can_reverse_again(plan)
        buffers, tape = IRDiff._reverse_workspace(ad, (f!, y, x, ty, ctx...))
        IRDiff.reset!(tape)
        shadows = IRDiff._start_shadows!(plan, buffers, f!, y, x, ctx...)
        IRDiff._call_ad(plan.fwds_mc, tape, f!, y, x, ctx..., shadows...)
        ptrs = IRDiff.checkpoint_ptrs(tape::Tape)
        IRDiff._map_seeds(
            _replay_seed!, ty, tx, plan.rev_mc, tape, ptrs, shadows, f!, y, x, ctx)
    else
        IRDiff._map_seeds(
            _rerun_seed!, ty, tx, ad, prep.y_buf, _copy_tangent(y), f!, y, x, ctx)
    end
    return (y, tx === nothing ? results : tx)
end

function DI.value_and_pullback!(
        f!::F,
        y,
        tx::Tuple{},
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    f!(y, x, _unwrap_contexts(contexts...)...)
    return (y, tx)
end

function DI.value_and_pullback!(
        f!::F,
        y,
        tx::NTuple{1},
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    rgrads, shadows = _run_twoarg_single!(
        prep.adprep, prep.y_buf, ty[1], f!, y, x, ctx_vals)
    IRDiff._store_grad!(tx[1], rgrads[3], shadows[3])
    return (y, tx)
end

function DI.value_and_pullback!(
        f!::F,
        y,
        tx::NTuple{B},
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    return _twoarg_batch!(prep, f!, y, x, ty, tx, _unwrap_contexts(contexts...))
end

function DI.pullback(
        f!::F,
        y,
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pullback(f!, y, prep, backend, x, ty, contexts...)[2]
end

function DI.pullback!(
        f!::F,
        y,
        tx::NTuple,
        prep::IRDiffTwoArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pullback!(f!, y, tx, prep, backend, x, ty, contexts...)[2]
end
