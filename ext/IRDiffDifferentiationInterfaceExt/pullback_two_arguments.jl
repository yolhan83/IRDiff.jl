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
    IRDiff.reset!(adprep.tape)
    shadows = IRDiff._start_shadows!(adprep, f!, y, x, ctx_vals...)
    IRDiff._call_ad(plan.fwds_mc, adprep.tape, f!, y, x, ctx_vals..., shadows...)
    if plan.has_overwrites
        # Prepared for another size
        IRDiff._fits(y_buf, y) || (y_buf = _copy_tangent(y))
        _write_tangent!(y_buf, y)
    end
    _write_seed!(shadows[2], dy)
    rgrads = IRDiff._call_ad(
        plan.rev_mc, adprep.tape, IRDiff._fit_dret(plan.rev_mc, nothing),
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
    adprep = prep.adprep
    plan = adprep.plan
    ctx_vals = _unwrap_contexts(contexts...)

    if IRDiff._can_reverse_again(plan)
        IRDiff.reset!(adprep.tape)
        shadows = IRDiff._start_shadows!(adprep, f!, y, x, ctx_vals...)
        IRDiff._call_ad(plan.fwds_mc, adprep.tape, f!, y, x, ctx_vals..., shadows...)
        ptrs = IRDiff.checkpoint_ptrs(adprep.tape::Tape)
        tx = ntuple(Val(B)) do b
            b > 1 && IRDiff.restore_ptrs!(adprep.tape, ptrs)
            IRDiff.zero_shadow!(shadows)
            _write_seed!(shadows[2], ty[b])
            rgrads = IRDiff._call_ad(
                plan.rev_mc, adprep.tape, IRDiff._fit_dret(plan.rev_mc, nothing),
                f!, y, x, ctx_vals..., shadows...)
            IRDiff._extract_arg_grad(rgrads[3], shadows[3], x)
        end
        return (y, tx)
    else
        y_init = _copy_tangent(y)
        tx = ntuple(Val(B)) do b
            b > 1 && _write_tangent!(y, y_init)
            rgrads, shadows = _run_twoarg_single!(
                adprep, prep.y_buf, ty[b], f!, y, x, ctx_vals)
            IRDiff._extract_arg_grad(rgrads[3], shadows[3], x)
        end
        return (y, tx)
    end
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
    adprep = prep.adprep
    plan = adprep.plan
    ctx_vals = _unwrap_contexts(contexts...)

    if IRDiff._can_reverse_again(plan)
        IRDiff.reset!(adprep.tape)
        shadows = IRDiff._start_shadows!(adprep, f!, y, x, ctx_vals...)
        IRDiff._call_ad(plan.fwds_mc, adprep.tape, f!, y, x, ctx_vals..., shadows...)
        ptrs = IRDiff.checkpoint_ptrs(adprep.tape::Tape)
        ntuple(Val(B)) do b
            b > 1 && IRDiff.restore_ptrs!(adprep.tape, ptrs)
            IRDiff.zero_shadow!(shadows)
            _write_seed!(shadows[2], ty[b])
            rgrads = IRDiff._call_ad(
                plan.rev_mc, adprep.tape, IRDiff._fit_dret(plan.rev_mc, nothing),
                f!, y, x, ctx_vals..., shadows...)
            IRDiff._store_grad!(tx[b], rgrads[3], shadows[3])
        end
        return (y, tx)
    else
        y_init = _copy_tangent(y)
        ntuple(Val(B)) do b
            b > 1 && _write_tangent!(y, y_init)
            rgrads, shadows = _run_twoarg_single!(
                adprep, prep.y_buf, ty[b], f!, y, x, ctx_vals)
            IRDiff._store_grad!(tx[b], rgrads[3], shadows[3])
        end
        return (y, tx)
    end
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
