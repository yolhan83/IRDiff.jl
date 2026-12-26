#=============================================================================
 One-Arg Pullback: f(x, contexts...)
=============================================================================#

struct IRDiffOneArgPullbackPrep{SIG,P<:IRDiff.ADPrep,C<:Tuple} <: DI.PullbackPrep{SIG}
    _sig::Val{SIG}
    adprep::P
    ctx_kinds::C
end

function DI.prepare_pullback_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    _sig = DI.signature(f, backend, x, ty, contexts...; strict)
    ctx_vals = _unwrap_contexts(contexts...)
    ctx_acts = _context_activities(contexts...)
    x_act = IRDiff._input_activity(x)
    acts = (IRDiff.ACT_CONST, x_act, ctx_acts...)
    cfg = IRDiff.IRDiffConfig(backend)
    adprep = IRDiff.prepare_ad(f, x, ctx_vals...; activities = acts, config = cfg)
    return IRDiffOneArgPullbackPrep(_sig, adprep, ctx_acts)
end

function DI.value_and_pullback(
        f::F,
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    y = f(x, _unwrap_contexts(contexts...)...)
    return (y, ())
end

function DI.value_and_pullback(
        f::F,
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    y, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.fwds_mc, ad, ty[1], f, x, ctx_vals...)
    dx = IRDiff._extract_arg_grad(rgrads[2], shadows[2], x)
    return (y, (dx,))
end

function DI.value_and_pullback(
        f::F,
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    y, results = IRDiff.execute_multi_pullback!(prep.adprep, ty, f, x, ctx_vals...)
    tx = ntuple(Val(B)) do b
        rgrads_b, shadows_b = results[b]
        IRDiff._extract_arg_grad(rgrads_b[2], shadows_b[2], x)
    end
    return (y, tx)
end

function DI.value_and_pullback!(
        f::F,
        tx::Tuple{},
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::Tuple{},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    y = f(x, _unwrap_contexts(contexts...)...)
    return (y, tx)
end

function DI.value_and_pullback!(
        f::F,
        tx::NTuple{1},
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{1},
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    y, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.fwds_mc, ad, ty[1], f, x, ctx_vals...)
    IRDiff._store_grad!(tx[1], rgrads[2], shadows[2])
    return (y, tx)
end

function DI.value_and_pullback!(
        f::F,
        tx::NTuple{B},
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    y, results = IRDiff.execute_multi_pullback!(prep.adprep, ty, f, x, ctx_vals...)
    ntuple(Val(B)) do b
        rgrads_b, shadows_b = results[b]
        IRDiff._store_grad!(tx[b], rgrads_b[2], shadows_b[2])
    end
    return (y, tx)
end

function DI.pullback(
        f::F,
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pullback(f, prep, backend, x, ty, contexts...)[2]
end

function DI.pullback!(
        f::F,
        tx::NTuple,
        prep::IRDiffOneArgPullbackPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pullback!(f, tx, prep, backend, x, ty, contexts...)[2]
end
