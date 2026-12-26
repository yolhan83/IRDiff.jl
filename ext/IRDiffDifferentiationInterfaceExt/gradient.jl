#=============================================================================
 Direct Gradient Fast-Path: f(x, contexts...) -> Real
=============================================================================#

struct IRDiffGradientPrep{SIG,P<:IRDiff.ADPrep} <: DI.GradientPrep{SIG}
    _sig::Val{SIG}
    adprep::P
end

@inline function DI.prepare_gradient_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    _sig = DI.signature(f, backend, x, contexts...; strict)
    ctx_vals = _unwrap_contexts(contexts...)
    ctx_acts = _context_activities(contexts...)
    x_act = IRDiff._input_activity(x)
    acts = (IRDiff.ACT_CONST, x_act, ctx_acts...)
    cfg = IRDiff.IRDiffConfig(backend)
    adprep = IRDiff._prepare_reverse(f, (x, ctx_vals...), acts, cfg)
    return IRDiffGradientPrep(_sig, adprep)
end

@inline function DI.value_and_gradient(
        f::F,
        prep::IRDiffGradientPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    y, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.fwds_mc, ad, nothing, f, x, ctx_vals...)
    dx = IRDiff._extract_arg_grad(rgrads[2], shadows[2], x)
    return (y, dx)
end

@inline function DI.value_and_gradient!(
        f::F,
        grad,
        prep::IRDiffGradientPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    y, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.fwds_mc, ad, nothing, f, x, ctx_vals...)
    IRDiff._store_grad!(grad, rgrads[2], shadows[2])
    return (y, grad)
end

@inline function DI.gradient(
        f::F,
        prep::IRDiffGradientPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    _, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.gradient_mc, ad, nothing, f, x, ctx_vals...)
    return IRDiff._extract_arg_grad(rgrads[2], shadows[2], x)
end

@inline function DI.gradient!(
        f::F,
        grad,
        prep::IRDiffGradientPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    ad = prep.adprep
    _, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.gradient_mc, ad, nothing, f, x, ctx_vals...)
    IRDiff._store_grad!(grad, rgrads[2], shadows[2])
    return grad
end
