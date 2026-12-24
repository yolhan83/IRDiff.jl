#=============================================================================
 Direct Gradient Fast-Path: f(x, contexts...) -> Real
=============================================================================#

struct IRDiffGradientPrep{SIG,P<:IRDiff.ADPrep} <: DI.GradientPrep{SIG}
    _sig::Val{SIG}
    adprep::P
end

function DI.prepare_gradient_nokwarg(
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
    adprep = IRDiff.prepare_ad(f, x, ctx_vals...; activities = acts, config = cfg)
    return IRDiffGradientPrep(_sig, adprep)
end

# A captured preparation is constant, but execute_ad! writes active values
# into its shadows and tape. Tie the workspace to the differentiated input
# and reuse its tangent when the caller already supplied one (e.g. HVP).
@inline _gradient_workspace(p, x) = p
@inline function IRDiff.forward_rule(::typeof(_gradient_workspace), xs::Tuple, ds::Tuple)
    p = xs[1]
    return (p, ds[1] === nothing ? IRDiff.zero_tangent(p) : ds[1])
end
@inline function IRDiff.forward_rule(
        w::Val, ::typeof(_gradient_workspace), xs::Tuple, ds::Tuple)
    p = xs[1]
    return (p, ds[1] === nothing ? IRDiff.zero_tangent_batch(w, p) : ds[1])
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
    y, rgrads, shadows = IRDiff.execute_ad!(
        _gradient_workspace(prep.adprep, x), nothing, f, x, ctx_vals...)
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
    y, rgrads, shadows = IRDiff.execute_ad!(
        _gradient_workspace(prep.adprep, x), nothing, f, x, ctx_vals...)
    IRDiff._store_grad!(grad, rgrads[2], shadows[2])
    return (y, grad)
end

function DI.gradient(
        f::F,
        prep::IRDiffGradientPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    return IRDiff.gradient(_gradient_workspace(prep.adprep, x), f, x,
        _unwrap_contexts(contexts...)...)
end

function DI.gradient!(
        f::F,
        grad,
        prep::IRDiffGradientPrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    return IRDiff.gradient!(_gradient_workspace(prep.adprep, x), grad, f, x,
        _unwrap_contexts(contexts...)...)
end
