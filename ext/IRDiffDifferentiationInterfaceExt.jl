module IRDiffDifferentiationInterfaceExt

using PrecompileTools: @compile_workload, @setup_workload
using IRDiff
import ADTypes
import DifferentiationInterface as DI

#=============================================================================
 1. Backend Traits
=============================================================================#

DI.check_available(::IRDiff.AutoIRDiff) = true
DI.inplace_support(::IRDiff.AutoIRDiff) = DI.InPlaceSupported()
DI.pullback_performance(::IRDiff.AutoIRDiff) = DI.PullbackFast()

# Second derivatives with a single backend: forward over reverse
function DI.outer(b::IRDiff.AutoIRDiff)
    IRDiff.AutoIRDiffForward(
        b.chainrules_fallback, nothing, b.enzyme_rules, b.chainrules_warn)
end
DI.hvp_mode(b::IRDiff.AutoIRDiff) = DI.hvp_mode(DI.SecondOrder(DI.outer(b), b))

#=============================================================================
 2. Type-Stable Context Mapping & Tangent Helpers
=============================================================================#

@inline _unwrap_contexts() = ()
@inline _unwrap_contexts(c::DI.Context, rest::Vararg{DI.Context}) = (
    DI.unwrap(c), _unwrap_contexts(rest...)...)

@inline _context_activities() = ()
@inline _context_activities(::DI.Constant, rest::Vararg{DI.Context}) = (
    IRDiff.ACT_CONST, _context_activities(rest...)...)
@inline _context_activities(::DI.Cache, rest::Vararg{DI.Context}) = (
    IRDiff.ACT_DUPLICATED, _context_activities(rest...)...)
@inline _context_activities(::DI.Context, rest::Vararg{DI.Context}) = (
    IRDiff.ACT_CONST, _context_activities(rest...)...)

@inline _copy_tangent(dx::AbstractArray) = copy(dx)
@inline _copy_tangent(dx::Number) = dx
@inline _copy_tangent(dx::Nothing) = nothing
@inline _copy_tangent(dx::Tuple) = map(_copy_tangent, dx)
@inline _copy_tangent(dx::NamedTuple) = map(_copy_tangent, dx)
@inline _copy_tangent(dx::Base.RefValue) = Ref(_copy_tangent(dx[]))
@inline _copy_tangent(dx) = deepcopy(dx)

@inline function _write_tangent!(dst::AbstractArray, src::AbstractArray)
    copyto!(dst, src)
    return dst
end
@inline function _write_tangent!(dst::AbstractArray, src::Number)
    fill!(dst, src)
    return dst
end
@inline function _write_tangent!(dst::AbstractArray, ::Nothing)
    fill!(dst, zero(eltype(dst)))
    return dst
end
@inline function _write_tangent!(dst::Base.RefValue, src::Base.RefValue)
    dst[] = _copy_tangent(src[])
    return dst
end
@inline function _write_tangent!(dst::Base.RefValue, src)
    dst[] = _copy_tangent(src)
    return dst
end
@inline function _write_tangent!(dst::Tuple, src::Tuple)
    map(_write_tangent!, dst, src)
    return dst
end
@inline function _write_tangent!(dst::NamedTuple, src::NamedTuple)
    map(_write_tangent!, dst, src)
    return dst
end
@inline _write_tangent!(dst, src) = src

#=============================================================================
 3. One-Arg Pullback: f(x, contexts...)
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
    x_act = IRDiff.classify_type(Core.Typeof(x))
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
    y, rgrads, shadows = IRDiff.execute_ad!(prep.adprep, ty[1], f, x, ctx_vals...)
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
    y, rgrads, shadows = IRDiff.execute_ad!(prep.adprep, ty[1], f, x, ctx_vals...)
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

#=============================================================================
 4. Two-Arg Pullback: f!(y, x, contexts...)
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
    x_act = IRDiff.classify_type(Core.Typeof(x))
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
    IRDiff.zero_shadow!(adprep.shadows)
    IRDiff._call_ad(plan.fwds_mc, adprep.tape, f!, y, x, ctx_vals..., adprep.shadows...)
    if plan.has_overwrites
        _write_tangent!(y_buf, y)
    end
    _write_tangent!(adprep.shadows[2], dy)
    rgrads = IRDiff._call_ad(
        plan.rev_mc, adprep.tape, IRDiff._fit_dret(plan.rev_mc, nothing),
        f!, y, x, ctx_vals..., adprep.shadows...)
    if plan.has_overwrites
        _write_tangent!(y, y_buf)
    end
    return rgrads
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
    rgrads = _run_twoarg_single!(prep.adprep, prep.y_buf, ty[1], f!, y, x, ctx_vals)
    dx = IRDiff._extract_arg_grad(rgrads[3], prep.adprep.shadows[3], x)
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
        IRDiff.zero_shadow!(adprep.shadows)
        IRDiff._call_ad(plan.fwds_mc, adprep.tape, f!, y, x, ctx_vals..., adprep.shadows...)
        ptrs = IRDiff.checkpoint_ptrs(adprep.tape)
        tx = ntuple(Val(B)) do b
            b > 1 && IRDiff.restore_ptrs!(adprep.tape, ptrs)
            IRDiff.zero_shadow!(adprep.shadows)
            _write_tangent!(adprep.shadows[2], ty[b])
            rgrads = IRDiff._call_ad(
                plan.rev_mc, adprep.tape, IRDiff._fit_dret(plan.rev_mc, nothing),
                f!, y, x, ctx_vals..., adprep.shadows...)
            IRDiff._extract_arg_grad(rgrads[3], adprep.shadows[3], x)
        end
        return (y, tx)
    else
        y_init = _copy_tangent(y)
        tx = ntuple(Val(B)) do b
            b > 1 && _write_tangent!(y, y_init)
            rgrads = _run_twoarg_single!(adprep, prep.y_buf, ty[b], f!, y, x, ctx_vals)
            IRDiff._extract_arg_grad(rgrads[3], adprep.shadows[3], x)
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
    rgrads = _run_twoarg_single!(prep.adprep, prep.y_buf, ty[1], f!, y, x, ctx_vals)
    IRDiff._store_grad!(tx[1], rgrads[3], prep.adprep.shadows[3])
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
        IRDiff.zero_shadow!(adprep.shadows)
        IRDiff._call_ad(plan.fwds_mc, adprep.tape, f!, y, x, ctx_vals..., adprep.shadows...)
        ptrs = IRDiff.checkpoint_ptrs(adprep.tape)
        ntuple(Val(B)) do b
            b > 1 && IRDiff.restore_ptrs!(adprep.tape, ptrs)
            IRDiff.zero_shadow!(adprep.shadows)
            _write_tangent!(adprep.shadows[2], ty[b])
            rgrads = IRDiff._call_ad(
                plan.rev_mc, adprep.tape, IRDiff._fit_dret(plan.rev_mc, nothing),
                f!, y, x, ctx_vals..., adprep.shadows...)
            IRDiff._store_grad!(tx[b], rgrads[3], adprep.shadows[3])
        end
        return (y, tx)
    else
        y_init = _copy_tangent(y)
        ntuple(Val(B)) do b
            b > 1 && _write_tangent!(y, y_init)
            rgrads = _run_twoarg_single!(adprep, prep.y_buf, ty[b], f!, y, x, ctx_vals)
            IRDiff._store_grad!(tx[b], rgrads[3], adprep.shadows[3])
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

#=============================================================================
 4b. Reverse-Mode Derivative: f(x, contexts...) -> y (B1/B2: MAIN-4, MAIN-8, MAIN-9, MAIN-11)
=============================================================================#

# DI's generic derivative preparation routes a reverse-only backend through its
# `PushforwardSlow` fallback, which executes the primal once during preparation (to build
# the output seed from the runtime value) and again during execution (MAIN-11: side-effect
# counter 2), and builds seeds whose type follows the runtime primal value rather than the
# compiled plan (MAIN-4/8/9: `TypeError`/`MethodError` internals on union or inactive
# returns). This preparation compiles the plan without executing the primal, and execution
# runs a single `execute_ad!` sweep whose seed is resolved from the runtime output inside
# IRDiff (counter 1, robust to union returns).
struct IRDiffReverseDerivativePrep{SIG,P<:IRDiff.ADPrep} <: DI.DerivativePrep{SIG}
    _sig::Val{SIG}
    adprep::P
end

function DI.prepare_derivative_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    # B2/Q5: `derivative` is the scalar-input API (DI's generic fallback seeds the input
    # with `oneunit(x)`, which calls `one(x)`). Reject inputs for which that seed is
    # undefined explicitly, instead of the internal `MethodError: one(::Vector)` of the
    # generic fallback.
    if !hasmethod(one, Tuple{Core.Typeof(x)})
        throw(ArgumentError(
            "IRDiff reverse mode: `derivative` requires a scalar input (one(x) must \\
            be defined), got x::$(Core.Typeof(x)). Use `gradient`/`jacobian` for array inputs."))
    end
    _sig = DI.signature(f, backend, x, contexts...; strict)
    ctx_vals = _unwrap_contexts(contexts...)
    ctx_acts = _context_activities(contexts...)
    x_act = IRDiff.classify_type(Core.Typeof(x))
    acts = (IRDiff.ACT_CONST, x_act, ctx_acts...)
    cfg = IRDiff.IRDiffConfig(backend)
    adprep = IRDiff.prepare_ad(f, x, ctx_vals...; activities = acts, config = cfg)
    # Array-valued outputs: the single-sweep reverse derivative is only defined for
    # scalar outputs. Delegate to DI's generic fallback (PushforwardSlow -> one pullback
    # per output basis element), which is exactly the pre-existing behaviour for
    # array-valued outputs (DIT derivative scenarios). Tuple/struct/Union outputs keep
    # the explicit-ArgumentError path below (breaker-approved over main's internal
    # MethodError/TypeError).
    R = typeof(adprep.plan.fwds_mc.oc).parameters[2]
    if R isa Type && R <: AbstractArray
        pf_prep = DI.prepare_pushforward_nokwarg(
            strict, f, backend, x, (oneunit(x),), contexts...)
        return DI.PushforwardDerivativePrep(_sig, pf_prep)
    end
    return IRDiffReverseDerivativePrep(_sig, adprep)
end

# B2/Q5: same explicit scalar-input rejection for the forward backend. For scalar inputs
# this replicates DI's generic one-argument `prepare_derivative_nokwarg` verbatim
# (PushforwardDerivativePrep over the native fast pushforward), so the forward behaviour
# is unchanged; only the internal `MethodError: one(::Vector)` becomes an explicit
# ArgumentError.
function DI.prepare_derivative_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiffForward,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    if !hasmethod(one, Tuple{Core.Typeof(x)})
        throw(ArgumentError(
            "IRDiff forward mode: `derivative` requires a scalar input (one(x) must \\
            be defined), got x::$(Core.Typeof(x)). Use `gradient`/`jacobian` for array inputs."))
    end
    _sig = DI.signature(f, backend, x, contexts...; strict)
    pf_prep = DI.prepare_pushforward_nokwarg(
        strict, f, backend, x, (oneunit(x),), contexts...)
    return DI.PushforwardDerivativePrep(_sig, pf_prep)
end

# Ambiguity resolution (Aqua "method ambiguities"): the two `prepare_derivative_nokwarg`
# overrides above intersect DI's mutating variant
# `prepare_derivative_nokwarg(strict, f!, y, backend::AbstractADType, x, contexts...)`
# (a call whose `y` slot holds one of our backends and whose `x` slot is a Context).
# Such a call is nonsensical (a backend as the output storage); these intersection
# methods delegate to DI's generic mutating preparation via `invoke`, preserving the
# pre-existing behavior exactly.
function DI.prepare_derivative_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiff,
        b::ADTypes.AbstractADType,
        x::DI.Context,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return invoke(
        DI.prepare_derivative_nokwarg,
        Tuple{Val,F,Any,ADTypes.AbstractADType,Any,Vararg{DI.Context,C}},
        strict, f, backend, b, x, contexts...)
end
function DI.prepare_derivative_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiffForward,
        b::ADTypes.AbstractADType,
        x::DI.Context,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return invoke(
        DI.prepare_derivative_nokwarg,
        Tuple{Val,F,Any,ADTypes.AbstractADType,Any,Vararg{DI.Context,C}},
        strict, f, backend, b, x, contexts...)
end

# The derivative result, mirroring the forward mode's output-tangent convention
# (`_output_tangent`): a scalar output gives its zero or the input gradient, while `nothing`
# is preserved. Every other output is rejected explicitly: this single-sweep reverse
# derivative is only defined for scalar outputs. Type activity cannot make that decision:
# even a constant Tuple{Float64} has an active element type.
@inline function _reverse_derivative_result(y, a, x, adprep)
    if y isa Number
        return a === nothing ? zero(y) : a
    end
    y === nothing && return nothing
    throw(ArgumentError(
        "IRDiff reverse mode: `derivative` requires a scalar output, got \\
        y::$(typeof(y)). Use `jacobian` for a non-scalar output or define a rule for it."))
end

@inline function DI.value_and_derivative(
        f::F,
        prep::IRDiffReverseDerivativePrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    ctx_vals = _unwrap_contexts(contexts...)
    y, rgrads, shadows = IRDiff.execute_ad!(prep.adprep, nothing, f, x, ctx_vals...)
    a = IRDiff._extract_arg_grad(rgrads[2], shadows[2], x)
    return (y, _reverse_derivative_result(y, a, x, prep.adprep))
end

@inline function DI.value_and_derivative!(
        f::F,
        der,
        prep::IRDiffReverseDerivativePrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    y, d = DI.value_and_derivative(f, prep, backend, x, contexts...)
    _write_tangent!(der, d)
    return (y, der)
end

@inline function DI.derivative(
        f::F,
        prep::IRDiffReverseDerivativePrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_derivative(f, prep, backend, x, contexts...)[2]
end

@inline function DI.derivative!(
        f::F,
        der,
        prep::IRDiffReverseDerivativePrep,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_derivative!(f, der, prep, backend, x, contexts...)[2]
end

#=============================================================================
 5. Direct Gradient Fast-Path: f(x, contexts...) -> Real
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
    x_act = IRDiff.classify_type(Core.Typeof(x))
    acts = (IRDiff.ACT_CONST, x_act, ctx_acts...)
    cfg = IRDiff.IRDiffConfig(backend)
    adprep = IRDiff.prepare_ad(f, x, ctx_vals...; activities = acts, config = cfg)
    return IRDiffGradientPrep(_sig, adprep)
end

# A captured preparation is constant, but execute_ad! writes active values
# into its shadows and tape. Tie the workspace to the differentiated input
# and reuse its tangent when the caller already supplied one (e.g. HVP).
@inline _gradient_workspace(p, x) = p
@inline function IRDiff.jvp(::typeof(_gradient_workspace), xs::Tuple, ds::Tuple)
    p = xs[1]
    return (p, ds[1] === nothing ? IRDiff.zero_tangent(p) : ds[1])
end
@inline function IRDiff.jvp_batch(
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

#=============================================================================
 5. Forward Mode: f(x, contexts...) and f!(y, x, contexts...)
=============================================================================#

DI.check_available(::IRDiff.AutoIRDiffForward) = true
DI.inplace_support(::IRDiff.AutoIRDiffForward) = DI.InPlaceSupported()
DI.pushforward_performance(::IRDiff.AutoIRDiffForward) = DI.PushforwardFast()

const _DEFAULT_CHUNKSIZE = IRDiff._AUTO_FORWARD_LIMIT

function DI.pick_batchsize(backend::IRDiff.AutoIRDiffForward, N::Integer)
    n = Int(N)
    B = if backend.chunksize === nothing
        DI.reasonable_batchsize(n, _DEFAULT_CHUNKSIZE)
    else
        n == 0 ? 1 : max(1, min(Int(backend.chunksize), n))
    end
    return DI.BatchSizeSettings(B, n)
end

function DI.threshold_batchsize(backend::IRDiff.AutoIRDiffForward, B::Integer)
    backend.chunksize === nothing && return backend
    return IRDiff.AutoIRDiffForward(
        backend.chainrules_fallback, max(1, min(Int(backend.chunksize), Int(B))),
        backend.enzyme_rules, backend.chainrules_warn)
end

# DI's generic gradient uses a pullback with one pushforward per coordinate.
# Reuse B dense basis vectors across batches, keeping scratch space linear in n.
struct IRDiffForwardGradientPrep{SIG,P,S<:Tuple} <: DI.GradientPrep{SIG}
    _sig::Val{SIG}
    pushforward_prep::P
    seeds::S
    # Offset of the batch whose seeds are set, or -1: a call that threw leaves them set. No `try`/`finally`, which
    # IRDiff cannot differentiate (forward over forward)
    pending::Base.RefValue{Int}
end

function DI.prepare_gradient_nokwarg(strict::Val, f::F, backend::IRDiff.AutoIRDiffForward,
        x::Array{T}, contexts::Vararg{DI.Context,C}) where {F,T<:Union{Float32,Float64},C}
    sig = DI.signature(f, backend, x, contexts...; strict)
    settings = DI.pick_batchsize(backend, length(x))
    if backend.chunksize === nothing
        return _auto_gradient_prep(strict, sig, settings, f, backend, x, contexts)
    end
    return _gradient_prep(strict, sig, settings, f, backend, x, contexts)
end

# Only retry a failed preparation. No evaluations or seed writes are replayed.
function _auto_gradient_prep(strict, sig, settings, f::F, backend, x, contexts) where {F}
    remaining = nothing
    while true
        try
            return _gradient_prep(strict, sig, settings, f, backend, x, contexts)
        catch err
            err isa IRDiff.EnzymeWidthError || rethrow()
            n = length(x)
            if remaining === nothing
                remaining = filter(w -> w <= n, err.available)
                sort!(remaining; by = w -> (cld(n, w), w))
            else
                intersect!(remaining, err.available)
            end
            isempty(remaining) && throw(ArgumentError(
                "No common automatic batch width for this gradient. " *
                sprint(showerror, err)))
            settings = DI.BatchSizeSettings(popfirst!(remaining), n)
        end
    end
end

function _gradient_prep(strict, sig, settings, f::F, backend, x, contexts) where {F}
    seeds = _gradient_seeds(settings, x)
    p = DI.prepare_pushforward_nokwarg(strict, f, backend, x, seeds, contexts...)
    return IRDiffForwardGradientPrep(sig, p, seeds, Ref(-1))
end

function _gradient_seeds(::DI.BatchSizeSettings{B}, x) where {B}
    ntuple(_ -> zeros(eltype(x), size(x)), Val(B))
end

function _set_seeds!(seeds::NTuple{B}, offset::Int, v) where {B}
    for i in 1:min(B, length(first(seeds)) - offset)
        seeds[i][offset + i] = v
    end
    return nothing
end

function _gradient_batch(f::F, p, backend, x, seeds::NTuple{B}, offset, ctx,
        pending::Base.RefValue{Int}) where {F,B}
    _set_seeds!(seeds, offset, one(eltype(x)))
    pending[] = offset
    r = DI.value_and_pushforward(f, p, backend, x, seeds, ctx...)
    _set_seeds!(seeds, offset, zero(eltype(x)))
    pending[] = -1
    return r
end

function _forward_gradient(
        f::F, dest, prep::IRDiffForwardGradientPrep,
        backend, x, ctx, ::Val{need_value} = Val(true)) where {F,need_value}
    DI.check_prep(f, prep, backend, x, ctx...)
    seeds = prep.seeds
    axes(first(seeds)) == axes(x) || throw(DimensionMismatch("input size changed"))
    # Seeds left by a call that threw
    if prep.pending[] >= 0
        _set_seeds!(seeds, prep.pending[], zero(eltype(x)))
        prep.pending[] = -1
    end
    dest === nothing || axes(dest) == axes(x) || throw(DimensionMismatch("gradient size"))
    if isempty(x)
        y = f(x, _unwrap_contexts(ctx...)...)
        return y, dest === nothing ? similar(x, typeof(y)) : dest
    end
    # Later batches still need the original point.
    if dest !== nothing && Base.mightalias(dest, x)
        x = copy(x)
    end
    p = prep.pushforward_prep
    B = length(seeds)
    tangent = _tangent_prep(p)
    y, dy = _gradient_batch(
        f, need_value ? p : tangent, backend, x, seeds, 0, ctx, prep.pending)
    grad = dest === nothing ? similar(x, typeof(first(dy))) : dest
    for i in 1:min(B, length(x))
        grad[i] = dy[i]
    end
    for offset in B:B:(length(x) - 1)
        _, batch = _gradient_batch(f, tangent, backend, x, seeds, offset, ctx, prep.pending)
        for i in 1:min(B, length(x) - offset)
            grad[offset + i] = batch[i]
        end
    end
    return y, grad
end

function DI.value_and_gradient(f::F, prep::IRDiffForwardGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, nothing, prep, backend, x, ctx)
end
function DI.value_and_gradient!(f::F, grad, prep::IRDiffForwardGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, grad, prep, backend, x, ctx)
end
function DI.gradient(f::F, prep::IRDiffForwardGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, nothing, prep, backend, x, ctx, Val(false))[2]
end
function DI.gradient!(f::F, grad, prep::IRDiffForwardGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, ctx::Vararg{DI.Context,C}) where {F,C}
    return _forward_gradient(f, grad, prep, backend, x, ctx, Val(false))[2]
end

# Contexts which `f` may write into come with a tangent buffer, the others have no tangent
@inline _forward_context(c::DI.Context) = IRDiff.EnzymeCore.Const(DI.unwrap(c))
@inline _forward_context(c::Union{DI.Cache,DI.ConstantOrCache}) = DI.unwrap(c)

# `f` may return one of its caches: the result must survive the next evaluation
@inline _detach(dy, ::Tuple{Vararg{Nothing}}) = dy
@inline _detach(dy, buffers::Tuple) = _copy_tangent(dy)
@inline _detach_batch(ty::NTuple{B}, ::Tuple{Vararg{Nothing}}) where {B} = ty
@inline _detach_batch(ty::NTuple{B}, buffers::Tuple) where {B} = map(_copy_tangent, ty)

struct IRDiffOneArgPushforwardPrep{SIG,W,P<:IRDiff.ForwardADPrep} <: DI.PushforwardPrep{SIG}
    _sig::Val{SIG}
    fwdprep::P
end
function IRDiffOneArgPushforwardPrep(
        _sig::Val{SIG}, ::Val{W}, fwdprep::P) where {SIG,W,P<:IRDiff.ForwardADPrep}
    return IRDiffOneArgPushforwardPrep{SIG,W,P}(_sig, fwdprep)
end

function DI.prepare_pushforward_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    _sig = DI.signature(f, backend, x, tx, contexts...; strict)
    W = B == 0 ? 1 : B
    fwdprep = IRDiff.prepare_pushforward(
        f, x, map(_forward_context, contexts)...; backend = backend, width = W)
    return IRDiffOneArgPushforwardPrep(_sig, Val(W), fwdprep)
end

@inline function _tangent_prep(p::IRDiffOneArgPushforwardPrep{SIG,W}) where {SIG,W}
    return IRDiffOneArgPushforwardPrep(p._sig, Val(W), IRDiff._tangent_prep(p.fwdprep))
end

@inline function _pushforward_step(
        prep::IRDiffOneArgPushforwardPrep, f::F, x, dx, ctx::Tuple) where {F}
    y, dy = IRDiff.value_and_pushforward(prep.fwdprep, f, x, dx, ctx...)
    return (y, _detach(dy, prep.fwdprep.context_tangents))
end

function DI.value_and_pushforward(
        f::F,
        prep::IRDiffOneArgPushforwardPrep{SIG,W},
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    B == 0 && return (f(x, _unwrap_contexts(contexts...)...), ())
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        y, dy = IRDiff.value_and_pushforward(prep.fwdprep, f, x, tx[1], ctx...)
        return (y, (_detach(dy, prep.fwdprep.context_tangents),))
    elseif B == W
        y, ty = IRDiff.value_and_pushforward_batch(prep.fwdprep, f, x, tx, ctx...)
        return (y, _detach_batch(ty, prep.fwdprep.context_tangents))
    elseif W == 1
        results = map(dx -> _pushforward_step(prep, f, x, dx, ctx), tx)
        return (first(results)[1], map(last, results))
    else
        fwdprep = IRDiff.prepare_pushforward(
            f, x, ctx...; backend = backend, width = B)
        if B == 1
            y, dy = IRDiff.value_and_pushforward(fwdprep, f, x, tx[1], ctx...)
            return (y, (_detach(dy, fwdprep.context_tangents),))
        else
            y, ty = IRDiff.value_and_pushforward_batch(fwdprep, f, x, tx, ctx...)
            return (y, _detach_batch(ty, fwdprep.context_tangents))
        end
    end
end

function DI.value_and_pushforward!(
        f::F,
        ty::NTuple{B},
        prep::IRDiffOneArgPushforwardPrep{SIG,W},
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    B == 0 && return (f(x, _unwrap_contexts(contexts...)...), ty)
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        y = IRDiff.value_and_pushforward!(prep.fwdprep, ty[1], f, x, tx[1], ctx...)[1]
        return (y, ty)
    elseif B == W
        y, _ = IRDiff.value_and_pushforward_batch!(prep.fwdprep, ty, f, x, tx, ctx...)
        return (y, ty)
    elseif W == 1
        ys = map(
            (dy, dx) -> IRDiff.value_and_pushforward!(prep.fwdprep, dy, f, x, dx, ctx...)[1],
            ty, tx)
        return (first(ys), ty)
    else
        fwdprep = IRDiff.prepare_pushforward(
            f, x, ctx...; backend = backend, width = B)
        if B == 1
            y = IRDiff.value_and_pushforward!(fwdprep, ty[1], f, x, tx[1], ctx...)[1]
            return (y, ty)
        else
            y, _ = IRDiff.value_and_pushforward_batch!(fwdprep, ty, f, x, tx, ctx...)
            return (y, ty)
        end
    end
end

function DI.pushforward(
        f::F,
        prep::IRDiffOneArgPushforwardPrep,
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward(f, _tangent_prep(prep), backend, x, tx, contexts...)[2]
end

function DI.pushforward!(
        f::F,
        ty::NTuple,
        prep::IRDiffOneArgPushforwardPrep,
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward!(
        f, ty, _tangent_prep(prep), backend, x, tx, contexts...)[2]
end

struct IRDiffTwoArgPushforwardPrep{SIG,W,P<:IRDiff.ForwardADPrep} <: DI.PushforwardPrep{SIG}
    _sig::Val{SIG}
    fwdprep::P
end
function IRDiffTwoArgPushforwardPrep(
        _sig::Val{SIG}, ::Val{W}, fwdprep::P) where {SIG,W,P<:IRDiff.ForwardADPrep}
    return IRDiffTwoArgPushforwardPrep{SIG,W,P}(_sig, fwdprep)
end

function DI.prepare_pushforward_nokwarg(
        strict::Val,
        f!::F,
        y,
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,B,C}
    _sig = DI.signature(f!, y, backend, x, tx, contexts...; strict)
    W = B == 0 ? 1 : B
    fwdprep = IRDiff.prepare_pushforward_inplace(
        f!, y, x, map(_forward_context, contexts)...; backend = backend, width = W)
    return IRDiffTwoArgPushforwardPrep(_sig, Val(W), fwdprep)
end

function DI.value_and_pushforward(
        f!::F,
        y,
        prep::IRDiffTwoArgPushforwardPrep{SIG,W},
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    if B == 0
        f!(y, x, _unwrap_contexts(contexts...)...)
        return (y, ())
    end
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        _, dy = IRDiff.value_and_pushforward(prep.fwdprep, f!, y, x, tx[1], ctx...)
        return (y, (dy,))
    elseif B == W
        _, ty = IRDiff.value_and_pushforward_batch(prep.fwdprep, f!, y, x, tx, ctx...)
        return (y, ty)
    elseif W == 1
        ty = map(
            dx -> IRDiff.value_and_pushforward(prep.fwdprep, f!, y, x, dx, ctx...)[2], tx)
        return (y, ty)
    else
        fwdprep = IRDiff.prepare_pushforward_inplace(
            f!, y, x, ctx...; backend = backend, width = B)
        if B == 1
            _, dy = IRDiff.value_and_pushforward(fwdprep, f!, y, x, tx[1], ctx...)
            return (y, (dy,))
        else
            _, ty = IRDiff.value_and_pushforward_batch(fwdprep, f!, y, x, tx, ctx...)
            return (y, ty)
        end
    end
end

function DI.value_and_pushforward!(
        f!::F,
        y,
        ty::NTuple{B},
        prep::IRDiffTwoArgPushforwardPrep{SIG,W},
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context,C}
) where {F,SIG,W,B,C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    if B == 0
        f!(y, x, _unwrap_contexts(contexts...)...)
        return (y, ty)
    end
    ctx = map(_forward_context, contexts)
    if W == 1 && B == 1
        IRDiff.value_and_pushforward!(prep.fwdprep, ty[1], f!, y, x, tx[1], ctx...)
        return (y, ty)
    elseif B == W
        IRDiff.value_and_pushforward_batch!(prep.fwdprep, ty, f!, y, x, tx, ctx...)
        return (y, ty)
    elseif W == 1
        foreach(
            (dy, dx) -> IRDiff.value_and_pushforward!(
                prep.fwdprep, dy, f!, y, x, dx, ctx...),
            ty, tx)
        return (y, ty)
    else
        fwdprep = IRDiff.prepare_pushforward_inplace(
            f!, y, x, ctx...; backend = backend, width = B)
        if B == 1
            IRDiff.value_and_pushforward!(fwdprep, ty[1], f!, y, x, tx[1], ctx...)
            return (y, ty)
        else
            IRDiff.value_and_pushforward_batch!(fwdprep, ty, f!, y, x, tx, ctx...)
            return (y, ty)
        end
    end
end

function DI.pushforward(
        f!::F,
        y,
        prep::IRDiffTwoArgPushforwardPrep,
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward(f!, y, prep, backend, x, tx, contexts...)[2]
end

function DI.pushforward!(
        f!::F,
        y,
        ty::NTuple,
        prep::IRDiffTwoArgPushforwardPrep,
        backend::IRDiff.AutoIRDiffForward,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    return DI.value_and_pushforward!(f!, y, ty, prep, backend, x, tx, contexts...)[2]
end

#=============================================================================
 6. Second Order
=============================================================================#

DI.inner_preparation_behavior(::IRDiff.AutoIRDiffForward) = DI.PrepareInnerSimple()

# Preparing the inner backend is not differentiated, but its buffers get a tangent
for op in (:pushforward, :pullback, :derivative, :gradient, :jacobian)
    prepare = Symbol(:prepare_, op, :_nokwarg)
    @eval function IRDiff.jvp(
            ::typeof(DI.$prepare), xs::Tuple{Val,Any,Vararg{Any}}, dxs::Tuple)
        prep = DI.$prepare(xs...)
        return (prep, IRDiff.zero_tangent(prep))
    end
    @eval function IRDiff.jvp_batch(
            ::Val{B}, ::typeof(DI.$prepare), xs::Tuple{Val,Any,Vararg{Any}}, dxs::Tuple) where {B}
        prep = DI.$prepare(xs...)
        return (prep, IRDiff.zero_tangent_batch(Val(B), prep))
    end
end

# The vectors of the standard basis are constant. On a GPU, they are filled by scalar indexing, inside a `try`.
for f in (:basis, :multibasis)
    @eval function IRDiff.jvp(
            ::typeof(DI.$f), xs::Tuple{IRDiff.AbstractGPUArray,Any}, dxs::Tuple)
        b = DI.$f(xs...)
        return (b, IRDiff.zero_tangent(b))
    end
    @eval function IRDiff.jvp_batch(::Val{B}, ::typeof(DI.$f),
            xs::Tuple{IRDiff.AbstractGPUArray,Any}, dxs::Tuple) where {B}
        b = DI.$f(xs...)
        return (b, IRDiff.zero_tangent_batch(Val(B), b))
    end
end

#=============================================================================
 7. Trimmed binaries
=============================================================================#

IRDiff._static_tangent(p::IRDiffGradientPrep) = IRDiff.static_prep(p)

# DI stores the type of the inner gradient preparation in the signature
# of the outer pushforward. Preserve strict checking after converting it.
function _static_signature(sig::Val{S}, before, after) where {S}
    S === Nothing && return sig
    typeof(before) === typeof(after) && return sig
    args = Any[S.parameters...]
    ctx = Any[last(args).parameters...]
    for i in eachindex(ctx)
        if typeof(before[i]) !== typeof(after[i])
            T = IRDiff._context_type(after[i])
            ctx[i] = IRDiff.ConstructionBase.constructorof(ctx[i]){T}
        end
    end
    args[end] = Tuple{ctx...}
    return Val(Tuple{args...})
end

# A scalar second derivative is a pushforward of a prepared first derivative.
# DI's generic shuffled_derivative prepares the inner derivative during execution.
struct StaticSecondDerivativePrep{SIG,P,Q} <: DI.SecondDerivativePrep{SIG}
    _sig::Val{SIG}
    inner::P
    outer::Q
end
IRDiff.static_prep(p::StaticSecondDerivativePrep) = p
_scalar_gradient(x, p, f, ctx...) = IRDiff.value_and_gradient(p, f, x, ctx...)[2]
function IRDiff.static_prep(::typeof(DI.prepare_second_derivative), f::F,
        backend::IRDiff.AutoIRDiff, x::Real, contexts::Vararg{DI.Constant,N};
        strict = Val(true)) where {F,N}
    sig = DI.signature(f, backend, x, contexts...; strict)
    p = IRDiff.static_prep(DI.prepare_gradient(f, backend, x, contexts...; strict)).adprep
    ctx = map(_forward_context, contexts)
    q = IRDiff.static_prep(IRDiff.prepare_pushforward(_scalar_gradient, x, p,
        IRDiff.EnzymeCore.Const(f), ctx...; backend = DI.outer(backend)))
    return StaticSecondDerivativePrep(sig, p, q)
end
function _scalar_derivatives(f::F, p::StaticSecondDerivativePrep, backend, x,
        contexts...) where {F}
    DI.check_prep(f, p, backend, x, contexts...)
    return IRDiff.value_and_pushforward(p.outer, _scalar_gradient, x, oneunit(x),
        p.inner, IRDiff.EnzymeCore.Const(f), map(_forward_context, contexts)...)
end
function DI.second_derivative(
        f::F, p::StaticSecondDerivativePrep, backend::IRDiff.AutoIRDiff,
        x::Real, contexts::Vararg{DI.Constant,N}) where {F,N}
    return last(_scalar_derivatives(f, p, backend, x, contexts...))
end
function DI.value_derivative_and_second_derivative(f::F, p::StaticSecondDerivativePrep,
        backend::IRDiff.AutoIRDiff, x::Real, contexts::Vararg{DI.Constant,N}) where {F,N}
    d, dd = _scalar_derivatives(f, p, backend, x, contexts...)
    return (f(x, _unwrap_contexts(contexts...)...), d, dd)
end

# The preparations of IRDiff are fields of those of DifferentiationInterface, at any depth
IRDiff.static_prep(prep::DI.Prep) = _static_fields(prep)
function IRDiff.static_prep(prep::IRDiffOneArgPushforwardPrep{SIG,W}) where {SIG,W}
    q = IRDiff.static_prep(prep.fwdprep)
    sig = _static_signature(prep._sig, prep.fwdprep.context_tangents, q.context_tangents)
    return IRDiffOneArgPushforwardPrep(sig, Val(W), q)
end
function IRDiff.static_prep(prep::IRDiffTwoArgPushforwardPrep{SIG,W}) where {SIG,W}
    q = IRDiff.static_prep(prep.fwdprep)
    sig = _static_signature(prep._sig, prep.fwdprep.context_tangents, q.context_tangents)
    return IRDiffTwoArgPushforwardPrep(sig, Val(W), q)
end

_static_field(x) = x
_static_field(x::Union{IRDiff.ADPrep,IRDiff.ForwardADPrep,DI.Prep}) = IRDiff.static_prep(x)
_static_field(x::Tuple) = map(_static_field, x)
function _static_fields(prep::T) where {T}
    fields = ntuple(i -> _static_field(getfield(prep, i)), fieldcount(T))
    return IRDiff.ConstructionBase.constructorof(T)(fields...)
end

#=============================================================================
 Precompilation: gradients and second derivatives (forward over reverse) through DifferentiationInterface
=============================================================================#

@setup_workload begin
    x = [0.5, 1.5, 2.5]
    W = IRDiff._Workload
    @compile_workload begin
        backend = IRDiff.AutoIRDiff()
        DI.derivative(W.scalar, backend, 0.5)
        for f in (W.broadcast, W.loop)
            DI.gradient(f, backend, x)
            DI.hessian(f, backend, x)
        end
    end
    IRDiff.clear_plan_cache!()
end

end # module IRDiffDifferentiationInterfaceExt
