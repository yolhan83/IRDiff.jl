#=============================================================================
 Reverse-Mode Derivative: f(x, contexts...) -> y
=============================================================================#

# DI's generic derivative preparation routes a reverse-only backend through its
# `PushforwardSlow` fallback, which executes the primal once during preparation (to build
# the output seed from the runtime value) and again during execution, and builds seeds whose type follows the runtime primal value rather than the
# compiled plan (internal errors on union or inactive
# returns). This preparation compiles the plan without executing the primal, and execution
# runs a single reverse sweep whose seed is resolved from the runtime output inside
# IRDiff.
struct IRDiffReverseDerivativePrep{SIG,P<:IRDiff.ADPrep} <: DI.DerivativePrep{SIG}
    _sig::Val{SIG}
    adprep::P
end

@inline function DI.prepare_derivative_nokwarg(
        strict::Val,
        f::F,
        backend::IRDiff.AutoIRDiff,
        x,
        contexts::Vararg{DI.Context,C}
) where {F,C}
    # `derivative` is the scalar-input API (DI's generic fallback seeds the input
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
    x_act = IRDiff._input_activity(x)
    acts = (IRDiff.ACT_CONST, x_act, ctx_acts...)
    cfg = IRDiff.IRDiffConfig(backend)
    adprep = IRDiff._prepare_reverse(f, (x, ctx_vals...), acts, cfg)
    # Array-valued outputs: the single-sweep reverse derivative is only defined for
    # scalar outputs. Delegate to DI's generic fallback (PushforwardSlow -> one pullback
    # per output basis element). Tuple/struct/Union outputs keep
    # the explicit `ArgumentError` below.
    R = typeof(adprep.plan.fwds_mc.oc).parameters[2]
    if R isa Type && R <: AbstractArray
        pf_prep = DI.prepare_pushforward_nokwarg(
            strict, f, backend, x, (oneunit(x),), contexts...)
        return DI.PushforwardDerivativePrep(_sig, pf_prep)
    end
    return IRDiffReverseDerivativePrep(_sig, adprep)
end

# The same explicit scalar-input rejection for the forward backend. For scalar inputs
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
@inline function DI.prepare_derivative_nokwarg(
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
    ad = prep.adprep
    y, rgrads, shadows = IRDiff._execute_prepared!(
        ad.plan.fwds_mc, ad, nothing, f, x, ctx_vals...)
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
