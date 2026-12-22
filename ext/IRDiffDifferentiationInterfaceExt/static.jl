#=============================================================================
 Trimmed binaries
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
