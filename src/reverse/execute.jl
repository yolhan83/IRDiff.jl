#=============================================================================
 Hot-Path Execution (Zero-Allocation, Strictly Type-Stable)
=============================================================================#

@inline _default_dret(::Nothing) = nothing
@inline _default_dret(y::Real) = is_inactive_type(typeof(y)) ? nothing : one(y)
@inline _default_dret(y::Complex{<:AbstractFloat}) = one(y)
@inline _default_dret(y) = nothing

@noinline _throw_no_default_dret(::Type{T}) where {T} = throw(ArgumentError(
    "IRDiff reverse mode: no default output cotangent seed is defined for a primal result of type $T. " *
    "Reverse-mode `derivative`/`gradient` seed the output cotangent with one for scalar (Number) results " *
    "only. For a non-scalar active result, provide an explicit output cotangent (e.g. via `pullback`/" *
    "`value_and_pullback` or `jacobian`) or define a rule for this function."))

@inline function _resolve_dret(plan::AbstractReverseADPlan, y, dret)
    plan.ret_activity == ACT_MIXED && return mixed_cotangent(y, dret)
    if dret === nothing
        d = _default_dret(y)
        # B1: an active non-scalar result has no default seed. Fail with an explicit, documented
        # ArgumentError instead of a silent zero seed (`_zero_bits`) or an internal TypeError
        # inside the reverse opaque closure. Inactive (CONST) results and Number results keep
        # the pre-existing behaviour (nothing seed / one seed).
        if d === nothing && plan.ret_activity != ACT_CONST && !(y isa Number)
            _throw_no_default_dret(typeof(y))
        end
        return d
    end
    return _structural(dret)
end

@inline _call_ad(mc::MistyClosure, args::Vararg{Any,N}) where {N} = mc.oc(args...)

# Cotangent of the result that the reverse pass `oc` takes: `nothing` when the result is constant, and zero when there
# is none for a result made of numbers
@inline _fit_dret(mc::MistyClosure, dret) = _fit_dret(mc.oc, dret)
@inline _fit_dret(oc::Core.OpaqueClosure{A}, dret) where {A} = _fit_dret(
    fieldtype(A, 2), dret)
@inline _fit_dret(::Type{Nothing}, dret) = nothing
@inline _fit_dret(::Type{D}, dret) where {D} = dret
@inline _fit_dret(::Type{D}, ::Nothing) where {D} = isbitstype(D) ? _zero_bits(D) :
                                                    ((Nothing <: D) ? nothing :
                                                     _throw_dret_mismatch(D))
@inline _fit_dret(::Type{Nothing}, ::Nothing) = nothing
@inline _fit_dret(::Type{BigFloat}, ::Nothing) = zero(BigFloat)

@noinline _throw_dret_mismatch(::Type{D}) where {D} = throw(ArgumentError(
    "IRDiff reverse mode: the reverse pass expects an output cotangent of type $D, but none was " *
    "provided and no default seed exists for that type. Provide an explicit output cotangent " *
    "(e.g. via `pullback`/`value_and_pullback`) or define a rule for this function."))

# Before the forward pass: the shadows of this run, set to zero. They are those of the preparation, unless it was made for a
# value of another size, or that shares its memory otherwise (see `_fits`). Nothing is compiled.
@inline function _start_shadows!(prep::ADPrep, args::Vararg{Any,N}) where {N}
    return _start_shadows!(prep.plan, prep.shadows, args...)
end
@inline function _start_shadows!(
        plan::AbstractReverseADPlan, shadows_in, args::Vararg{Any,N}) where {N}
    shadows = _all_fit(shadows_in, args) ? shadows_in :
              _other_shadows!(plan, shadows_in, args)
    zero_shadow!(shadows)
    return shadows
end
# Generated: `juliac --trim` does not resolve the calls of `Base.tail` of a recursion on a tuple that holds `nothing`
@inline @generated function _all_fit(shadows::NTuple{N,Any}, args::NTuple{N,Any}) where {N}
    fits = [:(_fits(getfield(shadows, $i), getfield(args, $i))) for i in 1:N]
    return foldr((a, b) -> :($a && $b), fits; init = true)
end
_ER.inactive(::typeof(_fits), args...) = nothing

@noinline function _other_shadows!(prep::ADPrep{P,S}, args::Tuple)::S where {P,S}
    return _other_shadows!(prep.plan, prep.shadows, args)
end
@noinline function _other_shadows!(
        plan::AbstractReverseADPlan, shadows::S, args::Tuple)::S where {S}
    return map(_renewed_shadow, shadows, args, plan.activities)
end
function _renewed_shadow(sh::S, x, act::ActivityKind) where {S}
    _fits(sh, x) && return sh
    new = _new_shadow(sh, x, act)
    new isa S || throw(ArgumentError(
        "IRDiff reverse mode: the preparation was made for another argument than this $(typeof(x)). " *
        "Prepare the derivative again."))
    return new
end
_new_shadow(sh, x, act::ActivityKind) = _make_arg_shadow(x, act)
# In place: the next calls with this size do not allocate
function _new_shadow(sh::Vector{T}, x::Vector{T}, act::ActivityKind) where {T}
    return _holds_only_numbers(T) ? resize!(sh, length(x)) : _make_arg_shadow(x, act)
end
# Often the next column of the same matrix, whose shadow need not be allocated again
function _new_shadow(sh::SubArray, x::SubArray, act::ActivityKind)
    p = parent(sh)
    return _fits(p, parent(x)) ? view(p, parentindices(x)...) : _make_arg_shadow(x, act)
end

# A captured preparation is constant, but its buffers receive active values during
# evaluation. Tie the workspace to the call inputs and keep any tangent/shadow
# already supplied by an inner pass (e.g. HVP) tied to them as well for outer passes.
@inline _reverse_buffer(p, x) = p
@inline function forward_rule(::typeof(_reverse_buffer), xs::Tuple, ds::Tuple)
    p = _reverse_buffer(xs[1], xs[2])
    d = ds[1] === nothing ? _reverse_buffer(zero_tangent(p), xs[2]) :
        _reverse_buffer(ds[1], xs[2])
    return (p, d)
end
@inline function forward_rule(
        w::Val, ::typeof(_reverse_buffer), xs::Tuple, ds::Tuple)
    p = _reverse_buffer(xs[1], xs[2])
    d = ds[1] === nothing ? _reverse_buffer(zero_tangent_batch(w, p), xs[2]) :
        _reverse_buffer(ds[1], xs[2])
    return (p, d)
end

# The same in reverse mode. Both primal and shadow stay wrapped with `_reverse_buffer` so outer passes
# also treat them as active workspaces tied to `x`.
@inline function augmented_rule(::ReverseConfig,
        ::typeof(_reverse_buffer), (p, x)::Tuple, (dp, _)::Tuple)
    sh = dp === nothing ?
         (is_inactive_type(typeof(p)) ? nothing :
          _reverse_buffer(make_shadow(p), x)) :
         _reverse_buffer(dp, x)
    return (_reverse_buffer(p, x), sh, nothing)
end
@inline reverse_rule(::ReverseConfig, ::typeof(_reverse_buffer),
dp, _, ::Tuple, ::Tuple) = (nothing, nothing)

# Any input of the inner call (`f`, `x`, output cotangent `seed`, or a context) may be
# the only active value of an outer pass.
@inline _workspace_input(x, ::Nothing) = x
@inline _workspace_input(x, seed) = (x, seed)
@inline _workspace_input(f, x, ::Nothing) = (f, x)
@inline _workspace_input(f, x, seed) = (f, x, seed)
@inline _workspace_input(
f, x, ::Nothing, contexts::Vararg{Any,N}) where {N} = (f, x, contexts...)
@inline _workspace_input(
f, x, seed, contexts::Vararg{Any,N}) where {N} = (f, x, seed, contexts...)
@inline _reverse_workspace(prep::ADPrep, input) = (
    _reverse_buffer(prep.shadows, input), _reverse_buffer(prep.tape, input))
@inline _reverse_workspace(prep::ADPrep, x, seed) = _reverse_workspace(
    prep, _workspace_input(x, seed))

# DI owns these buffers. Keep the plan constant and leave raw ADPrep calls
# under their existing constant-write checks.
@inline function _execute_prepared!(
        fw, prep::ADPrep, seed, f::F, x, contexts::Vararg{Any,N}) where {F,N}
    shadows, tape = _reverse_workspace(prep, _workspace_input(f, x, seed, contexts...))
    return _execute_ad!(fw, prep.plan, shadows, tape, seed, f, x, contexts...)
end

"""
    execute_ad!(prep::ADPrep, dret_in, f, args...)

Execute forward and reverse AD passes on `prep` with zero heap allocations.
Returns `(y, grads, shadows)`.
"""
@inline function execute_ad!(prep::ADPrep, dret_in, f::F, args::Vararg{Any,N}) where {F,N}
    return _execute_ad!(prep.plan.fwds_mc, prep, dret_in, f, args...)
end

@inline function _execute_ad!(
        fw, prep::ADPrep, dret_in, f::F, args::Vararg{Any,N}) where {F,N}
    return _execute_ad!(fw, prep.plan, prep.shadows, prep.tape, dret_in, f, args...)
end
@inline function _execute_ad!(
        fw, plan::AbstractReverseADPlan, shadows_in, tape, dret_in,
        f::F, args::Vararg{Any,N}) where {F,N}
    reset!(tape)
    shadows = _start_shadows!(plan, shadows_in, f, args...)
    y = _call_ad(fw, tape, f, args..., shadows...)
    dret = _resolve_dret(plan, y, dret_in)
    rev = plan.rev_mc
    grads = _call_ad(rev, tape, _fit_dret(rev, dret), f, args..., shadows...)
    return (y, grads, shadows)
end

@inline function execute_inplace_ad!(
        prep::ADPrep, dy, f!::F, y, args::Vararg{Any,N}) where {F,N}
    reset!(prep.tape)
    shadows = _start_shadows!(prep, f!, y, args...)
    _call_ad(prep.plan.fwds_mc, prep.tape, f!, y, args..., shadows...)
    accumulate_natural!(shadows[2], dy)
    rev = prep.plan.rev_mc
    grads = _call_ad(
        rev, prep.tape, _fit_dret(rev, nothing), f!, y, args..., shadows...)
    return (y, grads, shadows)
end

@inline _extract_arg_grad(::Nothing, ::Nothing, x) = zero_rgrad(Core.Typeof(x))
@inline _extract_arg_grad(g, ::Nothing, x) = g
@inline _extract_arg_grad(::Nothing, sh, x) = make_shadow_copy(sh)
@inline _extract_arg_grad(::Nothing, sh::Union{_SymmetricMatrix,_UnitTriangular}, x) = _natural(sh)
@inline _extract_arg_grad(g, sh, x) = reconstruct_mixed_tangent(sh, g, Core.Typeof(x))

@inline make_shadow_copy(::Nothing) = nothing
@inline make_shadow_copy(x::Number) = x
@inline make_shadow_copy(x::AbstractArray) = copy(x)
@inline make_shadow_copy(x::Base.RefValue) = Ref(make_shadow_copy(x[]))
@inline make_shadow_copy(x::Tuple) = map(make_shadow_copy, x)
@inline make_shadow_copy(x::NamedTuple) = map(make_shadow_copy, x)
@inline make_shadow_copy(x) = deepcopy(x)

@inline function _store_grad!(dst::AbstractArray, ::Nothing, sh::AbstractArray)
    copyto!(dst, sh isa _SymmetricMatrix ? _natural(sh) : sh)
    return dst
end
@inline function _store_grad!(dst::AbstractArray, g::AbstractArray, ::Nothing)
    copyto!(dst, g)
    return dst
end
@inline function _store_grad!(dst::AbstractArray, ::Nothing, ::Nothing)
    fill!(dst, zero(eltype(dst)))
    return dst
end
@inline function _store_grad!(dst::Base.RefValue, g, ::Nothing)
    dst[] = g
    return dst
end
@inline function _store_grad!(dst::Base.RefValue, ::Nothing, sh::Base.RefValue)
    dst[] = sh[]
    return dst
end
@inline function _store_grad!(dst::Base.RefValue, ::Nothing, sh)
    dst[] = sh
    return dst
end
@inline function _store_grad!(dst, ::Nothing, sh)
    zero_shadow!(dst)
    accumulate_tangent!(dst, sh)
    return dst
end
@inline function _store_grad!(dst, g, ::Nothing)
    zero_shadow!(dst)
    accumulate_tangent!(dst, g)
    return dst
end
@inline _store_grad!(dst::Base.RefValue, ::Nothing, ::Nothing) = zero_shadow!(dst)
@inline function _store_grad!(dst, ::Nothing, ::Nothing)
    zero_shadow!(dst)
    return dst
end
@inline function _store_grad!(dst, g, sh)
    zero_shadow!(dst)
    accumulate_tangent!(dst, reconstruct_mixed_tangent(sh, g, Core.Typeof(dst)))
    return dst
end

# Execute seeds in order. Pass the tape and buffers explicitly so a nested
# reverse pass does not have to differentiate a closure capturing the plan.
@inline @generated function _map_seeds(
        step::F, seeds::NTuple{B,Any}, args::Vararg{Any,N}) where {F,B,N}
    return Expr(:tuple, [:(step($i, seeds[$i], args...)) for i in 1:B]...)
end

@inline function _multi_rev_step!(
        _, dy, rev, tape, shadows, ptrs, f::F, args::Tuple) where {F}
    restore_ptrs!(tape, ptrs)
    zero_shadow!(shadows)
    grads = _call_ad(rev, tape, _fit_dret(rev, _structural(dy)), f, args..., shadows...)
    return (grads, make_shadow_copy(shadows))
end

@inline function _multi_full_step!(_, dy, prep::ADPrep, f::F, args::Tuple) where {F}
    _, grads, shadows = _execute_prepared!(prep.plan.fwds_mc, prep, dy, f, args...)
    return (grads, make_shadow_copy(shadows))
end

# Whether the reverse pass can run several times after one forward pass. It cannot when it uses up what was
# recorded: the tapes of the functions called, and those of the rules that may undo a write.
@inline function _can_reverse_again(plan::AbstractReverseADPlan)::Bool
    plan.has_overwrites && return false
    for s in plan.tape_layout.slots
        s.kind === :sub_tape && return false
        s.kind === :single_use_tape && return false
    end
    return true
end

@inline function execute_multi_pullback!(
        prep::ADPrep, dys::NTuple{B,Any}, f::F, args::Vararg{Any,N}) where {B,F,N}
    B == 0 && return (f(args...), ())
    if _can_reverse_again(prep.plan)
        buffers, tape = _reverse_workspace(prep, (f, dys, args...))
        reset!(tape)
        shadows = _start_shadows!(prep.plan, buffers, f, args...)
        y = _call_ad(prep.plan.fwds_mc, tape, f, args..., shadows...)
        ptrs = checkpoint_ptrs(tape)
        results = _map_seeds(
            _multi_rev_step!, dys, prep.plan.rev_mc, tape, shadows, ptrs, f, args)
        return (y, results)
    else
        res1 = _execute_prepared!(prep.plan.fwds_mc, prep, dys[1], f, args...)
        y = res1[1]
        r1 = (res1[2], make_shadow_copy(res1[3]))
        rest = _map_seeds(_multi_full_step!, Base.tail(dys), prep, f, args)
        return (y, (r1, rest...))
    end
end
