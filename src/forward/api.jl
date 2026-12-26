#=============================================================================
 Public API
=============================================================================#

"""
    ForwardADPrep

Result of `prepare_pushforward`: a compiled plan and the tangent buffers of the mutable contexts.
Not thread-safe when contexts are mutated; use one per task.
"""
struct ForwardADPrep{InPlace,P<:AbstractForwardADPlan,S<:Tuple}
    plan::P
    context_tangents::S
end
function ForwardADPrep{I}(plan::P, s::S) where {I,P<:AbstractForwardADPlan,S<:Tuple}
    ForwardADPrep{I,P,S}(plan, s)
end

# Select a cached entry point without copying the context buffers.
struct _TangentOnly{C<:_AbstractForwardClosure} <: AbstractForwardADPlan
    closure::C
end
@inline _tangent_prep(p::ForwardADPrep{true}) = p
@inline _tangent_prep(p::ForwardADPrep{false,<:_TangentOnly}) = p
@inline _tangent_prep(p::ForwardADPrep{false}) = ForwardADPrep{false}(
    _TangentOnly(p.plan.tangent_closure), p.context_tangents)

# Contexts are constant, but a mutable one may be used as a scratch buffer and then needs a tangent
@inline _context_tangent(c) = isbits(c) ? nothing : zero_tangent(c)
@inline _context_tangent(::EnzymeCore.Const) = nothing
@inline _context_tangent_batch(::Val{B}, c) where {B} = isbits(c) ? nothing :
                                                        zero_tangent_batch(Val(B), c)
@inline _context_tangent_batch(::Val{B}, ::EnzymeCore.Const) where {B} = nothing

# Stacks of a reverse pass: the tangents are pushed on and popped from the tangent stacks
@inline function forward_rule(::typeof(push_tape!), xs::Tuple{Stack,Any}, dxs::Tuple)
    push_tape!(xs[1], xs[2])
    if dxs[1] === nothing
        dxs[2] === nothing || _throw_const_write()
    else
        push_tape!(dxs[1], to_component(xs[2], dxs[2]))
    end
    return (nothing, nothing)
end
@inline forward_rule(::typeof(_getindex_inbounds), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) = @inbounds forward_rule(
    getindex, xs, dxs)
for f in (pop_tape!, peek_tape)
    @eval @inline function forward_rule(::typeof($f), xs::Tuple{Stack}, dxs::Tuple)
        x = $f(xs[1])
        return (x, dxs[1] === nothing ? nothing : _component_tangent(x, $f(dxs[1])))
    end
end
for f in (:_advance_tape!, :_retreat_tape!)
    @eval @inline function forward_rule(::typeof($f), xs::Tuple{Stack,Int}, dxs::Tuple)
        dxs[1] === nothing || $f(dxs[1], xs[2])
        return ($f(xs...), nothing)
    end
end
@inline forward_rule(::typeof(_tape_data), xs::Tuple{Stack}, dxs::Tuple) = (
    _tape_data(xs[1]), dxs[1] === nothing ? nothing : _tape_data(dxs[1]))
@inline function forward_rule(
        ::typeof(_store_entry!), xs::Tuple{Vector,Int,Int,Int,Int,Any}, dxs::Tuple)
    _store_entry!(xs...)
    if dxs[1] === nothing
        dxs[6] === nothing || _throw_const_write()
    else
        _store_entry!(dxs[1], xs[2:5]..., to_component(xs[6], dxs[6]))
    end
    return (nothing, nothing)
end
@inline function forward_rule(
        ::typeof(_load_entry), xs::Tuple{Vector,Int,Int,Int}, dxs::Tuple)
    x = _load_entry(xs...)
    return (x,
        dxs[1] === nothing ? nothing :
        _component_tangent(x, _load_entry(dxs[1], Base.tail(xs)...)))
end
@inline function forward_rule(::typeof(sizehint_tape!), xs::Tuple{Stack,Int}, dxs::Tuple)
    sizehint_tape!(xs...)
    dxs[1] === nothing || sizehint_tape!(dxs[1], xs[2])
    return (xs[1], dxs[1])
end
@inline function forward_rule(
        ::typeof(_acquire_subtape!), xs::Tuple{Stack,TapeLayout}, dxs::Tuple)
    t = _acquire_subtape!(xs...)
    return (t,
        dxs[1] === nothing ? nothing :
        _component_tangent(t, _acquire_subtape!(dxs[1], xs[2])))
end

# The buffers of a prepared object are reset by the evaluation itself
@inline reset_tangent(dx::Union{ADPrep,ForwardADPrep}) = dx

Base.@constprop :aggressive function _prepare_forward(
        inplace::Val{I}, f, args::Tuple, contexts::Tuple, config::IRDiffConfig) where {I}
    ctx = map(_unwrap_arg, contexts)
    ctx_tangents = config.width == 1 ? map(_context_tangent, contexts) :
                   map(c -> _context_tangent_batch(Val(config.width), c), contexts)
    tt = Tuple{Core.Typeof(f),map(Core.Typeof, args)...,map(Core.Typeof, ctx)...}
    mask = (false, map(a -> !_is_fwd_inactive(typeof(a)), args)...,
        map(!isnothing, ctx_tangents)...)
    plan = _entry_forward_plan(tt, mask, config)
    return ForwardADPrep{I}(plan, ctx_tangents)
end

"""
    prepare_pushforward(f, x, contexts...; backend = AutoIRDiffForward(), width = 1) -> ForwardADPrep

Compile the forward-mode derivative of `f(x, contexts...)` with respect to `x`. Pass `width > 1` to
propagate `width` tangent directions simultaneously in a single pass. Wrap a mutable context in
`Const` if `f` never writes into it.
"""
function prepare_pushforward(
        f, x, contexts...;
        backend::AutoIRDiffForward = AutoIRDiffForward(),
        width::Int = 1)
    width >= 1 || throw(ArgumentError("IRDiff forward mode width must be >= 1, got $width"))
    _check_input(x)
    return _prepare_forward(
        Val(false), f, (x,), contexts, _with_width(IRDiffConfig(backend), width))
end

"""
    prepare_pushforward_inplace(f!, y, x, contexts...; backend = AutoIRDiffForward(), width = 1) -> ForwardADPrep

Same as [`prepare_pushforward`](@ref) for a function `f!(y, x, contexts...)` writing its result into `y`.
"""
function prepare_pushforward_inplace(
        f!, y, x, contexts...;
        backend::AutoIRDiffForward = AutoIRDiffForward(),
        width::Int = 1)
    width >= 1 || throw(ArgumentError("IRDiff forward mode width must be >= 1, got $width"))
    _check_input(x)
    return _prepare_forward(
        Val(true), f!, (y, x), contexts, _with_width(IRDiffConfig(backend), width))
end

@inline _check_tangent(x, dx) = nothing
@inline _check_tangent(x::AbstractArray, dx::AbstractArray) = axes(x) == axes(dx) ?
                                                              nothing :
                                                              _throw_tangent_axes(x, dx)
@noinline _throw_tangent_axes(x, dx) = throw(DimensionMismatch(
    "tangent of axes $(axes(dx)) for a value of axes $(axes(x))"))
@inline _check_tangent_batch(x, dx::TangentBatch) = (map(
    d -> _check_tangent(x, d), dx.vals);
nothing)

# Validate all destinations before resetting the first one. A lane can overlap a later
# seed even when its own input and output are disjoint.
@inline _buffer_overlap(a, b) = a === b && ismutable(a)
@inline _buffer_overlap(a::AbstractArray, b::AbstractArray) = Base.mightalias(a, b)
@inline _buffer_overlap(a::Tuple, b) = any(x -> _buffer_overlap(x, b), a)
@inline _buffer_overlap(a, b::Tuple) = any(x -> _buffer_overlap(a, x), b)
@inline _buffer_overlap(a::Tuple, b::Tuple) = any(x -> _buffer_overlap(x, b), a)
@noinline _throw_forward_overlap() = throw(ArgumentError(
    "IRDiff.value_and_pushforward!: output buffers must be disjoint from the primal, input tangents and each other."))
@inline function _check_forward_buffers(ty::Tuple, y, x, tx::Tuple)
    _buffer_overlap(y, tx) && _throw_forward_overlap()
    for i in eachindex(ty)
        d = ty[i]
        (_buffer_overlap(d, y) || _buffer_overlap(d, x) || _buffer_overlap(d, tx)) &&
            _throw_forward_overlap()
        for j in 1:(i - 1)
            _buffer_overlap(d, ty[j]) && _throw_forward_overlap()
        end
    end
    return nothing
end

_forward_contexts(p, ctx) = ctx
# Context tangent buffers are scratch memory reset on every call: when an outer pass
# differentiates through a captured `ForwardADPrep`, tie them to the call inputs so they
# receive an outer tangent/shadow instead of staying constant memory.
@inline _forward_context_tangents(
prep::ForwardADPrep{I,P,Tuple{Vararg{Nothing}}}, _) where {
I,P<:AbstractForwardADPlan} = prep.context_tangents
@inline _forward_context_tangents(
prep::ForwardADPrep, input) = _reverse_buffer(prep.context_tangents, input)

@inline function execute_forward!(
        prep::ForwardADPrep{false}, f::F, x, dx, contexts::Vararg{Any,N}) where {F,N}
    _check_tangent(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(reset_tangent, _forward_context_tangents(prep, (f, x, dx, ctx)))
    return prep.plan.closure(f, x, ctx..., nothing, to_tangent(x, dx), s...)
end

# `dy` is the tangent of `y` on input and is overwritten by the result
@inline function execute_forward_inplace!(
        prep::ForwardADPrep{true}, f!::F, y, dy, x, dx, contexts::Vararg{Any,N}) where {F,N}
    _check_tangent(y, dy)
    _check_tangent(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(reset_tangent, _forward_context_tangents(prep, (f!, y, dy, x, dx, ctx)))
    prep.plan.closure(f!, y, x, ctx..., nothing, dy, to_tangent(x, dx), s...)
    return nothing
end

@inline function execute_forward_batch!(
        prep::ForwardADPrep{false}, f::F, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    _check_tangent_batch(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(c -> reset_tangent_batch(Val(B), c),
        _forward_context_tangents(prep, (f, x, dx, ctx)))
    return prep.plan.closure(f, x, ctx..., nothing, to_tangent_batch(Val(B), x, dx), s...)
end

@inline function execute_forward_inplace_batch!(
        prep::ForwardADPrep{true}, f!::F, y, dy::TangentBatch{B}, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    _check_tangent_batch(y, dy)
    _check_tangent_batch(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(c -> reset_tangent_batch(Val(B), c),
        _forward_context_tangents(prep, (f!, y, dy, x, dx, ctx)))
    prep.plan.closure(f!, y, x, ctx..., nothing, dy, to_tangent_batch(Val(B), x, dx), s...)
    return nothing
end

@inline _output_tangent(y, dy) = dy
@inline function _output_tangent(y, ::Nothing)
    y isa Number && return zero(y)
    t = zero_tangent(y)
    # B1: a non-scalar primal output that carries no tangent used to silently produce
    # `nothing` as the pushforward tangent (e.g. `f(x::Int) = (x,)`), which violates the
    # DifferentiationInterface contract. Fail explicitly instead.
    (t === nothing && y !== nothing) && _throw_inactive_output_tangent(y)
    return t
end
@noinline _throw_inactive_output_tangent(y) = throw(ArgumentError(
    "IRDiff forward mode: the primal returned a value of type $(typeof(y)) that carries no \\
    tangent (its tangent type is `Nothing`), so the pushforward tangent is undefined. \\
    Differentiate a function with an active scalar output, or define a rule for it."))
@inline _output_tangent_batch(::Val{B}, y, dy::TangentBatch{B}) where {B} = dy.vals
@inline _output_tangent_batch(w::Val{B}, y, ::Nothing) where {B} = ntuple(
    _ -> _output_tangent(y, nothing), w)

"""
    value_and_pushforward(prep, f, x, dx, contexts...) -> (y, dy)
    value_and_pushforward(prep, f!, y, x, dx, contexts...) -> (y, dy)

Value of `f` at `x` and its directional derivative along `dx`. The second form applies to a `prep` built by
[`prepare_pushforward_inplace`](@ref). Pass `dx::TangentBatch{B}` with a `prep` built with `width = B` to
evaluate `B` directional derivatives simultaneously.
"""
@inline function value_and_pushforward(
        prep::ForwardADPrep{false}, f::F, x, dx, contexts::Vararg{Any,N}) where {F,N}
    y, dy = execute_forward!(prep, f, x, dx, contexts...)
    return (y, _output_tangent(y, dy))
end
@inline function value_and_pushforward(
        prep::ForwardADPrep{true}, f!::F, y, x, dx, contexts::Vararg{Any,N}) where {F,N}
    dy = zero_tangent(y)
    execute_forward_inplace!(prep, f!, y, dy, x, dx, contexts...)
    return (y, dy)
end
@inline function value_and_pushforward(
        prep::ForwardADPrep{false}, f::F, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    y, ty = value_and_pushforward_batch(prep, f, x, dx.vals, contexts...)
    return (y, TangentBatch(ty))
end
@inline function value_and_pushforward(
        prep::ForwardADPrep{true}, f!::F, y, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    _, ty = value_and_pushforward_batch(prep, f!, y, x, dx.vals, contexts...)
    return (y, TangentBatch(ty))
end

"""
    value_and_pushforward!(prep, dy, f, x, dx, contexts...) -> (y, dy)
    value_and_pushforward!(prep, dy, f!, y, x, dx, contexts...) -> (y, dy)

Same as [`value_and_pushforward`](@ref), writing the derivative into `dy`.
"""
@inline function value_and_pushforward!(
        prep::ForwardADPrep{false}, dy, f::F, x, dx, contexts::Vararg{Any,N}) where {F,N}
    _check_forward_buffers((dy,), nothing, x, (dx,))
    y, d = execute_forward!(prep, f, x, dx, contexts...)
    _copy_tangent!(dy, d)
    return (y, dy)
end
@inline function value_and_pushforward!(
        prep::ForwardADPrep{true}, dy, f!::F, y, x, dx, contexts::Vararg{Any,N}) where {F,N}
    _check_forward_buffers((dy,), y, x, (dx,))
    _check_tangent(x, dx)
    _check_tangent(y, dy)
    if typeof(dy) === typeof(y)
        execute_forward_inplace!(prep, f!, y, reset_tangent(dy), x, dx, contexts...)
    else
        d = zero_tangent(y)
        execute_forward_inplace!(prep, f!, y, d, x, dx, contexts...)
        _copy_tangent!(dy, d)
    end
    return (y, dy)
end
@inline function value_and_pushforward!(
        prep::ForwardADPrep{false}, dy::TangentBatch{B}, f::F, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    y, _ = value_and_pushforward_batch!(prep, dy.vals, f, x, dx.vals, contexts...)
    return (y, dy)
end
@inline function value_and_pushforward!(
        prep::ForwardADPrep{true}, dy::TangentBatch{B}, f!::F, y, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    value_and_pushforward_batch!(prep, dy.vals, f!, y, x, dx.vals, contexts...)
    return (y, dy)
end

@inline _copy_tangent!(dst::AbstractArray, ::Nothing) = fill!(dst, zero(eltype(dst)))
@inline function _copy_tangent!(dst::AbstractArray, src::AbstractArray)
    # `copyto!` accepts a shorter source: the end of `dst` would silently keep old values
    length(dst) == length(src) || _throw_tangent_length(length(dst), length(src))
    return copyto!(dst, src)
end
@noinline _throw_tangent_length(dst::Int, src::Int) = throw(DimensionMismatch(
    "the derivative has $src elements, but its destination has $dst. If the size of the output changed since the \
     preparation, prepare again."))
@inline _copy_tangent!(dst::Base.RefValue, src) = (dst[] = src; dst)
@inline _copy_tangent!(dst::Base.RefValue, src::Base.RefValue) = (dst[] = src[]; dst)
@inline _copy_tangent!(dst::Union{Tuple,NamedTuple}, src) = (map(_copy_tangent!, dst, src); dst)
@inline _copy_tangent!(dst, src) = (reset_tangent(dst); accumulate_tangent!(dst, src))

@inline _copy_tangent_batch!(ty::Tuple, ::Nothing) = (map(
    dst -> _copy_tangent!(dst, nothing), ty);
ty)
@inline _copy_tangent_batch!(ty::Tuple, d::TangentBatch) = (map(
    _copy_tangent!, ty, d.vals);
ty)

"""
    value_and_pushforward_batch(prep, f, x, tx::NTuple{B}, contexts...) -> (y, ty)
    value_and_pushforward_batch(prep, f!, y, x, tx::NTuple{B}, contexts...) -> (y, ty)

Value of `f` at `x` and `B` directional derivatives along `tx` computed simultaneously in a single pass.
`prep` must have been prepared with `width = B`.
"""
@inline function value_and_pushforward_batch(
        prep::ForwardADPrep{false}, f::F, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        return (f(x, map(_unwrap_arg, contexts)...), ())
    elseif B == 1
        y, dy = value_and_pushforward(prep, f, x, tx[1], contexts...)
        return (y, (dy,))
    end
    y, dy = execute_forward_batch!(prep, f, x, TangentBatch(tx), contexts...)
    return (y, _output_tangent_batch(Val(B), y, dy))
end
@inline function value_and_pushforward_batch(
        prep::ForwardADPrep{true}, f!::F, y, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        f!(y, x, map(_unwrap_arg, contexts)...)
        return (y, ())
    elseif B == 1
        _, dy = value_and_pushforward(prep, f!, y, x, tx[1], contexts...)
        return (y, (dy,))
    end
    dy = zero_tangent_batch(Val(B), y)
    execute_forward_inplace_batch!(prep, f!, y, dy, x, TangentBatch(tx), contexts...)
    return (y, dy.vals)
end
function value_and_pushforward_batch(
        f, x, tx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    tx isa Tuple || throw(ArgumentError("expected a tuple of tangents, got $(typeof(tx))"))
    B = length(tx)
    B == 0 && return (f(x, map(_unwrap_arg, contexts)...), ())
    prep = prepare_pushforward(f, x, contexts...; backend = backend, width = B)
    return value_and_pushforward_batch(prep, f, x, tx, contexts...)
end

"""
    value_and_pushforward_batch!(prep, ty::NTuple{B}, f, x, tx::NTuple{B}, contexts...) -> (y, ty)
    value_and_pushforward_batch!(prep, ty::NTuple{B}, f!, y, x, tx::NTuple{B}, contexts...) -> (y, ty)

Same as [`value_and_pushforward_batch`](@ref), writing the `B` directional derivatives into `ty`.
"""
@inline function value_and_pushforward_batch!(
        prep::ForwardADPrep{false}, ty::NTuple{B,Any}, f::F, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        return (f(x, map(_unwrap_arg, contexts)...), ty)
    elseif B == 1
        y, _ = value_and_pushforward!(prep, ty[1], f, x, tx[1], contexts...)
        return (y, ty)
    end
    _check_forward_buffers(ty, nothing, x, tx)
    y, d = execute_forward_batch!(prep, f, x, TangentBatch(tx), contexts...)
    _copy_tangent_batch!(ty, d)
    return (y, ty)
end
@inline function value_and_pushforward_batch!(
        prep::ForwardADPrep{true}, ty::NTuple{B,Any}, f!::F, y, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        f!(y, x, map(_unwrap_arg, contexts)...)
        return (y, ty)
    elseif B == 1
        value_and_pushforward!(prep, ty[1], f!, y, x, tx[1], contexts...)
        return (y, ty)
    end
    _check_forward_buffers(ty, y, x, tx)
    _check_tangent_batch(x, TangentBatch(tx))
    foreach(d -> _check_tangent(y, d), ty)
    if ty isa NTuple{B,typeof(y)}
        dy = TangentBatch(map(reset_tangent, ty))
        execute_forward_inplace_batch!(prep, f!, y, dy, x, TangentBatch(tx), contexts...)
    else
        d = zero_tangent_batch(Val(B), y)
        execute_forward_inplace_batch!(prep, f!, y, d, x, TangentBatch(tx), contexts...)
        _copy_tangent_batch!(ty, d)
    end
    return (y, ty)
end

"""
    pushforward_batch([prep], f, x, tx::NTuple{B}, contexts...)

Batched directional derivatives of `f` at `x` along `tx`; see [`value_and_pushforward_batch`](@ref).
"""
@inline pushforward_batch(prep::ForwardADPrep, args::Vararg{Any,N}) where {N} = value_and_pushforward_batch(
    _tangent_prep(prep), args...)[2]
function pushforward_batch(
        f, x, tx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    tx isa Tuple || throw(ArgumentError("expected a tuple of tangents, got $(typeof(tx))"))
    isempty(tx) && return value_and_pushforward_batch(f, x, tx, contexts...; backend)[2]
    prep = prepare_pushforward(f, x, contexts...; backend, width = length(tx))
    return pushforward_batch(prep, f, x, tx, contexts...)
end

"""
    pushforward_batch!(prep, ty::NTuple{B}, f, x, tx::NTuple{B}, contexts...)

In-place version of [`pushforward_batch`](@ref).
"""
@inline pushforward_batch!(prep::ForwardADPrep, ty, args::Vararg{Any,N}) where {N} = value_and_pushforward_batch!(
    _tangent_prep(prep), ty, args...)[2]

function value_and_pushforward(
        f, x, dx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    width = dx isa TangentBatch ? max(1, length(dx)) : 1
    prep = prepare_pushforward(f, x, contexts...; backend = backend, width = width)
    return value_and_pushforward(prep, f, x, dx, contexts...)
end

"""
    pushforward([prep], f, x, dx, contexts...)

Directional derivative of `f` at `x` along `dx`; see [`value_and_pushforward`](@ref).
"""
@inline pushforward(prep::ForwardADPrep, args::Vararg{Any,N}) where {N} = value_and_pushforward(
    _tangent_prep(prep), args...)[2]
function pushforward(
        f, x, dx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    width = dx isa TangentBatch ? max(1, length(dx)) : 1
    prep = prepare_pushforward(f, x, contexts...; backend, width)
    return pushforward(prep, f, x, dx, contexts...)
end

"""
    pushforward!(prep, dy, f, x, dx, contexts...)

In-place version of [`pushforward`](@ref).
"""
@inline pushforward!(prep::ForwardADPrep, dy, args::Vararg{Any,N}) where {N} = value_and_pushforward!(
    _tangent_prep(prep), dy, args...)[2]
