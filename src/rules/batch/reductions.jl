#=============================================================================
 Reductions (`sum`, `prod`, `maximum`, `minimum`, `mapreduce`, `extrema`)
=============================================================================#

@inline function _reduce_batch_duals(::Val{B}, op, bc, nt::NamedTuple) where {B}
    if haskey(nt, :dims) && !(nt.dims isa Colon)
        rs = mapreduce(identity, op, Base.Broadcast.materialize(bc); nt...)
        y = map(_bdual_val, rs)
        dys = ntuple(b -> map(e -> _bdual_deriv(e, b), rs), Val(B))
        return (y, TangentBatch(dys))
    end
    r = mapreduce(identity, op, bc; nt...)
    return (_bdual_val(r), TangentBatch(ntuple(b -> _bdual_deriv(r, b), Val(B))))
end

@inline _batch_init_tangent(w::Val, nt::NamedTuple, dnt) = haskey(nt, :init) ?
                                                           tangent_getfield_batch(
    w, nt.init, dnt, :init) : nothing
@inline _batch_dual_init(w::Val{B}, nt::NamedTuple, dinit) where {B} = merge(
    nt, (init = _batch_dual_number(w, nt.init, dinit.vals),))
@inline _batch_dual_number(w::Val{B}, x::Real, dx::NTuple{B,Any}) where {B} = _BatchDual{
    B,typeof(x)}(x, map(d -> convert(typeof(x), d), dx))
@inline _batch_dual_number(w::Val{B}, x::Complex, dx::NTuple{B,Any}) where {B} = Complex(
    _batch_dual_number(w, real(x), map(real, dx)),
    _batch_dual_number(w, imag(x), map(imag, dx)))
@inline _batch_dual_number(w::Val{B}, x::Tuple{Any,Any}, dx::NTuple{B,Any}) where {B} = (
    _batch_dual_number(w, x[1], map(first, dx)), _batch_dual_number(w, x[2], map(last, dx)))
_batch_dual_number(::Val{B}, x, dx::NTuple{B,Any}) where {B} = _throw_active_init(x)
@inline function _batch_dual_init(::Val{B}, nt::NamedTuple, ::Nothing) where {B}
    (haskey(nt, :init) && nt.init isa AbstractFloat) || return nt
    z = zero(nt.init)
    return merge(nt, (init = _BatchDual{B,typeof(z)}(nt.init, ntuple(_ -> z, Val(B))),))
end

# The elements given to a reduction, as dual numbers: `f` is called once for each of them. Nothing on a GPU, where the plan
# of `f` cannot run.
@inline function _batch_reduction_bc(w::Val{B}, f, df, x, dx) where {B}
    is_gpu_array(x) && return nothing
    mask = _tangent_mask((dx,))
    if df === nothing && !_has_batch_host_array(dx)
        k = _batch_dual_kernel(w, f, mask)
        bops = _batch_bc_operands(w, (dx,))
        T = Base.promote_op(k, _bc_eltype(x), map(_bc_eltype, bops)...)
        T <: _BatchDualResult && T !== Union{} &&
            return Base.Broadcast.instantiate(Base.Broadcast.broadcasted(k, x, bops...))
    end
    k = _batch_plan_kernel(w, f, to_tangent_or_nothing_batch(w, f, df), mask, (x,))
    return Base.Broadcast.instantiate(
        Base.Broadcast.broadcasted(k, x, _batch_plan_operands(w, (dx,))...))
end

@inline function _batch_reduction_bc(w::Val, f::_WithRules, df, x, dx)
    k = _batch_plan_kernel(w, f.f, nothing, _tangent_mask((dx,)), (x,))
    return Base.Broadcast.instantiate(
        Base.Broadcast.broadcasted(k, x, _batch_plan_operands(w, (dx,))...))
end

@inline function _jvp_mapreduce_batch(
        ::Val{B}, f, df, op, x, dx, nt::NamedTuple, dinit = nothing) where {B}
    bc = _batch_reduction_bc(Val(B), f, df, x, dx)
    # Base types the result of a reduction after `init`, and `FastMath` operators have no dual method. New names in
    # another function: reassigning `op` or `nt` here would make them unstable
    bc === nothing || return _reduce_batch_duals(
        Val(B), _plain_op(op), bc, _batch_dual_init(Val(B), nt, dinit))
    y, d1 = _jvp_mapreduce(f, _lane(df, 1), op, x, _lane(dx, 1), nt, _lane(dinit, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> _jvp_mapreduce(
            f, _lane(df, i + 1), op, x, _lane(dx, i + 1), nt, _lane(dinit, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline function _jvp_mapreduce_batch(::Val{B}, f::Base.ExtremaMap, df,
        ::typeof(Base._extrema_rf), x, dx, nt::NamedTuple, dinit = nothing) where {B}
    return _jvp_extrema_batch(
        Val(B), f.f, tangent_getfield_batch(Val(B), f.f, df, :f), x, dx, nt, dinit)
end

@inline _bextrema_val(t::Tuple{Any,Any}) = (_bdual_val(t[1]), _bdual_val(t[2]))
@inline _bextrema_deriv(t::Tuple{Any,Any}, b::Int) = (
    _bdual_deriv(t[1], b), _bdual_deriv(t[2], b))

@inline function _jvp_extrema_batch(
        ::Val{B}, f, df, x, dx, nt0::NamedTuple, dinit = nothing) where {B}
    bc = _batch_reduction_bc(Val(B), f, df, x, dx)
    if bc !== nothing
        nt = dinit === nothing ? nt0 : _batch_dual_init(Val(B), nt0, dinit)
        if haskey(nt, :dims) && !(nt.dims isa Colon)
            rs = extrema(Base.Broadcast.materialize(bc); nt...)
            y = map(_bextrema_val, rs)
            dys = ntuple(b -> map(e -> _bextrema_deriv(e, b), rs), Val(B))
            return (y, TangentBatch(dys))
        end
        r = extrema(bc; nt...)
        return (_bextrema_val(r),
            TangentBatch(ntuple(b -> _bextrema_deriv(r, b), Val(B))))
    end
    y, d1 = _jvp_extrema(f, _lane(df, 1), x, _lane(dx, 1), nt0, _lane(dinit, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> _jvp_extrema(
            f, _lane(df, i + 1), x, _lane(dx, i + 1), nt0, _lane(dinit, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline function forward_rule(
        ::Val{B}, ::typeof(sum), xs::Tuple{_NumArray}, dxs::Tuple) where {B}
    y = sum(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> sum(@inbounds(dx.vals[b])), Val(B))))
end
@inline forward_rule(
::Val{B}, ::typeof(sum), xs::Tuple{Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[1], dxs[1], Base.add_sum, xs[2], dxs[2], (;))
@inline function forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(sum),_NumArray}, dxs::Tuple) where {B}
    y = sum(xs[3]; xs[1]...)
    dx, dinit = dxs[3], _batch_init_tangent(Val(B), xs[1], dxs[1])
    dx === nothing && dinit === nothing && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> _sum_tangent(xs[3], _lane(dx, b), xs[1], _lane(dinit, b)), Val(B))))
end
@inline forward_rule(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(sum),Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[3], dxs[3], Base.add_sum, xs[4], dxs[4], xs[1],
    _batch_init_tangent(Val(B), xs[1], dxs[1]))

for (r, op) in ((prod, Base.mul_prod), (maximum, max), (minimum, min))
    @eval begin
        @inline forward_rule(
        ::Val{B}, ::typeof($r), xs::Tuple{_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), identity, nothing, $op, xs[1], dxs[1], (;))
        @inline forward_rule(
        ::Val{B}, ::typeof($r), xs::Tuple{Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), xs[1], dxs[1], $op, xs[2], dxs[2], (;))
        @inline forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof($r),_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), identity, nothing, $op, xs[3], dxs[3], xs[1],
            _batch_init_tangent(Val(B), xs[1], dxs[1]))
        @inline forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof($r),Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), xs[3], dxs[3], $op, xs[4], dxs[4], xs[1],
            _batch_init_tangent(Val(B), xs[1], dxs[1]))
    end
end

@inline forward_rule(::Val{B}, ::typeof(mapreduce),
xs::Tuple{Any,Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[1], dxs[1], xs[2], xs[3], dxs[3], (;))
@inline forward_rule(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(mapreduce),Any,Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[3], dxs[3], xs[4], xs[5], dxs[5], xs[1],
    _batch_init_tangent(Val(B), xs[1], dxs[1]))

@inline forward_rule(
::Val{B}, ::typeof(extrema), xs::Tuple{_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), identity, nothing, xs[1], dxs[1], (;))
@inline forward_rule(
::Val{B}, ::typeof(extrema), xs::Tuple{Any,_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), xs[1], dxs[1], xs[2], dxs[2], (;))
@inline forward_rule(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(extrema),_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), identity, nothing, xs[3], dxs[3], xs[1],
    _batch_init_tangent(Val(B), xs[1], dxs[1]))
@inline forward_rule(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(extrema),Any,_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), xs[3], dxs[3], xs[4], dxs[4], xs[1],
    _batch_init_tangent(Val(B), xs[1], dxs[1]))
