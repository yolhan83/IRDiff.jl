#=============================================================================
 Reductions
=============================================================================#

@inline Base.typemax(::Type{_ScalarDual{T}}) where {T<:Real} = _ScalarDual{T}(
    typemax(T), zero(T))
@inline Base.typemin(::Type{_ScalarDual{T}}) where {T<:Real} = _ScalarDual{T}(
    typemin(T), zero(T))

# Reduce the two fields independently so LLVM can vectorize the mapped sum.
@inline function _sum_dual_kernel(k, x, dx)
    y = dy = zero(eltype(x))
    @inbounds @simd for i in eachindex(x, dx)
        v = k(x[i], dx[i])
        y += v.val
        dy += v.deriv
    end
    return y, dy
end

# Elements carry both value and derivative through the reduction operator
#
# `dinit`: the tangent of the keyword `init`
@inline function _jvp_mapreduce(f, df, op, x, dx, nt::NamedTuple, dinit = nothing)
    k = elementwise_kernel(f, df, (x,), (dx,))
    # StridedVector also includes device arrays that forbid scalar indexing.
    if (op === Base.add_sum || op === (+)) && isempty(nt) && k isa _DualKernel &&
       x isa StridedVector{<:Union{Float32,Float64}} && dx isa StridedVector{eltype(x)} &&
       _is_host_array(typeof(x)) && _is_host_array(typeof(dx)) &&
       Base.promote_op(k, eltype(x), eltype(dx)) === _ScalarDual{eltype(x)}
        return _sum_dual_kernel(k, x, dx)
    end
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(
        k, x, _drop_nothing((dx,))...))
    return _reduce_duals(op, bc, nt, dinit)
end
@inline _init_tangent(nt::NamedTuple, dnt) = haskey(nt, :init) ?
                                             tangent_getfield(nt.init, dnt, :init) : nothing
# The operators of `FastMath` on dual numbers: Base gives the array of the result of a reduction the type of a number
@inline _plain_op(op) = op
@inline _plain_op(::typeof(Base.FastMath.max_fast)) = max
@inline _plain_op(::typeof(Base.FastMath.min_fast)) = min
@inline _plain_op(::typeof(Base.FastMath.add_fast)) = +
@inline _plain_op(::typeof(Base.FastMath.mul_fast)) = *
@inline _reduce_duals(op, bc, nt::NamedTuple, dinit) = _reduce_plain_duals(
    _plain_op(op), bc, _dual_init(nt, dinit))
# An `init` of the type of the numbers: the reduction gives dual numbers, and Base types its result after `init`
@inline _dual_init(nt::NamedTuple, ::Nothing) = haskey(nt, :init) && nt.init isa Real ?
                                                merge(
    nt, (init = _ScalarDual(nt.init, zero(nt.init)),)) : nt
@inline _dual_init(nt::NamedTuple, dinit) = merge(
    nt, (init = _dual_number(nt.init, dinit),))
@inline _dual_number(x::Real, dx) = _ScalarDual(x, convert(typeof(x), dx))
@inline _dual_number(x::Complex, dx) = Complex(
    _dual_number(real(x), real(dx)), _dual_number(imag(x), imag(dx)))
@inline _dual_number(x::Tuple, dx::Tuple) = map(_dual_number, x, dx)
_dual_number(x, dx) = _throw_active_init(x)
@noinline _throw_active_init(x) = throw(ArgumentError(
    "IRDiff forward mode cannot differentiate a reduction whose `init`, a `$(typeof(x))`, depends on the \
    differentiated arguments. Add it to the result of the reduction instead."))
@inline function _reduce_plain_duals(op, bc, nt::NamedTuple)
    if haskey(nt, :dims) && !(nt.dims isa Colon)
        r = mapreduce(identity, op, Base.Broadcast.materialize(bc); nt...)
        return (map(_dual_val, r), map(_dual_deriv, r))
    end
    r = mapreduce(identity, op, bc; nt...)
    return (_dual_val(r), _dual_deriv(r))
end

const _NumArray = AbstractArray{<:Union{AbstractFloat,Complex{<:AbstractFloat}}}

# Names of Base reductions and the operator they stand for
for (f, op) in ((sum, Base.add_sum), (prod, Base.mul_prod), (maximum, max), (minimum, min))
    @eval @inline _reduction_op(::typeof($f)) = $op
end
const _Reduction = Union{typeof(sum),typeof(prod),typeof(maximum),typeof(minimum)}

@inline forward_rule(r::_Reduction, xs::Tuple{_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    identity, nothing, _reduction_op(r), xs[1], dxs[1], (;))
@inline forward_rule(r::_Reduction, xs::Tuple{Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[1], dxs[1], _reduction_op(r), xs[2], dxs[2], (;))
@inline forward_rule(::typeof(sum), xs::Tuple{_NumArray}, dxs::Tuple) = (
    sum(xs[1]), sum(dxs[1]))
@inline forward_rule(::typeof(mapreduce), xs::Tuple{Any,Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[1], dxs[1], xs[2], xs[3], dxs[3], (;))

@inline forward_rule(::typeof(Core.kwcall), xs::Tuple{NamedTuple,_Reduction,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    identity, nothing, _reduction_op(xs[2]), xs[3], dxs[3], xs[1],
    _init_tangent(xs[1], dxs[1]))
@inline forward_rule(::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(sum),_NumArray}, dxs::Tuple) = (
    sum(xs[3]; xs[1]...),
    _sum_tangent(xs[3], dxs[3], xs[1], _init_tangent(xs[1], dxs[1])))
@inline _sum_tangent(x, ::Nothing, nt::NamedTuple, ::Nothing) = nothing
@inline _sum_tangent(x, dx, nt::NamedTuple, ::Nothing) = sum(dx; _drop_init(nt)...)
@inline _sum_tangent(x, dx, nt::NamedTuple, dinit) = sum(
    dx === nothing ? zero(x) : dx; merge(nt, (init = dinit,))...)
@inline _drop_init(nt::NamedTuple{N}) where {N} = :init in N ?
                                                  Base.structdiff(
    nt, NamedTuple{(:init,)}) :
                                                  nt
@inline forward_rule(::typeof(Core.kwcall), xs::Tuple{NamedTuple,_Reduction,Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[3], dxs[3], _reduction_op(xs[2]), xs[4], dxs[4], xs[1],
    _init_tangent(xs[1], dxs[1]))
@inline forward_rule(::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(mapreduce),Any,Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[3], dxs[3], xs[4], xs[5], dxs[5], xs[1], _init_tangent(xs[1], dxs[1]))

@inline function _jvp_extrema(f, df, x, dx, nt::NamedTuple, dinit = nothing)
    k = elementwise_kernel(f, df, (x,), (dx,))
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(
        k, x, _drop_nothing((dx,))...))
    return _reduce_extrema(bc, dinit === nothing ? nt : _dual_init(nt, dinit))
end
@inline function _jvp_mapreduce(
        f::Base.ExtremaMap, df, ::typeof(Base._extrema_rf), x, dx, nt::NamedTuple,
        dinit = nothing)
    return _jvp_extrema(f.f, tangent_getfield(f.f, df, :f), x, dx, nt, dinit)
end
@inline function _reduce_extrema(bc, nt::NamedTuple)
    if haskey(nt, :dims) && !(nt.dims isa Colon)
        r = extrema(Base.Broadcast.materialize(bc); nt...)
        return (map(_extrema_val, r), map(_extrema_deriv, r))
    end
    r = extrema(bc; nt...)
    return (_extrema_val(r), _extrema_deriv(r))
end
@inline _extrema_val(t::Tuple{Any,Any}) = (_dual_val(t[1]), _dual_val(t[2]))
@inline _extrema_deriv(t::Tuple{Any,Any}) = (_dual_deriv(t[1]), _dual_deriv(t[2]))

@inline forward_rule(::typeof(extrema), xs::Tuple{_NumArray}, dxs::Tuple) = _jvp_extrema(
    identity, nothing, xs[1], dxs[1], (;))
@inline forward_rule(::typeof(extrema), xs::Tuple{Any,_NumArray}, dxs::Tuple) = _jvp_extrema(
    xs[1], dxs[1], xs[2], dxs[2], (;))
@inline forward_rule(::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(extrema),_NumArray}, dxs::Tuple) = _jvp_extrema(
    identity, nothing, xs[3], dxs[3], xs[1], _init_tangent(xs[1], dxs[1]))
@inline forward_rule(::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(extrema),Any,_NumArray}, dxs::Tuple) = _jvp_extrema(
    xs[3], dxs[3], xs[4], dxs[4], xs[1], _init_tangent(xs[1], dxs[1]))

const _LinearKw = Union{typeof(cumsum),typeof(reverse),typeof(repeat),typeof(diff)}
@inline function forward_rule(
        ::typeof(Core.kwcall), xs::Tuple{NamedTuple,_LinearKw,_NumArray}, dxs::Tuple)
    return (xs[2](xs[3]; xs[1]...), xs[2](dxs[3]; xs[1]...))
end
@inline function forward_rule(
        ::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(cat),Vararg}, dxs::Tuple)
    As = Base.tail(Base.tail(xs))
    y = cat(As...; xs[1]...)
    return (y,
        to_tangent(y, cat(map(_cat_tangent, As, Base.tail(Base.tail(dxs)))...; xs[1]...)))
end
