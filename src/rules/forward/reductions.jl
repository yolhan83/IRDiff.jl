#=============================================================================
 Reductions
=============================================================================#

# The values are reduced as Base does. The tangent of the result is a sum over the elements, whose weights depend on the operator.

# The values of `f` over `x`, and their tangents
@inline _mapped(::typeof(identity), ::Nothing, x, dx) = (x, dx)
@inline function _mapped(f::F, df, x, dx) where {F}
    bc = Base.Broadcast.broadcasted(f, x)
    d = StructTangent{_BC}((nothing, df, (dx,), nothing))
    is_gpu_array(x) && dx !== nothing || return _jvp_materialize(bc, d)
    # A single call for each element: `f` may draw random numbers
    pairs = Base.Broadcast.materialize(_kernel_broadcast(bc, d))
    return (map(_dual_val, pairs), map(_dual_deriv, pairs))
end

@inline function _jvp_mapreduce(
        f::F, df, op::O, x, dx, nt::NamedTuple, dinit = nothing) where {F,O}
    if _is_sum(op) && isempty(nt) && df === nothing && dx !== nothing && f isa _Derived &&
       _is_host_array(typeof(x)) && x isa StridedArray{<:Base.IEEEFloat} &&
       dx isa StridedArray{eltype(x)}
        return _sum_products(_tangent_kernel(Val((true,)), _as_fused(f, Val(1))), x, dx)
    end
    isempty(x) && return _reduced_nothing(f, op, x, nt, dinit)
    v, dv = _mapped(f, df, x, dx)
    y = mapreduce(identity, op, v; nt...)
    return (y, _reduced_tangent(op, v, dv, y, nt, dinit))
end
# Base has its own answer, or error, without elements
@inline function _reduced_nothing(f, op, x, nt::NamedTuple, dinit)
    y = mapreduce(_plain_function(f), op, x; nt...)
    return (y, to_tangent(y, dinit === nothing ? zero(y) : zero(y) .+ dinit))
end
# A single loop, without an array for the values. `dx` gives a tangent, or a tuple of tangents.
@inline function _sum_products(k::K, x, dx) where {K}
    T = Base.promote_op(k.f, eltype(x))
    y = zero(T)
    dy = _zero_sum(T, eltype(dx))
    @inbounds @simd for i in eachindex(x, dx)
        r = k(x[i], dx[i])
        y += _dual_val(r)
        dy = _add_sum(dy, r.deriv)
    end
    return y, _tangent_batch(dy)
end
@inline _zero_sum(::Type{T}, ::Type) where {T} = zero(T)
@inline _zero_sum(::Type{T}, ::Type{<:NTuple{B,Any}}) where {T,B} = ntuple(
    Returns(zero(T)), Val(B))
@inline _add_sum(a, d) = a + d
@inline _add_sum(a, ::Nothing) = a
@inline _add_sum(a::Tuple, d::TangentBatch) = map(+, a, d.vals)

@inline _is_sum(op) = op === (+) || op === Base.add_sum || op === Base.FastMath.add_fast
@inline _is_product(op) = op === (*) || op === Base.mul_prod ||
                          op === Base.FastMath.mul_fast
@inline _is_extremum(op) = op === max || op === min || op === Base.FastMath.max_fast ||
                           op === Base.FastMath.min_fast
@inline _init_tangent(nt::NamedTuple, dnt) = haskey(nt, :init) ?
                                             tangent_getfield(nt.init, dnt, :init) : nothing
@inline _dims_only(nt::NamedTuple) = haskey(nt, :dims) ? (dims = nt.dims,) : (;)
@inline _result_type(y::Number) = typeof(y)
@inline _result_type(y::AbstractArray) = eltype(y)

"""
    _reduced_tangent(op, v, dv, y, nt, dinit)

Tangent of `y = reduce(op, v; nt...)`, where `dinit` is that of the keyword `init`.
"""
@inline _reduced_tangent(op, v, ::Nothing, y, nt::NamedTuple, ::Nothing) = nothing
@inline function _reduced_tangent(op::O, v, dv, y, nt::NamedTuple, dinit) where {O}
    dinit === nothing || dinit isa Number || _throw_active_init(nt.init)
    dims = _dims_only(nt)
    d = dv === nothing ? zero(v) : dv
    if _is_sum(op)
        dy = _tadd.(sum(d; dims...), dinit)
    elseif _is_extremum(op)
        # Equal elements share the derivative, as in reverse mode
        m = v .== y
        n = sum(m; dims...) .+ (haskey(nt, :init) ? nt.init .== y : false)
        dy = sum(ifelse.(m, d, zero(eltype(d))); dims...) ./ max.(n, 1)
        dinit === nothing ||
            (dy = dy .+ ifelse.(nt.init .== y, dinit, zero(dinit)) ./ max.(n, 1))
    elseif _is_product(op)
        p = prod(v; dims...)
        others = fill!(similar(v), zero(eltype(v)))
        gpu_prod_rev!(
            others, v, p, p isa Number ? one(p) : fill!(similar(p), one(eltype(p)));
            dims = get(nt, :dims, Colon()))
        dy = sum(others .* d; dims...)
        haskey(nt, :init) && (dy = nt.init .* dy)
        dinit === nothing || (dy = dy .+ p .* dinit)
    else
        _throw_unsupported_forward("a reduction by `$op`")
    end
    return to_tangent(y, _of_type.(_result_type(y), dy))
end
@inline _of_type(::Type{T}, d) where {T} = convert(T, d)
@inline _of_type(::Type{T}, d::Complex) where {T<:Real} = convert(T, real(d))
@noinline _throw_active_init(x) = throw(ArgumentError(
    "IRDiff forward mode cannot differentiate a reduction whose `init`, a `$(typeof(x))`, depends on the \
    differentiated arguments. Add it to the result of the reduction instead."))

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

@inline function _jvp_extrema(f::F, df, x, dx, nt::NamedTuple, dinit = nothing) where {F}
    v, dv = _mapped(f, df, x, dx)
    y = extrema(v; nt...)
    return (y, _extrema_tangent(v, dv, y, nt, dinit))
end
@inline function _jvp_mapreduce(
        f::Base.ExtremaMap, df, ::typeof(Base._extrema_rf), x, dx, nt::NamedTuple,
        dinit = nothing)
    return _jvp_extrema(f.f, tangent_getfield(f.f, df, :f), x, dx, nt, dinit)
end
@inline _extrema_tangent(v, ::Nothing, y, nt::NamedTuple, ::Nothing) = nothing
@inline function _extrema_tangent(v, dv, y, nt::NamedTuple, dinit)
    function part(op, k)
        _reduced_tangent(op, v, dv, y isa Tuple ? y[k] : map(t -> t[k], y),
            haskey(nt, :init) ? merge(nt, (init = nt.init[k],)) : nt,
            dinit === nothing ? nothing : dinit[k])
    end
    lo, hi = part(min, 1), part(max, 2)
    return y isa Tuple ? (lo, hi) : map(tuple, lo, hi)
end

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
