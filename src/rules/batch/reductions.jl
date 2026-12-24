#=============================================================================
 Reductions (`sum`, `prod`, `maximum`, `minimum`, `mapreduce`, `extrema`)
=============================================================================#

@inline _batch_init_tangent(w::Val, nt::NamedTuple, dnt) = haskey(nt, :init) ?
                                                           tangent_getfield_batch(
    w, nt.init, dnt, :init) : nothing

@inline _mapped_batch(::Val, ::typeof(identity), ::Nothing, x, dx) = (x, dx)
@inline function _mapped_batch(w::Val, f::F, df, x, dx) where {F}
    bc = Base.Broadcast.broadcasted(f, x)
    d = StructTangent{_BC}((nothing, df, (dx,), nothing))
    kbc = is_gpu_array(x) && dx !== nothing ?
          _try_products(w, bc, d, _batch_plan_operands) :
          nothing
    return kbc === nothing ? _jvp_materialize_batch(w, bc, d) :
           _materialize_inline_batch(w, kbc)
end

@inline function _jvp_mapreduce_batch(w::Val{B}, f::F, df, op::O, x, dx, nt::NamedTuple,
        dinit = nothing) where {B,F,O}
    if _is_sum(op) && isempty(nt) && df === nothing && f isa _Derived &&
       _is_host_array(typeof(x)) && x isa StridedArray{<:Base.IEEEFloat} &&
       dx isa TangentBatch{B,<:StridedArray{eltype(x)}}
        return _sum_products(_tangent_kernel(Val((true,)), _as_fused(f, Val(1))), x,
            _batch_bc_operand(w, dx))
    end
    if isempty(x)
        y0 = mapreduce(_plain_function(f), op, x; nt...)
        return (y0,
            TangentBatch(ntuple(
                b -> last(_reduced_nothing(f, op, x, nt, _lane(dinit, b))), w)))
    end
    v, dv = _mapped_batch(w, f, df, x, dx)
    y = mapreduce(identity, op, v; nt...)
    dv === nothing && dinit === nothing && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> _reduced_tangent(op, v, _lane(dv, b), y, nt, _lane(dinit, b)), w)))
end
@inline function _jvp_mapreduce_batch(w::Val, f::Base.ExtremaMap, df,
        ::typeof(Base._extrema_rf), x, dx, nt::NamedTuple, dinit = nothing)
    return _jvp_extrema_batch(
        w, f.f, tangent_getfield_batch(w, f.f, df, :f), x, dx, nt, dinit)
end
@inline function _jvp_extrema_batch(w::Val{B}, f::F, df, x, dx, nt::NamedTuple,
        dinit = nothing) where {B,F}
    v, dv = _mapped_batch(w, f, df, x, dx)
    y = extrema(v; nt...)
    dv === nothing && dinit === nothing && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> _extrema_tangent(v, _lane(dv, b), y, nt, _lane(dinit, b)), w)))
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
