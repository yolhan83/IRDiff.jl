#=============================================================================
 Reverse-pass runtime primitives, Stack/Tape, Dict/IdDict, QR & float_parts
=============================================================================#

@inline forward_rule(::Val{B}, ::typeof(_logdet),
xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B} = forward_rule(Val(B), logdet, xs, dxs)

const _BatchRealQ = Union{
    LinearAlgebra.QRCompactWYQ{<:AbstractFloat,<:Matrix},
    LinearAlgebra.QRPackedQ{<:AbstractFloat,<:Matrix}
}
@inline function forward_rule(
        ::Val{B}, ::typeof(_qr), xs::Tuple{StridedMatrix}, dxs::Tuple) where {B}
    F = _qr(xs[1])
    dA = dxs[1]
    dA === nothing && return (F, nothing)
    return (F, TangentBatch(ntuple(b -> _qr_tangent(F, @inbounds(dA.vals[b])), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_qmul), xs::Tuple{_BatchRealQ,Any}, dxs::Tuple) where {B}
    Q, X = xs
    Y = _qmul(Q, X)
    dQ, dX = dxs
    (dQ === nothing && dX === nothing) && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(Val(B)) do b
            dQb = _lane(dQ, b)
            dY = _tadd(_lane(dX, b),
                dQb === nothing ? nothing : _skew_mul(tril(_qr_factors(dQb), -1), X))
            _qmul(Q, dY)
        end))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_qtmul), xs::Tuple{_BatchRealQ,Any}, dxs::Tuple) where {B}
    Q, X = xs
    Y = _qtmul(Q, X)
    dQ, dX = dxs
    (dQ === nothing && dX === nothing) && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(Val(B)) do b
            dQb = _lane(dQ, b)
            dXb = _lane(dX, b)
            turn = dQb === nothing ? nothing : -_skew_mul(tril(_qr_factors(dQb), -1), Y)
            _tadd(dXb === nothing ? nothing : _qtmul(Q, dXb), turn)
        end))
end

@inline function forward_rule(
        w::Val, ::typeof(similar), xs::Tuple{Array{<:Base.IEEEFloat}}, dxs::Tuple)
    y = similar(xs[1])
    return (y, zero_tangent_batch(w, y))
end

@inline function forward_rule(::Val{B}, ::typeof(prim_getindex_rev!),
        xs::_ScalarIndexUpdate, dxs::Tuple) where {B}
    prim_getindex_rev!(xs...)
    idx = Base.tail(Base.tail(xs))
    ntuple(b -> _add_index_tangent!(_lane(dxs[1], b), _lane(dxs[2], b), idx...), Val(B))
    return (nothing, nothing)
end

@inline function forward_rule(::Val{B}, ::typeof(prim_setindex_rev!),
        xs::_ScalarIndexTake, dxs::Tuple) where {B}
    y = prim_setindex_rev!(xs...)
    dxs[2] === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> _take_index_tangent(xs, _lane(dxs[2], b)), Val(B))))
end

@inline function forward_rule(
        ::Val{B}, ::typeof(_sum_abs2_rev!), xs::Tuple, dxs::Tuple) where {B}
    _sum_abs2_rev!(xs...)
    ntuple(
        b -> _sum_abs2_tangent!(xs, _lane(dxs[1], b), _lane(dxs[2], b),
            _lane(dxs[3], b)),
        Val(B))
    return (nothing, nothing)
end

@inline function forward_rule(::Val{B}, ::typeof(prim_sum_rev!),
        xs::_ScalarSumUpdate, dxs::Tuple) where {B}
    prim_sum_rev!(xs...)
    ntuple(b -> _add_sum_tangent!(_lane(dxs[1], b), _lane(dxs[3], b)), Val(B))
    return (nothing, nothing)
end

@inline function forward_rule(::Val{B}, ::typeof(_acquire_shadow!),
        xs::Tuple{Stack,_ScratchArray}, dxs::Tuple) where {B}
    y = _acquire_shadow!(xs...)
    dxs[1] === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> _acquire_shadow!(_lane(dxs[1], b), xs[2]), Val(B))))
end

# Stack & Tape operations (SecondOrder: AutoIRDiffForward over AutoIRDiff!)
for read in (get_stack, _return_shadow)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($read), xs::Tuple{Tape,Val}, dxs::Tuple) where {B}
        y = $read(xs...)
        dxs[1] === nothing && return (y, nothing)
        return (y,
            TangentBatch(ntuple(
                b -> to_tangent(y, $read(_lane(dxs[1], b), xs[2])), Val(B))))
    end
end

@inline function forward_rule(
        w::Val{B}, ::Type{_BCShadow}, xs::Tuple{Tuple}, dxs::Tuple) where {B}
    y = _BCShadow(xs[1])
    dxs[1] === nothing && return (y, nothing)
    d = to_tangent_batch(w, xs[1], dxs[1])
    return (y, d === nothing ? nothing : TangentBatch(map(_BCShadow, d.vals)))
end

@inline function forward_rule(
        ::Val{B}, ::typeof(zero_shadow!), xs::Tuple{_ScratchArray}, dxs::Tuple) where {B}
    y = zero_shadow!(xs[1])
    dxs[1] === nothing || ntuple(b -> zero_shadow!(_lane(dxs[1], b)), Val(B))
    return (y, dxs[1])
end

@inline function forward_rule(
        ::Val{B}, ::typeof(push_tape!), xs::Tuple{Stack,Any}, dxs::Tuple) where {B}
    push_tape!(xs[1], xs[2])
    ds, dv = dxs[1], dxs[2]
    if ds === nothing
        dv === nothing || _throw_const_write()
    else
        for b in 1:B
            push_tape!(@inbounds(ds.vals[b]), to_component(xs[2], _lane(dv, b)))
        end
    end
    return (nothing, nothing)
end
@inline function forward_rule(w::Val{B}, ::typeof(_getindex_inbounds),
        xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) where {B}
    return @inbounds forward_rule(w, getindex, xs, dxs)
end
for f in (pop_tape!, peek_tape)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{Stack}, dxs::Tuple) where {B}
        x = $f(xs[1])
        ds = dxs[1]
        ds === nothing && return (x, nothing)
        xs_b = ntuple(b -> $f(@inbounds(ds.vals[b])), Val(B))
        return (x, _is_fwd_inactive(typeof(x)) ? nothing : TangentBatch(xs_b))
    end
end
# A dynamic push reserves a full record at once. Keep geometric growth
# when the trip count is unknown, just as in push_tape!.
@inline function forward_rule(::Val{B}, ::typeof(push_tape!),
        xs::Tuple{Stack,Any,_Interleaved}, ds::Tuple) where {B}
    s, x = xs
    if ds[1] === nothing
        ds[2] === nothing || _throw_const_write()
        return (push_tape!(s, x), nothing)
    end
    i = s.ptr + 1
    a = s.data
    if i + B > length(a)
        resize!(a, max(i + B, 8, 2 * length(a)))
    end
    s.ptr = i + B
    @inbounds a[i] = x
    @inbounds for b in 1:B
        a[i + b] = to_component(x, _lane(ds[2], b))
    end
    return (nothing, nothing)
end

@inline function forward_rule(w::Val{B}, ::typeof(pop_tape!),
        xs::Tuple{Stack,_Interleaved}, ds::Tuple) where {B}
    s = xs[1]
    ds[1] === nothing && return (pop_tape!(s), nothing)
    i = s.ptr - B
    s.ptr = i - 1
    a = s.data
    return (@inbounds(a[i]), TangentBatch(ntuple(b -> @inbounds(a[i + b]), w)))
end

# The stack cursor counts physical elements. Return a logical record index
# so offsets of nested blocks are independent of the batch width.
for f in (_advance_tape!, _retreat_tape!)
    @eval @inline function forward_rule(::Val{B}, ::typeof($f),
            xs::Tuple{Stack,Int,_Interleaved}, ds::Tuple) where {B}
        width = ds[1] === nothing ? 1 : B + 1
        return (div($f(xs[1], xs[2] * width), width), nothing)
    end
end

@inline function forward_rule(::Val{B}, ::typeof(_store_entry!),
        xs::Tuple{Vector,Int,Int,Int,Int,Any,_Interleaved}, ds::Tuple) where {B}
    if ds[1] === nothing
        ds[6] === nothing || _throw_const_write()
        _store_entry!(xs...)
    else
        a, base, lo, iv, st, x = xs
        i = 1 + (base + div(iv - lo, st)) * (B + 1)
        @inbounds a[i] = x
        @inbounds for b in 1:B
            a[i + b] = to_component(x, _lane(ds[6], b))
        end
    end
    return (nothing, nothing)
end

@inline function forward_rule(w::Val{B}, ::typeof(_load_entry),
        xs::Tuple{Vector,Int,Int,Int,_Interleaved}, ds::Tuple) where {B}
    ds[1] === nothing && return (_load_entry(xs...), nothing)
    a, base, n, k = xs
    i = 1 + (base + n - k - 1) * (B + 1)
    return (@inbounds(a[i]), TangentBatch(ntuple(b -> @inbounds(a[i + b]), w)))
end

for (f, args) in ((push_tape!, Tuple{Stack,Any,_Interleaved}),
    (pop_tape!, Tuple{Stack,_Interleaved}),
    (_advance_tape!, Tuple{Stack,Int,_Interleaved}),
    (_retreat_tape!, Tuple{Stack,Int,_Interleaved}),
    (_store_entry!, Tuple{Vector,Int,Int,Int,Int,Any,_Interleaved}),
    (_load_entry, Tuple{Vector,Int,Int,Int,_Interleaved}))
    @eval @inline function forward_rule(::typeof($f), xs::$args, ds::Tuple)
        y, d = forward_rule(Val(1), $f, xs, ds)
        return (y, _lane(d, 1))
    end
end

for f in (_advance_tape!, _retreat_tape!)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{Stack,Int}, dxs::Tuple) where {B}
        ds = dxs[1]
        ds === nothing || ntuple(b -> $f(@inbounds(ds.vals[b]), xs[2]), Val(B))
        return ($f(xs...), nothing)
    end
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_tape_data), xs::Tuple{Stack}, dxs::Tuple) where {B}
    y = _tape_data(xs[1])
    ds = dxs[1]
    ds === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> _tape_data(@inbounds(ds.vals[b])), Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(_store_entry!),
        xs::Tuple{Vector,Int,Int,Int,Int,Any}, dxs::Tuple) where {B}
    _store_entry!(xs...)
    dv, dx = dxs[1], dxs[6]
    if dv === nothing
        dx === nothing || _throw_const_write()
    else
        for b in 1:B
            _store_entry!(@inbounds(dv.vals[b]), xs[2], xs[3], xs[4], xs[5],
                to_component(xs[6], _lane(dx, b)))
        end
    end
    return (nothing, nothing)
end
@inline function forward_rule(::Val{B}, ::typeof(_load_entry),
        xs::Tuple{Vector,Int,Int,Int}, dxs::Tuple) where {B}
    x = _load_entry(xs...)
    dv = dxs[1]
    (dv === nothing || _is_fwd_inactive(typeof(x))) && return (x, nothing)
    return (x,
        TangentBatch(ntuple(
            b -> _load_entry(@inbounds(dv.vals[b]), xs[2], xs[3], xs[4]), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(sizehint_tape!), xs::Tuple{Stack,Int}, dxs::Tuple) where {B}
    sizehint_tape!(xs...)
    ds = dxs[1]
    ds === nothing || ntuple(b -> sizehint_tape!(@inbounds(ds.vals[b]), xs[2]), Val(B))
    return (xs[1], ds)
end
@inline function forward_rule(::Val{B}, ::typeof(_acquire_subtape!),
        xs::Tuple{Stack,TapeLayout}, dxs::Tuple) where {B}
    t = _acquire_subtape!(xs...)
    ds = dxs[1]
    ds === nothing && return (t, nothing)
    ts = ntuple(b -> _acquire_subtape!(@inbounds(ds.vals[b]), xs[2]), Val(B))
    return (t, _is_fwd_inactive(typeof(t)) ? nothing : TangentBatch(ts))
end

# Memory / shadow / deepcopy runtime primitives
@inline function forward_rule(
        ::Val{B}, ::typeof(_arbitrary_value), xs::Tuple{Type}, dxs::Tuple) where {B}
    y = _arbitrary_value(xs[1])
    forward_tangent_type(typeof(y)) === Nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(_ -> _arbitrary_value(xs[1]), Val(B))))
end
for f in _UNSETINDEX_FUNCTIONS
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple, dxs::Tuple) where {B}
        y = _unsetindex!(xs...)
        dA = dxs[1]
        if dA !== nothing
            rest = Base.tail(xs)
            ntuple(b -> _unsetindex!(@inbounds(dA.vals[b]), rest...), Val(B))
        end
        return (y, dA)
    end
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_save_memory), xs::Tuple, dxs::Tuple) where {B}
    lanes = ntuple(b -> map((x, dx) -> _save_tangent(x, _lane(dx, b)), xs, dxs), Val(B))
    return (_save_memory(xs...), TangentBatch(lanes))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_restore_memory!), xs::Tuple{Tuple}, dxs::Tuple) where {B}
    _restore_memory!(xs[1])
    d = dxs[1]
    d === nothing || ntuple(b -> _restore_tangents!(_lane(d, b)), Val(B))
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(make_shadow), xs::Tuple{Any}, dxs::Tuple) where {B}
    y = make_shadow(xs[1])
    return (y, zero_tangent_batch(Val(B), y))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_zero_immutable_shadow), xs::Tuple{Any}, dxs::Tuple) where {B}
    y = _zero_immutable_shadow(xs[1])
    return (y, zero_tangent_batch(Val(B), y))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_add_copy!), xs::Tuple{Any,Any}, dxs::Tuple) where {B}
    _add_copy!(xs...)
    dxs[2] === nothing && return (nothing, nothing)
    dxs[1] === nothing && _throw_const_write()
    ntuple(b -> _add_copy!(@inbounds(dxs[1].vals[b]), @inbounds(dxs[2].vals[b])), Val(B))
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_clear_copy!), xs::Tuple{Any}, dxs::Tuple) where {B}
    _clear_copy!(xs[1])
    dxs[1] === nothing || ntuple(b -> _clear_copy!(@inbounds(dxs[1].vals[b])), Val(B))
    return (nothing, nothing)
end
@inline forward_rule(
::Val{B}, ::typeof(_deepcopy), xs::Tuple{Any}, dxs::Tuple) where {B} = forward_rule(
    Val(B), deepcopy, xs, dxs)

# Dict & IdDict operations (primal mutated ONCE, all `B` tangent dicts kept in sync!)
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_new), xs::Tuple{Type}, ::Tuple) where {B}
    y = _dict_new(xs[1])
    return (y, TangentBatch(ntuple(_ -> _dict_new(xs[1]), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_value), xs::Tuple{Dict,Int}, dxs::Tuple) where {B}
    d, i = xs
    v = _dict_value(d, i)
    dd = dxs[1]
    dd === nothing && return (v, nothing)
    ntuple(b -> _check_layout(d, @inbounds(dd.vals[b])), Val(B))
    _is_fwd_inactive(typeof(v)) && return (v, nothing)
    return (v, TangentBatch(ntuple(b -> _dict_value(@inbounds(dd.vals[b]), i), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_value), xs::Tuple{IdDict,Any}, dxs::Tuple) where {B}
    v = _dict_value(xs...)
    dd = dxs[1]
    (dd === nothing || _is_fwd_inactive(typeof(v))) && return (v, nothing)
    return (v, TangentBatch(ntuple(b -> _dict_value(@inbounds(dd.vals[b]), xs[2]), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_set!), xs::Tuple{Dict{K,V},Any,Any}, dxs::Tuple) where {
        B,K,V}
    d, v, key = xs
    dd, dv, dkey = dxs
    dkey === nothing ||
        throw(ArgumentError("IRDiff forward mode cannot differentiate the keys of a `Dict`"))
    if dd === nothing
        dv === nothing || _throw_const_write()
        _dict_set!(d, v, key)
    else
        ntuple(b -> _check_layout(d, @inbounds(dd.vals[b])), Val(B))
        _dict_set!(d, v, key)
        ntuple(b -> _dict_set!(@inbounds(dd.vals[b]), to_component(v, _lane(dv, b)), key),
            Val(B))
    end
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_set!), xs::Tuple{IdDict,Any,Any}, dxs::Tuple) where {B}
    d, v, key = xs
    dd, dv, _ = dxs
    _dict_set!(d, v, key)
    if dd !== nothing
        ntuple(b -> _dict_set!(@inbounds(dd.vals[b]), to_component(v, _lane(dv, b)), key),
            Val(B))
    elseif dv !== nothing
        _throw_const_write()
    end
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_delete!), xs::Tuple{Dict,Int}, dxs::Tuple) where {B}
    d, i = xs
    dd = dxs[1]
    if dd !== nothing
        ntuple(Val(B)) do b
            ddb = @inbounds dd.vals[b]
            _check_layout(d, ddb)
            _dict_delete!(ddb, i)
        end
    end
    _dict_delete!(d, i)
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_delete!), xs::Tuple{IdDict,Any}, dxs::Tuple) where {B}
    _dict_delete!(xs...)
    dd = dxs[1]
    dd === nothing || ntuple(b -> _dict_delete!(@inbounds(dd.vals[b]), xs[2]), Val(B))
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_empty!), xs::Tuple{Dict}, dxs::Tuple) where {B}
    _dict_empty!(xs[1])
    dd = dxs[1]
    dd === nothing || ntuple(b -> _dict_empty!(@inbounds(dd.vals[b])), Val(B))
    return (nothing, nothing)
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dict_empty!), xs::Tuple{IdDict}, dxs::Tuple) where {B}
    _dict_empty!(xs[1])
    dd = dxs[1]
    dd === nothing || ntuple(b -> _dict_empty!(@inbounds(dd.vals[b])), Val(B))
    return (nothing, nothing)
end
