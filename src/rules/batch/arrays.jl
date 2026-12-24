#=============================================================================
 Arrays: indexing, mutation, and structural functions
=============================================================================#

Base.@propagate_inbounds function forward_rule(
        ::Val{B}, ::typeof(getindex), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) where {B}
    idx = Base.tail(xs)
    y = getindex(xs[1], idx...)
    return _index_pair(Val(B), y, dxs[1], idx...)
end
# Specialize on the element read from an array of unions so inference
# keeps the pair (value, tangent) for each element type.
@inline function _index_pair(w, y::Y, d, idx...) where {Y}
    return (y, _tangent_getindex_batch(w, y, d, idx...))
end
@inline _tangent_getindex_batch(::Val{B}, y, ::Nothing, idx...) where {B} = nothing
@inline function _tangent_getindex_batch(
        ::Val{B}, y::Y, dA::TangentBatch{B}, idx...) where {B,Y}
    _is_fwd_inactive(Y) && return nothing
    return TangentBatch(ntuple(
        b -> @inbounds(getindex(@inbounds(dA.vals[b]), idx...))::Y, Val(B)))
end

Base.@propagate_inbounds function forward_rule(::Val{B}, ::typeof(setindex!),
        xs::Tuple{AbstractArray,Any,Vararg}, dxs::Tuple) where {B}
    A, v = xs[1], xs[2]
    idx = Base.tail(Base.tail(xs))
    setindex!(A, v, idx...)
    _tangent_setindex_batch!(Val(B), dxs[1], v, dxs[2], idx...)
    return (A, dxs[1])
end
@inline _tangent_setindex_batch!(
::Val{B}, ::Nothing, v, ::Nothing, idx...) where {B} = nothing
@inline _tangent_setindex_batch!(
::Val{B}, ::Nothing, v, dv, idx...) where {B} = _check_const_write(dv)
@inline function _tangent_setindex_batch!(
        ::Val{B}, dA::TangentBatch{B}, v, dv, idx...) where {B}
    if _all_scalar_indices(idx...)
        v_el = convert(eltype(@inbounds dA.vals[1]), v)
        ntuple(Val(B)) do b
            @inbounds dA.vals[b][idx...] = _to_element(v_el, _lane(dv, b))
        end
    elseif dv === nothing
        ntuple(Val(B)) do b
            _zero_slice!(view(@inbounds(dA.vals[b]), idx...), v)
        end
    else
        ntuple(Val(B)) do b
            @inbounds dA.vals[b][idx...] = _lane(dv, b)
        end
    end
    return nothing
end

for f in (view, Base.maybeview, reshape, vec, permutedims,
    copy, transpose, adjoint, cumsum, reverse,
    repeat, circshift, diff)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) where {B}
        y = $f(xs...)
        dA = dxs[1]
        dA === nothing && return (y, nothing)
        rest = Base.tail(xs)
        return (y, TangentBatch(ntuple(b -> $f(@inbounds(dA.vals[b]), rest...), Val(B))))
    end
end
for f in (conj, real, imag, +, -)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractArray}, dxs::Tuple) where {B}
        y = $f(xs[1])
        dA = dxs[1]
        dA === nothing && return (y, nothing)
        return (y, TangentBatch(ntuple(b -> $f(@inbounds(dA.vals[b])), Val(B))))
    end
end
@inline function forward_rule(
        ::Val{B}, ::typeof(deepcopy), xs::Tuple{Any}, dxs::Tuple) where {B}
    y = deepcopy(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> deepcopy(_lane(dx, b)), Val(B))))
end
for f in (vcat, hcat)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{Any,Vararg}, dxs::Tuple) where {B}
        y = $f(xs...)
        return (y,
            TangentBatch(ntuple(
                b -> to_tangent(y, $f(map(_cat_tangent, xs, _extract_lane(dxs, b))...)),
                Val(B))))
    end
end

@inline function forward_rule(
        ::Val{B}, ::typeof(fill!), xs::Tuple{AbstractArray,Number}, dxs::Tuple) where {B}
    fill!(xs[1], xs[2])
    dA, dv = dxs[1], dxs[2]
    if dA === nothing
        _check_const_write(dv)
    else
        v_el = convert(eltype(@inbounds dA.vals[1]), xs[2])
        ntuple(Val(B)) do b
            fill!(@inbounds(dA.vals[b]), _to_element(v_el, _lane(dv, b)))
        end
    end
    return (xs[1], dA)
end

@inline function forward_rule(::Val{B}, ::typeof(reverse!),
        xs::_ReverseArgs, dxs::Tuple) where {B}
    y = reverse!(xs...)
    dx = dxs[1]
    dx === nothing || ntuple(b -> reverse!(_lane(dx, b), Base.tail(xs)...), Val(B))
    return (y, dx)
end

@inline function forward_rule(::Val{B}, ::typeof(copyto!),
        xs::Tuple{AbstractArray,AbstractArray}, dxs::Tuple) where {B}
    copyto!(xs[1], xs[2])
    ddst, dsrc = dxs[1], dxs[2]
    if ddst === nothing
        _check_const_write(dsrc)
    elseif dsrc === nothing
        n = length(xs[2])
        ntuple(Val(B)) do b
            db = @inbounds ddst.vals[b]
            n == length(db) ? _zero_slice!(db, xs[2]) :
            _zero_slice!(view(db, firstindex(db):(firstindex(db) + n - 1)), xs[2])
        end
    else
        ntuple(b -> copyto!(@inbounds(ddst.vals[b]), @inbounds(dsrc.vals[b])), Val(B))
    end
    return (xs[1], ddst)
end
@inline function forward_rule(::Val{B}, ::typeof(copyto!),
        xs::Tuple{AbstractArray,Integer,AbstractArray,Integer,Integer},
        dxs::Tuple) where {B}
    dst, d0, src, s0, n = xs
    copyto!(dst, d0, src, s0, n)
    ddst, dsrc = dxs[1], dxs[3]
    if ddst === nothing
        dsrc === nothing ||
            _check_const_write(map(v -> view(v, s0:(s0 + n - 1)), dsrc.vals)...)
    elseif dsrc === nothing
        src_v = view(src, s0:(s0 + n - 1))
        ntuple(b -> _zero_slice!(view(@inbounds(ddst.vals[b]), d0:(d0 + n - 1)), src_v),
            Val(B))
    else
        ntuple(
            b -> copyto!(@inbounds(ddst.vals[b]), d0, @inbounds(dsrc.vals[b]), s0, n),
            Val(B))
    end
    return (dst, ddst)
end

# Growable vectors: primal mutated ONCE, all `B` tangent vectors kept in sync
for f in (resize!, deleteat!, sizehint!, empty!)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractVector,Vararg}, dxs::Tuple) where {B}
        n = length(xs[1])
        $f(xs...)
        dA = dxs[1]
        if dA !== nothing
            rest = Base.tail(xs)
            ntuple(Val(B)) do b
                db = @inbounds dA.vals[b]
                $f(db, rest...)
                for i in (n + 1):length(db)
                    isassigned(xs[1], i) && (@inbounds db[i] = _zero_element(xs[1][i]))
                end
            end
        end
        return (xs[1], dA)
    end
end
for f in (pop!, popfirst!)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractVector}, dxs::Tuple) where {B}
        y = $f(xs[1])
        dA = dxs[1]
        dA === nothing && return (y, nothing)
        ys = ntuple(b -> $f(@inbounds(dA.vals[b])), Val(B))
        return (y, _is_fwd_inactive(typeof(y)) ? nothing : TangentBatch(ys))
    end
end
for f in (push!, pushfirst!)
    @eval @inline function forward_rule(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractVector,Any}, dxs::Tuple) where {B}
        $f(xs[1], xs[2])
        dA, dv = dxs[1], dxs[2]
        if dA === nothing
            _check_const_write(dv)
        else
            v_el = convert(eltype(xs[1]), xs[2])
            ntuple(b -> $f(@inbounds(dA.vals[b]), _to_element(v_el, _lane(dv, b))), Val(B))
        end
        return (xs[1], dA)
    end
end
@inline function forward_rule(::Val{B}, ::typeof(insert!),
        xs::Tuple{AbstractVector,Integer,Any}, dxs::Tuple) where {B}
    insert!(xs...)
    dA, dv = dxs[1], dxs[3]
    if dA === nothing
        _check_const_write(dv)
    else
        v_el = convert(eltype(xs[1]), xs[3])
        ntuple(b -> insert!(@inbounds(dA.vals[b]), xs[2], _to_element(v_el, _lane(dv, b))),
            Val(B))
    end
    return (xs[1], dA)
end
for f in (append!, prepend!)
    @eval @inline function forward_rule(::Val{B}, ::typeof($f),
            xs::Tuple{AbstractVector,AbstractVector}, dxs::Tuple) where {B}
        dA, dv = dxs[1], dxs[2]
        # Before the change: both may be the same vector
        items = dv === nothing ? nothing :
                ntuple(b -> to_component(xs[2], _lane(dv, b)), Val(B))
        zeros = dA === nothing || dv !== nothing ? nothing : _zero_elements(xs[2])
        $f(xs[1], xs[2])
        if dA === nothing
            _check_const_write(dv)
        else
            ntuple(b -> $f(@inbounds(dA.vals[b]), items === nothing ? zeros : items[b]),
                Val(B))
        end
        return (xs[1], dA)
    end
end

for f in (cumsum, reverse, repeat, diff)
    @eval @inline function forward_rule(::Val{B}, ::typeof(Core.kwcall),
            xs::Tuple{NamedTuple,typeof($f),_NumArray}, dxs::Tuple) where {B}
        y = $f(xs[3]; xs[1]...)
        dA = dxs[3]
        dA === nothing && return (y, nothing)
        return (y, TangentBatch(ntuple(b -> $f(@inbounds(dA.vals[b]); xs[1]...), Val(B))))
    end
end
@inline function forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(cat),Vararg}, dxs::Tuple) where {B}
    As = Base.tail(Base.tail(xs))
    dAs = Base.tail(Base.tail(dxs))
    y = cat(As...; xs[1]...)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(
                y, cat(map(_cat_tangent, As, _extract_lane(dAs, b))...; xs[1]...)),
            Val(B))))
end
