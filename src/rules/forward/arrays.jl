#=============================================================================
 Arrays: indexing and structural functions (the same operation applies to the tangent)
=============================================================================#

Base.@propagate_inbounds function forward_rule(
        ::typeof(getindex), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple)
    idx = Base.tail(xs)
    y = getindex(xs[1], idx...)
    return (y, _tangent_getindex(y, dxs[1], idx...))
end
@inline _tangent_getindex(y, ::Nothing, idx...) = nothing
# The primal `getindex` has already checked the bounds
@inline _tangent_getindex(y, dA, idx...) = _component_tangent(
    y, @inbounds getindex(dA, idx...))

Base.@propagate_inbounds function forward_rule(
        ::typeof(setindex!), xs::Tuple{AbstractArray,Any,Vararg}, dxs::Tuple)
    A, v = xs[1], xs[2]
    idx = Base.tail(Base.tail(xs))
    dxs[1] === nothing && _check_const_write(dxs[2])
    setindex!(A, v, idx...)
    dxs[1] === nothing || _tangent_setindex!(dxs[1], v, dxs[2], idx...)
    return (A, dxs[1])
end
@inline function _zero_slice!(dst::AbstractArray{T}, src) where {T}
    if isconcretetype(T) && T <: Number
        return fill!(dst, zero(T))
    end
    for (id, is) in zip(eachindex(dst), eachindex(src))
        isassigned(src, is) && (@inbounds dst[id] = _zero_element(src[is]))
    end
    return dst
end
@inline function _zero_elements(x::AbstractVector{T}) where {T}
    if isconcretetype(T) && T <: Number
        return fill!(similar(x), zero(T))
    end
    dx = similar(x)
    for i in eachindex(x)
        isassigned(x, i) && (@inbounds dx[i] = _zero_element(x[i]))
    end
    return dx
end
@inline function _tangent_setindex!(dA, v, dv, idx...)
    if _all_scalar_indices(idx...)
        @inbounds dA[idx...] = _to_element(convert(eltype(dA), v), dv)
    elseif dv === nothing
        _zero_slice!(view(dA, idx...), v)
    else
        @inbounds dA[idx...] = dv
    end
    return nothing
end

@inline _apply_linear(f, ::Nothing, rest...) = nothing
@inline _apply_linear(f, dx, rest...) = f(dx, rest...)

for f in (view, Base.maybeview, reshape, vec, permutedims,
    copy, transpose, adjoint, cumsum, reverse,
    repeat, circshift, diff)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) = (
        $f(xs...), _apply_linear($f, dxs[1], Base.tail(xs)...))
end
for f in (conj, real, imag, +, -)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{AbstractArray}, dxs::Tuple) = (
        $f(xs[1]), $f(dxs[1]))
end
@inline forward_rule(::typeof(deepcopy), xs::Tuple{Any}, dxs::Tuple) = (
    deepcopy(xs[1]), dxs[1] === nothing ? nothing : deepcopy(dxs[1]))

for f in (vcat, hcat)
    @eval @inline function forward_rule(::typeof($f), xs::Tuple{Any,Vararg}, dxs::Tuple)
        y = $f(xs...)
        return (y, to_tangent(y, $f(map(_cat_tangent, xs, dxs)...)))
    end
end
@inline _cat_tangent(x, dx) = dx === nothing ? zero(x) : dx

@inline function forward_rule(::typeof(fill!), xs::Tuple{AbstractArray,Number}, dxs::Tuple)
    dxs[1] === nothing && _check_const_write(dxs[2])
    fill!(xs[1], xs[2])
    if dxs[1] !== nothing
        fill!(dxs[1], _to_element(convert(eltype(dxs[1]), xs[2]), dxs[2]))
    end
    return (xs[1], dxs[1])
end

# Reverse the same interval of each tangent, leaving the other entries intact.
const _ReverseArgs = Tuple{AbstractVector,Vararg{Integer}}
@inline function forward_rule(::typeof(reverse!), xs::_ReverseArgs, dxs::Tuple)
    y = reverse!(xs...)
    dx = dxs[1]
    dx === nothing || reverse!(dx, Base.tail(xs)...)
    return (y, dx)
end

@inline function forward_rule(
        ::typeof(copyto!), xs::Tuple{AbstractArray,AbstractArray}, dxs::Tuple)
    ddst, dsrc = dxs
    if ddst === nothing
        _check_const_write(dsrc)
        return (copyto!(xs[1], xs[2]), nothing)
    end
    copyto!(xs[1], xs[2])
    if dsrc === nothing
        n = length(xs[2])
        n == length(ddst) ? _zero_slice!(ddst, xs[2]) :
        _zero_slice!(view(ddst, firstindex(ddst):(firstindex(ddst) + n - 1)), xs[2])
    else
        copyto!(ddst, dsrc)
    end
    return (xs[1], ddst)
end
@inline function forward_rule(::typeof(copyto!),
        xs::Tuple{AbstractArray,Integer,AbstractArray,Integer,Integer}, dxs::Tuple)
    dst, d0, src, s0, n = xs
    ddst, dsrc = dxs[1], dxs[3]
    if ddst === nothing
        dsrc === nothing || _check_const_write(view(dsrc, s0:(s0 + n - 1)))
        return (copyto!(dst, d0, src, s0, n), nothing)
    end
    copyto!(dst, d0, src, s0, n)
    if dsrc === nothing
        _zero_slice!(view(ddst, d0:(d0 + n - 1)), view(src, s0:(s0 + n - 1)))
    else
        copyto!(ddst, d0, dsrc, s0, n)
    end
    return (dst, ddst)
end

# Growable vectors: the tangent must keep the same length as the primal
for f in (resize!, deleteat!, sizehint!, empty!)
    @eval @inline function forward_rule(
            ::typeof($f), xs::Tuple{AbstractVector,Vararg}, dxs::Tuple)
        n = length(xs[1])
        $f(xs...)
        if dxs[1] !== nothing
            $f(dxs[1], Base.tail(xs)...)
            for i in (n + 1):length(dxs[1])
                isassigned(xs[1], i) && (@inbounds dxs[1][i] = _zero_element(xs[1][i]))
            end
        end
        return (xs[1], dxs[1])
    end
end
for f in (pop!, popfirst!)
    @eval @inline function forward_rule(::typeof($f), xs::Tuple{AbstractVector}, dxs::Tuple)
        y = $f(xs[1])
        return (y, dxs[1] === nothing ? nothing : _component_tangent(y, $f(dxs[1])))
    end
end
for f in (push!, pushfirst!)
    @eval @inline function forward_rule(
            ::typeof($f), xs::Tuple{AbstractVector,Any}, dxs::Tuple)
        dxs[1] === nothing && _check_const_write(dxs[2])
        $f(xs[1], xs[2])
        if dxs[1] !== nothing
            $f(dxs[1], _to_element(convert(eltype(xs[1]), xs[2]), dxs[2]))
        end
        return (xs[1], dxs[1])
    end
end
@inline function forward_rule(
        ::typeof(insert!), xs::Tuple{AbstractVector,Integer,Any}, dxs::Tuple)
    dxs[1] === nothing && _check_const_write(dxs[3])
    insert!(xs...)
    if dxs[1] !== nothing
        insert!(dxs[1], xs[2], _to_element(convert(eltype(xs[1]), xs[3]), dxs[3]))
    end
    return (xs[1], dxs[1])
end
for f in (append!, prepend!)
    @eval @inline function forward_rule(
            ::typeof($f), xs::Tuple{AbstractVector,AbstractVector}, dxs::Tuple)
        dxs[1] === nothing && _check_const_write(dxs[2])
        # Before the change: both may be the same vector
        items = dxs[1] === nothing ? nothing :
                dxs[2] === nothing ? _zero_elements(xs[2]) : to_component(xs[2], dxs[2])
        $f(xs[1], xs[2])
        if dxs[1] !== nothing
            $f(dxs[1], items)
        end
        return (xs[1], dxs[1])
    end
end
