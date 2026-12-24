#=============================================================================
 Floating-point ranges
=============================================================================#

# The constructors of floating-point ranges search for a nearby rational start and step, so that the
# derivative cannot be read off their code. The tangent of a range is the range of the tangents.
@inline function _range_tangent(r::T, dstart, dstep) where {V,R,S,T<:StepRangeLen{V,R,S}}
    ds = _tangent_or_zero(step(r), dstep)
    dref = muladd(r.offset - 1, ds, _tangent_or_zero(first(r), dstart))
    return T(R(dref), S(ds), length(r), r.offset)
end
@inline _tangent_or_zero(x, ::Nothing) = zero(x)
@inline _tangent_or_zero(x, dx) = dx

@inline function forward_rule(
        ::typeof(Base.range_start_stop_length), xs::Tuple{T,T,Integer},
        dxs::Tuple) where {T<:Base.IEEEFloat}
    r = Base.range_start_stop_length(xs...)
    da, db = _tangent_or_zero(xs[1], dxs[1]), _tangent_or_zero(xs[2], dxs[2])
    return (r, _range_tangent(r, da, (db - da) / max(xs[3] - 1, 1)))
end
@inline function forward_rule(
        ::typeof(Base.range_start_step_length), xs::Tuple{T,T,Integer},
        dxs::Tuple) where {T<:Base.IEEEFloat}
    r = Base.range_start_step_length(xs...)
    return (r, _range_tangent(r, dxs[1], dxs[2]))
end
@inline function forward_rule(
        ::Colon, xs::Tuple{T,T,T}, dxs::Tuple) where {T<:Base.IEEEFloat}
    r = (:)(xs...)
    return (r, _range_tangent(r, dxs[1], dxs[2]))
end
