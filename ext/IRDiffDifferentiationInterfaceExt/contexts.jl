#=============================================================================
 Backend Traits
=============================================================================#

DI.check_available(::IRDiff.AutoIRDiff) = true
DI.inplace_support(::IRDiff.AutoIRDiff) = DI.InPlaceSupported()
DI.pullback_performance(::IRDiff.AutoIRDiff) = DI.PullbackFast()

# Second derivatives with a single backend: forward over reverse
function DI.outer(b::IRDiff.AutoIRDiff)
    IRDiff.AutoIRDiffForward(
        b.chainrules_fallback, nothing, b.enzyme_rules, b.chainrules_warn, b.boxes_warn)
end
DI.hvp_mode(b::IRDiff.AutoIRDiff) = DI.hvp_mode(DI.SecondOrder(DI.outer(b), b))

#=============================================================================
 Type-Stable Context Mapping & Tangent Helpers
=============================================================================#

@inline _unwrap_contexts() = ()
@inline _unwrap_contexts(c::DI.Context, rest::Vararg{DI.Context}) = (
    DI.unwrap(c), _unwrap_contexts(rest...)...)

@inline _context_activities() = ()
@inline _context_activities(::DI.Constant, rest::Vararg{DI.Context}) = (
    IRDiff.ACT_CONST, _context_activities(rest...)...)
@inline _context_activities(::DI.Cache, rest::Vararg{DI.Context}) = (
    IRDiff.ACT_DUPLICATED, _context_activities(rest...)...)
@inline _context_activities(::DI.Context, rest::Vararg{DI.Context}) = (
    IRDiff.ACT_CONST, _context_activities(rest...)...)

@inline _copy_tangent(dx::AbstractArray) = copy(dx)
@inline _copy_tangent(dx::Number) = dx
@inline _copy_tangent(dx::Nothing) = nothing
@inline _copy_tangent(dx::Tuple) = map(_copy_tangent, dx)
@inline _copy_tangent(dx::NamedTuple) = map(_copy_tangent, dx)
@inline _copy_tangent(dx::Base.RefValue) = Ref(_copy_tangent(dx[]))
@inline _copy_tangent(dx) = deepcopy(dx)

@inline function _write_tangent!(dst::AbstractArray, src::AbstractArray)
    length(dst) == length(src) || throw(DimensionMismatch(
        "a tangent of size $(size(src)) for a value of size $(size(dst))"))
    copyto!(dst, src)
    return dst
end
@inline function _write_tangent!(dst::AbstractArray, src::Number)
    fill!(dst, src)
    return dst
end
@inline function _write_tangent!(dst::AbstractArray, ::Nothing)
    fill!(dst, zero(eltype(dst)))
    return dst
end
@inline function _write_tangent!(dst::Base.RefValue, src::Base.RefValue)
    dst[] = _copy_tangent(src[])
    return dst
end
@inline function _write_tangent!(dst::Base.RefValue, src)
    dst[] = _copy_tangent(src)
    return dst
end
@inline function _write_tangent!(dst::Tuple, src::Tuple)
    map(_write_tangent!, dst, src)
    return dst
end
@inline function _write_tangent!(dst::NamedTuple, src::NamedTuple)
    map(_write_tangent!, dst, src)
    return dst
end
@inline _write_tangent!(dst, src) = src
# A struct: each of its fields. The numbers of an immutable one cannot be replaced.
@inline @generated function _write_tangent!(dst::T, src::T) where {T}
    (isbitstype(T) || !isstructtype(T) || fieldcount(T) == 0) && return :src
    stmts = map(1:fieldcount(T)) do i
        value = :(_write_tangent!(getfield(dst, $i), getfield(src, $i)))
        ismutabletype(T) && !isconst(T, i) && (value = :(setfield!(dst, $i, $value)))
        :(isdefined(src, $i) && $value)
    end
    return Expr(:block, stmts..., :(return dst))
end
# The cotangent of the output of `f!`, into its shadow
@inline _write_seed!(dst::Union{AbstractArray,Base.RefValue,Tuple,NamedTuple}, src) = _write_tangent!(
    dst, src)
@inline function _write_seed!(dst, src)
    IRDiff.zero_shadow!(dst)
    IRDiff.accumulate_tangent!(dst, src)
    return nothing
end
