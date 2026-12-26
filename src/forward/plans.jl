# Forward mode: tape-free transform of `StructuredIRCode`, plans and public API
#
# The generated closure computes values and tangents in a single pass, with the calling convention
#     oc(f, x1, ..., xn, df, dx1, ..., dxn) -> (y, dy)
# A value is active exactly when it has a tangent of static type other than `Nothing`; for values carried
# by loops this is decided by propagating known tangent dependencies before emission, with retries for unknown rules.

#=============================================================================
 Plans
=============================================================================#

"""
    _ForwardClosure(oc)

Calls `oc` with a trailing `true`, which every generated closure takes and ignores.

Julia 1.13 miscompiles statically dispatched calls to an `OpaqueClosure` when neither its return value nor any
of its arguments is stored unboxed (the callee uses the generic calling convention, the caller the specialized
one), which corrupts the arguments. An isbits argument rules this case out.
"""
struct _ForwardClosure{O<:Core.OpaqueClosure} <: _AbstractForwardClosure
    oc::O
end
@inline (c::_ForwardClosure)(args::Vararg{Any,N}) where {N} = c.oc(args..., true)

# Type of the result of a `_ForwardClosure` or `_RecursiveClosure`
function _closure_result_type(C::TypeRef)::Type
    while !(C.type <: Core.OpaqueClosure)
        C = TypeRef(_params(C.type)[1])
    end
    return _params(C.type)[2]
end

_flags(@nospecialize(mask::Tuple)) = Bool[getfield(mask, i)::Bool for i in 1:nfields(mask)]

# Type of the closure that differentiates a function `F(types...)::R` with respect to the arguments in `mask`
function _forward_closure_type(
        types::TypeList, @nospecialize(mask::Tuple), @nospecialize(R), width::Int = 1)
    flags = _flags(mask)
    tangent_types = _map_types(
        i -> flags[i] ? forward_tangent_type(types[i].type, width) : Nothing, eachindex(types))
    return _ForwardClosure{Core.OpaqueClosure{
        Tuple{_raw_types(types)...,_raw_types(tangent_types)...,Bool},
        Tuple{R,forward_tangent_type(R, width)}}}
end

"""
    ForwardADPlan

Compiled forward-mode plan for one call signature and one set of active arguments
(`mask[1]` refers to the function itself).
"""
struct ForwardADPlan{C<:_ForwardClosure,Mask<:Tuple} <: AbstractForwardADPlan
    tt::TypeRef
    world_age::UInt
    mask::Mask
    config::IRDiffConfig
    closure::C
    tangent_closure::C
    mc::MistyClosure          # `closure` with its IR, for inspection
    ret_type::TypeRef
end

const _FWD_PLAN_CACHE = Dict{_Key,_CachedPlan}()
function _clear_forward_plans!()
    empty!(_FWD_PLAN_CACHE)
    empty!(_CHECKED_FORWARD_PLANS)
    return nothing
end

# Filled once the enclosing plan is compiled: lets a recursive function call its own forward plan.
mutable struct _RecursiveClosure{C<:_ForwardClosure}
    used::Bool
    closure::C
    _RecursiveClosure{C}() where {C} = new{C}(false)
end
@inline (c::_RecursiveClosure{C})(args::Vararg{Any,N}) where {C,N} = (c.closure::C)(args...)
# A recursive forward plan captures this cell before `compile.jl` fills `closure`.
# IR passes that copy `StructuredIRCode` (e.g. `_reorder_sums`) must keep the same cell
# rather than cloning an unfilled copy.
Base.deepcopy_internal(c::_RecursiveClosure, ::IdDict) = c

# Which arguments are active
const _Mask = Tuple{Vararg{Bool}}

# By signature or source of an opaque closure, and activity of the arguments
const _InProgress = Dict{_Key,_RecursiveClosure}
