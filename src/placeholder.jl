# Values of a variable that is not assigned yet
#
# The tape records the variables of loops and the results of branches, and reading an undefined value is undefined
# behavior. `_arbitrary_value(T)` stands for it: the program never uses it, but it is stored, copied, and gets a shadow
# or a tangent. It must thus be a valid `T`: a null pointer in a field that Julia believes assigned crashes the process.

# Their fields are private to Julia
const _OPAQUE_OBJECTS = Union{
    Core.OpaqueClosure,Task,Method,MethodInstance,Core.CodeInstance,Core.TypeName}

# Tried in this order for a field of abstract type
const _PLACEHOLDER_TYPES = TypeList((
    Nothing, Float64, Int, Symbol, String, typeof(identity), Vector{Float64}, Vector, Array,
    Base.RefValue, Dict))

"""
    _placeholder(T)

Expression that builds a valid value of type `T`, as small as possible, or `nothing` when none is known.
"""
_placeholder(T::TypeRef) = _placeholder!(TypeList(), TypeRef(_extract_type(T.type)))

# `path` holds the types being built: a recursive type has another way out, or no value at all
function _placeholder!(path::TypeList, T::TypeRef)
    T.type === Union{} && return nothing
    Nothing <: T.type && return :(nothing)
    if T.type isa Union
        for S in _union_members(T)
            ex = _placeholder!(path, S)
            ex === nothing || return ex
        end
        return nothing
    end
    if Base.isType(T.type)
        P = TypeRef(_params(T.type)[1])
        return P.type isa TypeVar ? :(Nothing) : QuoteNode(P.type)
    end
    T.type === DataType && return :(Nothing)
    T.type === Symbol && return QuoteNode(:undef)
    T.type === String && return ""
    T.type === Module && return QuoteNode(Core)
    if !Base.isconcretetype(T.type)
        for C in _PLACEHOLDER_TYPES
            S = TypeRef(typeintersect(C.type, T.type))
            S.type !== Union{} && Base.isconcretetype(S.type) &&
                return _placeholder!(path, S)
        end
        return nothing
    end
    T.type <: _OPAQUE_OBJECTS && return nothing
    Base.issingletontype(T.type) && return QuoteNode(T.type.instance)
    T.type === BigFloat && return :(zero(BigFloat))
    T.type <: Array &&
        return Expr(:call, T.type, undef, fill(0, _params(T.type)[2]::Int)...)
    T.type <: GenericMemory && return :($(T.type)(undef, 0))
    T.type <: Core.GenericMemoryRef &&
        return :(Core.memoryrefnew($(fieldtype(T.type, :mem))(undef, 0)))
    isbitstype(T.type) && return :(Ref{$(T.type)}()[])
    isstructtype(T.type) || return nothing

    any(S -> S.type === T.type, path) && return nothing
    push!(path, T.type)
    new = T.type <: Tuple ? Expr(:tuple) : Expr(:new, T.type)
    types = _field_types(T.type)
    complete = true
    # Julia knows that the last fields may be unassigned, and checks them when they are read
    for i in 1:Int(CC.datatype_min_ninitialized(T.type))
        ex = _placeholder!(path, types[i])
        complete = ex !== nothing
        complete || break
        push!(new.args, ex)
    end
    pop!(path)
    return complete ? new : nothing
end

# Objects without a valid value (a field whose abstract type is unknown here) throw when the variable is reached
function _has_placeholder(@nospecialize(T))::Bool
    _placeholder(TypeRef(T)) === nothing || return true
    return Base.isconcretetype(T) && isstructtype(T) && !(T <: _OPAQUE_OBJECTS)
end

@inline _arbitrary_value(::Type{T}) where {T<:Number} = zero(T)
@inline @generated function _arbitrary_value(::Type{T}) where {T}
    ex = _placeholder(TypeRef(T))
    ex === nothing || return ex
    msg = "IRDiff does not support a variable of type $T that is first assigned inside a loop or a branch: \
        assign it before"
    return :(throw(ArgumentError($msg)))
end
