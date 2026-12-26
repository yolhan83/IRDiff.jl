#=============================================================================
 Constant memory that the program overwrites

 The reverse of `y = x .* c` reads `c`: when the program modifies `c` afterwards, its content is recorded first, and
 written back by the reverse pass.
=============================================================================#

# A global object, or the variable that holds it, as an operand of the generated code. Copies of this code
# (`copy(::StructuredIRCode)`) copy the objects that it holds: they have to keep this one.
struct _SharedObject{T}
    value::T
end
Base.deepcopy_internal(x::_SharedObject, ::IdDict) = x
@inline _shared_value(x::_SharedObject) = x.value
@inline _shared_value(x::_SharedObject{GlobalRef}) = getglobal(x.value.mod, x.value.name)

_save_memory(xs...) = map(_save_content, xs)
@inline _save_content(x::_SharedObject) = _save_content(_shared_value(x))
@inline function _save_content(x::X) where {X}
    X <: StridedArray && _is_value_type(eltype(X)) && return x => copy(x)
    X <: Base.RefValue && isbitstype(eltype(X)) && return x => x[]
    objects = IdDict{Any,Any}()
    _save_objects!(objects, x)
    return objects
end

# `BigFloat` and the like, strings, types... are never modified in place
function _is_value_type(::Type{T}) where {T}
    isbitstype(T) ||
        T <: Union{Number,AbstractString,Symbol,Type,Module,
            IO,Task,Base.AbstractLock,AbstractADPlan,Core.OpaqueClosure,MistyClosure}
end

# The content of all the mutable objects that can be reached from `x`
function _save_objects!(objects::IdDict{Any,Any}, @nospecialize(x))
    (_is_value_type(typeof(x)) || haskey(objects, x)) && return nothing
    if x isa Union{Array,Memory,AbstractGPUArray}
        objects[x] = copy(x)
        _is_value_type(eltype(x)) && return nothing
        for i in eachindex(x)
            isassigned(x, i) && _save_objects!(objects, x[i])
        end
        return nothing
    end
    n = nfields(x)
    if ismutable(x)
        objects[x] = Any[isdefined(x, i) ? Some{Any}(getfield(x, i)) : nothing for i in 1:n]
    end
    for i in 1:n
        isdefined(x, i) && _save_objects!(objects, getfield(x, i))
    end
    return nothing
end

@inline function _save_element(ref::Core.GenericMemoryRef{<:Any,T}) where {T}
    isbitstype(T) && return ref => Core.memoryrefget(ref, :not_atomic, false)
    old = Core.memoryref_isassigned(ref, :not_atomic, false) ?
          Some{T}(Core.memoryrefget(ref, :not_atomic, false)) : nothing
    return Pair{typeof(ref),Union{Nothing,Some{T}}}(ref, old)
end

# Only the entry written: the others may belong to other tasks
@inline function _save_entry(x::Array, index::Vararg{Int,N}) where {N}
    checkbounds(x, index...)
    return _save_element(Core.memoryrefnew(x.ref, LinearIndices(x)[index...], false))
end

@inline _save_entry(x::_SharedObject, index::Vararg{Int}) = _save_entry(
    _shared_value(x), index...)

# `push!` leaves the other elements alone
_save_length(x::Vector) = x => length(x)
_save_length(x::_SharedObject) = _save_length(_shared_value(x))

_restore_memory!(saved::Tuple) = (foreach(_restore_memory!, saved); nothing)
function _restore_memory!((x, content)::Pair{<:AbstractArray,<:AbstractArray})
    x isa Vector && length(x) != length(content) && resize!(x, length(content))
    copyto!(x, content)
    return nothing
end
_restore_memory!((x, n)::Pair{<:Vector,Int}) = (resize!(x, n); nothing)
_restore_memory!((x, v)::Pair{<:Base.RefValue}) = (x[] = v; nothing)
@inline function _restore_memory!((ref, old)::Pair{<:Core.GenericMemoryRef})
    old === nothing && return nothing
    Core.memoryrefset!(ref, old isa Some ? something(old) : old, :not_atomic, false)
    return nothing
end
function _restore_memory!(objects::IdDict{Any,Any})
    for (x, content) in objects
        if x isa Union{Array,Memory,AbstractGPUArray}
            _restore_memory!(x => content)
        else
            for (i, v) in enumerate(content)
                v === nothing || isconst(typeof(x), i) || setfield!(x, i, something(v))
            end
        end
    end
    return nothing
end
