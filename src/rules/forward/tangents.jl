# Forward mode: tangent representation and `forward_rule` rules
#
# The tangent of a value `x::T` is either `nothing` (statically constant) or another `T`
# (non-differentiable components such as integers or array sizes are copied from the primal).
# Two lazy forms avoid materializing zeros for constant components inside a block: a `Tuple` with
# `nothing` entries, and `StructTangent`. They are turned into a `T` by `to_tangent` whenever they
# cross a control-flow or call boundary.

#=============================================================================
 Tangent types
=============================================================================#

const _PlainFloat = Union{Base.IEEEFloat,Complex{<:Base.IEEEFloat}}
# Foldable: otherwise inference gives up on the recursion over the fields of nested types. The answer is the same on a GPU, whose
# compiler must know it too: `_inactive` cannot run there.
@_foldable_everywhere function _is_fwd_inactive(@nospecialize(T))::Bool
    T isa TypeVar && return _is_fwd_inactive(T.ub)
    T isa Type || return false
    T === Union{} && return true
    T <: Type && return true
    # The usual numbers, and below a function without captured variable: known without `_inactive`, which cannot run on
    # a GPU
    T <: Union{_PlainFloat,Tuple{_PlainFloat,Vararg{_PlainFloat}}} && return false
    T <: Union{Bool,Base.BitInteger} && return true
    T <: Enum && isprimitivetype(T) && return true
    Base.has_free_typevars(T) && return false
    Base.issingletontype(T) && return true
    return _inactive(T)
end

"""
    forward_tangent_type(T, width = 1)

Type of the materialized tangent of a value of type `T`: `Nothing` when `T` carries no derivative,
`T` itself when `width == 1` or `TangentBatch{width, T}` when `width > 1` (`Any` for abstract types,
whose activity is only known at run time).
"""
function forward_tangent_type(@nospecialize(T), width::Int = 1)
    T = widen_type(T)
    T === Union{} && return Nothing
    if T isa Union
        return Union{forward_tangent_type(T.a, width),forward_tangent_type(T.b, width)}
    end
    _is_fwd_inactive(T) && return Nothing
    Base.isconcretetype(T) || return Any
    return width == 1 ? T : TangentBatch{width,T}
end

"""
    StructTangent{T, D<:Tuple}

Lazy tangent of an immutable struct `T`: one tangent (or `nothing`) per field.
"""
struct StructTangent{T,D<:Tuple}
    fields::D
end
@inline StructTangent{T}(fields::D) where {T,D<:Tuple} = StructTangent{T,D}(fields)

#=============================================================================
 Zero tangents and conversion to the materialized form
=============================================================================#

"""
    zero_component(x::T)::T

Zero tangent of `x`, or `x` itself when `T` is not differentiable.
"""
@inline zero_component(x::AbstractFloat) = zero(x)
@inline zero_component(x::Complex{<:AbstractFloat}) = zero(x)
@inline zero_component(x::Union{Integer,Symbol,AbstractString,Type,Nothing,Module}) = x
@inline zero_component(x::AbstractGPUArray{T}) where {T} = is_inactive_type(T) ? x :
                                                           fill!(similar(x), zero(T))
# Array/memory elements of an inactive numeric type (e.g. `Int` inside `Vector{Real}`) need additive zero,
# not a copy of the primal (unlike struct metadata fields such as array sizes).
@inline _zero_element(x::Number) = _is_fwd_inactive(typeof(x)) ? zero(x) : zero_component(x)
@inline _zero_element(x) = zero_component(x)
@inline _zero_shared_element(x::Number, seen) = _is_fwd_inactive(typeof(x)) ? zero(x) :
                                                _zero_shared(x, seen)
@inline _zero_shared_element(x, seen) = _zero_shared(x, seen)
@inline _reset_element(dx::Number) = _is_fwd_inactive(typeof(dx)) ? zero(dx) :
                                     reset_tangent(dx)
@inline _reset_element(dx) = reset_tangent(dx)
@inline _to_element(x::Number, dx) = _is_fwd_inactive(typeof(x)) ? zero(x) :
                                     to_component(x, dx)
@inline _to_element(x, dx) = to_component(x, dx)

@inline function zero_component(x::Union{
        Array{T},Core.GenericMemory{K,T} where K}) where {T}
    is_inactive_type(T) && return x
    dx = similar(x)
    if T <: Number && isbitstype(T)
        return fill!(dx, zero(T))
    end
    for i in eachindex(x)
        isassigned(x, i) && (@inbounds dx[i] = _zero_element(x[i]))
    end
    return dx
end
@inline function zero_component(x::Core.GenericMemoryRef{K,T}) where {K,T}
    is_inactive_type(T) && return x
    dmem = zero_component(x.mem)
    return Core.memoryrefnew(Core.memoryrefnew(dmem), Core.memoryrefoffset(x), false)
end
@inline function zero_component(x::T) where {T}
    _is_fwd_inactive(T) && return x
    return _zero_struct(x)
end

@inline @generated function _zero_struct(x::T) where {T}
    isstructtype(T) || return :(throw(ArgumentError(
        "IRDiff forward mode: no zero tangent for a value of type $T")))
    n = fieldcount(T)
    if T.name.n_uninitialized > 0
        if ismutabletype(T)
            sets = [:(isdefined(x, $i) && ccall(
                        :jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, $(i - 1),
                        zero_component(getfield(x, $i)))) for i in 1:n]
            return quote
                y = ccall(:jl_new_struct_uninit, Any, (Any,), T)::T
                $(sets...)
                return y
            end
        end
        n_min = Int(Core.Compiler.datatype_min_ninitialized(T))
        syms = [gensym(:f) for _ in 1:n]
        binds = [:($(syms[i]) = zero_component(getfield(x, $i))) for i in 1:n_min]
        ex = Expr(:new, T, syms[1:n_min]...)
        for k in (n_min + 1):n
            ex = :(isdefined(x, $k) ?
                   ($(syms[k]) = zero_component(getfield(x, $k));
            $(Expr(:new, T, syms[1:k]...))) : $ex)
        end
        return Expr(:block, binds..., ex)
    end
    return Expr(:new, T, (:(zero_component(getfield(x, $i))) for i in 1:n)...)
end

"""
    zero_tangent(x)

`nothing` when `x` is not differentiable, otherwise a freshly allocated zero of the same type.
"""
@inline function zero_tangent(x::T) where {T}
    _is_fwd_inactive(T) && return nothing
    return _may_share(T) ? _zero_shared(x) : zero_component(x)
end

_zero_shared(x) = _zero_shared(x, IdDict{Any,Any}())
@generated function _zero_shared_immutable(x::T, seen::IdDict{Any,Any}) where {T}
    n = fieldcount(T)
    if T <: Tuple
        return Expr(:tuple, (:(_zero_shared(getfield(x, $i), seen)) for i in 1:n)...)
    end
    n_min = Int(Core.Compiler.datatype_min_ninitialized(T))
    syms = [gensym(:f) for _ in 1:n]
    binds = [:($(syms[i]) = _zero_shared(getfield(x, $i), seen)) for i in 1:n_min]
    ex = Expr(:new, T, syms[1:n_min]...)
    for k in (n_min + 1):n
        ex = :(isdefined(x, $k) ?
               ($(syms[k]) = _zero_shared(getfield(x, $k), seen);
        $(Expr(:new, T, syms[1:k]...))) : $ex)
    end
    return Expr(:block, binds..., ex)
end
function _zero_shared(x::T, seen::IdDict{Any,Any}) where {T}
    _is_fwd_inactive(T) && return x
    x isa Number && return zero_component(x)
    if ismutable(x)
        haskey(seen, x) && return seen[x]::T
    end
    if x isa Union{Array,Core.GenericMemory,AbstractGPUArray}
        E = eltype(T)
        if x isa AbstractGPUArray || isbitstype(E) ||
           (E <: Number && Base.isconcretetype(E))
            return (seen[x] = zero_component(x))::T
        end
        dx = similar(x)
        seen[x] = dx
        for i in eachindex(x)
            isassigned(x, i) && (dx[i] = _zero_shared_element(x[i], seen))
        end
        return dx::T
    elseif x isa Core.GenericMemoryRef
        dmem = _zero_shared(x.mem, seen)
        return Core.memoryrefnew(Core.memoryrefnew(dmem), Core.memoryrefoffset(x), false)::T
    elseif ismutable(x)
        dx = ccall(:jl_new_struct_uninit, Any, (Any,), T)::T
        seen[x] = dx
        for i in 1:fieldcount(T)
            isdefined(x, i) && ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), dx,
                i - 1, _zero_shared(getfield(x, i), seen))
        end
        return dx
    end
    return _zero_shared_immutable(x, seen)::T
end

"""
    reset_tangent(dx)

Zero a materialized tangent, reusing its memory. Returns the zeroed tangent.
"""
@inline reset_tangent(::Nothing) = nothing
@inline reset_tangent(dx::Union{AbstractFloat,Complex{<:AbstractFloat}}) = zero(dx)
@inline reset_tangent(dx::AbstractGPUArray{T}) where {T} = is_inactive_type(T) ? dx :
                                                           fill!(dx, zero(T))
@inline function reset_tangent(dx::Union{
        Array{T},Core.GenericMemory{K,T} where K}) where {T}
    is_inactive_type(T) && return dx
    if T <: Number && isbitstype(T)
        return fill!(dx, zero(T))
    end
    for i in eachindex(dx)
        isassigned(dx, i) && (@inbounds dx[i] = _reset_element(dx[i]))
    end
    return dx
end
@inline function reset_tangent(dx::T) where {T}
    (_is_fwd_inactive(T) || !isstructtype(T)) && return dx
    return _reset_struct(dx)
end
@inline @generated function _reset_struct(dx::T) where {T}
    N = fieldcount(T)
    if ismutabletype(T)
        ex = Expr(:block)
        for i in 1:N
            _is_fwd_inactive(fieldtype(T, i)) && continue
            push!(ex.args,
                :(isdefined(dx, $i) && setfield!(dx, $i, reset_tangent(getfield(dx, $i)))))
        end
        push!(ex.args, :(return dx))
        return ex
    end
    return Expr(:new, T, (:(reset_tangent(getfield(dx, $i))) for i in 1:N)...)
end

"""
    to_component(x::T, dx)::T

Materialize the tangent `dx` of a component `x` (the primal itself if `T` is not differentiable).
"""
@inline to_component(x::T, dx) where {T} = _is_fwd_inactive(T) ? x :
                                           x isa Tuple && dx isa Tuple ?
                                           _materialize_tuple(x, dx) :
                                           _materialize_tangent(x, dx)

"""
    to_tangent(x::T, dx)

Materialize any tangent form (`nothing`, lazy, ChainRules) into `forward_tangent_type(T)`.
"""
@inline to_tangent(x::T, dx) where {T} = _is_fwd_inactive(T) ? nothing :
                                         x isa Tuple && dx isa Tuple ?
                                         _materialize_tuple(x, dx) :
                                         _materialize_tangent(x, dx)

@inline _materialize_tangent(x::T, dx::T) where {T} = dx
@inline _materialize_tangent(x, ::Nothing) = zero_component(x)
@inline _materialize_tangent(x, ::AbstractZero) = zero_component(x)
@inline _materialize_tangent(x, dx::ChainRulesCore.AbstractThunk) = _materialize_tangent(
    x, unthunk(dx))
@inline _materialize_tangent(::Nothing, ::Nothing) = nothing
# A value that is itself a `Tangent` (reverse pass differentiated in forward mode): `dx` is not a tangent by fields
for Z in (AbstractZero, ChainRulesCore.AbstractThunk, Tangent)
    @eval @inline _materialize_tangent(::T, dx::T) where {T<:$Z} = dx
end
@inline _materialize_tangent(x::Number, dx::Number) = convert(typeof(x), dx)
@inline _materialize_tangent(x::T, dx::T) where {T<:Number} = dx
@inline _materialize_tangent(x::T, dx::StructTangent{T}) where {T} = _new_from_components(
    x, dx.fields)
@inline _materialize_tangent(x::T, dx::T) where {T<:Tuple} = dx
@inline _materialize_tangent(x::Tuple, dx::Tuple) = _materialize_tuple(x, dx)
# A single method, also for tuples whose type is only known when the program runs
# Written out for any length: `map` loses the types of more than 31 elements
@inline @generated function _materialize_tuple(x::Tuple, dx::Tuple)
    dx <: x && return :dx
    fieldcount(x) == fieldcount(dx) || return :(map(to_component, x, dx))
    return Expr(:tuple,
        (:(to_component(getfield(x, $i), getfield(dx, $i))) for i in 1:fieldcount(x))...)
end
@inline _materialize_tangent(x::T, dx::T) where {T<:NamedTuple} = dx
@inline _materialize_tangent(x::NamedTuple{N}, dx::NamedTuple{N}) where {N} = NamedTuple{N}(map(
    to_component, values(x), values(dx)))
@inline _materialize_tangent(x::T, dx::T) where {T<:AbstractArray} = dx
# Tangents of the entries given for matrices that only store a part of them
function _materialize_tangent(
        x::Union{_SymmetricMatrix,_UnitTriangular}, dx::AbstractMatrix)
    axes(x) == axes(dx) || _throw_tangent_axes(x, dx)
    z = zero_component(x)
    if z isa SymTridiagonal
        z.dv .= diag(dx)
        view(z.ev, 1:(size(z, 1) - 1)) .= diag(dx, 1)
    elseif z isa _UnitTriangular
        _add_stored!(z, dx)
    else
        parent(z) .= _stored_part(z, dx)
    end
    return z
end
@inline _materialize_tangent(x::T, dx::T) where {T<:Union{_SymmetricMatrix,_UnitTriangular}} = dx

# Seen as a matrix, the tangent of a unit triangular matrix would have ones on its diagonal: the rules must not read it
@inline _entry_tangent(d) = d
_entry_tangent(d::_UnitTriangular) = _natural(d)
# The argument that `f` modifies keeps its own tangent, and so does what is recorded on a tape: the shadows recorded are
# modified later
@inline _entry_tangents(f, dxs::Tuple) = _entry_tangents(dxs)
@inline _entry_tangents(
::Union{typeof(copyto!),typeof(LinearAlgebra.lmul!),typeof(LinearAlgebra.rmul!),
typeof(LinearAlgebra.ldiv!),typeof(LinearAlgebra.rdiv!),typeof(push_tape!),
typeof(_store_entry!)},
dxs::Tuple) = dxs
@inline _entry_tangents(dxs::Tuple) = map(_entry_tangent, dxs)

@inline function _materialize_tangent(x::AbstractArray, dx::AbstractArray)
    axes(x) == axes(dx) || _throw_tangent_axes(x, dx)
    # A value array (`SMatrix`) cannot be written: it is built from the tangent
    _is_value_array(typeof(x)) && return convert(typeof(x), dx)
    z = zero_component(x)
    z .= dx
    return z
end
# `frule(+, A, λ * I)` returns the tangent of `λ * I` when `A` is constant
@inline function _materialize_tangent(x::AbstractMatrix, dx::UniformScaling)
    z = zero_component(x)
    copyto!(z, dx)
    return z
end
@inline function _materialize_tangent(x::T, dx::Tangent) where {T}
    b = ChainRulesCore.backing(dx)
    return _new_from_components(x, _ordered_backing(x, b))
end

@inline _ordered_backing(::Tuple, b::Tuple) = b
@inline @generated function _ordered_backing(x::T, b::NamedTuple{Names}) where {T,Names}
    return Expr(:tuple,
        (n in Names ? :(getfield(b, $(QuoteNode(n)))) : :nothing for n in fieldnames(T))...)
end

@inline @generated function _new_from_components(x::T, d::Tuple) where {T}
    return Expr(:new, T,
        (:(to_component(getfield(x, $i), getfield(d, $i))) for i in 1:fieldcount(T))...)
end

# A component stored in a materialized tangent may be a copy of an inactive primal.
@inline _component_tangent(::T, dx) where {T} = _is_fwd_inactive(T) ? nothing : dx

@inline tangent_getfield(y, ::Nothing, f, rest...) = nothing
@inline tangent_getfield(y, dx, f, rest...) = _component_tangent(
    y, getfield(dx, f, rest...))
# The box of a variable does not know its type. A tangent stored in memory has the type of the value.
@inline tangent_getfield(y::Y, dx::Core.Box, f, rest...) where {Y} = _component_tangent(
    y, getfield(dx, f, rest...)::Y)
@inline tangent_getfield(y, dx::StructTangent{T}, f::Int, rest...) where {T} = getfield(
    dx.fields, f)
@inline tangent_getfield(y, dx::StructTangent{T}, f::Symbol, rest...) where {T} = getfield(
    dx.fields, Base.fieldindex(T, f))

const _CONST_WRITE_MSG = "IRDiff forward mode: a value with a nonzero derivative is written into \
memory that was declared constant. Pass that buffer as `DI.Cache` (or as a differentiated argument) \
instead of `DI.Constant`."
@noinline _throw_const_write() = throw(ArgumentError(_CONST_WRITE_MSG))

# Constant memory may receive a value whose derivative is zero, such as a new array
@inline _check_const_write(ds...) = (all(_is_zero_tangent, ds) || _throw_const_write(); nothing)
@inline _is_zero_tangent(::Nothing) = true
@inline _is_zero_tangent(d::Number) = iszero(d)
@inline _is_zero_tangent(d::Union{Tuple,NamedTuple}) = all(_is_zero_tangent, d)
@inline _is_zero_tangent(d::StructTangent) = _is_zero_tangent(d.fields)
@inline _is_zero_tangent(d::TangentBatch) = all(_is_zero_tangent, d.vals)
function _is_zero_tangent(d::AbstractArray{T}) where {T}
    T <: Number && isbitstype(T) && return all(iszero, d)
    for i in eachindex(d)
        isassigned(d, i) && !_is_zero_tangent(@inbounds d[i]) && return false
    end
    return true
end
# The tangent of a struct holds copies of its fields without derivative
_is_zero_tangent(d) = false

@inline tangent_setfield!(::Nothing, f, v, ::Nothing, rest...) = nothing
@inline tangent_setfield!(::Nothing, f, v, dv, rest...) = _check_const_write(dv)
@inline function tangent_setfield!(ds, f, v, dv, rest...)
    c = to_component(v, dv)
    setfield!(ds, f, c, rest...)
    return _component_tangent(v, c)
end

@inline tangent_memoryrefget(y, ::Nothing, rest...) = nothing
@inline tangent_memoryrefget(y, dref, rest...) = _component_tangent(
    y, Core.memoryrefget(dref, rest...))

@inline tangent_memoryrefset!(::Nothing, v, ::Nothing, rest...) = nothing
@inline tangent_memoryrefset!(::Nothing, v, dv, rest...) = _check_const_write(dv)
@inline function tangent_memoryrefset!(dref, v, dv, rest...)
    c = _to_element(v, dv)
    Core.memoryrefset!(dref, c, rest...)
    return _component_tangent(v, c)
end

"""
    new_tangent(y::T, fields::Tuple)

Tangent of a freshly built `y = T(...)` given the tangents of its fields. Immutable structs stay lazy
as long as one differentiable field is constant.
"""
@inline @generated function new_tangent(y::T, d::D) where {T,D<:Tuple}
    n = fieldcount(D)
    missing_field = any(
        i -> fieldtype(D, i) === Nothing && !_is_fwd_inactive(fieldtype(T, i)), 1:n)
    # The constant arguments of a broadcast are in a tuple: an array of zeros for one of them would give `Inf * 0`
    missing_field |= T <: Base.Broadcast.Broadcasted
    if !ismutabletype(T) && n == fieldcount(T) && missing_field
        return :(StructTangent{$T}(d))
    end
    dy = Expr(:new, T, (:(to_component(getfield(y, $i), getfield(d, $i))) for i in 1:n)...)
    return T <: AbstractGPUArray ? :(_check_gpu_storage(y, $dy)) : dy
end

# The tangent of an opaque storage reference may be that very reference
@inline function _check_gpu_storage(y::AbstractGPUArray, dy::AbstractGPUArray)
    isempty(y) || pointer(y) != pointer(dy) ||
        _throw_unsupported_forward("a GPU array built directly from its storage")
    return dy
end

@inline function jvp_ifelse(c, a, b, da, db)
    return (Core.ifelse(c, a, b), Core.ifelse(c, to_tangent(a, da), to_tangent(b, db)))
end

@noinline function _throw_unsupported_forward(what::String)
    throw(ArgumentError("IRDiff forward mode cannot differentiate $what. Define an \
`EnzymeRules.forward` or `ChainRulesCore.frule` rule for the function that contains it."))
end
