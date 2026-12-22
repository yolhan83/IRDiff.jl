# Forward mode, part 1: tangent representation and `jvp` rules
#
# The tangent of a value `x::T` is either `nothing` (statically constant) or another `T`
# (non-differentiable components such as integers or array sizes are copied from the primal).
# Two lazy forms avoid materializing zeros for constant components inside a block: a `Tuple` with
# `nothing` entries, and `StructTangent`. They are turned into a `T` by `to_tangent` whenever they
# cross a control-flow or call boundary.

#=============================================================================
 Tangent types
=============================================================================#

# `:foldable`: otherwise inference gives up on the recursion over the fields of nested types
Base.@assume_effects :foldable function _is_fwd_inactive(@nospecialize(T))::Bool
    T isa TypeVar && return _is_fwd_inactive(T.ub)
    T isa Type || return false
    T === Union{} && return true
    T <: Type && return true
    Base.has_free_typevars(T) && return false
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
@inline _materialize_tuple(x::Tuple, dx::Tuple) = dx isa typeof(x) ? dx :
                                                  map(to_component, x, dx)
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
# The argument that `f` modifies keeps its own tangent
@inline _entry_tangents(f, dxs::Tuple) = _entry_tangents(dxs)
@inline _entry_tangents(
::Union{typeof(copyto!),typeof(LinearAlgebra.lmul!),typeof(LinearAlgebra.rmul!),
typeof(LinearAlgebra.ldiv!),typeof(LinearAlgebra.rdiv!)},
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

#=============================================================================
 Scalar rules (generated from single source of truth in `scalar_rules.jl`)
=============================================================================#

"""
    jvp(f, xs::Tuple, dxs::Tuple) -> (y, dy)

Built-in forward rule for `y = f(xs...)`. Each `dxs[i]` is the tangent of `xs[i]` or `nothing` if it is
constant. Mutating functions update the tangent of their destination in place.
"""
function jvp end

for f in _SCALAR_UNARY_FUNCS
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function jvp(::typeof($f), xs::Tuple{Number}, dxs::Tuple)
            y, J = value_and_deriv($f, xs[1])
            return (y, _tscale_singular(J, dxs[1], y))
        end
    else
        @eval @inline function jvp(::typeof($f), xs::Tuple{Number}, dxs::Tuple)
            y, J = value_and_deriv($f, xs[1])
            return (y, _tscale(J, dxs[1]))
        end
    end
end

# Real-linear scalar functions
for f in (+, -, conj, real, imag, complex, float)
    @eval @inline jvp(::typeof($f), xs::Tuple{Number}, dxs::Tuple) = ($f(xs[1]), $f(dxs[1]))
end
@inline jvp(::Type{T}, xs::Tuple{Number}, dxs::Tuple) where {T<:Union{AbstractFloat,Complex}} = (
    T(xs[1]), T(dxs[1]))
# Tuples store the target type as DataType at run time.
@inline function jvp(::typeof(convert), xs::Tuple{Type,Number}, dxs::Tuple)
    T = xs[1]
    return (convert(T, xs[2]),
        _is_fwd_inactive(T) || dxs[2] === nothing ? nothing : convert(T, dxs[2]))
end

@inline function jvp(::typeof(similar), xs::Tuple{Array{<:Base.IEEEFloat}}, dxs::Tuple)
    y = similar(xs[1])
    return (y, zero_tangent(y))
end

# The pullback of a scalar array read adds to one entry. Differentiate that
# linear update directly so the enclosing reverse loop can inline it.
const _FloatScalar = Union{AbstractFloat,Complex{<:AbstractFloat}}
const _ScalarIndexUpdate = Tuple{Array{T},T,Vararg{Int}} where {T<:_FloatScalar}
@inline function _add_index_tangent!(dA, dv, idx...)
    dv === nothing && return nothing
    dA === nothing && return _check_const_write(dv)
    return prim_getindex_rev!(dA, dv, idx...)
end
@inline function jvp(::typeof(prim_getindex_rev!), xs::_ScalarIndexUpdate, dxs::Tuple)
    prim_getindex_rev!(xs...)
    _add_index_tangent!(dxs[1], dxs[2], Base.tail(Base.tail(xs))...)
    return (nothing, nothing)
end

# An unrecorded write only consumes the indexed cotangent and clears its slot.
const _ScalarIndexTake = Tuple{Array,Array{<:_FloatScalar},Nothing,Val{false},Vararg{Int}}
@inline function _take_index_tangent(xs, dA)
    dA === nothing && return nothing
    return prim_setindex_rev!(xs[1], dA, Base.tail(Base.tail(xs))...)
end
@inline function jvp(::typeof(prim_setindex_rev!), xs::_ScalarIndexTake, dxs::Tuple)
    return (prim_setindex_rev!(xs...), _take_index_tangent(xs, dxs[2]))
end

@inline function _sum_abs2_tangent!(xs, ddx, tx, tdy)
    _, x, dy = xs
    ddx === nothing && return _check_const_write(tx, tdy)
    tx === nothing || _sum_abs2_rev!(ddx, tx, dy)
    tdy === nothing || _sum_abs2_rev!(ddx, x, tdy)
    return nothing
end

@inline function jvp(::typeof(_sum_abs2_rev!), xs::Tuple, dxs::Tuple)
    _sum_abs2_rev!(xs...)
    _sum_abs2_tangent!(xs, dxs...)
    return (nothing, nothing)
end

const _ScalarSumUpdate = Tuple{Array{T},Any,T} where {T<:_FloatScalar}
@inline function _add_sum_tangent!(dx, dv)
    dv === nothing && return nothing
    dx === nothing && return _check_const_write(dv)
    return prim_sum_rev!(dx, nothing, dv)
end
@inline function jvp(::typeof(prim_sum_rev!), xs::_ScalarSumUpdate, dxs::Tuple)
    prim_sum_rev!(xs...)
    _add_sum_tangent!(dxs[1], dxs[3])
    return (nothing, nothing)
end

@inline function jvp(::typeof(_acquire_shadow!), xs::Tuple{Stack,_ScratchArray}, dxs::Tuple)
    y = _acquire_shadow!(xs...)
    return (y, dxs[1] === nothing ? nothing : _acquire_shadow!(dxs[1], xs[2]))
end

# Second derivatives read a stack for every recorded value, whose type holds those of all the others: a rule saves
# the compilation of one closure per read
for read in (get_stack, _return_shadow)
    @eval @inline function jvp(::typeof($read), xs::Tuple{Tape,Val}, dxs::Tuple)
        y = $read(xs...)
        return y, dxs[1] === nothing ? nothing : to_tangent(y, $read(dxs[1], xs[2]))
    end
end

@inline function jvp(::Type{_BCShadow}, xs::Tuple{Tuple}, dxs::Tuple)
    y = _BCShadow(xs[1])
    return y, dxs[1] === nothing ? nothing : _BCShadow(to_component(xs[1], dxs[1]))
end

@inline function jvp(::typeof(zero_shadow!), xs::Tuple{_ScratchArray}, dxs::Tuple)
    return (zero_shadow!(xs[1]), dxs[1] === nothing ? nothing : zero_shadow!(dxs[1]))
end
@inline jvp(::typeof(abs), xs::Tuple{Real}, dxs::Tuple) = (abs(xs[1]), sign(xs[1]) * dxs[1])
@inline function jvp(::typeof(abs), xs::Tuple{Complex}, dxs::Tuple)
    x = xs[1]
    y = abs(x)
    return (y, ifelse(iszero(y), zero(y), real(conj(x) * dxs[1]) / y))
end
@inline jvp(::typeof(abs2), xs::Tuple{Number}, dxs::Tuple) = (
    abs2(xs[1]), 2 * real(conj(xs[1]) *
                          dxs[1]))
@inline function jvp(::typeof(sincos), xs::Tuple{Number}, dxs::Tuple)
    s, c = sincos(xs[1])
    return ((s, c), (c * dxs[1], -s * dxs[1]))
end
@inline function jvp(::typeof(sincospi), xs::Tuple{Number}, dxs::Tuple)
    s, c = sincospi(xs[1])
    p = _real_float_const(xs[1], pi) * dxs[1]
    return ((s, c), (c * p, -s * p))
end

# Binary
@inline jvp(::typeof(+), xs::Tuple{Number,Number}, dxs::Tuple) = (
y = xs[1] + xs[2]; (y, _as_type(y, _tadd(dxs[1], dxs[2]))))
@inline jvp(::typeof(-), xs::Tuple{Number,Number}, dxs::Tuple) = (
y = xs[1] - xs[2]; (y, _as_type(y, _tsub(dxs[1], dxs[2]))))
@inline jvp(::typeof(*), xs::Tuple{Number,Number}, dxs::Tuple) = (
    xs[1] * xs[2], _tadd(_tscale(xs[2], dxs[1]), _tscale(xs[1], dxs[2])))
@inline jvp(::typeof(/), xs::Tuple{Number,Number}, dxs::Tuple) = _scalar_div_jvp(
    xs[1], xs[2], dxs[1], dxs[2])
@inline jvp(::typeof(\), xs::Tuple{Number,Number}, dxs::Tuple) = jvp(
    /, (xs[2], xs[1]), (dxs[2], dxs[1]))

@inline _pow_dbase(x, p, ::Nothing) = nothing
@inline _pow_dbase(x, p, dx::Number) = ifelse(iszero(p), zero(dx), dx) *
                                       _pow_dbase_coeff(x, p)
# `x^0` is constant. `p * x^(p - 1)` would be `0 * Inf` for `x == 0`, and `ifelse` evaluates both of its values: the
# coefficient itself has to be replaced.
@inline function _pow_dbase_coeff(x, p)
    c = p * x^(p - one(p))
    return ifelse(iszero(p), zero(c), c)
end
@inline _pow_dbase(x, p::Integer, dx::Number) = iszero(p) ? zero(x^p * dx) :
                                                (p * x^(p - 1)) * dx
@inline _pow_dexp(x, p, y, ::Nothing) = nothing
@inline _pow_dexp(x::Real, p, y, dp::Number) = x > 0 ? _pow_log(y, x) * dp : zero(y * dp)
# A negative base has a complex logarithm
@inline _pow_dexp(x::Real, p, y::Complex, dp::Number) = _pow_dexp(complex(x), p, y, dp)
@inline _pow_dexp(x, p, y, dp::Number) = iszero(x) ? zero(y * dp) : _pow_log(y, x) * dp
@inline function jvp(::typeof(^), xs::Tuple{Number,Number}, dxs::Tuple)
    x, p = xs
    y = x^p
    return (y, _as_type(y, _tadd(_pow_dbase(x, p, dxs[1]), _pow_dexp(x, p, y, dxs[2]))))
end

@inline function jvp(::typeof(atan), xs::Tuple{Real,Real}, dxs::Tuple)
    y, x = xs
    z = atan(y, x)
    py, px = _scalar_atan2_partials(y, x)
    return (z, _as_type(z, _tadd(_tscale(py, dxs[1]), _tscale(px, dxs[2]))))
end
@inline function jvp(::typeof(hypot), xs::Tuple{Real,Real}, dxs::Tuple)
    h, px, py = _scalar_hypot_partials(xs[1], xs[2])
    return (h, _as_type(h, _tadd(_tscale(px, dxs[1]), _tscale(py, dxs[2]))))
end
@inline jvp(::typeof(max), xs::Tuple{Real,Real}, dxs::Tuple) = _scalar_max_jvp(
    xs[1], xs[2], dxs[1], dxs[2])
@inline jvp(::typeof(min), xs::Tuple{Real,Real}, dxs::Tuple) = _scalar_min_jvp(
    xs[1], xs[2], dxs[1], dxs[2])
for f in (copysign, flipsign)
    @eval @inline function jvp(::typeof($f), xs::Tuple{Real,Real}, dxs::Tuple)
        y = $f(xs[1], xs[2])
        return (y, _tscale(ifelse(signbit(y) == signbit(xs[1]), one(y), -one(y)), dxs[1]))
    end
end
@inline jvp(::typeof(complex), xs::Tuple{Real,Real}, dxs::Tuple) = (
y = complex(xs[1], xs[2]); (y, oftype(y, complex(_tz(dxs[1], xs[1]), _tz(dxs[2], xs[2])))))
@inline function jvp(
        ::typeof(rem), xs::Tuple{AbstractFloat,AbstractFloat,RoundingMode}, dxs::Tuple)
    x, y, r = xs
    z = rem(x, y, r)
    dy = dxs[2] === nothing ? nothing : -_scalar_rem_quot(x, y, z) * dxs[2]
    return (z, _as_type(z, _tadd(dxs[1], dy)))
end
@inline function jvp(::typeof(rem), xs::Tuple{Real,Real}, dxs::Tuple)
    x, y = xs
    z = rem(x, y)
    dy = dxs[2] === nothing ? nothing : -_scalar_rem_quot(x, y, z) * dxs[2]
    return (z, _as_type(z, _tadd(dxs[1], dy)))
end
@inline function jvp(::typeof(mod), xs::Tuple{Real,Real}, dxs::Tuple)
    x, y = xs
    z = mod(x, y)
    dy = dxs[2] === nothing ? nothing : -_scalar_mod_quot(x, y, z) * dxs[2]
    return (z, _as_type(z, _tadd(dxs[1], dy)))
end
@inline jvp(::typeof(mod2pi), xs::Tuple{Real}, dxs::Tuple) = (mod2pi(xs[1]), dxs[1])
@inline jvp(::typeof(rem2pi), xs::Tuple{Real,RoundingMode}, dxs::Tuple) = (
    rem2pi(xs...), dxs[1])
@inline jvp(::typeof(ldexp), xs::Tuple{AbstractFloat,Integer}, dxs::Tuple) = (
    ldexp(xs...), ldexp(dxs[1], xs[2]))

# Ternary
for f in (muladd, fma)
    @eval @inline function jvp(::typeof($f), xs::Tuple{Number,Number,Number}, dxs::Tuple)
        a, b, c = xs
        dab = _tadd(_tscale(b, dxs[1]), _tscale(a, dxs[2]))
        return ($f(a, b, c), _tadd(dab, dxs[3]))
    end
end
@inline function jvp(::typeof(clamp), xs::Tuple{Real,Real,Real}, dxs::Tuple)
    x, lo, hi = xs
    y = clamp(x, lo, hi)
    d = ifelse(x < lo, _as_type(y, _tz(dxs[2], y)),
        ifelse(x > hi, _as_type(y, _tz(dxs[3], y)), _as_type(y, _tz(dxs[1], y))))
    return (y, d)
end

# n-ary `+` and `*`, folded left like Base
@inline function jvp(
        f::Union{typeof(+),typeof(*)}, xs::Tuple{Any,Any,Any,Vararg}, dxs::Tuple)
    y, dy = jvp(f, (xs[1], xs[2]), (dxs[1], dxs[2]))
    return jvp(f, (y, Base.tail(Base.tail(xs))...), (dy, Base.tail(Base.tail(dxs))...))
end

#=============================================================================
 Arrays: indexing and structural functions (the same operation applies to the tangent)
=============================================================================#

Base.@propagate_inbounds function jvp(
        ::typeof(getindex), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple)
    idx = Base.tail(xs)
    y = getindex(xs[1], idx...)
    return (y, _tangent_getindex(y, dxs[1], idx...))
end
@inline _tangent_getindex(y, ::Nothing, idx...) = nothing
# The primal `getindex` has already checked the bounds
@inline _tangent_getindex(y, dA, idx...) = _component_tangent(
    y, @inbounds getindex(dA, idx...))

Base.@propagate_inbounds function jvp(
        ::typeof(setindex!), xs::Tuple{AbstractArray,Any,Vararg}, dxs::Tuple)
    A, v = xs[1], xs[2]
    idx = Base.tail(Base.tail(xs))
    setindex!(A, v, idx...)
    _tangent_setindex!(dxs[1], v, dxs[2], idx...)
    return (A, dxs[1])
end
@inline _tangent_setindex!(::Nothing, v, ::Nothing, idx...) = nothing
@inline _tangent_setindex!(::Nothing, v, dv, idx...) = _check_const_write(dv)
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
    @eval @inline jvp(::typeof($f), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) = (
        $f(xs...), _apply_linear($f, dxs[1], Base.tail(xs)...))
end
for f in (conj, real, imag, +, -)
    @eval @inline jvp(::typeof($f), xs::Tuple{AbstractArray}, dxs::Tuple) = (
        $f(xs[1]), $f(dxs[1]))
end
@inline jvp(::typeof(deepcopy), xs::Tuple{Any}, dxs::Tuple) = (
    deepcopy(xs[1]), dxs[1] === nothing ? nothing : deepcopy(dxs[1]))

for f in (vcat, hcat)
    @eval @inline function jvp(::typeof($f), xs::Tuple{Any,Vararg}, dxs::Tuple)
        y = $f(xs...)
        return (y, to_tangent(y, $f(map(_cat_tangent, xs, dxs)...)))
    end
end
@inline _cat_tangent(x, dx) = dx === nothing ? zero(x) : dx

@inline function jvp(::typeof(fill!), xs::Tuple{AbstractArray,Number}, dxs::Tuple)
    fill!(xs[1], xs[2])
    if dxs[1] === nothing
        _check_const_write(dxs[2])
    else
        fill!(dxs[1], _to_element(convert(eltype(dxs[1]), xs[2]), dxs[2]))
    end
    return (xs[1], dxs[1])
end

# Reverse the same interval of each tangent, leaving the other entries intact.
const _ReverseArgs = Tuple{AbstractVector,Vararg{Integer}}
@inline function jvp(::typeof(reverse!), xs::_ReverseArgs, dxs::Tuple)
    y = reverse!(xs...)
    dx = dxs[1]
    dx === nothing || reverse!(dx, Base.tail(xs)...)
    return (y, dx)
end

@inline function jvp(::typeof(copyto!), xs::Tuple{AbstractArray,AbstractArray}, dxs::Tuple)
    copyto!(xs[1], xs[2])
    ddst, dsrc = dxs
    if ddst === nothing
        _check_const_write(dsrc)
    elseif dsrc === nothing
        n = length(xs[2])
        n == length(ddst) ? _zero_slice!(ddst, xs[2]) :
        _zero_slice!(view(ddst, firstindex(ddst):(firstindex(ddst) + n - 1)), xs[2])
    else
        copyto!(ddst, dsrc)
    end
    return (xs[1], ddst)
end
@inline function jvp(::typeof(copyto!),
        xs::Tuple{AbstractArray,Integer,AbstractArray,Integer,Integer}, dxs::Tuple)
    dst, d0, src, s0, n = xs
    copyto!(dst, d0, src, s0, n)
    ddst, dsrc = dxs[1], dxs[3]
    if ddst === nothing
        dsrc === nothing || _check_const_write(view(dsrc, s0:(s0 + n - 1)))
    elseif dsrc === nothing
        _zero_slice!(view(ddst, d0:(d0 + n - 1)), view(src, s0:(s0 + n - 1)))
    else
        copyto!(ddst, d0, dsrc, s0, n)
    end
    return (dst, ddst)
end

# Growable vectors: the tangent must keep the same length as the primal
for f in (resize!, deleteat!, sizehint!, empty!)
    @eval @inline function jvp(::typeof($f), xs::Tuple{AbstractVector,Vararg}, dxs::Tuple)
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
    @eval @inline function jvp(::typeof($f), xs::Tuple{AbstractVector}, dxs::Tuple)
        y = $f(xs[1])
        return (y, dxs[1] === nothing ? nothing : _component_tangent(y, $f(dxs[1])))
    end
end
for f in (push!, pushfirst!)
    @eval @inline function jvp(::typeof($f), xs::Tuple{AbstractVector,Any}, dxs::Tuple)
        $f(xs[1], xs[2])
        if dxs[1] === nothing
            _check_const_write(dxs[2])
        else
            $f(dxs[1], _to_element(convert(eltype(xs[1]), xs[2]), dxs[2]))
        end
        return (xs[1], dxs[1])
    end
end
@inline function jvp(::typeof(insert!), xs::Tuple{AbstractVector,Integer,Any}, dxs::Tuple)
    insert!(xs...)
    if dxs[1] === nothing
        _check_const_write(dxs[3])
    else
        insert!(dxs[1], xs[2], _to_element(convert(eltype(xs[1]), xs[3]), dxs[3]))
    end
    return (xs[1], dxs[1])
end
for f in (append!, prepend!)
    @eval @inline function jvp(
            ::typeof($f), xs::Tuple{AbstractVector,AbstractVector}, dxs::Tuple)
        # Before the change: both may be the same vector
        items = dxs[1] === nothing ? nothing :
                dxs[2] === nothing ? _zero_elements(xs[2]) : to_component(xs[2], dxs[2])
        $f(xs[1], xs[2])
        if dxs[1] === nothing
            _check_const_write(dxs[2])
        else
            $f(dxs[1], items)
        end
        return (xs[1], dxs[1])
    end
end

#=============================================================================
 Elementwise kernels shared by broadcast and reductions
=============================================================================#

@inline _mkdual(x::AbstractFloat, dx) = _ScalarDual(x, dx)
@inline _mkdual(x::Complex{<:AbstractFloat}, dx) = Complex(
    _ScalarDual(real(x), real(dx)), _ScalarDual(imag(x), imag(dx)))

@inline _dual_val(r::_ScalarDual) = r.val
@inline _dual_val(r::Complex{<:_ScalarDual}) = Complex(real(r).val, imag(r).val)
@inline _dual_val(r) = r
@inline _dual_deriv(r::_ScalarDual) = r.deriv
@inline _dual_deriv(r::Complex{<:_ScalarDual}) = Complex(real(r).deriv, imag(r).deriv)
@inline _dual_deriv(r) = _zero_element(r)

"""
    _DualKernel{F, Mask}

`f` evaluated on dual numbers. Called with the primal arguments followed by the tangents of the
arguments whose `Mask` entry is `true`, so that it can be broadcast over plain arrays (CPU and GPU).
"""
struct _DualKernel{F,Mask}
    f::F
end

@inline function _apply_kernel(k::_DualKernel, xs::Tuple, ds::Tuple)
    _is_nested(xs..., ds...) && return k.f(_nest_duals(_dual_base(xs..., ds...), xs, ds)...)
    return k.f(_pair_duals(xs, ds)...)
end
@inline _nest_duals(::Type, ::Tuple{}, ::Tuple{}) = ()
@inline _nest_duals(::Type{P}, xs::Tuple, ds::Tuple) where {P} = (
    _nest_dual(P, xs[1], ds[1]), _nest_duals(P, Base.tail(xs), Base.tail(ds))...)
@inline _nest_dual(::Type{P}, x, ::Nothing) where {P} = _nest(P, x, false)
@inline _nest_dual(::Type{P}, x::Union{AbstractFloat,_ScalarDual}, dx::Real) where {P} = _ScalarDual(
    convert(P, x), convert(P, dx))
@inline _pair_duals(::Tuple{}, ::Tuple{}) = ()
@inline _pair_duals(xs::Tuple, ds::Tuple) = (
    _pair_dual(xs[1], ds[1]), _pair_duals(Base.tail(xs), Base.tail(ds))...)
@inline _pair_dual(x, ::Nothing) = x
@inline _pair_dual(x, dx) = _mkdual(x, dx)
@inline _pair_dual(x::AbstractArray, dx::AbstractArray) = _DualArray(x, dx)

"""
    _DualArray(x, dx)

Array of dual numbers, for elementwise functions that index into a whole array (`getindex.(Ref(x), i)`).
"""
struct _DualArray{T,N,A<:AbstractArray,D<:AbstractArray} <: AbstractArray{T,N}
    x::A
    dx::D
end
@inline function _DualArray(
        x::A, dx::D) where {V,N,A<:AbstractArray{V,N},D<:AbstractArray{V,N}}
    return _DualArray{_dual_eltype(V),N,A,D}(x, dx)
end
_dual_eltype(::Type{T}) where {T<:AbstractFloat} = _ScalarDual{T}
_dual_eltype(::Type{Complex{T}}) where {T<:AbstractFloat} = Complex{_ScalarDual{T}}
Base.size(a::_DualArray) = size(a.x)
Base.IndexStyle(::Type{<:_DualArray{T,N,A}}) where {T,N,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(a::_DualArray, i::Int) = _mkdual(a.x[i], a.dx[i])
Base.@propagate_inbounds Base.getindex(a::_DualArray{T,N}, i::Vararg{Int,N}) where {T,N} = _mkdual(
    a.x[i...], a.dx[i...])
Base.@propagate_inbounds Base.getindex(a::_DualArray{T,1}, i::Int) where {T} = _mkdual(
    a.x[i], a.dx[i])

"""
    _PlanKernel{Mask}

Same calling convention as `_DualKernel`, for functions that do not accept dual numbers: runs their own
forward plan on each element.
"""
struct _PlanKernel{Mask,F,DF,C}
    f::F
    df::DF
    closure::C
end

@inline function _apply_kernel(k::_PlanKernel, xs::Tuple, ds::Tuple)
    y, dy = k.closure(k.f, xs..., k.df, ds...)
    return _join_dual(y, dy)
end
@inline _join_dual(y::Union{AbstractFloat,Complex{<:AbstractFloat}}, dy::Number) = _mkdual(
    y, dy)
@inline _join_dual(y, ::Nothing) = y
@inline _join_dual(y, dy) = _ValueAndTangent(y, dy)
# Element that is not a number (a tuple for instance)
struct _ValueAndTangent{Y,D}
    val::Y
    deriv::D
end
@inline _dual_val(r::_ValueAndTangent) = r.val
@inline _dual_deriv(r::_ValueAndTangent) = r.deriv

@inline (k::_DualKernel{F,Mask})(vals::Vararg{Any,M}) where {F,Mask,M} = _apply_kernel(
    k, _kernel_primals(Val(Mask), vals), _kernel_tangents(Val(Mask), vals))
@inline (k::_PlanKernel{Mask})(vals::Vararg{Any,M}) where {Mask,M} = _apply_kernel(
    k, _kernel_primals(Val(Mask), vals), _kernel_tangents(Val(Mask), vals))

@inline @generated function _kernel_primals(::Val{Mask}, vals::Tuple) where {Mask}
    return Expr(:tuple, (:(getfield(vals, $i)) for i in 1:length(Mask))...)
end
@inline @generated function _kernel_tangents(::Val{Mask}, vals::Tuple) where {Mask}
    j = length(Mask)
    return Expr(:tuple, (m ? :(getfield(vals, $(j += 1))) : :nothing for m in Mask)...)
end

struct _KernelValue{K}
    k::K
end
@inline (v::_KernelValue)(vals::Vararg{Any,M}) where {M} = _dual_val(v.k(vals...))
struct _KernelDeriv{K}
    k::K
end
@inline (v::_KernelDeriv)(vals::Vararg{Any,M}) where {M} = _dual_deriv(v.k(vals...))

@inline _drop_nothing(::Tuple{}) = ()
@inline _drop_nothing(t::Tuple{Nothing,Vararg}) = _drop_nothing(Base.tail(t))
@inline _drop_nothing(t::Tuple) = (t[1], _drop_nothing(Base.tail(t))...)

@generated function _tangent_mask(::D) where {D<:Tuple}
    return Val(Tuple(fieldtype(D, i) !== Nothing for i in 1:fieldcount(D)))
end

"""
    elementwise_kernel(f, df, args::Tuple, dargs::Tuple)

Kernel computing `f` and its derivative on the elements of `args`/`dargs`. Uses dual numbers when inference
proves that `f` accepts them, the forward plan of `f` otherwise.
"""
@inline function elementwise_kernel(f::F, df::DF, args::Tuple, dargs::Tuple) where {F,DF}
    mask = _tangent_mask(dargs)
    k = _dual_kernel(f, mask)
    # Whole CPU arrays are better served by the rules of the forward plan (BLAS, reductions, ...)
    _has_host_array(dargs...) && return _select_kernel(Union{}, k, f, df, mask, args, dargs)
    T = Base.promote_op(
        k, map(_bc_eltype, args)..., map(_bc_eltype, _drop_nothing(dargs))...)
    return _select_kernel(T, k, f, df, mask, args, dargs)
end
@inline _has_host_array() = false
@inline _has_host_array(d, rest...) = _is_host_array(_bc_eltype(d)) ||
                                      _has_host_array(rest...)
@inline _has_host_array(::Nothing, rest...) = _has_host_array(rest...)
_is_host_array(::Type) = false
_is_host_array(::Type{<:Array}) = true
_is_host_array(::Type{<:SubArray{<:Any,<:Any,P}}) where {P} = _is_host_array(P)
@inline _bc_eltype(a) = Base.Broadcast._broadcast_getindex_eltype(a)
@inline _dual_kernel(f::F, ::Val{Mask}) where {F,Mask} = _DualKernel{F,Mask}(f)
@inline _dual_kernel(::Type{T}, ::Val{Mask}) where {T,Mask} = _DualKernel{Type{T},Mask}(T)

const _DualResult = Union{
    _ScalarDual,Complex{<:_ScalarDual},AbstractFloat,Complex{<:AbstractFloat}}
@inline _select_kernel(::Type{T}, k, f, ::Nothing, mask, args, dargs) where {T<:_DualResult} = k
@inline _select_kernel(::Type{Union{}}, k, f, ::Nothing, mask, args, dargs) = _plan_kernel(
    f, nothing, mask, args, dargs)
@inline _select_kernel(::Type{T}, k, f, df, mask, args, dargs) where {T} = _plan_kernel(
    f, df, mask, args, dargs)

Base.@constprop :aggressive @noinline function _plan_kernel(
        f::F, df::DF, ::Val{Mask}, args::Tuple, dargs::Tuple) where {F,DF,Mask}
    tt = Tuple{Core.Typeof(f),map(_bc_eltype, args)...}
    plan = _forward_plan(
        tt, (df !== nothing, Mask...), IRDiffConfig(forward = true))
    c = plan.closure
    return _PlanKernel{Mask,F,DF,typeof(c)}(f, df, c)
end

#=============================================================================
 Broadcast
=============================================================================#

const _BC = Base.Broadcast.Broadcasted

# Tangents of the leaves of a `Broadcasted` tree, in the order of `Base.Broadcast.flatten`
@inline _bc_args_tangent(bc::_BC, ::Nothing) = map(Returns(nothing), bc.args)
@inline _bc_args_tangent(bc::_BC, d::StructTangent) = _bc_args_tuple(
    bc.args, getfield(d.fields, Base.fieldindex(_BC, :args)))
@inline _bc_args_tangent(bc::_BC, d::_BC) = _bc_args_tuple(bc.args, d.args)
@inline _bc_args_tuple(args::Tuple, ::Nothing) = map(Returns(nothing), args)
@inline _bc_args_tuple(args::Tuple, d::Tuple) = map(_bc_arg_tangent, args, d)
@inline _bc_arg_tangent(a, ::Nothing) = nothing
@inline _bc_arg_tangent(::_BC, ::Nothing) = nothing
@inline _bc_arg_tangent(a::_BC, d) = d
@inline _bc_arg_tangent(a, d) = _entry_tangent(to_tangent(a, d))

@inline _bc_f_tangent(bc::_BC, ::Nothing) = nothing
@inline _bc_f_tangent(bc::_BC, d::StructTangent) = getfield(
    d.fields, Base.fieldindex(_BC, :f))
@inline _bc_f_tangent(bc::_BC, d::_BC) = _component_tangent(bc.f, d.f)

function _emit_flat_tangents!(
        out::Vector{Any}, @nospecialize(A), @nospecialize(D), a_ex, d_ex)
    N = fieldcount(A)
    for i in 1:N
        Ai = fieldtype(A, i)
        ai = :(getfield($a_ex, $i))
        Di = D === Nothing ? Nothing : fieldtype(D, i)
        di = D === Nothing ? :nothing : :(getfield($d_ex, $i))
        if Ai isa DataType && Ai <: _BC
            subA = fieldtype(Ai, :args)
            if Di === Nothing
                _emit_flat_tangents!(out, subA, Nothing, :(getfield($ai, :args)), :nothing)
            elseif Di isa DataType && Di <: StructTangent
                Flds = fieldtype(Di, :fields)
                args_idx = Base.fieldindex(_BC, :args)
                subD = fieldtype(Flds, args_idx)
                _emit_flat_tangents!(out, subA, subD, :(getfield($ai, :args)),
                    subD === Nothing ? :nothing :
                    :(getfield(getfield($di, :fields), $args_idx)))
            elseif Di isa DataType && Di <: _BC
                subD = fieldtype(Di, :args)
                _emit_flat_tangents!(out, subA, subD, :(getfield($ai, :args)),
                    :(getfield($di, :args)))
            else
                _emit_flat_tangents!(out, subA, Nothing, :(getfield($ai, :args)), :nothing)
            end
        else
            push!(out, Di === Nothing ? :nothing : :(_bc_arg_tangent($ai, $di)))
        end
    end
    return out
end

@inline @generated function _flat_tangents(args::A, d::D) where {A<:Tuple,D<:Tuple}
    out = Any[]
    _emit_flat_tangents!(out, A, D, :args, :d)
    return Expr(:tuple, out...)
end

function _any_f_tangent_type(@nospecialize(T), @nospecialize(D))::Bool
    D === Nothing && return false
    (T isa DataType && T <: _BC) || return false
    A = fieldtype(T, :args)
    if D isa DataType && D <: StructTangent
        Flds = fieldtype(D, :fields)
        (Flds isa DataType && Flds <: Tuple && Base.isconcretetype(Flds)) || return true
        fieldtype(Flds, Base.fieldindex(_BC, :f)) !== Nothing && return true
        DA = fieldtype(Flds, Base.fieldindex(_BC, :args))
        DA === Nothing && return false
    elseif D isa DataType && D <: _BC
        FT = fieldtype(T, :f)
        DFT = fieldtype(D, :f)
        if DFT !== Nothing && !(Base.isconcretetype(FT) ? _is_fwd_inactive(FT) : FT <: Type)
            return true
        end
        DA = fieldtype(D, :args)
    else
        return false
    end
    (A isa DataType && A <: Tuple && Base.isconcretetype(A) &&
     DA isa DataType && DA <: Tuple && Base.isconcretetype(DA)) || return true
    for i in 1:min(fieldcount(A), fieldcount(DA))
        _any_f_tangent_type(fieldtype(A, i), fieldtype(DA, i)) && return true
    end
    return false
end

@inline @generated function _any_f_tangent(a::T, d::D) where {T,D}
    return _any_f_tangent_type(T, D)
end

# A broadcast function that captures differentiated values has a tangent of its own, which a fused
# kernel has no place for: evaluate the nested broadcasts one by one instead.
@inline function _unfuse(bc::_BC{S}, d) where {S}
    vals = map(_unfuse_arg, bc.args, _bc_args_tangent(bc, d))
    return (_BC{S}(bc.f, map(first, vals), bc.axes), _bc_f_tangent(bc, d), map(last, vals))
end
@inline _unfuse_arg(a, d) = (a, d)
@inline _unfuse_arg(a::_BC, d) = _jvp_materialize(a, d)

@inline function _kernel_broadcast(bc::_BC{S}, d) where {S}
    if _any_f_tangent(bc, d)
        node, df, dargs = _unfuse(bc, d)
        return _kernel_broadcasted(node, df, dargs)
    end
    return _kernel_broadcasted(_flatten(bc), nothing,
        _flat_tangents(
            bc.args, _bc_args_tangent(bc, d)))
end
@inline function _kernel_broadcasted(bc::_BC{S}, df, dargs::Tuple) where {S}
    k = elementwise_kernel(bc.f, df, bc.args, dargs)
    return _BC{S}(k, (bc.args..., _drop_nothing(dargs)...), bc.axes)
end

@inline jvp(::typeof(Base.Broadcast.materialize), xs::Tuple{_BC}, dxs::Tuple) = _jvp_materialize(
    xs[1], dxs[1])
@inline jvp(::typeof(Base.Broadcast.materialize), xs::Tuple{Any}, dxs::Tuple) = (
    xs[1], dxs[1])
@inline jvp(::typeof(copy), xs::Tuple{_BC}, dxs::Tuple) = _jvp_materialize(xs[1], dxs[1])

@inline function jvp(::typeof(_buffered_broadcast), xs::Tuple{Stack,_BC}, dxs::Tuple)
    s, bc = xs
    ds, d = dxs
    kbc = Base.Broadcast.instantiate(_kernel_broadcast(bc, d))
    y = _broadcast_buffer(s, kbc)
    if ds === nothing
        dy = similar(kbc, eltype(y))
        _broadcast_loop!(y, dy, kbc)
        _check_const_write(dy)
        return ((y, nothing), (nothing, nothing))
    end
    dy = _broadcast_buffer(ds, kbc)
    _broadcast_loop!(y, dy, kbc)
    return ((y, nothing), (dy, nothing))
end

@inline function _jvp_materialize(bc::_BC, d)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    if isconcretetype(R) && _is_fwd_inactive(R)
        return (Base.Broadcast.materialize(bc), nothing)
    end
    kbc = _kernel_broadcast(bc, d)
    return _run_broadcast(bc, Base.Broadcast.instantiate(kbc), R)
end

# Tuple broadcasts may mix element types (e.g. `(Float64, Int)`): evaluate each slot
# independently at compile-time index `Val(I)` so every slot stays concretely typed.
@inline _all_nothing(::Tuple{}) = true
@inline _all_nothing(t::Tuple{Nothing,Vararg}) = _all_nothing(Base.tail(t))
@inline _all_nothing(::Tuple) = false

@inline _any_host_array_val() = false
@inline _any_host_array_val(::Nothing, rest...) = _any_host_array_val(rest...)
@inline _any_host_array_val(d, rest...) = _is_host_array(typeof(d)) ||
                                          _any_host_array_val(rest...)

function _tuple_bc_len_type(@nospecialize(T))
    if T isa DataType && T <: _BC && length(T.parameters) == 4
        A = T.parameters[4]
        A isa DataType && A <: Tuple || return nothing
        n = nothing
        for p in A.parameters
            m = _tuple_bc_len_type(p)
            m === :bad && return :bad
            m === nothing && continue
            if n === nothing || n == 1
                n = m
            elseif m != 1 && m != n
                return :bad
            end
        end
        return n
    elseif T isa DataType && T <: Tuple && Base.isconcretetype(T)
        return fieldcount(T)
    end
    return nothing
end

@inline @generated function _tuple_bc_val_len(bc::BC) where {BC<:_BC}
    n = _tuple_bc_len_type(BC)
    return n isa Int ? :(Val($n)) :
           :(Val(length((bc.axes === nothing ? Base.Broadcast.combine_axes(bc.args...) :
                         bc.axes)[1])))
end

@inline _tuple_bc_eval(::_BC, d, ::Val{0}) = ()
@inline _tuple_bc_eval(bc::_BC, d, ::Val{N}) where {N} = (
    _tuple_bc_eval(bc, d, Val(N - 1))..., _jvp_tuple_bc_at(bc, d, Val(N)))

@inline function _jvp_materialize(bc::_BC{Base.Broadcast.Style{Tuple}}, d)
    d === nothing && return (Base.Broadcast.materialize(bc), nothing)
    return _jvp_materialize_tuple(bc, d, _tuple_bc_val_len(bc))
end
@inline _jvp_materialize_tuple(::_BC, d, ::Val{0}) = ((), nothing)
@inline function _jvp_materialize_tuple(bc::_BC, d, v::Val{N}) where {N}
    res = _tuple_bc_eval(bc, d, v)
    y = map(first, res)
    dy = map(last, res)
    return (y, _all_nothing(dy) ? nothing : to_tangent(y, dy))
end

@inline function _jvp_tuple_bc_at(bc::_BC, d, i::Val)
    df = _bc_f_tangent(bc, d)
    dargs = _bc_args_tangent(bc, d)
    pairs = _jvp_tuple_args_at(bc.args, dargs, i)
    vals = map(first, pairs)
    dvals = map(last, pairs)
    if df === nothing && _all_nothing(dvals)
        return (bc.f(vals...), nothing)
    end
    return _jvp_tuple_call(bc.f, df, vals, dvals)
end

@inline _jvp_tuple_args_at(::Tuple{}, ::Tuple{}, ::Val) = ()
@inline _jvp_tuple_args_at(args::Tuple, dargs::Tuple, i::Val) = (
    _jvp_tuple_arg_at(args[1], dargs[1], i),
    _jvp_tuple_args_at(Base.tail(args), Base.tail(dargs), i)...)

@inline _jvp_tuple_arg_at(a::_BC, da, i::Val) = _jvp_tuple_bc_at(a, da, i)
@inline function _jvp_tuple_arg_at(a::Tuple{Any}, da, ::Val)
    v = a[1]
    return (v, da === nothing ? nothing : _component_tangent(v, da[1]))
end
@inline function _jvp_tuple_arg_at(a::Tuple, da, ::Val{I}) where {I}
    v = a[I]
    return (v, da === nothing ? nothing : _component_tangent(v, da[I]))
end
@inline function _jvp_tuple_arg_at(a::Union{Ref,AbstractArray{<:Any,0}}, da, ::Val)
    v = a[]
    return (v, da === nothing ? nothing : _component_tangent(v, da[]))
end
@inline _jvp_tuple_arg_at(a, da, ::Val) = (
    a, da === nothing ? nothing : _component_tangent(a, da))

@inline function _jvp_tuple_call(f::F, df::DF, vals::Tuple, dvals::Tuple) where {F,DF}
    mask = _tangent_mask(dvals)
    k = _dual_kernel(f, mask)
    _any_host_array_val(dvals...) && return _jvp_tuple_plan_call(f, df, vals, dvals)
    T = Base.promote_op(
        k, map(Core.Typeof, vals)..., map(Core.Typeof, _drop_nothing(dvals))...)
    return _select_tuple_call(T, k, f, df, vals, dvals)
end
@inline function _jvp_tuple_call(::Type{T}, df::DF, vals::Tuple, dvals::Tuple) where {T,DF}
    mask = _tangent_mask(dvals)
    k = _dual_kernel(T, mask)
    _any_host_array_val(dvals...) && return _jvp_tuple_plan_call(T, df, vals, dvals)
    R = Base.promote_op(
        k, map(Core.Typeof, vals)..., map(Core.Typeof, _drop_nothing(dvals))...)
    return _select_tuple_call(R, k, T, df, vals, dvals)
end

@inline function _select_tuple_call(
        ::Type{T}, k, f, ::Nothing, vals, dvals) where {T<:_DualResult}
    r = _apply_kernel(k, vals, dvals)
    return (_dual_val(r), _dual_deriv(r))
end
@inline _select_tuple_call(::Type{Union{}}, k, f, ::Nothing, vals, dvals) = _jvp_tuple_plan_call(
    f, nothing, vals, dvals)
@inline _select_tuple_call(::Type{T}, k, f, df, vals, dvals) where {T} = _jvp_tuple_plan_call(
    f, df, vals, dvals)

@inline @generated function _tuple_call_tt(::F, ::V) where {F,V<:Tuple}
    return Tuple{F,V.parameters...}
end
@inline @generated function _tuple_call_tt(::Type{T}, ::V) where {T,V<:Tuple}
    return Tuple{Type{T},V.parameters...}
end
@inline @generated function _tuple_active_mask(::D) where {D<:Tuple}
    return Tuple(fieldtype(D, i) !== Nothing for i in 1:fieldcount(D))
end

@inline function _jvp_tuple_plan_call(f::F, df, vals::Tuple, dvals::Tuple) where {F}
    dfm = to_tangent_or_nothing(f, df)
    dm = map(to_tangent_or_nothing, vals, dvals)
    plan = _forward_plan(
        _tuple_call_tt(f, vals), _tuple_active_mask((dfm, dm...)),
        IRDiffConfig(forward = true))
    return plan.closure(f, vals..., dfm, dm...)
end
@inline function _jvp_tuple_plan_call(::Type{T}, df, vals::Tuple, dvals::Tuple) where {T}
    dm = map(to_tangent_or_nothing, vals, dvals)
    plan = _forward_plan(
        _tuple_call_tt(T, vals), _tuple_active_mask((nothing, dm...)),
        IRDiffConfig(forward = true))
    return plan.closure(T, vals..., nothing, dm...)
end

# Runs `f` with a setting of the task, restored by a `finally`: used by `@allowscalar`
@inline jvp(::typeof(task_local_storage), xs::Tuple{Any,Any,Any}, dxs::Tuple) = task_local_storage(
    () -> _jvp_tuple_plan_call(xs[1], dxs[1], (), ()), xs[2], xs[3])

# Generic styles (GPU arrays, static arrays, tuples, structured matrices): two fused broadcasts
@inline function _run_broadcast(bc::_BC, kbc::_BC, ::Type{R}) where {R}
    y = Base.Broadcast.materialize(bc)
    return (y, to_tangent(y, _broadcast_deriv(kbc)))
end
@inline _broadcast_deriv(kbc::_BC{S}) where {S} = Base.Broadcast.materialize(
    _BC{S}(_KernelDeriv(kbc.f), kbc.args, kbc.axes))

@inline function _run_broadcast(
        bc::_BC, kbc::_BC{Base.Broadcast.DefaultArrayStyle{0}}, ::Type{R}) where {R}
    r = kbc[CartesianIndex()]
    return (_dual_val(r), _dual_deriv(r))
end

# CPU arrays: value and derivative are computed in the same loop
@inline function _run_broadcast(
        bc::_BC, kbc::_BC{Base.Broadcast.DefaultArrayStyle{N}}, ::Type{R}) where {N,R}
    if !(isconcretetype(R) && R <: Number)
        y = Base.Broadcast.materialize(bc)
        return (y, to_tangent(y, _broadcast_deriv(kbc)))
    end
    y = similar(kbc, R)
    dy = similar(kbc, R)
    _broadcast_loop!(y, dy, kbc)
    return (y, dy)
end

@inline function _broadcast_loop!(y, dy, kbc::_BC)
    p = Base.Broadcast.preprocess(y, kbc)
    @inbounds @simd for I in eachindex(p)
        r = p[I]
        y[I] = _dual_val(r)
        dy[I] = _dual_deriv(r)
    end
    return nothing
end

@inline function jvp(
        ::typeof(Base.Broadcast.materialize!), xs::Tuple{AbstractArray,_BC}, dxs::Tuple)
    dest, bc = xs
    ddest, d = dxs
    if d === nothing
        Base.Broadcast.materialize!(dest, bc)
        ddest === nothing || fill!(ddest, zero(eltype(ddest)))
        return (dest, ddest)
    end
    if ddest === nothing
        _is_fwd_inactive(typeof(dest)) &&
            return (Base.Broadcast.materialize!(dest, bc), nothing)
        # The derivative is computed apart, and must be zero
        dtmp = zero_component(dest)
        jvp(Base.Broadcast.materialize!, xs, (dtmp, d))
        _check_const_write(dtmp)
        return (dest, nothing)
    end
    kbc = _kernel_broadcast(bc, d)
    args = map(a -> Base.Broadcast.broadcast_unalias(ddest, a), kbc.args)
    _run_broadcast!(Base.Broadcast.combine_styles(dest, bc), dest, ddest, bc, kbc.f, args)
    return (dest, ddest)
end
@inline jvp(::typeof(Base.Broadcast.materialize!), xs::Tuple{AbstractArray,Any}, dxs::Tuple) = jvp(
    Base.Broadcast.materialize!, (xs[1], Base.Broadcast.broadcasted(identity, xs[2])),
    (dxs[1],
        dxs[2] === nothing ? nothing :
        StructTangent{_BC}((nothing, nothing, (dxs[2],), nothing))))

# The derivative is written first: it still reads the old primal when `dest` appears in `bc`
@inline function _run_broadcast!(style, dest, ddest, bc, k, args)
    Base.Broadcast.materialize!(ddest, Base.Broadcast.broadcasted(_KernelDeriv(k), args...))
    Base.Broadcast.materialize!(dest, bc)
    return nothing
end
@inline function _run_broadcast!(
        ::Base.Broadcast.DefaultArrayStyle, dest, ddest, bc, k, args)
    kbc = Base.Broadcast.instantiate(
        _BC{Base.Broadcast.DefaultArrayStyle{ndims(dest)}}(k, args, axes(dest)))
    _broadcast_loop!(dest, ddest, kbc)
    return nothing
end

@inline _bc_dual_el(x::T, ::Nothing) where {T} = x
@inline _bc_dual_el(x::T, dx::T) where {T<:AbstractFloat} = _ScalarDual{T}(x, dx)
@inline _bc_dual_el(x::Real, dx::Real) = _ScalarDual(x, dx)

@generated function _bc_fused_rev_dual!(
        dargs::D, ddargs::DD, dy::DY, ddy::DDY, f::F, flat_args::A,
        dflat_args::DA) where {
        D<:Tuple,DD,DY<:AbstractArray,DDY,F<:_Fused,A<:Tuple,DA}
    N = fieldcount(A)
    act_mask = ntuple(i -> fieldtype(D, i) !== Nothing, N)
    init_stmts = Expr[]
    elem_exprs = Any[]
    dedup_elem_exprs = Any[]
    arr_types = Type[DY]
    DDY !== Nothing && push!(arr_types, DDY)
    accum_stmts = Expr[]
    dedup_accum_stmts = Expr[]
    fin_stmts = Expr[]
    ret_elems = Any[]
    dret_elems = Any[]

    act_in_arrs = Int[]
    act_out_arrs = Int[]
    for i in 1:N
        AT = fieldtype(A, i)
        DAT = DA === Nothing ? Nothing : fieldtype(DA, i)
        if AT <: AbstractArray && eltype(AT) <: AbstractFloat && DAT !== Nothing &&
           DAT <: AbstractArray && eltype(DAT) <: Real
            push!(act_in_arrs, i)
        end
        DT = fieldtype(D, i)
        DDT = DD === Nothing ? Nothing : fieldtype(DD, i)
        if DT <: AbstractArray && DDT !== Nothing && DDT <: AbstractArray
            push!(act_out_arrs, i)
        end
    end
    can_dedup = length(act_in_arrs) >= 2 || length(act_out_arrs) >= 2
    first_in = isempty(act_in_arrs) ? 0 : act_in_arrs[1]
    first_out = isempty(act_out_arrs) ? 0 : act_out_arrs[1]

    for i in 1:N
        AT = fieldtype(A, i)
        DAT = DA === Nothing ? Nothing : fieldtype(DA, i)
        if AT <: AbstractArray
            asym = Symbol(:a_, i)
            push!(init_stmts, :($asym = getfield(flat_args, $i)))
            push!(arr_types, AT)
            if eltype(AT) <: AbstractFloat && DAT !== Nothing && DAT <: AbstractArray &&
               eltype(DAT) <: Real
                dasym = Symbol(:da_src_, i)
                push!(init_stmts, :($dasym = getfield(dflat_args, $i)))
                push!(arr_types, DAT)
                push!(elem_exprs,
                    :(_bc_dual_el(@inbounds($asym[idx]), @inbounds($dasym[idx]))))
                push!(dedup_elem_exprs, :x_shared)
            else
                push!(elem_exprs, :(@inbounds $asym[idx]))
                push!(dedup_elem_exprs, :(@inbounds $asym[idx]))
            end
        elseif AT <: Base.RefValue
            if eltype(AT) <: AbstractFloat && DAT !== Nothing && DAT <: Base.RefValue &&
               eltype(DAT) <: Real
                rsym = Symbol(:r_, i)
                push!(init_stmts,
                    :($rsym = _bc_dual_el(
                        getfield(flat_args, $i)[], getfield(dflat_args, $i)[])))
                push!(elem_exprs, rsym)
                push!(dedup_elem_exprs, rsym)
            else
                ex = :(_bc_elem(getfield(flat_args, $i), idx))
                push!(elem_exprs, ex)
                push!(dedup_elem_exprs, ex)
            end
        elseif AT <: AbstractFloat && DAT !== Nothing
            ssym = Symbol(:s_, i)
            push!(init_stmts,
                :($ssym = _bc_dual_el(getfield(flat_args, $i), getfield(dflat_args, $i))))
            push!(elem_exprs, ssym)
            push!(dedup_elem_exprs, ssym)
        else
            ex = :(_bc_elem(getfield(flat_args, $i), idx))
            push!(elem_exprs, ex)
            push!(dedup_elem_exprs, ex)
        end
        DT = fieldtype(D, i)
        DDT = DD === Nothing ? Nothing : fieldtype(DD, i)
        if DT === Nothing
            push!(ret_elems, :nothing)
            push!(dret_elems, :nothing)
        elseif DT <: AbstractArray
            dsym = Symbol(:da_, i)
            gsym = Symbol(:g_, i)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(arr_types, DT)
            push!(accum_stmts, :($gsym = getfield(gs, $i)))
            push!(accum_stmts,
                :(@inbounds $dsym[idx] += convert(eltype($dsym), _dual_val($gsym))))
            push!(ret_elems, dsym)
            if DDT !== Nothing && DDT <: AbstractArray
                ddsym = Symbol(:dda_, i)
                push!(init_stmts, :($ddsym = getfield(ddargs, $i)))
                push!(arr_types, DDT)
                push!(accum_stmts,
                    :(@inbounds $ddsym[idx] += convert(eltype($ddsym), _dual_deriv($gsym))))
                push!(dret_elems, ddsym)
            else
                st = :(!_is_zero_deriv(_dual_deriv($gsym)) && _throw_const_write())
                push!(accum_stmts, st)
                push!(dedup_accum_stmts, :($gsym = getfield(gs, $i)))
                push!(dedup_accum_stmts,
                    :(@inbounds $dsym[idx] += convert(eltype($dsym), _dual_val($gsym))))
                push!(dedup_accum_stmts, st)
                push!(dret_elems, :nothing)
            end
        elseif DT <: Base.RefValue
            dsym = Symbol(:dr_, i)
            ssym = Symbol(:sr_, i)
            gsym = Symbol(:g_, i)
            ET = eltype(DT)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(init_stmts, :($ssym = zero($ET)))
            for target in (accum_stmts, dedup_accum_stmts)
                push!(target, :($gsym = getfield(gs, $i)))
                push!(target, :($ssym += convert($ET, _dual_val($gsym))))
            end
            push!(fin_stmts, :($dsym[] += $ssym))
            push!(ret_elems, dsym)
            if DDT !== Nothing && DDT <: Base.RefValue
                ddsym = Symbol(:ddr_, i)
                dssym = Symbol(:dsr_, i)
                DET = eltype(DDT)
                push!(init_stmts, :($ddsym = getfield(ddargs, $i)))
                push!(init_stmts, :($dssym = zero($DET)))
                for target in (accum_stmts, dedup_accum_stmts)
                    push!(target, :($dssym += convert($DET, _dual_deriv($gsym))))
                end
                push!(fin_stmts, :($ddsym[] += $dssym))
                push!(dret_elems, ddsym)
            else
                push!(dret_elems, :nothing)
            end
        else
            ssym = Symbol(:sn_, i)
            gsym = Symbol(:g_, i)
            push!(init_stmts, :($ssym = getfield(dargs, $i)))
            for target in (accum_stmts, dedup_accum_stmts)
                push!(target, :($gsym = getfield(gs, $i)))
                push!(target, :($ssym += convert($DT, _dual_val($gsym))))
            end
            push!(ret_elems, ssym)
            if DDT !== Nothing
                dssym = Symbol(:dsn_, i)
                push!(init_stmts, :($dssym = getfield(ddargs, $i)))
                for target in (accum_stmts, dedup_accum_stmts)
                    push!(target, :($dssym += convert($DDT, _dual_deriv($gsym))))
                end
                push!(dret_elems, dssym)
            else
                dssym = Symbol(:dsn_, i)
                push!(init_stmts, :($dssym = zero($DT)))
                for target in (accum_stmts, dedup_accum_stmts)
                    push!(target, :($dssym += convert($DT, _dual_deriv($gsym))))
                end
                push!(dret_elems, dssym)
            end
        end
    end
    use_linear = all(T -> IndexStyle(T) === IndexLinear(), arr_types)
    iter_ex = use_linear ? :(eachindex(IndexLinear(), dy)) : :(CartesianIndices(axes(dy)))
    dy_ex = DDY === Nothing ? :(@inbounds dy[idx]) :
            :(_bc_dual_el(@inbounds(dy[idx]), @inbounds(ddy[idx])))
    call_ex = Expr(
        :call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), dy_ex, elem_exprs...)
    gen_loop = quote
        @inbounds for idx in $iter_ex
            gs = $call_ex
            $(accum_stmts...)
        end
    end
    loop_ex = if can_dedup
        conds = Expr[]
        for k in act_in_arrs[2:end]
            push!(conds, :($(Symbol(:a_, k)) === $(Symbol(:a_, first_in))))
            push!(conds, :($(Symbol(:da_src_, k)) === $(Symbol(:da_src_, first_in))))
        end
        for k in act_out_arrs[2:end]
            push!(conds, :($(Symbol(:da_, k)) === $(Symbol(:da_, first_out))))
            push!(conds, :($(Symbol(:dda_, k)) === $(Symbol(:dda_, first_out))))
        end
        cond_ex = foldl((a, b) -> :($a && $b), conds)
        dedup_in_stmt = first_in == 0 ? :nothing :
                        :(x_shared = _bc_dual_el(
            @inbounds($(Symbol(:a_, first_in))[idx]),
            @inbounds($(Symbol(:da_src_, first_in))[idx])))
        dedup_call = Expr(:call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), dy_ex,
            dedup_elem_exprs...)
        dedup_out_stmts = Expr[]
        if first_out != 0
            gsum = foldl((a, b) -> :($a + $b), (:(getfield(gs, $k)) for k in act_out_arrs))
            dsym0 = Symbol(:da_, first_out)
            ddsym0 = Symbol(:dda_, first_out)
            push!(dedup_out_stmts, :(g_tot = $gsum))
            push!(dedup_out_stmts,
                :(@inbounds $dsym0[idx] += convert(eltype($dsym0), _dual_val(g_tot))))
            push!(dedup_out_stmts,
                :(@inbounds $ddsym0[idx] += convert(eltype($ddsym0), _dual_deriv(g_tot))))
        end
        quote
            if $cond_ex
                @inbounds for idx in $iter_ex
                    $dedup_in_stmt
                    gs = $dedup_call
                    $(dedup_out_stmts...)
                    $(dedup_accum_stmts...)
                end
            else
                $gen_loop
            end
        end
    else
        gen_loop
    end
    return Expr(:block,
        init_stmts...,
        loop_ex,
        fin_stmts...,
        :(($(Expr(:tuple, ret_elems...)), $(Expr(:tuple, dret_elems...)))))
end

@inline function jvp(::typeof(_bc_fused_rev_prim!),
        xs::Tuple{Tuple,AbstractArray,_Fused,Tuple}, dxs::Tuple)
    dargs, dy, f, flat_args = xs
    ddargs, ddy, _, dflat_args = dxs
    if ddargs === nothing && ddy === nothing && dflat_args === nothing
        return (_bc_fused_rev!(dargs, dy, f, flat_args), nothing)
    end
    return _bc_fused_rev_dual!(dargs, ddargs, dy, ddy, f, flat_args, dflat_args)
end

@inline jvp(::typeof(map), xs::Tuple{Any,AbstractArray}, dxs::Tuple) = _jvp_map(xs, dxs)
@inline function _jvp_map(xs::Tuple, dxs::Tuple)
    bc = Base.Broadcast.broadcasted(xs[1], xs[2])
    return _jvp_materialize(bc, StructTangent{_BC}((nothing, dxs[1], (dxs[2],), nothing)))
end

@inline function jvp(
        ::typeof(map!), xs::Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}, dxs::Tuple)
    f, dest = xs
    df, ddest = dxs
    srcs, dsrcs = Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs))
    all(a -> axes(a) == axes(dest), srcs) ||
        _throw_unsupported_forward("`map!` over arrays of different axes")
    d = df === nothing && all(isnothing, dsrcs) ? nothing :
        StructTangent{_BC}((nothing, df, dsrcs, nothing))
    return jvp(Base.Broadcast.materialize!,
        (dest, Base.Broadcast.broadcasted(f, srcs...)), (ddest, d))
end

#=============================================================================
 Reductions
=============================================================================#

@inline Base.typemax(::Type{_ScalarDual{T}}) where {T<:Real} = _ScalarDual{T}(
    typemax(T), zero(T))
@inline Base.typemin(::Type{_ScalarDual{T}}) where {T<:Real} = _ScalarDual{T}(
    typemin(T), zero(T))

# Reduce the two fields independently so LLVM can vectorize the mapped sum.
@inline function _sum_dual_kernel(k, x, dx)
    y = dy = zero(eltype(x))
    @inbounds @simd for i in eachindex(x, dx)
        v = k(x[i], dx[i])
        y += v.val
        dy += v.deriv
    end
    return y, dy
end

# Elements carry both value and derivative through the reduction operator
@inline function _jvp_mapreduce(f, df, op, x, dx, nt::NamedTuple)
    k = elementwise_kernel(f, df, (x,), (dx,))
    # StridedVector also includes device arrays that forbid scalar indexing.
    if (op === Base.add_sum || op === (+)) && isempty(nt) && k isa _DualKernel &&
       x isa StridedVector{<:Union{Float32,Float64}} && dx isa StridedVector{eltype(x)} &&
       _is_host_array(typeof(x)) && _is_host_array(typeof(dx)) &&
       Base.promote_op(k, eltype(x), eltype(dx)) === _ScalarDual{eltype(x)}
        return _sum_dual_kernel(k, x, dx)
    end
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(
        k, x, _drop_nothing((dx,))...))
    return _reduce_duals(op, bc, nt)
end
# The operators of `FastMath` on dual numbers: Base gives the array of the result of a reduction the type of a number
@inline _plain_op(op) = op
@inline _plain_op(::typeof(Base.FastMath.max_fast)) = max
@inline _plain_op(::typeof(Base.FastMath.min_fast)) = min
@inline _plain_op(::typeof(Base.FastMath.add_fast)) = +
@inline _plain_op(::typeof(Base.FastMath.mul_fast)) = *
@inline _reduce_duals(op, bc, nt::NamedTuple) = _reduce_plain_duals(
    _plain_op(op), bc, _dual_init(nt))
# An `init` of the type of the numbers: the reduction gives dual numbers, and Base types its result after `init`
@inline _dual_init(nt::NamedTuple) = haskey(nt, :init) && nt.init isa Real ?
                                     merge(
    nt, (init = _ScalarDual(nt.init, zero(nt.init)),)) : nt
@inline function _reduce_plain_duals(op, bc, nt::NamedTuple)
    if haskey(nt, :dims) && !(nt.dims isa Colon)
        r = mapreduce(identity, op, Base.Broadcast.materialize(bc); nt...)
        return (map(_dual_val, r), map(_dual_deriv, r))
    end
    r = mapreduce(identity, op, bc; nt...)
    return (_dual_val(r), _dual_deriv(r))
end

const _NumArray = AbstractArray{<:Union{AbstractFloat,Complex{<:AbstractFloat}}}

# Names of Base reductions and the operator they stand for
for (f, op) in ((sum, Base.add_sum), (prod, Base.mul_prod), (maximum, max), (minimum, min))
    @eval @inline _reduction_op(::typeof($f)) = $op
end
const _Reduction = Union{typeof(sum),typeof(prod),typeof(maximum),typeof(minimum)}

@inline jvp(r::_Reduction, xs::Tuple{_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    identity, nothing, _reduction_op(r), xs[1], dxs[1], (;))
@inline jvp(r::_Reduction, xs::Tuple{Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[1], dxs[1], _reduction_op(r), xs[2], dxs[2], (;))
@inline jvp(::typeof(sum), xs::Tuple{_NumArray}, dxs::Tuple) = (sum(xs[1]), sum(dxs[1]))
@inline jvp(::typeof(mapreduce), xs::Tuple{Any,Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[1], dxs[1], xs[2], xs[3], dxs[3], (;))

@inline jvp(::typeof(Core.kwcall), xs::Tuple{NamedTuple,_Reduction,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    identity, nothing, _reduction_op(xs[2]), xs[3], dxs[3], xs[1])
@inline jvp(::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(sum),_NumArray}, dxs::Tuple) = (
    sum(xs[3]; xs[1]...), sum(dxs[3]; _drop_init(xs[1])...))
@inline _drop_init(nt::NamedTuple{N}) where {N} = :init in N ?
                                                  Base.structdiff(
    nt, NamedTuple{(:init,)}) :
                                                  nt
@inline jvp(::typeof(Core.kwcall), xs::Tuple{NamedTuple,_Reduction,Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[3], dxs[3], _reduction_op(xs[2]), xs[4], dxs[4], xs[1])
@inline jvp(::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(mapreduce),Any,Any,_NumArray}, dxs::Tuple) = _jvp_mapreduce(
    xs[3], dxs[3], xs[4], xs[5], dxs[5], xs[1])

@inline function _jvp_extrema(f, df, x, dx, nt::NamedTuple)
    k = elementwise_kernel(f, df, (x,), (dx,))
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(
        k, x, _drop_nothing((dx,))...))
    return _reduce_extrema(bc, nt)
end
@inline function _jvp_mapreduce(
        f::Base.ExtremaMap, df, ::typeof(Base._extrema_rf), x, dx, nt::NamedTuple)
    return _jvp_extrema(f.f, tangent_getfield(f.f, df, :f), x, dx, nt)
end
@inline function _reduce_extrema(bc, nt::NamedTuple)
    if haskey(nt, :dims) && !(nt.dims isa Colon)
        r = extrema(Base.Broadcast.materialize(bc); nt...)
        return (map(_extrema_val, r), map(_extrema_deriv, r))
    end
    r = extrema(bc; nt...)
    return (_extrema_val(r), _extrema_deriv(r))
end
@inline _extrema_val(t::Tuple{Any,Any}) = (_dual_val(t[1]), _dual_val(t[2]))
@inline _extrema_deriv(t::Tuple{Any,Any}) = (_dual_deriv(t[1]), _dual_deriv(t[2]))

@inline jvp(::typeof(extrema), xs::Tuple{_NumArray}, dxs::Tuple) = _jvp_extrema(
    identity, nothing, xs[1], dxs[1], (;))
@inline jvp(::typeof(extrema), xs::Tuple{Any,_NumArray}, dxs::Tuple) = _jvp_extrema(
    xs[1], dxs[1], xs[2], dxs[2], (;))
@inline jvp(::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(extrema),_NumArray}, dxs::Tuple) = _jvp_extrema(
    identity, nothing, xs[3], dxs[3], xs[1])
@inline jvp(::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(extrema),Any,_NumArray}, dxs::Tuple) = _jvp_extrema(
    xs[3], dxs[3], xs[4], dxs[4], xs[1])

const _LinearKw = Union{typeof(cumsum),typeof(reverse),typeof(repeat),typeof(diff)}
@inline function jvp(
        ::typeof(Core.kwcall), xs::Tuple{NamedTuple,_LinearKw,_NumArray}, dxs::Tuple)
    return (xs[2](xs[3]; xs[1]...), xs[2](dxs[3]; xs[1]...))
end
@inline function jvp(
        ::typeof(Core.kwcall), xs::Tuple{NamedTuple,typeof(cat),Vararg}, dxs::Tuple)
    As = Base.tail(Base.tail(xs))
    y = cat(As...; xs[1]...)
    return (y,
        to_tangent(y, cat(map(_cat_tangent, As, Base.tail(Base.tail(dxs)))...; xs[1]...)))
end

#=============================================================================
 Linear algebra
=============================================================================#

@inline _linop(f, ::Nothing, ::Nothing) = nothing
@inline _linop(f, ::Nothing, b) = nothing
@inline _linop(f, a, ::Nothing) = nothing
@inline _linop(f, a, b) = f(a, b)

const _Arr = AbstractArray{<:Number}

@inline function jvp(::typeof(+), xs::Tuple{_Arr,_Arr}, dxs::Tuple)
    y = xs[1] + xs[2]
    return (y, to_tangent(y, _tadd(dxs[1], dxs[2])))
end
@inline function jvp(::typeof(-), xs::Tuple{_Arr,_Arr}, dxs::Tuple)
    y = xs[1] - xs[2]
    return (y, to_tangent(y, _tadd(dxs[1], _tneg(dxs[2]))))
end

@inline function jvp(
        ::typeof(*), xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple)
    A, B = xs
    dA, dB = dxs
    y = A * B
    return (y, _mul_tangent(y, A, B, dA, dB))
end
@inline _mul_tangent(y, A, B, ::Nothing, ::Nothing) = nothing
@inline _mul_tangent(y, A, B, ::Nothing, dB) = to_tangent(y, A * dB)
@inline _mul_tangent(y, A, B, dA, ::Nothing) = to_tangent(y, dA * B)
@inline _mul_tangent(y, A, B, dA, dB) = to_tangent(y, dA * B + A * dB)
@inline function _mul_tangent(y::StridedVecOrMat, A::AbstractMatrix, B::AbstractVecOrMat,
        dA::AbstractMatrix, dB::AbstractVecOrMat)
    return mul!(dA * B, A, dB, true, true)
end

@inline function jvp(::typeof(/), xs::Tuple{_Arr,Number}, dxs::Tuple)
    y = xs[1] / xs[2]
    return (y, to_tangent(y, _tdiv(_tadd(dxs[1], _tneg(_tscale(y, dxs[2]))), xs[2])))
end

@inline function jvp(::typeof(LinearAlgebra.mul!), xs::Tuple{_Arr,Any,Any}, dxs::Tuple)
    C, A, B = xs
    dC, dA, dB = dxs
    if dC === nothing
        (dA === nothing && dB === nothing) || _throw_const_write()
    elseif dA === nothing && dB === nothing
        fill!(dC, zero(eltype(dC)))
    elseif dA === nothing
        mul!(dC, A, dB)
    else
        mul!(dC, dA, B)
        dB === nothing || mul!(dC, A, dB, true, true)
    end
    mul!(C, A, B)
    return (C, dC)
end
@inline function jvp(
        ::typeof(LinearAlgebra.mul!), xs::Tuple{_Arr,Any,Any,Number,Number}, dxs::Tuple)
    C, A, B, α, β = xs
    dC, dA, dB, dα, dβ = dxs
    if dC === nothing
        all(isnothing, dxs) || _throw_const_write()
    else
        # dC = β dC + dβ C + α (dA B + A dB) + dα A B, with a strong zero for β == false
        iszero(β) ? fill!(dC, zero(eltype(dC))) : rmul!(dC, β)
        dβ === nothing || (dC .+= dβ .* C)
        dA === nothing || mul!(dC, dA, B, α, true)
        dB === nothing || mul!(dC, A, dB, α, true)
        dα === nothing || mul!(dC, A, B, dα, true)
    end
    mul!(C, A, B, α, β)
    return (C, dC)
end

@inline function jvp(::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray}, dxs::Tuple)
    α, X, Y = xs
    dα, dX, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing) || _throw_const_write()
        LinearAlgebra.axpy!(α, X, Y)
        return (Y, nothing)
    end
    if dα !== nothing && Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = copy(X)
            dX === nothing ||
                LinearAlgebra.axpy!(α, Base.mightalias(dX, dY) ? copy(dX) : dX, dY)
            LinearAlgebra.axpy!(dα, X0, dY)
            LinearAlgebra.axpy!(α, X, Y)
        else
            _axpy_aliased!(α, dα, X, dX, Y, dY)
        end
    else
        dX === nothing || LinearAlgebra.axpy!(α, dX, dY)
        dα === nothing || LinearAlgebra.axpy!(dα, X, dY)
        LinearAlgebra.axpy!(α, X, Y)
    end
    return (Y, dY)
end
@inline function jvp(::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray{<:Integer},AbstractArray,
            AbstractArray{<:Integer}}, dxs::Tuple)
    α, X, rx, Y, ry = xs
    dα, dX, _, dY, _ = dxs
    jvp(LinearAlgebra.axpy!, (α, view(X, rx), view(Y, ry)),
        (dα, dX === nothing ? nothing : view(dX, rx),
            dY === nothing ? nothing : view(dY, ry)))
    return (Y, dY)
end
function _axpy_aliased!(α, dα, X, dX, Y, dY)
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        dxi = dX === nothing ? nothing : dX[ix]
        dY[iy] = _tadd(dY[iy], _tadd(_tscale(α, dxi), dα * xi))
        Y[iy] = muladd(α, xi, Y[iy])
    end
    return nothing
end

@inline function jvp(::typeof(LinearAlgebra.axpby!),
        xs::Tuple{Number,AbstractArray,Number,AbstractArray}, dxs::Tuple)
    α, X, β, Y = xs
    dα, dX, dβ, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing && dβ === nothing) || _throw_const_write()
        LinearAlgebra.axpby!(α, X, β, Y)
        return (Y, nothing)
    end
    if Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = dα === nothing ? nothing : copy(X)
            Y0 = dβ === nothing ? nothing : copy(Y)
            dX0 = dX === nothing ? nothing : copy(dX)
            if dX0 !== nothing
                LinearAlgebra.axpby!(α, dX0, β, dY)
            else
                iszero(β) ? fill!(dY, zero(eltype(dY))) : rmul!(dY, β)
            end
            dα === nothing || LinearAlgebra.axpy!(dα, X0, dY)
            dβ === nothing || LinearAlgebra.axpy!(dβ, Y0, dY)
            LinearAlgebra.axpby!(α, X, β, Y)
        else
            _axpby_aliased!(α, dα, X, dX, β, dβ, Y, dY)
        end
    else
        if dX !== nothing
            LinearAlgebra.axpby!(α, dX, β, dY)
        else
            iszero(β) ? fill!(dY, zero(eltype(dY))) : rmul!(dY, β)
        end
        dα === nothing || LinearAlgebra.axpy!(dα, X, dY)
        dβ === nothing || LinearAlgebra.axpy!(dβ, Y, dY)
        LinearAlgebra.axpby!(α, X, β, Y)
    end
    return (Y, dY)
end
function _axpby_aliased!(α, dα, X, dX, β, dβ, Y, dY)
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        yi = Y[iy]
        dyi = dY[iy]
        dxi = dX === nothing ? nothing : dX[ix]
        d = iszero(β) ? zero(dyi) : β * dyi
        dβ === nothing || (d += dβ * yi)
        dxi === nothing || (d += α * dxi)
        dα === nothing || (d += dα * xi)
        dY[iy] = d
        Y[iy] = iszero(β) ? α * xi : muladd(α, xi, β * yi)
    end
    return nothing
end

@inline jvp(::typeof(LinearAlgebra.dot), xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple) = (
    dot(xs[1], xs[2]), _tadd(_linop(dot, dxs[1], xs[2]), _linop(dot, xs[1], dxs[2])))
@inline jvp(::typeof(LinearAlgebra.tr), xs::Tuple{AbstractMatrix}, dxs::Tuple) = (
    tr(xs[1]), tr(dxs[1]))

@inline function jvp(::typeof(LinearAlgebra.norm), xs::Tuple{_NumArray}, dxs::Tuple)
    y = norm(xs[1])
    return (y, iszero(y) ? zero(y) : real(dot(xs[1], dxs[1])) / y)
end
@inline function jvp(::typeof(LinearAlgebra.norm), xs::Tuple{_NumArray,Real}, dxs::Tuple)
    x, p = xs
    dxs[2] === nothing || _throw_unsupported_forward("`norm(x, p)` with respect to `p`")
    dx = dxs[1]
    p == 2 && return jvp(norm, (x,), (dx,))
    y = norm(x, p)
    if isinf(p)
        a, da = _jvp_mapreduce(abs, nothing, p > 0 ? max : min, x, dx, (;))
        return (y, convert(typeof(y), da))
    end
    # d‖x‖ₚ = ‖x‖ₚ^(1-p) Σ |xᵢ|^(p-2) Re(conj(xᵢ) dxᵢ)
    s = sum(Base.Broadcast.instantiate(Base.Broadcast.broadcasted(_NormTerm(p), x, dx)))
    return (y, iszero(y) ? zero(y) : convert(typeof(y), y^(1 - p) * s))
end
struct _NormTerm{P}
    p::P
end
@inline function (t::_NormTerm)(x, dx)
    a = abs(x)
    s = real(conj(x) * dx)
    return iszero(a) ? zero(a^(t.p - 2) * s) : a^(t.p - 2) * s
end

@inline jvp(::typeof(\), xs::Tuple{AbstractMatrix,AbstractVecOrMat}, dxs::Tuple) = _solve_jvp(
    xs..., dxs...)
# For the matrices that have no rule in `solve_rules.jl`
@inline function _solve_jvp(A, B, dA, dB)
    size(A, 1) == size(A, 2) || _throw_unsupported_forward("a least-squares solve `A \\ b`")
    X = A \ B
    rhs = _tadd(dB, _tneg(_linop(*, dA, X)))
    return (X, to_tangent(X, A \ rhs))
end
@inline function jvp(::typeof(inv), xs::Tuple{AbstractMatrix}, dxs::Tuple)
    Y = inv(xs[1])
    return (Y, to_tangent(Y, -(Y * dxs[1] * Y)))
end
@inline function jvp(::typeof(LinearAlgebra.det), xs::Tuple{AbstractMatrix}, dxs::Tuple)
    A = xs[1]
    dA = dxs[1]
    y = det(A)
    dy = iszero(y) ? _det_singular_jvp(A, dA) : y * tr(A \ dA)
    return (y, convert(typeof(y), dy))
end
function _det_singular_jvp(A::AbstractMatrix, dA::AbstractMatrix)
    n = size(A, 1)
    T = promote_type(float(eltype(A)), float(eltype(dA)))
    n == 0 && return zero(T)
    n == 1 && return convert(T, sum(dA))
    if T <: LinearAlgebra.BlasFloat
        Am = A isa Matrix{T} ? A : Matrix{T}(A)
        dAm = dA isa Matrix{T} ? dA : Matrix{T}(dA)
        F = svd(Am)
        U, S, V = F.U, F.S, F.V
        p = similar(S)
        acc = one(eltype(S))
        @inbounds for k in 1:n
            p[k] = acc
            acc *= S[k]
        end
        acc = one(eltype(S))
        @inbounds for k in n:-1:1
            p[k] *= acc
            acc *= S[k]
        end
        return det(U * F.Vt) * dot(U, dAm * (V * Diagonal(p)))
    end
    Am = Matrix{T}(A)
    s = zero(T)
    tmp = Vector{T}(undef, n)
    for j in 1:n
        copyto!(tmp, view(Am, :, j))
        copyto!(view(Am, :, j), view(dA, :, j))
        s += det(Am)
        copyto!(view(Am, :, j), tmp)
    end
    return s
end
@inline function jvp(::typeof(LinearAlgebra.logdet), xs::Tuple{AbstractMatrix}, dxs::Tuple)
    y = logdet(xs[1])
    return (y, convert(typeof(y), tr(xs[1] \ dxs[1])))
end
function _det_grad_tangent(invA_adj, G, dA, dyv)
    t1 = dyv === nothing ? nothing : conj(dyv) .* invA_adj
    t2 = dA === nothing ? nothing : -(G * adjoint(dA) * invA_adj)
    return _tadd(t1, t2)
end
function jvp(::typeof(_det_grad_matrix), xs::Tuple{AbstractMatrix,Number}, dxs::Tuple)
    A, yv = xs
    dA, dyv = dxs
    if is_gpu_array(A) || iszero(yv)
        _throw_unsupported_forward("second derivative of `det` on GPU or at a singular matrix")
    end
    F = LinearAlgebra.lu(A isa Matrix ? A : Matrix(A); check = false)
    LinearAlgebra.issuccess(F) ||
        _throw_unsupported_forward("second derivative of `det` at a singular matrix")
    invA_adj = adjoint(inv(F))
    G = conj(yv) .* invA_adj
    dG = _det_grad_tangent(invA_adj, G, dA, dyv)
    return (G, dG === nothing ? zero_tangent(G) : to_tangent(G, dG))
end

# Factorizations. The tangent of a factorization holds the tangents of its factors.

const _LU = LinearAlgebra.LU{<:Number,<:StridedMatrix}
const _Cholesky = LinearAlgebra.Cholesky{<:Number,<:StridedMatrix}

# P A = L U  =>  L⁻¹ (P dA) U⁻¹ = L⁻¹ dL + dU U⁻¹, whose terms are strictly lower and upper triangular
function _lu_tangent(F::_LU, dA)
    dA === nothing && return zero_tangent(F)
    m, n = size(F)
    if m != n
        k = min(m, n)
        D = dA[F.p, :]
        C = F.factors[1:k, 1:k]
        L, U = UnitLowerTriangular(C), UpperTriangular(C)
        X = (L \ D[1:k, 1:k]) / U
        dL, dU = L * tril(X, -1), triu(X) * U
        if m > n
            rows = (k + 1):m
            D[rows, :] = (D[rows, :] - F.factors[rows, :] * dU) / U
        else
            cols = (k + 1):n
            D[:, cols] = L \ (D[:, cols] - dL * F.factors[:, cols])
        end
        D[1:k, 1:k] = dL + dU
        return typeof(F)(D, copy(F.ipiv), F.info)
    end
    L, U = UnitLowerTriangular(F.factors), UpperTriangular(F.factors)
    X = rdiv!(ldiv!(L, convert(typeof(F.factors), dA[F.p, :])), U)
    dfactors = L * tril(X, -1) + triu(X) * U
    return typeof(F)(dfactors, copy(F.ipiv), F.info)
end
@inline function jvp(
        ::typeof(LinearAlgebra.lu), xs::Tuple{StridedMatrix,Vararg}, dxs::Tuple)
    F = lu(xs...)
    return (F, _lu_tangent(F, dxs[1]))
end
@inline function jvp(::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.lu),StridedMatrix,Vararg}, dxs::Tuple)
    F = Core.kwcall(xs...)
    return (F, _lu_tangent(F, dxs[3]))
end

# A = L L'  =>  L⁻¹ dA L⁻' = M + M' with M = L⁻¹ dL lower triangular
function _cholesky_tangent(F::_Cholesky, dA)
    dA === nothing && return zero_tangent(F)
    L = F.L
    X = rdiv!(ldiv!(L, Matrix{eltype(F)}(dA)), L')
    M = tril!(X)
    for i in axes(M, 1)
        M[i, i] = real(M[i, i]) / 2
    end
    dL = L * M
    return typeof(F)(
        F.uplo == 'L' ? dL : convert(typeof(F.factors), copy(dL')), F.uplo, F.info)
end
const _CholeskyArg = Union{StridedMatrix{<:Number},
    Symmetric{<:Real,<:StridedMatrix},Hermitian{<:Number,<:StridedMatrix}}
@inline function jvp(
        ::typeof(LinearAlgebra.cholesky), xs::Tuple{_CholeskyArg,Vararg}, dxs::Tuple)
    F = cholesky(xs...)
    return (F, _cholesky_tangent(F, dxs[1]))
end
@inline function jvp(::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.cholesky),_CholeskyArg,Vararg}, dxs::Tuple)
    F = Core.kwcall(xs...)
    return (F, _cholesky_tangent(F, dxs[3]))
end

# A = V Λ V': dΛ is the diagonal of V' dA V, and the rest of it gives the rotation of the vectors
const _RealSymmetric = Union{Symmetric{<:LinearAlgebra.BlasReal,<:StridedMatrix},
    Hermitian{<:LinearAlgebra.BlasReal,<:StridedMatrix}}
@inline function jvp(::typeof(LinearAlgebra.eigvals), xs::Tuple{_RealSymmetric}, dxs::Tuple)
    F = eigen(xs[1])
    return (F.values, diag(F.vectors' * dxs[1] * F.vectors))
end
@inline function jvp(::typeof(LinearAlgebra.eigen), xs::Tuple{_RealSymmetric}, dxs::Tuple)
    F = eigen(xs[1])
    λ, V = F.values, F.vectors
    W = V' * dxs[1] * V
    dλ = diag(W)
    for j in axes(W, 2), i in axes(W, 1)
        W[i, j] = i == j ? zero(eltype(W)) : W[i, j] / (λ[j] - λ[i])
    end
    return (F, typeof(F)(dλ, V * W))
end
@inline function jvp(
        ::typeof(LinearAlgebra.svdvals), xs::Tuple{StridedMatrix{<:LinearAlgebra.BlasReal}}, dxs::Tuple)
    F = svd(xs[1])
    return (F.S, diag(F.U' * dxs[1] * F.V))
end

# dA * X, from the tangents of the factors of A
function _factor_tangent_mul(F::_LU, dF::_LU, X)
    L, U = UnitLowerTriangular(F.factors), UpperTriangular(F.factors)
    Y = tril(dF.factors, -1) * (U * X) + L * (triu(dF.factors) * X)
    return Y isa AbstractVector ? Y[invperm(F.p)] : Y[invperm(F.p), :]
end
function _factor_tangent_mul(F::_Cholesky, dF::_Cholesky, X)
    L, dL = F.L, dF.L
    return dL * (L' * X) + L * (dL' * X)
end
@inline _factor_rhs_tangent(F, ::Nothing, dB, X) = dB
@inline _factor_rhs_tangent(F, dF, dB, X) = _tadd(dB, _tneg(_factor_tangent_mul(F, dF, X)))

@inline function jvp(
        ::typeof(\), xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple)
    F, B = xs
    X = F \ B
    return (X, to_tangent(X, F \ _factor_rhs_tangent(F, dxs[1], dxs[2], X)))
end
@inline function jvp(
        ::typeof(LinearAlgebra.ldiv!), xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple)
    F, B = xs
    dF, dB = dxs
    dB === nothing && _throw_const_write()
    ldiv!(F, B)
    dF === nothing || (dB .-= _factor_tangent_mul(F, dF, B))
    ldiv!(F, dB)
    return (B, dB)
end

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

@inline function jvp(::typeof(Base.range_start_stop_length), xs::Tuple{T,T,Integer},
        dxs::Tuple) where {T<:Base.IEEEFloat}
    r = Base.range_start_stop_length(xs...)
    da, db = _tangent_or_zero(xs[1], dxs[1]), _tangent_or_zero(xs[2], dxs[2])
    return (r, _range_tangent(r, da, (db - da) / max(xs[3] - 1, 1)))
end
@inline function jvp(::typeof(Base.range_start_step_length), xs::Tuple{T,T,Integer},
        dxs::Tuple) where {T<:Base.IEEEFloat}
    r = Base.range_start_step_length(xs...)
    return (r, _range_tangent(r, dxs[1], dxs[2]))
end
@inline function jvp(::Colon, xs::Tuple{T,T,T}, dxs::Tuple) where {T<:Base.IEEEFloat}
    r = (:)(xs...)
    return (r, _range_tangent(r, dxs[1], dxs[2]))
end

#=============================================================================
 EnzymeRules.forward and ChainRulesCore.frule bridges
=============================================================================#

const _FwdRuleConfig{NP,NS} = EnzymeCore.EnzymeRules.FwdConfig{NP,NS,1,false,false}

"""
    has_enzyme_forward_rule(f, argtypes)::Bool

Check whether a custom `EnzymeRules.forward` method exists for `f`, ignoring generic fallbacks.
"""
function has_enzyme_forward_rule(
        f::FuncRef, argtypes::TypeRef, own_only::Bool = false,
        kw::TypeRef = TypeRef(Nothing), width::Int = 1)::Bool
    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    # Type{<:Duplicated} and Type{<:BatchDuplicated} intersect at Type{Union{}}.
    # Restrict the argument annotations to the requested width as well.
    anns = _map_types(ts) do t
        if !isconcretetype(t.type)
            EnzymeCore.Annotation{<:t.type}
        elseif width == 0
            EnzymeCore.Annotation{t.type}
        elseif width == 1
            Union{EnzymeCore.Const{t.type},EnzymeCore.Duplicated{t.type}}
        else
            Union{EnzymeCore.Const{t.type},EnzymeCore.BatchDuplicated{t.type,width}}
        end
    end
    cfg = TypeRef(width == 0 ? EnzymeRules.FwdConfig :
                  width == 1 ? _FwdRuleConfig :
                  _BatchFwdRuleConfig{NP,NS,width} where {NP,NS})
    ret = if kw.type === Nothing || width == 0
        TypeRef(Type)
    elseif width == 1
        TypeRef(Type{<:Union{EnzymeCore.Const,EnzymeCore.Duplicated}})
    else
        TypeRef(Type{<:Union{EnzymeCore.Const,EnzymeCore.BatchDuplicated{T,width} where T}})
    end
    ms = try
        methods(EnzymeCore.EnzymeRules.forward,
            Tuple{cfg.type,EnzymeCore.Annotation{FT},ret.type,_raw_types(anns)...})
    catch
        _rethrow_interrupt()
        return false
    end
    for m in ms
        own_only && m.module !== IRDiff && continue
        kw.type !== Nothing && !_accepts_keywords(m, kw) && continue
        params = _params(m.sig)
        length(params) >= 4 || continue
        p_func = params[3]
        p_func isa TypeVar && (p_func = p_func.ub)
        EnzymeCore.Const{_IRDiffDummyCallable} <: p_func && continue
        _enzyme_params_match_args(params, 5, ts, m.sig) && return true
    end
    return false
end

# Width zero searches all widths so a mismatched rule cannot silently disappear
# through inlining. The call site resolves the exact method during preparation.
function _uses_enzyme_forward(f::FuncRef, args::TypeRef, config::IRDiffConfig)
    return has_enzyme_forward_rule(f, args, !config.enzyme_rules, TypeRef(Nothing), 0)
end

const _AUTO_FORWARD_LIMIT = 12

# Expose compatible widths to the dense gradient planner. A pushforward
# with explicit directions must never silently change its tuple length.
struct EnzymeWidthError <: Exception
    signature::String
    requested::Int
    available::Vector{Int}
end
function Base.showerror(io::IO, err::EnzymeWidthError)
    print(io, "No compatible EnzymeRules.forward method for ", err.signature,
        " at width ", err.requested, ". Define a matching method or explicitly ignore the rule.")
end

# Resolve the exact annotations only once the argument tangents are known.
# Method discovery alone cannot tell Const and Duplicated arguments apart.
function _select_enzyme_forward(callee, types, R, activity, width, world)
    f, tt, active, kw = if callee === Core.kwcall
        (types.parameters[2].instance, Tuple{types.parameters[3:end]...},
            (false, activity[4:end]...), types.parameters[1])
    else
        (callee, types, activity, Nothing)
    end
    function signature(n)
        cfg = EnzymeRules.FwdConfig{R !== Nothing,!_is_fwd_inactive(R),n,false,false}
        function ann(T, a)
            !a ? EnzymeCore.Const{T} :
            n == 1 ? EnzymeCore.Duplicated{T} : EnzymeCore.BatchDuplicated{T,n}
        end
        RT = ann(R, !_is_fwd_inactive(R))
        args = map(ann, Tuple(tt.parameters), Base.tail(active))
        return Tuple{cfg,ann(Core.Typeof(f), active[1]),Type{RT},args...}
    end
    function supported(sig)
        m = Base._which(Tuple{typeof(EnzymeRules.forward),sig.parameters...};
            world, raise = false)
        return m !== nothing && (kw === Nothing || _accepts_keywords(m.method, TypeRef(kw)))
    end
    supported(signature(width)) && return :enzyme
    scalar = signature(1)
    name = _rule_signature(f, tt)
    if width == 1 || !supported(scalar)
        available = [n for n in 2:_AUTO_FORWARD_LIMIT if supported(signature(n))]
        throw(EnzymeWidthError(name, width, available))
    end
    # Repeating the scalar rule is valid only when it has no observable effects.
    fn, sig = kw === Nothing ? (EnzymeRules.forward, scalar) :
              (Core.kwcall, Tuple{kw,typeof(EnzymeRules.forward),scalar.parameters...})
    effects = Base.infer_effects(fn, sig; world)
    CC.is_effect_free(effects) || throw(ArgumentError(
        "Cannot repeat the scalar EnzymeRules.forward method for $name at width $width. " *
        "It may have side effects. Define a BatchDuplicated method."))
    @warn "No EnzymeRules.forward method for $name at width $width. Applying the scalar rule once per direction." maxlog=1 _id=hash(
        (:irdiff_scalar_fallback, f, tt, kw, width))
    return :enzyme_scalar
end

@inline _enzyme_fwd_ann(x, ::Nothing) = EnzymeCore.Const(x)
@inline _enzyme_fwd_ann(x, dx) = EnzymeCore.Duplicated(x, to_tangent(x, dx))

"""
    enzyme_forward(f, df, ::Type{R}, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `EnzymeRules.forward` for `f(xs...)::R`.
"""
@inline function enzyme_forward(f, df, ::Type{R}, xs::Tuple, dxs::Tuple) where {R}
    anns = map(_enzyme_fwd_ann, xs, dxs)
    f_ann = _enzyme_fwd_ann(f, df)
    if _is_fwd_inactive(R)
        y = EnzymeCore.EnzymeRules.forward(
            _FwdRuleConfig{R !== Nothing,false}(), f_ann, EnzymeCore.Const{R}, anns...)
        return (y, nothing)
    end
    r = EnzymeCore.EnzymeRules.forward(
        _FwdRuleConfig{true,true}(), f_ann, EnzymeCore.Duplicated{R}, anns...)
    return (r.val, r.dval)
end
# `f(args...; kw...)` with inactive keywords: the rule of `f`, with `kw` as keyword arguments
@inline function enzyme_forward(
        ::typeof(Core.kwcall), df, ::Type{R}, xs::Tuple, dxs::Tuple) where {R}
    kw, f = xs[1], xs[2]
    anns = map(_enzyme_fwd_ann, Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs)))
    if _is_fwd_inactive(R)
        y = EnzymeCore.EnzymeRules.forward(_FwdRuleConfig{R !== Nothing,false}(),
            EnzymeCore.Const(f), EnzymeCore.Const{R}, anns...; kw...)
        return (y, nothing)
    end
    r = EnzymeCore.EnzymeRules.forward(_FwdRuleConfig{true,true}(), EnzymeCore.Const(f),
        EnzymeCore.Duplicated{R}, anns...; kw...)
    return (r.val, r.dval)
end

"""
    IRDiffForwardRuleConfig <: ChainRulesCore.RuleConfig{HasForwardsMode}

`RuleConfig` through which `frule`s call back into IRDiff (`frule_via_ad`).
"""
struct IRDiffForwardRuleConfig <: ChainRulesCore.RuleConfig{HasForwardsMode}
    config::IRDiffConfig
end

function _has_concrete_frule(sig::TypeRef, f_param_idx::Int, user_only::Bool)::Bool
    ms = try
        methods(ChainRulesCore.frule, sig.type)
    catch
        _rethrow_interrupt()
        return false
    end
    for m in ms
        user_only && nameof(Base.moduleroot(m.module)) === :ChainRules && continue
        params = _params(m.sig)
        length(params) >= f_param_idx || continue
        pf = params[f_param_idx]
        Base.isvarargtype(pf) && continue
        pf isa TypeVar && (pf = pf.ub)
        _IRDiffDummyCallable <: pf || return true
    end
    return false
end

"""
    has_frule(f, argtypes, config; user_only = false)::Bool

Return `true` if a concrete `ChainRulesCore.frule` exists for the non-mutating function `f`. With `user_only`,
the rules of ChainRules.jl itself do not count.
"""
function has_frule(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig;
        user_only::Bool = false)::Bool
    imported = is_imported_chainrule(f, argtypes)
    (imported || config.chainrules_fallback) || return false
    # The functions that IRDiff differentiates itself, such as `fill!`: the rules of ChainRules.jl do not replace it
    skip_chainrules = user_only || _has_known_targets(f)
    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    return _has_concrete_frule(
        TypeRef(Tuple{Tuple,FT,_raw_types(ts)...}), 3, skip_chainrules) ||
           _has_concrete_frule(
        TypeRef(Tuple{IRDiffForwardRuleConfig,Tuple,FT,_raw_types(ts)...}), 4, skip_chainrules)
end

@inline _to_frule_tangent(x::T, ::Nothing) where {T} = _is_fwd_inactive(T) ? NoTangent() :
                                                       ZeroTangent()
@inline _to_frule_tangent(x::Tuple, ::Nothing) = _is_fwd_inactive(typeof(x)) ? NoTangent() :
                                                 ZeroTangent()
@inline _to_frule_tangent(x::Union{Number,AbstractArray}, ::Nothing) = _is_fwd_inactive(typeof(x)) ?
                                                                       NoTangent() :
                                                                       ZeroTangent()
@inline _to_frule_tangent(x::Union{Number,AbstractArray}, dx) = dx
@inline _to_frule_tangent(x::Tuple, dx) = (d = to_tangent(x, dx);
Tangent{typeof(x)}(map(_to_frule_component, x, d)...))
@inline _to_frule_tangent(x::T, dx) where {T} = _struct_frule_tangent(x, to_tangent(x, dx))
@inline _to_frule_component(x::T, dx) where {T} = _is_fwd_inactive(T) ? NoTangent() :
                                                  _to_frule_tangent(x, dx)
@inline @generated function _struct_frule_tangent(x::T, dx) where {T}
    kws = (Expr(:kw,
               n,
               :(_to_frule_component(
                   getfield(x, $(QuoteNode(n))), getfield(dx, $(QuoteNode(n))))))
    for n in fieldnames(T))
    return Expr(:call, Tangent{T}, Expr(:parameters, kws...))
end

"""
    chainrule_forward(rcfg, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `ChainRulesCore.frule` for `f(xs...)` and convert its tangent to IRDiff's representation.
"""
@inline function chainrule_forward(
        rcfg::IRDiffForwardRuleConfig, f::F, df, xs::Tuple, dxs::Tuple) where {F}
    ds = (_to_frule_tangent(f, df), map(_to_frule_tangent, xs, _entry_tangents(f, dxs))...)
    res = ChainRulesCore.frule(rcfg, ds, f, xs...)
    res === nothing && _throw_unsupported_forward("`$f` (its `frule` returned `nothing`)")
    return (res[1], to_tangent(res[1], res[2]))
end

function ChainRulesCore.frule_via_ad(rcfg::IRDiffForwardRuleConfig, ds, f, args...)
    d(x, dx) = dx isa AbstractZero ? nothing : to_tangent(x, dx)
    return forward_call(rcfg.config, f, d(f, ds[1]), args, map(d, args, Base.tail(ds)))
end

#=============================================================================
 Rule resolution
=============================================================================#

"""
    resolve_forward_rule(f, argtypes, config)::Symbol

Select the forward strategy for `f(::argtypes...)` in strict priority: `:inactive`, `:jvp` (built-in rule),
`:enzyme` (`EnzymeRules.forward`), `:chainrule` (`frule`), `:recurse` (differentiate its body).
"""
function resolve_forward_rule(
        f::FuncRef, @nospecialize(argtypes), config::IRDiffConfig,
        world::UInt = get_world_counter())::Symbol
    (f in _INACTIVE_CALLS || is_enzyme_inactive(f, TypeRef(argtypes))) && return :inactive
    kw_rule = _kw_enzyme_rule(f, TypeRef(argtypes), config, true)
    kw_rule === :recurse || return kw_rule
    # A specialized map may return a lazy array, and its broadcasted
    # counterpart need not return a Broadcasted object at all.
    if f.f === map && argtypes <: Tuple{Any,AbstractArray} &&
       !(argtypes <: Tuple{Any,Array})
        match = Base._which(Tuple{typeof(map),argtypes.parameters...}; world,
            raise = false)::Union{Nothing,Core.MethodMatch}
        if match !== nothing && match.method.module !== Base
            ignores_rules(f, TypeRef(argtypes)) && return :recurse
            _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
            return :recurse
        end
    end
    (f.f !== convert || argtypes <: Tuple{Type{<:Number},Number}) &&
        hasmethod(jvp, Tuple{Core.Typeof(f.f),Tuple{argtypes.parameters...},Tuple}) &&
        return :jvp
    ignores_rules(f, TypeRef(argtypes)) && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    is_imported_chainrule(f, TypeRef(argtypes)) &&
        has_frule(f, TypeRef(argtypes), config) &&
        return :chainrule
    _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
    has_frule(f, TypeRef(argtypes), config) && return :chainrule
    return :recurse
end
