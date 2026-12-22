#=
 Whether the shadows of a preparation suit another value

 The generated code writes in a shadow where the function reads the value: they need the same sizes, the same keys, the same
 stored entries, and the same components that are one object. Otherwise the gradient would be wrong, or written out of
 bounds. The comparison visits what `zero_shadow!` visits.
=#

# The objects compared so far, each with its counterpart, by address: they stay alive and in place during the comparison. An
# `IdDict` is twenty times slower. The length of the tables is a power of two, and no address is zero.
mutable struct _ObjectPairs
    keys::Vector{UInt}
    values::Vector{UInt}
    count::Int
end
function _ObjectPairs(n::Int)
    len = nextpow(2, max(16, 4n))
    return _ObjectPairs(zeros(UInt, len), Vector{UInt}(undef, len), 0)
end
# `nothing` for a type where no object can be met twice
const _Pairs = Union{Nothing,_ObjectPairs}
@inline _address(x) = ismutable(x) ? UInt(pointer_from_objref(x)) : UInt(objectid(x))

# The counterpart of `key`; zero if it had none, and `value` is now the one
@inline function _pair!(t::_ObjectPairs, key::UInt, value::UInt)::UInt
    mask = length(t.keys) - 1
    i = Int((((key >> 4) * 0x9e3779b97f4a7c15) >> 32) & mask)
    @inbounds while t.keys[i + 1] != 0
        t.keys[i + 1] == key && return t.values[i + 1]
        i = (i + 1) & mask
    end
    @inbounds t.keys[i + 1], t.values[i + 1] = key, value
    t.count += 1
    2 * t.count > length(t.keys) && _grow!(t)
    return UInt(0)
end
@noinline function _grow!(t::_ObjectPairs)
    keys, values = t.keys, t.values
    new = _ObjectPairs(length(keys))
    for i in eachindex(keys)
        keys[i] == 0 || _pair!(new, keys[i], values[i])
    end
    t.keys, t.values = new.keys, new.values
    return nothing
end

"""
    _fits(sh, x)::Bool

Whether `sh`, a shadow made for another value, can be that of `x`.
"""
@inline function _fits(sh, x)
    _may_share(typeof(x)) || return _same_form(sh, x, nothing)
    # A few arrays in a struct: no table is allocated
    _count_objects(typeof(x)) >= 0 ||
        return _same_form(sh, x, _ObjectPairs(_length_hint(x)))
    return _same_form(sh, x, nothing) && _pair_alike(_objects(sh), _objects(x))
end
@inline _length_hint(x) = 0
@inline _length_hint(x::Array) = length(x)
@inline _fits(::Nothing, x) = true
@inline _fits(sh::Tuple{}, x::Tuple{}) = true

# Whether `sh` and `x` are met for the first time (`nothing`), were met together (`true`), or not (`false`)
@inline _met!(::Nothing, sh, x) = nothing
@inline function _met!(pairs::_ObjectPairs, sh, x)
    a, b = _address(sh), _address(x)
    of_x, of_sh = _pair!(pairs, b, a), _pair!(pairs, a, b)
    of_x == of_sh == 0 && return nothing
    return of_x == a && of_sh == b
end

@inline _same_form(::Nothing, x, pairs::_Pairs) = true
@inline _same_form(::Number, ::Number, pairs::_Pairs) = true
@inline function _same_form(sh::T, x::T,
        pairs::_Pairs) where {T<:Union{
        Array,Core.GenericMemory,AbstractGPUArray}}
    size(sh) == size(x) || return false
    _holds_only_numbers(eltype(T)) && pairs === nothing && return true
    met = _met!(pairs, sh, x)
    met === nothing || return met
    return _holds_only_numbers(eltype(T)) || T <: AbstractGPUArray ||
           _same_elements(sh, x, pairs)
end
function _same_elements(sh, x, pairs::_Pairs)
    for i in eachindex(x)
        isassigned(sh, i) == isassigned(x, i) || return false
        isassigned(x, i) && !_same_component(sh[i], x[i], pairs) && return false
    end
    return true
end
@inline function _same_form(
        sh::T, x::T, pairs::_Pairs) where {T<:Core.GenericMemoryRef}
    return Core.memoryrefoffset(sh) == Core.memoryrefoffset(x) &&
           _same_form(sh.mem, x.mem, pairs)
end
# The positions of the entries depend on the keys and on the order of their insertion
function _same_form(sh::T, x::T, pairs::_Pairs) where {T<:Dict}
    met = _met!(pairs, sh, x)
    met === nothing || return met
    return _same_layout(x, sh) && _same_component(sh.vals, x.vals, pairs)
end
function _same_form(sh::T, x::T, pairs::_Pairs) where {T<:IdDict}
    met = _met!(pairs, sh, x)
    met === nothing || return met
    length(sh) == length(x) || return false
    return all(p -> haskey(sh, p.first) && _same_component(sh[p.first], p.second, pairs), x)
end
# The shadow of a symmetric matrix or of a unit triangular one has its own type
@inline _same_form(sh::AbstractArray, x::AbstractArray, pairs::_Pairs) = typeof(sh) ===
                                                                         typeof(x) ?
                                                                         _same_fields(
    sh, x, pairs) : size(sh) == size(x)
@inline _same_form(sh, x, pairs::_Pairs) = _same_fields(sh, x, pairs)

# `sh` is a struct of the type of `x`, or a tuple with the shadow of each field
@generated function _same_fields(sh::S, x::X, pairs::_Pairs) where {S,X}
    n = isstructtype(X) ? fieldcount(X) : 0
    S === X || S <: Union{Tuple,NamedTuple} && fieldcount(S) == n || return false
    same = S === X
    checks = Any[]
    if ismutabletype(X)
        push!(checks, quote
            met = _met!(pairs, sh, x)
            met === nothing || return met
        end)
    end
    for i in 1:n
        F = fieldtype(X, i)
        if Base.isconcretetype(F) && is_inactive_type(F)
            # Which entries of its parent an array stores
            X <: AbstractArray && same &&
                push!(checks,
                    :(_same_indices(getfield(sh, $i), getfield(x, $i)) ||
                      return false))
            continue
        end
        compare = same ? :_same_component : :_same_form
        check = :($compare(getfield(sh, $i), getfield(x, $i), pairs) || return false)
        if same && i > Base.datatype_min_ninitialized(X)
            check = quote
                isdefined(sh, $i) == isdefined(x, $i) || return false
                isdefined(x, $i) && $check
            end
        end
        push!(checks, check)
    end
    return Expr(:block, :(Base.@_inline_meta), checks..., true)
end
@inline _same_indices(a::T, b::T) where {T} = a === b || !isbitstype(T) && isequal(a, b)
@inline _same_indices(a, b) = false
# A field or an element whose type is not known may hold something else
@inline function _same_component(sh::S, x::X, pairs::_Pairs) where {S,X}
    return S === X && (is_inactive_type(X) || _same_form(sh, x, pairs))
end

#=
 The objects of a value, when its type tells how many there are
=#

const _MAX_OBJECTS = 8
# -1 when the type does not tell, or when there are many
@generated _count_objects(::Type{T}) where {T} = _count_objects!(Any[], T)
function _count_objects!(path::Vector{Any}, @nospecialize(T))::Int
    Base.isconcretetype(T) || return is_inactive_type(T) ? 0 : -1
    (is_inactive_type(T) || T <: Number) && return 0
    if T <: Union{Array,Core.GenericMemory,AbstractGPUArray}
        return _holds_only_numbers(eltype(T)) ? 1 : -1
    end
    (T <: Core.GenericMemoryRef || T <: AbstractDict || T in path) && return -1
    Base.datatype_min_ninitialized(T) == fieldcount(T) || return -1
    push!(path, T)
    n = ismutabletype(T) ? 1 : 0
    for F in fieldtypes(T)
        k = _count_objects!(path, F)
        k < 0 && return -1
        n += k
    end
    pop!(path)
    return n <= _MAX_OBJECTS ? n : -1
end
@generated function _objects(x::T) where {T}
    T === Nothing && return ()
    (is_inactive_type(T) || T <: Number) && return ()
    T <: Union{Array,Core.GenericMemory,AbstractGPUArray} && return :((x,))
    parts = Any[:(_objects(getfield(x, $i))...) for i in 1:fieldcount(T)]
    ismutabletype(T) && pushfirst!(parts, :x)
    return Expr(:block, :(Base.@_inline_meta), Expr(:tuple, parts...))
end
@inline _pair_alike(::Tuple{}, ::Tuple{}) = true
@inline _pair_alike(a::Tuple, b::Tuple) = length(a) == length(b) &&
                                          _same_place(
                                              a[1], b[1], Base.tail(a), Base.tail(b)) &&
                                          _pair_alike(Base.tail(a), Base.tail(b))
@inline _same_place(x, y, ::Tuple{}, ::Tuple{}) = true
@inline _same_place(x, y, a::Tuple, b::Tuple) = (x === a[1]) == (y === b[1]) &&
                                                _same_place(
    x, y, Base.tail(a), Base.tail(b))
