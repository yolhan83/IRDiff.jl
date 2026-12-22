#=============================================================================
 Dictionaries in reverse mode

 The shadow of a `Dict` is a `Dict` with the same layout: the cotangent of `d.vals[i]` is `dd.vals[i]`. Code that only
 reads (iteration, `values`...) is then differentiated like any other. What changes the layout goes through the functions
 below, put in the code by `rewrite_calls!`: they do the same to the shadow, and the reverse pass undoes it.

 An `IdDict` is a table managed by the runtime: its shadow is an `IdDict` with the same keys, and the functions below
 take the key where those of a `Dict` take a position.

 These functions belong to IRDiff: rules for those of Base would change what Enzyme does.
=============================================================================#

# The fields of a `Dict` after its three tables (Julia 1.14 added `popcursor`)
const _DICT_TAIL = fieldnames(Dict)[4:end]
const _DictTail = Tuple{fieldtypes(Dict{Int,Int})[4:end]...}
@generated function _dict_tail(d::Dict)
    return Expr(:tuple, (:(getfield(d, $(QuoteNode(n)))) for n in _DICT_TAIL)...)
end
# A `Dict` with these tables and the other fields of `d`
function _dict_with(d::Dict{K,V}, slots, keys, vals) where {K,V}
    Dict{K,V}(
        slots, keys, vals, _dict_tail(d)...)
end

# Everything but the values: the tables are shared by the dictionary and its shadow once the layout has changed
struct _DictState{K,V}
    slots::Memory{UInt8}
    keys::Memory{K}
    vals::Memory{V}
    tail::_DictTail
end
function _dict_state(d::Dict{K,V}) where {K,V}
    _DictState{K,V}(d.slots, d.keys, d.vals, _dict_tail(d))
end
@generated function _restore_dict!(d::Dict{K,V}, s::_DictState{K,V}) where {K,V}
    sets = (:(setfield!(d, $(QuoteNode(n)), s.tail[$i])) for (i, n) in enumerate(_DICT_TAIL))
    return quote
        d.slots, d.keys, d.vals = s.slots, s.keys, s.vals
        $(sets...)
        return nothing
    end
end
# Give to the shadow `dd` the layout of `d`, with the cotangents `vals`
function _follow_layout!(dd::Dict{K,V}, d::Dict{K,V}, vals::Memory{V}) where {K,V}
    _restore_dict!(dd, _DictState{K,V}(d.slots, d.keys, vals, _dict_tail(d)))
end

_is_filled(slots::Memory{UInt8}, i::Int) = (@inbounds slots[i] & 0x80) != 0

function _same_layout(d::Dict, dd::Dict)::Bool
    d.slots === dd.slots && d.keys === dd.keys && return true
    # Different keys may have the same short hash, which is all that `slots` holds
    return d.slots == dd.slots &&
           all(
        i -> !_is_filled(d.slots, i) ||
            isequal(@inbounds(d.keys[i]), @inbounds(dd.keys[i])),
        eachindex(d.slots))
end
function _check_layout(d::Dict, dd::Dict)
    _same_layout(d, dd) && return nothing
    throw(ArgumentError("IRDiff: the shadow of a `Dict` must have the same keys, inserted in the same order"))
end

# New cotangent of a value, of the type stored in the dictionary
_zero_entry(v) = _zero_field(v, IdDict{Any,Any}())

# Functions that replace those of Base

const _AnyDict{K,V} = Union{Dict{K,V},IdDict{K,V}}

# Positive if `key` is in `d`; the position of its value in a `Dict`
_dict_index(d::Dict, key) = Base.ht_keyindex(d, key)
_dict_index(d::IdDict, key) = haskey(d, key) ? 1 : 0
_dict_haskey(d::_AnyDict, key) = _dict_index(d, key) > 0
_dict_value(d::Dict, i::Int) = @inbounds d.vals[i]
_dict_value(d::IdDict, key) = d[key]
@inline _dict_at(d::Dict, i::Int, key) = _dict_value(d, i)
@inline _dict_at(d::IdDict, i::Int, key) = _dict_value(d, key)
@inline _dict_delete_at!(d::Dict, i::Int, key) = _dict_delete!(d, i)
@inline _dict_delete_at!(d::IdDict, i::Int, key) = _dict_delete!(d, key)
function _dict_set!(d::IdDict{K,V}, v::V, key) where {K,V}
    setindex!(d, v, key)
    return nothing
end
function _dict_set!(d::Dict{K,V}, v::V, key::K) where {K,V}
    setindex!(d, v, key)
    return nothing
end
# `key` is at the position `i`
function _dict_delete_raw!(d::Dict, i::Int)
    @inbounds d.slots[i] = 0x7f
    _unsetindex!(d.keys, i)
    _unsetindex!(d.vals, i)
    d.ndel += 1
    d.count -= 1
    d.age += 1
    return nothing
end
_dict_delete!(d::Dict, i::Int) = _dict_delete_raw!(d, i)
function _dict_empty_raw!(d::Dict{K,V}) where {K,V}
    _restore_dict!(d, _dict_state(Dict{K,V}()))
    return nothing
end
_dict_empty!(d::Dict) = _dict_empty_raw!(d)
_dict_delete!(d::IdDict, key) = (delete!(d, key); nothing)
_dict_empty!(d::IdDict) = (empty!(d); nothing)

_dict_convert(::Type{T}, x::T) where {T} = x
_dict_convert(::Type{T}, x) where {T} = convert(T, x)::T
_dict_key_convert(::Dict{K}, key) where {K} = _dict_convert(K, key)
# The keys of an `IdDict` are never converted
_dict_key_convert(::IdDict{K}, key) where {K} = key::K

function _dict_getindex(d::_AnyDict, key)
    i = _dict_index(d, key)
    i > 0 || throw(KeyError(key))
    return _dict_at(d, i, key)
end
function _dict_setindex!(d::_AnyDict{K,V}, @nospecialize(v), key) where {K,V}
    _dict_set!(d, _dict_convert(V, v), _dict_key_convert(d, key))
    return d
end
function _dict_get(d::_AnyDict, key, default)
    i = _dict_index(d, key)
    return i > 0 ? _dict_at(d, i, key) : default
end
function _dict_get_call(f::F, d::_AnyDict, key) where {F}
    i = _dict_index(d, key)
    return i > 0 ? _dict_at(d, i, key) : f()
end
function _dict_get!(d::_AnyDict{K,V}, key, default) where {K,V}
    i = _dict_index(d, key)
    i > 0 && return _dict_at(d, i, key)
    v = _dict_convert(V, default)
    _dict_set!(d, v, _dict_key_convert(d, key))
    return v
end
function _dict_get!_call(f::F, d::_AnyDict{K,V}, key) where {F,K,V}
    i = _dict_index(d, key)
    i > 0 && return _dict_at(d, i, key)
    v = _dict_convert(V, f())
    _dict_set!(d, v, _dict_key_convert(d, key))
    return v
end
function _dict_remove!(d::_AnyDict, key)
    i = _dict_index(d, key)
    i > 0 && _dict_delete_at!(d, i, key)
    return d
end
function _dict_pop!(d::_AnyDict, key)
    i = _dict_index(d, key)
    i > 0 || throw(KeyError(key))
    v = _dict_at(d, i, key)
    _dict_delete_at!(d, i, key)
    return v
end
function _dict_pop!(d::_AnyDict, key, default)
    i = _dict_index(d, key)
    i > 0 || return default
    v = _dict_at(d, i, key)
    _dict_delete_at!(d, i, key)
    return v
end
function _dict_clear!(d::_AnyDict)
    _dict_empty!(d)
    return d
end
function _dict_merge!(d::_AnyDict{K,V}, other::Dict) where {K,V}
    for i in 1:length(other.slots)
        _dict_filled(other, i) || continue
        _dict_set!(d, _dict_convert(V, _dict_value(other, i)),
            _dict_key_convert(d, _dict_key(other, i)))
    end
    return d
end
function _dict_merge!(d::_AnyDict{K,V}, other::IdDict) where {K,V}
    i = _dict_next(other, 0)
    while i > 0
        key = _dict_key(other, i)
        _dict_set!(d, _dict_convert(V, _dict_value(other, key)), _dict_key_convert(d, key))
        i = _dict_next(other, i + 1)
    end
    return d
end
_dict_filled(d::Dict, i::Int) = _is_filled(d.slots, i)
_dict_key(d::Dict, i::Int) = @inbounds d.keys[i]
# Position of the first key of an `IdDict` from `i` (counted from 0) on, 0 when there is none left
_dict_next(d::IdDict, i::Int) = Base._oidd_nextind(d.ht, i) + 1
_dict_key(d::IdDict{K}, i::Int) where {K} = d.ht[i]::K
function _dict_iterate(d::IdDict{K,V}, state::Int = 0) where {K,V}
    i = _dict_next(d, state)
    i > 0 || return nothing
    key = _dict_key(d, i)
    return (Pair{K,V}(key, _dict_value(d, key)), i + 1)
end
function _dict_merge!(d::_AnyDict, o1::_AnyDict, o2::_AnyDict, os::_AnyDict...)
    _dict_merge!(
        _dict_merge!(d, o1), o2, os...)
end
_dict_merge(::Type{D}, ds::_AnyDict...) where {D<:_AnyDict} = _dict_merge!(D(), ds...)

_dict_mergewith!(combine::F, d::_AnyDict) where {F} = d
function _dict_mergewith!(combine::F, d::_AnyDict, other::Dict) where {F}
    for i in 1:length(other.slots)
        _dict_filled(other, i) || continue
        _dict_combine!(combine, d, _dict_value(other, i), _dict_key(other, i))
    end
    return d
end
function _dict_mergewith!(combine::F, d::_AnyDict, other::IdDict) where {F}
    i = _dict_next(other, 0)
    while i > 0
        key = _dict_key(other, i)
        _dict_combine!(combine, d, _dict_value(other, key), key)
        i = _dict_next(other, i + 1)
    end
    return d
end
function _dict_combine!(combine::F, d::_AnyDict{K,V}, @nospecialize(v), key) where {F,K,V}
    k = _dict_key_convert(d, key)
    j = _dict_index(d, k)
    val = j > 0 ? combine(_dict_at(d, j, k), v) : v
    _dict_set!(d, _dict_convert(V, val), k)
    return nothing
end
function _dict_mergewith!(
        combine::F, d::_AnyDict, o1::_AnyDict, o2::_AnyDict, os::_AnyDict...) where {F}
    return _dict_mergewith!(combine, _dict_mergewith!(combine, d, o1), o2, os...)
end
function _dict_mergewith(::Type{D}, combine::F, ds::_AnyDict...) where {D<:_AnyDict,F}
    return _dict_mergewith!(combine, D(), ds...)
end

# Constructors: from pairs, or from any iterator
_dict_from_pairs(::Type{D}, ps::Pair...) where {D<:_AnyDict} = _dict_insert!(D(), ps...)
_dict_insert!(d::_AnyDict) = d
function _dict_insert!(d::_AnyDict, p::Pair, ps::Pair...)
    _dict_setindex!(d, p.second, p.first)
    return _dict_insert!(d, ps...)
end
function _dict_collect(::Type{D}, kv) where {D<:_AnyDict}
    d = D()
    for p in kv
        _dict_setindex!(d, p[2], p[1])
    end
    return d
end

# What only depends on the keys
for f in (_dict_index, _dict_haskey, _dict_filled, _dict_key, _dict_next, _check_layout)
    @eval _ER.inactive(::typeof($f), args...) = nothing
end

# Forward-mode tangent allocation and rules (independent tables keep primal and tangent layouts in sync)
function zero_component(d::Dict{K,V}) where {K,V}
    _is_fwd_inactive(Dict{K,V}) && return d
    keys = is_inactive_type(K) ? copy(d.keys) : zero_component(d.keys)
    return _dict_with(d, copy(d.slots), keys, zero_component(d.vals))
end
function new_tangent(y::Dict{K,V}, d::Tuple) where {K,V}
    keys = is_inactive_type(K) ? copy(y.keys) : to_component(y.keys, d[2])
    return _dict_with(y, copy(y.slots), keys, to_component(y.vals, d[3]))
end

@inline function jvp(::typeof(_dict_value), xs::Tuple{Dict,Int}, dxs::Tuple)
    d, i = xs
    v = _dict_value(d, i)
    dd = dxs[1]
    dd === nothing && return (v, nothing)
    _check_layout(d, dd)
    return (v, _component_tangent(v, _dict_value(dd, i)))
end
@inline function jvp(
        ::typeof(_dict_set!), xs::Tuple{Dict{K,V},Any,Any}, dxs::Tuple) where {K,V}
    d, v, key = xs
    dd, dv, dkey = dxs
    dkey === nothing ||
        throw(ArgumentError("IRDiff forward mode cannot differentiate the keys of a `Dict`"))
    if dd === nothing
        dv === nothing || _throw_const_write()
        _dict_set!(d, v, key)
    else
        _check_layout(d, dd)
        _dict_set!(d, v, key)
        _dict_set!(dd, to_component(v, dv), key)
    end
    return (nothing, nothing)
end
@inline function jvp(::typeof(_dict_delete!), xs::Tuple{Dict,Int}, dxs::Tuple)
    d, i = xs
    dd = dxs[1]
    if dd !== nothing
        _check_layout(d, dd)
        _dict_delete!(dd, i)
    end
    _dict_delete!(d, i)
    return (nothing, nothing)
end
@inline function jvp(::typeof(_dict_empty!), xs::Tuple{Dict}, dxs::Tuple)
    _dict_empty!(xs[1])
    dxs[1] === nothing || _dict_empty!(dxs[1])
    return (nothing, nothing)
end

# Rules

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_value)}, ::Type,
        d::EnzymeCore.Annotation{<:Dict}, i::EnzymeCore.Annotation{Int})
    v = @inbounds d.val.vals[i.val]
    d isa EnzymeCore.Duplicated || return _ER.AugmentedReturn(v, nothing, nothing)
    _check_layout(d.val, d.dval)
    vals = d.dval.vals
    dv = classify_type(typeof(v)) == ACT_DUPLICATED ? (@inbounds vals[i.val]) : nothing
    return _ER.AugmentedReturn(v, dv, vals)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_value)}, dret, vals,
        ::EnzymeCore.Annotation{<:Dict}, i::EnzymeCore.Annotation{Int})
    if vals !== nothing && dret isa EnzymeCore.Active
        @inbounds vals[i.val] = _accumulate_element(vals[i.val], dret.val)
    end
    return (nothing, nothing)
end

# A lookup before insertion may rebuild the hash table. Mirror that operation
# on the tangent tables so that the slot indices still correspond. Neither
# the slot nor the short hash carries a derivative.
_dict_insert_slot!(d, key) = Base.ht_keyindex2_shorthash!(d, key)
function jvp(::typeof(_dict_insert_slot!), xs::Tuple{Dict,Any}, dxs::Tuple)
    slot = _dict_insert_slot!(xs...)
    dxs[1] === nothing || _dict_insert_slot!(dxs[1], xs[2])
    return (slot, nothing)
end
function jvp_batch(
        ::Val{B}, ::typeof(_dict_insert_slot!), xs::Tuple{Dict,Any}, dxs::Tuple) where {B}
    slot = _dict_insert_slot!(xs...)
    if dxs[1] !== nothing
        for i in 1:B
            _dict_insert_slot!(_lane(dxs[1], i), xs[2])
        end
    end
    return (slot, nothing)
end

# Forward over reverse must insert the key into every tangent table too.
# Differentiating the writes to slots and keys separately loses their layout.
function _dict_insert_at!(d::Dict, v, key, i, sh)
    @inbounds Base._setindex!(d, v, key, i, sh)
    return nothing
end
function jvp(::typeof(_dict_insert_at!), xs::Tuple, dxs::Tuple)
    _dict_insert_at!(xs...)
    dxs[1] === nothing || _dict_insert_at!(
        dxs[1], to_component(xs[2], dxs[2]), xs[3], xs[4], xs[5])
    return (nothing, nothing)
end
function jvp_batch(::Val{B}, ::typeof(_dict_insert_at!), xs::Tuple, dxs::Tuple) where {B}
    _dict_insert_at!(xs...)
    if dxs[1] !== nothing
        for b in 1:B
            _dict_insert_at!(_lane(dxs[1], b), to_component(xs[2], _lane(dxs[2], b)),
                xs[3], xs[4], xs[5])
        end
    end
    return (nothing, nothing)
end

# Position of each entry of the new layout in the old one (0 for the new key), after the tables were rebuilt
function _moved_entries(old::_DictState{K,V}, d::Dict{K,V}) where {K,V}
    before = Dict{K,V}(old.slots, old.keys, old.vals, old.tail...)
    from = zeros(Int, length(d.slots))
    for i in eachindex(from)
        _is_filled(d.slots, i) || continue
        from[i] = max(0, Base.ht_keyindex(before, d.keys[i]))
    end
    return from
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_set!)}, ::Type,
        d::EnzymeCore.Annotation{<:Dict{K,V}}, v::EnzymeCore.Annotation, key::EnzymeCore.Annotation) where {
        K,V}
    x = d.val
    dx = d isa EnzymeCore.Duplicated ? d.dval : nothing
    dx === nothing || _check_layout(x, dx)
    key isa EnzymeCore.Const ||
        throw(ArgumentError("IRDiff reverse mode cannot differentiate the keys of a `Dict`"))
    old = _dict_state(x)
    dold = dx === nothing ? nothing : _dict_state(dx)
    # The same steps as `setindex!`, to know what must be undone
    i, sh = _dict_insert_slot!(x, key.val)
    rebuilt = x.slots !== old.slots
    found = i > 0
    i = abs(i)
    slot = @inbounds x.slots[i]
    saved = found ? Base.RefValue{V}(@inbounds x.vals[i]) : Base.RefValue{V}()
    if found
        x.age += 1
        @inbounds x.vals[i] = v.val
    else
        _dict_insert_at!(x, v.val, key.val, i, sh)
    end
    from = Int[]
    # Position of the new value
    j = i
    if x.slots !== old.slots
        from = _moved_entries(old, x)
        j = Base.ht_keyindex(x, key.val)
        from[j] = 0
    end
    dsaved = Base.RefValue{V}()
    if dx !== nothing
        dnew = v isa EnzymeCore.Duplicated ? v.dval : _zero_entry(v.val)
        if isempty(from)
            found && (dsaved[] = @inbounds dold.vals[i])
            _follow_layout!(dx, x, dold.vals)
        else
            vals = Memory{V}(undef, length(from))
            isbitstype(V) && fill!(vals, _zero_bits(V))
            for k in eachindex(from)
                from[k] > 0 || continue
                # Arrays keep their shadow, numbers get a new cotangent
                vals[k] = classify_type(V) == ACT_DUPLICATED ? dold.vals[from[k]] :
                          _zero_entry(dold.vals[from[k]])
            end
            _follow_layout!(dx, x, vals)
        end
        @inbounds dx.vals[j] = dnew
    end
    return _ER.AugmentedReturn(
        nothing, nothing, (old, dold, i, j, found, rebuilt, slot, saved, dsaved, from))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_set!)}, ::Type,
        (old, dold, i, j, found, rebuilt, slot, saved, dsaved, from),
        d::EnzymeCore.Annotation{<:Dict{K,V}}, v::EnzymeCore.Annotation, key::EnzymeCore.Annotation) where {
        K,V}
    x = d.val
    dv = nothing
    if d isa EnzymeCore.Duplicated
        dx = d.dval
        dvals = dx.vals
        dv = @inbounds dvals[j]
        if isempty(from)
            if found
                # The previous value has not been used since
                @inbounds dvals[i] = classify_type(V) == ACT_DUPLICATED ? dsaved[] :
                                     _zero_entry(dsaved[])
            else
                _unsetindex!(dvals, i)
                isbitstype(V) && (@inbounds dvals[i] = _zero_bits(V))
            end
        elseif classify_type(V) != ACT_DUPLICATED
            for k in eachindex(from)
                from[k] > 0 || continue
                dold.vals[from[k]] = accumulate_tangent(dold.vals[from[k]], dvals[k])
            end
        end
        _restore_dict!(dx, dold)
    end
    if !rebuilt
        # The old tables were modified in place
        @inbounds old.slots[i] = slot
        found ? (@inbounds old.vals[i] = saved[]) : _unsetindex!(old.vals, i)
    end
    _restore_dict!(x, old)
    return (nothing, v isa EnzymeCore.Active ? dv : nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_delete!)}, ::Type,
        d::EnzymeCore.Annotation{<:Dict{K,V}}, i::EnzymeCore.Annotation{Int}) where {K,V}
    x, k = d.val, i.val
    dx = d isa EnzymeCore.Duplicated ? d.dval : nothing
    dx === nothing || _check_layout(x, dx)
    old = _dict_state(x)
    dold = dx === nothing ? nothing : _dict_state(dx)
    dsaved = dx === nothing ? nothing : dx.vals[k]
    tape = (old, dold, x.slots[k], x.keys[k], x.vals[k], dsaved)
    _dict_delete_raw!(x, k)
    dx === nothing || _follow_layout!(dx, x, dold.vals)
    return _ER.AugmentedReturn(nothing, nothing, tape)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_delete!)}, ::Type,
        (old, dold, slot, key, val, dsaved), d::EnzymeCore.Annotation{<:Dict{K,V}},
        i::EnzymeCore.Annotation{Int}) where {K,V}
    k = i.val
    old.slots[k], old.keys[k], old.vals[k] = slot, key, val
    _restore_dict!(d.val, old)
    if d isa EnzymeCore.Duplicated
        dold.vals[k] = classify_type(V) == ACT_DUPLICATED ? dsaved : _zero_entry(dsaved)
        _restore_dict!(d.dval, dold)
    end
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_empty!)}, ::Type,
        d::EnzymeCore.Annotation{<:Dict})
    old = _dict_state(d.val)
    dold = d isa EnzymeCore.Duplicated ? _dict_state(d.dval) : nothing
    _dict_empty_raw!(d.val)
    d isa EnzymeCore.Duplicated && _dict_empty_raw!(d.dval)
    return _ER.AugmentedReturn(nothing, nothing, (old, dold))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_empty!)}, ::Type,
        (old, dold), d::EnzymeCore.Annotation{<:Dict})
    _restore_dict!(d.val, old)
    d isa EnzymeCore.Duplicated && _restore_dict!(d.dval, dold)
    return (nothing,)
end

# `IdDict`: every object with the keys of `d` has them as they are, and its own values
function _map_iddict(f::F, d::IdDict{K,V}) where {F,K,V}
    y = IdDict{K,V}()
    for (key, v) in d
        y[key] = f(v)
    end
    return y
end
function _map_iddict!(f::F, d::IdDict) where {F}
    for key in collect(keys(d))
        d[key] = f(d[key])
    end
    return d
end
_dict_new(::Type{D}) where {D<:IdDict} = D()

function _zero_struct(x::IdDict, seen::IdDict{Any,Any})
    haskey(seen, x) && return seen[x]::typeof(x)
    y = typeof(x)()
    seen[x] = y
    for (key, v) in x
        y[key] = _zero_field(v, seen)
    end
    return y
end
function _zero_struct!(x::IdDict)
    _map_iddict!(x) do v
        classify_type(typeof(v)) == ACT_DUPLICATED ? (zero_shadow!(v); v) : _zero_entry(v)
    end
end
function _add_iddict!(dst::IdDict, src::IdDict, add::F) where {F}
    for (key, v) in src
        dst[key] = haskey(dst, key) ? add(dst[key], v) : v
    end
    return dst
end
function accumulate_tangent!(dst::IdDict{K,V}, src::IdDict{K,V}) where {K,V}
    _add_iddict!(
        dst, src, accumulate_tangent)
end

function accumulate_tangent!(dst::Dict{K,V}, src::Dict{K,V}) where {K,V}
    is_inactive_type(V) && return dst
    same_layout = dst.slots === src.slots && dst.keys === src.keys
    for i in 1:length(src.slots)
        _is_filled(src.slots, i) || continue
        v = @inbounds src.vals[i]
        if same_layout
            @inbounds if classify_type(V) == ACT_DUPLICATED
                accumulate_tangent!(dst.vals[i], v)
            else
                dst.vals[i] = accumulate_tangent(dst.vals[i], v)
            end
        else
            k = @inbounds src.keys[i]
            j = Base.ht_keyindex(dst, k)
            if j > 0
                @inbounds if classify_type(V) == ACT_DUPLICATED
                    accumulate_tangent!(dst.vals[j], v)
                else
                    dst.vals[j] = accumulate_tangent(dst.vals[j], v)
                end
            else
                dst[k] = v
            end
        end
    end
    return dst
end

zero_component(d::IdDict) = _is_fwd_inactive(typeof(d)) ? d : _map_iddict(zero_component, d)
function _zero_shared(x::IdDict, seen::IdDict{Any,Any})
    haskey(seen, x) && return seen[x]::typeof(x)
    y = typeof(x)()
    seen[x] = y
    for (key, v) in x
        y[key] = _zero_shared(v, seen)
    end
    return y
end
_reset_struct(d::IdDict) = _map_iddict!(reset_tangent, d)

@inline jvp(::typeof(_dict_new), xs::Tuple{Type}, ::Tuple) = (y = _dict_new(xs[1]);
(
    y, _dict_new(xs[1])))
@inline function jvp(::typeof(_dict_value), xs::Tuple{IdDict,Any}, dxs::Tuple)
    v = _dict_value(xs...)
    dxs[1] === nothing && return (v, nothing)
    return (v, _component_tangent(v, _dict_value(dxs[1], xs[2])))
end
@inline function jvp(::typeof(_dict_set!), xs::Tuple{IdDict,Any,Any}, dxs::Tuple)
    d, v, key = xs
    dd, dv, _ = dxs
    _dict_set!(d, v, key)
    if dd !== nothing
        _dict_set!(dd, to_component(v, dv), key)
    elseif dv !== nothing
        _throw_const_write()
    end
    return (nothing, nothing)
end
@inline function jvp(::typeof(_dict_delete!), xs::Tuple{IdDict,Any}, dxs::Tuple)
    _dict_delete!(xs...)
    dxs[1] === nothing || _dict_delete!(dxs[1], xs[2])
    return (nothing, nothing)
end
@inline function jvp(::typeof(_dict_empty!), xs::Tuple{IdDict}, dxs::Tuple)
    _dict_empty!(xs[1])
    dxs[1] === nothing || _dict_empty!(dxs[1])
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_new)}, ::Type, D::EnzymeCore.Annotation)
    return _ER.AugmentedReturn(_dict_new(D.val), _dict_new(D.val), nothing)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_new)}, ::Type, _,
        ::EnzymeCore.Annotation)
    (nothing,)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_value)}, ::Type,
        d::EnzymeCore.Annotation{<:IdDict}, key::EnzymeCore.Annotation)
    v = d.val[key.val]
    dv = d isa EnzymeCore.Duplicated && classify_type(typeof(v)) == ACT_DUPLICATED ?
         d.dval[key.val] : nothing
    return _ER.AugmentedReturn(v, dv, nothing)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_value)}, dret, _,
        d::EnzymeCore.Annotation{<:IdDict}, key::EnzymeCore.Annotation)
    if d isa EnzymeCore.Duplicated && dret isa EnzymeCore.Active
        d.dval[key.val] = _accumulate_element(d.dval[key.val], dret.val)
    end
    return (nothing, nothing)
end

# The entry of `key`, which may have none
struct _Entry{V}
    found::Bool
    val::Base.RefValue{V}
end
function _iddict_entry(d::IdDict{K,V}, key) where {K,V}
    return haskey(d, key) ? _Entry{V}(true, Base.RefValue{V}(d[key])) :
           _Entry{V}(false, Base.RefValue{V}())
end
function _restore_entry!(d::IdDict, e::_Entry, key)
    (e.found ? (d[key] = e.val[]) : delete!(d, key); nothing)
end
# Numbers get a new cotangent: what they had has been propagated
function _restore_cotangent!(d::IdDict{K,V}, e::_Entry, key) where {K,V}
    _restore_entry!(d, e, key)
    e.found && classify_type(V) != ACT_DUPLICATED && (d[key] = _zero_entry(e.val[]))
    return nothing
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_set!)}, ::Type,
        d::EnzymeCore.Annotation{<:IdDict}, v::EnzymeCore.Annotation, key::EnzymeCore.Annotation)
    k = key.val
    old = _iddict_entry(d.val, k)
    d.val[k] = v.val
    d isa EnzymeCore.Duplicated ||
        return _ER.AugmentedReturn(nothing, nothing, (old, nothing))
    dold = _iddict_entry(d.dval, k)
    d.dval[k] = v isa EnzymeCore.Duplicated ? v.dval : _zero_entry(v.val)
    return _ER.AugmentedReturn(nothing, nothing, (old, dold))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_set!)}, ::Type, (old, dold),
        d::EnzymeCore.Annotation{<:IdDict}, v::EnzymeCore.Annotation, key::EnzymeCore.Annotation)
    dv = nothing
    if d isa EnzymeCore.Duplicated
        dv = d.dval[key.val]
        _restore_cotangent!(d.dval, dold, key.val)
    end
    _restore_entry!(d.val, old, key.val)
    return (nothing, v isa EnzymeCore.Active ? dv : nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_delete!)}, ::Type,
        d::EnzymeCore.Annotation{<:IdDict}, key::EnzymeCore.Annotation)
    old = _iddict_entry(d.val, key.val)
    delete!(d.val, key.val)
    d isa EnzymeCore.Duplicated ||
        return _ER.AugmentedReturn(nothing, nothing, (old, nothing))
    dold = _iddict_entry(d.dval, key.val)
    delete!(d.dval, key.val)
    return _ER.AugmentedReturn(nothing, nothing, (old, dold))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_delete!)}, ::Type,
        (old, dold), d::EnzymeCore.Annotation{<:IdDict}, key::EnzymeCore.Annotation)
    _restore_entry!(d.val, old, key.val)
    d isa EnzymeCore.Duplicated && _restore_entry!(d.dval, dold, key.val)
    return (nothing, nothing)
end

# `empty!` gives a new table to the dictionary: the old one is left as it is
_iddict_state(d::IdDict) = (d.ht, d.count, d.ndel)
_restore_iddict!(d::IdDict, s) = ((d.ht, d.count, d.ndel) = s; nothing)
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_empty!)}, ::Type,
        d::EnzymeCore.Annotation{<:IdDict})
    old = _iddict_state(d.val)
    dold = d isa EnzymeCore.Duplicated ? _iddict_state(d.dval) : nothing
    _dict_empty!(d.val)
    d isa EnzymeCore.Duplicated && _dict_empty!(d.dval)
    return _ER.AugmentedReturn(nothing, nothing, (old, dold))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dict_empty!)}, ::Type,
        (old, dold), d::EnzymeCore.Annotation{<:IdDict})
    _restore_iddict!(d.val, old)
    d isa EnzymeCore.Duplicated && _restore_iddict!(d.dval, dold)
    return (nothing,)
end

# Calls of Base that `rewrite_calls!` replaces, and that must not be inlined before

const _DICT_CALLS = _functions([
    getindex, setindex!, get, get!, haskey, delete!, pop!, empty!,
    merge, merge!, mergewith, mergewith!, copy, sizehint!])

# The values of an `IdDict` must have a known type: nothing else says what they are
function _is_dict(T::TypeRef)
    T.type isa DataType && Base.isconcretetype(T.type) &&
        (T.type <: Dict || _is_iddict(T))
end
function _is_iddict(T::TypeRef)
    T.type isa DataType && T.type <: IdDict && Base.isconcretetype(T.type) &&
        Base.isconcretetype(_valtype(T.type))
end
# Only the identity of the keys of an `IdDict` matters
function _is_inactive_key_dict(T::TypeRef)
    _is_iddict(T) ||
        _is_dict(T) && _is_fwd_inactive(_keytype(T.type))
end
# `iterate` gives the keys to the program, which may then use what they hold
function _is_iddict_iteration(f::FuncRef, types::TypeList)
    f.f === iterate && !isempty(types) &&
        _is_iddict(types[1]) &&
        _inactive(_keytype(types[1].type))
end
# `Dict`, `Dict{K,V}`: the type that a constructor is called on
_is_dict_type(f::FuncRef) = _is_type_below(f, _AnyDict)

function _is_dict_call(f::FuncRef, F::TypeRef, arg_params::TypeList)::Bool
    if Base.isType(F.type) && _is_dict_type(FuncRef(_params(F.type)[1]))
        return !isempty(arg_params) || _is_iddict(TypeRef(_params(F.type)[1]))
    end
    _is_iddict_iteration(f, _map_types(_unwrap_type, arg_params)) && return true
    f in _DICT_CALLS || return false
    return any(T -> _is_dict(_unwrap_type(T)), arg_params)
end

function _is_fwd_dict_call(
        f::FuncRef, F::TypeRef, arg_params::TypeList)::Bool
    if Base.isType(F.type) && _is_dict_type(FuncRef(_params(F.type)[1]))
        D = TypeRef(_params(F.type)[1])
        return _is_dict(D) ? _is_inactive_key_dict(D) : !isempty(arg_params)
    end
    _is_iddict_iteration(f, _map_types(_unwrap_type, arg_params)) && return true
    f in _DICT_CALLS || return false
    return any(T -> _is_inactive_key_dict(_unwrap_type(T)), arg_params)
end

# The call that replaces `f(args...)`, whose result has type `R`
function _rewritten_dict_call(
        f::FuncRef, args::Vector{Operand}, types::TypeList,
        R::TypeRef)::Union{Nothing,Expr,Operand}
    n = length(args)
    if _is_dict_type(f)
        n == 0 && _is_iddict(R) && return Expr(:call, _dict_new, R.type)
        (_is_dict(R) && n > 0) || return nothing
        all(T -> T.type isa DataType && T.type <: Pair, types) &&
            return Expr(:call, _dict_from_pairs, R.type, _raws(args)...)
        n == 1 || return nothing
        return Expr(
            :call, _is_dict(types[1]) ? _dict_merge : _dict_collect, R.type, _raws(args)...)
    end
    _is_iddict_iteration(f, types) && return Expr(:call, _dict_iterate, _raws(args)...)
    n >= 1 && _is_dict(types[1]) || (n >= 2 && _is_dict(types[2])) || return nothing
    if !_is_dict(types[1])
        f.f === get && n == 3 && return Expr(:call, _dict_get_call, _raws(args)...)
        f.f === get! && n == 3 && return Expr(:call, _dict_get!_call, _raws(args)...)
        if all(_is_dict, @view types[2:end])
            if f.f === mergewith! || (f.f === merge! && types[1].type <: Function)
                return n == 2 ? args[2] :
                       Expr(:call, _dict_mergewith!, _raws(args)...)
            elseif (f.f === mergewith || (f.f === merge && types[1].type <: Function)) &&
                   _is_dict(R)
                return Expr(:call, _dict_mergewith, R.type, _raws(args)...)
            end
        end
        return nothing
    end
    f.f === getindex && n == 2 && return Expr(:call, _dict_getindex, _raws(args)...)
    f.f === setindex! && n == 3 && return Expr(:call, _dict_setindex!, _raws(args)...)
    f.f === get && n == 3 && return Expr(:call, _dict_get, _raws(args)...)
    f.f === get! && n == 3 && return Expr(:call, _dict_get!, _raws(args)...)
    f.f === haskey && n == 2 && return Expr(:call, _dict_haskey, _raws(args)...)
    f.f === delete! && n == 2 && return Expr(:call, _dict_remove!, _raws(args)...)
    f.f === pop! && n in (2, 3) && return Expr(:call, _dict_pop!, _raws(args)...)
    f.f === empty! && n == 1 && return Expr(:call, _dict_clear!, _raws(args)...)
    f.f === copy && return Expr(:call, _dict_merge, types[1].type, _raws(args)...)
    f.f === sizehint! && return args[1]
    if all(_is_dict, types)
        f.f === merge! &&
            return n == 1 ? args[1] : Expr(:call, _dict_merge!, _raws(args)...)
        f.f === merge && _is_dict(R) &&
            return Expr(:call, _dict_merge, R.type, _raws(args)...)
    end
    return nothing
end
