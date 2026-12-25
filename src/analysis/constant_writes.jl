#=============================================================================
 Active values written into constant memory

 Reverse mode gives no shadow to a constant argument, a global, or an object captured by the function. When a value
 that depends on the differentiated arguments is written there and read back, the derivative would be lost silently.
 Writing without reading back loses nothing. This pass finds, before the code is differentiated, the writes that a
 read may follow, also when the write or the read is in a function that is called (test/contracts.jl).

 It does not use the activities: a value that is only stored in constant memory is already constant for them, and a
 call that returns nothing has no plan. Each function has one summary, for all the activities: its accesses to the
 memory that it did not allocate, with the arguments on which the values written depend.

 Two different arguments, or two different fields of one, are taken for different memory, unless the call says that
 its arguments may share theirs.
=============================================================================#

const _SITE_ARG, _SITE_GLOBAL, _SITE_LOCAL = 0x01, 0x02, 0x03

# An object in memory: an argument, an object of the program (by its `objectid`) or an allocation (by its statement).
# `path` holds up to three nested fields, 16 bits each, the first one in the low bits. Zero is the whole object.
struct _Site
    kind::UInt8
    id::UInt
    path::UInt
end
_whole(s::_Site) = _Site(s.kind, s.id, 0)

function _subsite(s::_Site, path::UInt)
    out, shift = s.path, 0
    while shift < 48 && (out >> shift) & 0xffff != 0
        shift += 16
    end
    return shift >= 48 ? s : _Site(s.kind, s.id, (out | (path << shift)) & 0xffffffffffff)
end
# Whether one contains the other
function _overlap(a::UInt, b::UInt)
    for shift in (0, 16, 32)
        x, y = (a >> shift) & 0xffff, (b >> shift) & 0xffff
        (x == 0 || y == 0) && return true
        x == y || return false
    end
    return true
end

struct _MemoryAccess
    write::Bool
    idx::Int                         # statement of the code analyzed
    site::_Site
    deps::BitSet                     # arguments on which the values written depend
    objects::Set{_Site}              # objects written; in the summary of a function, those that it did not allocate
    order::Int
    loops::Vector{Int}
    arms::Vector{Tuple{Int,Int}}     # (`IfOp`, branch) that contain it
    # Whether this is a proof that the memory is modified. Not for a write that is only assumed, for unknown code, nor for
    # one of several possible objects. A read is one when LAPACK or BLAS writes there.
    proven::Bool
end

struct _MemorySummary
    accesses::Vector{_MemoryAccess}
    objects::Dict{UInt,Constant}     # objects of the global sites
    returned::Set{_Site}             # objects that the result may be
    fields::Dict{UInt,Set{_Site}}    # objects that a new object returned holds, by the path of its fields
    result::BitSet                   # arguments on which the result depends
    kept::Set{_Site}                 # all that can be reached from the result, with the objects that it allocated
    held::Set{_Site}                 # objects reached through another one, or by a variable that may also be another one
end
const _MEMORY_SUMMARIES = Dict{_Key,_MemorySummary}()
const _EFFECT_FREE_CALLS = Dict{_Key,Bool}()
function _clear_memory_summaries!()
    empty!(_MEMORY_SUMMARIES)
    empty!(_EFFECT_FREE_CALLS)
    return nothing
end

# What is known of a value: the arguments on which it depends, and the objects that it may be
struct _Value
    deps::BitSet
    sites::Set{_Site}
end
_Value() = _Value(BitSet(), Set{_Site}())

struct _MemoryFlow
    index::_AnalysisIndex
    arg_types::TypeList
    config::IRDiffConfig
    world::UInt
    active::BitSet                            # arguments known to have a derivative, hence a shadow
    deep::Bool                                # also look for reads in the calls without effect
    # Whether a function whose code cannot be read, such as a recursive call, is supposed to write all that it can
    suppose::Bool
    any_memory::Bool                          # also follow the memory that cannot hold a derivative, such as a counter
    values::Dict{_FlowKey,_Value}
    # For each object, by the path of the field (zero for an element, or an unknown field):
    stored::Dict{_Site,Dict{UInt,BitSet}}        # what the numbers stored there depend on
    contents::Dict{_Site,Dict{UInt,Set{_Site}}}  # the objects stored there
    held::Set{_Site}                          # as in `_MemorySummary`, by the functions called
    assumed::Set{_Site}                       # objects in which an assumed write may have stored anything
    objects::Dict{UInt,Constant}
    accesses::Vector{_MemoryAccess}
    loops::Vector{Int}
    arms::Vector{Tuple{Int,Int}}
    paths::Dict{_Site,Set{UInt}}              # nested fields met in each object
    changed::Base.RefValue{Bool}
    recording::Base.RefValue{Bool}
    order::Base.RefValue{Int}
    current::Base.RefValue{Int}               # statement visited
end

# The field `path` of an object. An object that refers to itself, or with many nested fields, would have thousands of
# them: beyond a few, its fields are no longer told apart, which can only find more reads and writes.
const _MAX_NESTED_FIELDS = 32
function _field_site!(s::_MemoryFlow, x::_Site, path::UInt)
    y = _subsite(x, path)
    (x.path == 0 || y.path == x.path) && return y
    known = get!(Set{UInt}, s.paths, _whole(x))
    y.path in known && return y
    length(known) < _MAX_NESTED_FIELDS || return x
    push!(known, y.path)
    return y
end

function _union!(
        s::_MemoryFlow, dst::Union{BitSet,Set{_Site}}, src::Union{BitSet,Set{_Site}})
    n = length(dst)
    union!(dst, src)
    length(dst) == n || (s.changed[] = true)
    return nothing
end
function _join!(s::_MemoryFlow, key::_FlowKey, v::_Value)
    dst = get!(_Value, s.values, key)
    _union!(s, dst.deps, v.deps)
    _union!(s, dst.sites, v.sites)
    return nothing
end

function _is_followed(s::_MemoryFlow, T::TypeRef)::Bool
    return _is_memory_arg(T) || _holds_indices(T) || s.any_memory && _holds_memory(T)
end
function _global_value(s::_MemoryFlow, c::Constant)
    v = _Value()
    T = TypeRef(Core.Typeof(c.value))
    _is_followed(s, T) || return v
    id = UInt(objectid(c.value))
    s.objects[id] = c
    push!(v.sites, _Site(_SITE_GLOBAL, id, 0))
    return v
end

function _value(s::_MemoryFlow, o::Operand)::_Value
    _raw(o) isa PiNode && return _value(s, _pi_val(o))
    if _raw(o) isa Argument
        key = _FlowKey(_arg_key(_id(o)), 0)
        haskey(s.values, key) && return s.values[key]
        v = _Value()
        T = _orig_type(o, s.arg_types, s.index.types)
        _carries_derivative(T) && push!(v.deps, _id(o))
        _is_followed(s, T) &&
            push!(v.sites, _Site(_SITE_ARG, _id(o) % UInt, 0))
        s.values[key] = v
        return v
    end
    key = _ir_key(o)
    key === nothing || return get(_Value, s.values, _FlowKey(key, 0))
    _is_undef(o) && return _Value()
    _raw(o) isa QuoteNode && return _global_value(s, Constant(_quote_value(o)))
    g = _global_of(o)
    if g !== nothing
        isdefined(g.mod, g.name) && isconst(g.mod, g.name) &&
            return _global_value(s, Constant(getglobal(g.mod, g.name)))
        # The binding itself is a memory that the program may write
        v = _Value()
        push!(v.sites, _binding_site(s, g.mod, g.name))
        return v
    end
    return _global_value(s, Constant(_raw(o)))
end
function _binding_site(s::_MemoryFlow, mod::Module, name::Symbol)
    id = hash(name, UInt(objectid(mod)))
    s.objects[id] = Constant(GlobalRef(mod, name))
    return _Site(_SITE_GLOBAL, id, 0)
end

# The objects stored in `x`
function _inner!(s::_MemoryFlow, out::Set{_Site}, x::_Site)
    inner = get(s.contents, _whole(x), nothing)
    inner === nothing && return out
    for (path, sites) in inner
        _overlap(path, x.path) && union!(out, sites)
    end
    return out
end
# Adds the objects stored in these, or only in their fields, and so on
function _closure!(s::_MemoryFlow, sites::Set{_Site}, only_fields::Bool)
    work = collect(sites)
    # Many sites are fields of one object: what each of its fields holds is only added once
    added = Set{_Site}()
    while !isempty(work)
        x = pop!(work)
        contents = get(s.contents, _whole(x), nothing)
        contents === nothing && continue
        for (path, inner) in contents
            only_fields && path == 0 && continue
            field = _Site(x.kind, x.id, path)
            (field in added || !_overlap(path, x.path)) && continue
            push!(added, field)
            for y in inner
                y in sites || (push!(sites, y); push!(work, y))
            end
        end
    end
    return sites
end
# Everything that can be read or written through these objects
_reach(s::_MemoryFlow, sites::Set{_Site}) = _closure!(s, copy(sites), false)
_reach(s::_MemoryFlow, v::_Value) = _reach(s, v.sites)
# The objects stored in those that `v` may be
function _inner_objects(s::_MemoryFlow, v::_Value)
    out = Set{_Site}()
    for x in v.sites
        _inner!(s, out, x)
    end
    return out
end
# The field `path` of these objects
function _fields(s::_MemoryFlow, sites::Set{_Site}, path::UInt)
    from = Set{_Site}(_field_site!(s, x, path) for x in sites)
    out = copy(from)
    for x in from
        _inner!(s, out, x)
    end
    return out
end
function _stored_deps!(s::_MemoryFlow, out::BitSet, sites::Set{_Site})
    for x in sites
        stored = get(s.stored, _whole(x), nothing)
        stored === nothing && continue
        for (path, deps) in stored
            _overlap(path, x.path) && union!(out, deps)
        end
    end
    return out
end
_all_deps(s::_MemoryFlow, v::_Value) = _stored_deps!(s, copy(v.deps), _reach(s, v))
function _store!(s::_MemoryFlow, x::_Site, deps::BitSet, objects::Set{_Site})
    isempty(deps) || _union!(s,
        get!(BitSet, get!(Dict{UInt,BitSet}, s.stored, _whole(x)), x.path), deps)
    isempty(objects) || _union!(s,
        get!(Set{_Site}, get!(Dict{UInt,Set{_Site}}, s.contents, _whole(x)), x.path), objects)
    return nothing
end

function _access!(
        s::_MemoryFlow, write::Bool, sites::Set{_Site}, deps::BitSet, objects::Set{_Site},
        proven::Set{_Site})
    s.recording[] || return nothing
    for x in sites
        x.kind == _SITE_LOCAL && continue
        push!(s.accesses,
            _MemoryAccess(
                write, s.current[], x, copy(deps), objects,
                s.order[], copy(s.loops), copy(s.arms),
                x in proven))
    end
    return nothing
end
function _read!(s::_MemoryFlow, sites::Set{_Site}, proven::Set{_Site} = Set{_Site}())
    _access!(s, false, sites, BitSet(), Set{_Site}(), proven)
end

function _write!(s::_MemoryFlow, sites::Set{_Site}, deps::BitSet, objects::Set{_Site},
        proven::Set{_Site} = sites)
    for x in sites
        _store!(s, x, deps, objects)
        isempty(proven) && push!(s.assumed, _whole(x))
    end
    s.recording[] || return nothing
    # Constant memory may hold a local array: a write into this array is seen from there too
    owners = copy(sites)
    n = -1
    while n != length(owners)
        n = length(owners)
        for (owner, fields) in s.contents, (path, inner) in fields
            x = _Site(owner.kind, owner.id, path)
            x in owners || isdisjoint(inner, owners) || push!(owners, x)
        end
    end
    proven = filter(x -> !_is_one_of_many(s, x), proven)
    _access!(s, true, owners, deps, _reach(s, objects), proven)
    return nothing
end

# Whether `x` was stored with other objects in an array, whose elements are not told apart
function _is_one_of_many(s::_MemoryFlow, x::_Site)
    return any(s.contents) do (owner, fields)
        inner = owner in s.assumed ? nothing : get(fields, UInt(0), nothing)
        inner !== nothing && length(inner) > 1 && x in inner
    end
end

# Numbers stored in the value itself, not behind a reference to an object
function _has_inline_number(T::TypeRef, seen::Set{TypeRef} = Set{TypeRef}())::Bool
    T = TypeRef(widen_type(T.type))
    T.type === Union{} && return false
    # The type of a list or of a tree holds itself: its other fields give the answer
    T in seen && return false
    push!(seen, T)
    T.type isa Union && return any(S -> _has_inline_number(S, seen), _union_members(T))
    (_inactive(T.type) || T.type <: Union{Ptr,DenseArray,Core.GenericMemoryRef}) &&
        return false
    T.type <: Number && return true
    Base.isconcretetype(T.type) || return true
    return isstructtype(T.type) && !ismutabletype(T.type) &&
           any(S -> _has_inline_number(S, seen), _field_types(T.type))
end

# Arrays of integers have no derivative, but the reverse of `y[I]` reads `I`
function _is_index(T::TypeRef)::Bool
    U = TypeRef(widen_type(T.type))
    return U.type !== Union{} && U.type <: Union{Integer,CartesianIndex}
end
function _is_index_array(T::TypeRef)::Bool
    U = TypeRef(widen_type(T.type))
    U.type isa DataType && !isbitstype(U.type) || return false
    U.type <: Union{Array,BitArray,SubArray,Base.ReshapedArray,PermutedDimsArray,
        Core.GenericMemory,Core.GenericMemoryRef} || return false
    return _is_index(TypeRef(_eltype(U.type)))
end
# The same, or an object without derivative with such an array in a field
function _holds_indices(T::TypeRef, depth::Int = 0)::Bool
    _is_index_array(T) && return true
    U = TypeRef(widen_type(T.type))
    (depth < 4 && U.type isa DataType && Base.isconcretetype(U.type) &&
     !isbitstype(U.type) && _inactive(U.type)) || return false
    U.type <: Union{Array,Core.GenericMemory} &&
        return _holds_indices(TypeRef(_eltype(U.type)), depth + 1)
    U.type <: Union{Number,AbstractString,Symbol,Type,Module,IO,Task,Function} &&
        return false
    return any(F -> _holds_indices(F, depth + 1), _field_types(U.type))
end

_operand_type(s::_MemoryFlow, o::Operand) = _orig_type(o, s.arg_types, s.index.types)

# Field of `T` that is read or written, 0 when it is not known. Elements of an array are not told apart.
function _field_path(T::TypeRef, args::Vector{Operand})::UInt
    T = TypeRef(widen_type(T.type))
    length(args) >= 2 && T.type isa DataType && Base.isconcretetype(T.type) ||
        return UInt(0)
    T.type <: Union{Array,Core.GenericMemory,Core.GenericMemoryRef} && return UInt(0)
    f = FuncRef(_unwrap_quote(_raw(args[2])))
    i = f.f isa Int ? f.f::Int :
        f.f isa Symbol ? Base.fieldindex(T.type, f.f::Symbol, false) : 0
    return 0 < i < 0xffff ? UInt(i) : UInt(0)
end

# Whether an object of type `T` keeps references to what is written into it. An array of numbers copies them.
function _keeps_references(T::TypeRef)::Bool
    T = TypeRef(widen_type(T.type))
    T.type <: Union{AbstractArray,Core.GenericMemoryRef} || return true
    return _holds_memory(TypeRef(widen_type(_eltype(T.type))))
end

# The object `args[1].field`, `args[1][i]`
function _load!(s::_MemoryFlow, out::_Value, T::TypeRef, args::Vector{Operand}, path::UInt)
    v = _value(s, args[1])
    from = Set{_Site}(_field_site!(s, x, path) for x in v.sites)
    union!(out.deps, v.deps)
    _stored_deps!(s, out.deps, from)
    _holds_memory(T) && union!(out.sites, _fields(s, v.sites, path))
    # The address that an array holds is that of its own elements
    T.type isa DataType && T.type <: Ptr && union!(out.sites, v.sites)
    (_has_inline_number(T) || _is_index(T) && _is_index_array(_operand_type(s, args[1]))) &&
        _read!(s, from)
    return nothing
end

# Objects that a write into `o` changes. The wrapper of an array changes the array that it has in a field.
function _targets(s::_MemoryFlow, o::Operand, path::UInt = UInt(0))
    out = Set{_Site}(_field_site!(s, x, path) for x in _value(s, o).sites)
    path == 0 && _closure!(s, out, true)
    return out
end

function _core_functions(names...)
    _functions([getfield(Core, name) for name in names if isdefined(Core, name)])
end
# Julia 1.14 optimizes `swapglobal!(m, :x, v)` into `swapglobal_partition(partition, v)`, and so on
const _GLOBAL_WRITES = _core_functions(
    :setglobal!, :swapglobal!, :modifyglobal!, :replaceglobal!, :setglobalonce!,
    :setglobal_partition, :swapglobal_partition, :modifyglobal_partition,
    :replaceglobal_partition, :setglobalonce_partition)
const _GLOBAL_READS = _core_functions(:getglobal, :getglobal_partition)
const _ATOMIC_WRITES = union(_GLOBAL_WRITES,
    _core_functions(:swapfield!, :modifyfield!, :replacefield!, :setfieldonce!,
        :memoryrefswap!, :memoryrefmodify!, :memoryrefreplace!, :memoryrefsetonce!))
# The global that these functions access, and their other arguments
function _accessed_global(args::Vector{Operand})::Tuple{
        Union{Nothing,GlobalRef},Vector{Operand}}
    owner = _resolve_callee(_raw(args[1]))
    owner.f isa Module ||
        return _global_of(Operand(_unwrap_quote(_raw(args[1])))), args[2:end]
    field = length(args) >= 2 ? _resolve_callee(_raw(args[2])) : FuncRef(nothing)
    field.f isa Symbol || return nothing, args
    return GlobalRef(owner.f::Module, field.f::Symbol), args[3:end]
end
# They replace what they write. The others also read it.
const _PLAIN_WRITES = _functions(Any[
    Base.setindex!, Core.setfield!, Base.setfield!, Core.memoryrefset!,
    Base.copyto!, Base.fill!, Base.Broadcast.materialize!, _push!, _assign!, _dict_set!, _dict_delete!,
    _dict_empty!, _set_entry!, _set_region!, Core.setglobal!])

function _known_write!(s::_MemoryFlow, out::_Value, f::FuncRef, args::Vector{Operand})
    isempty(args) && return nothing
    sources = args[2:end]
    keeps = true
    if f in _GLOBAL_WRITES
        g, sources = _accessed_global(args)
        g === nothing && return nothing
        sites = Set{_Site}((_binding_site(s, g.mod, g.name),))
    elseif f in _ATOMIC_WRITES
        sites = _targets(s, args[1], _field_path(_operand_type(s, args[1]), args))
        keeps = _keeps_references(_operand_type(s, args[1]))
    else
        _, kind = _is_mutating_call(f)
        target, sources = _mutating_target_and_sources(kind, args)
        keeps = _keeps_references(_operand_type(s, target))
        path = kind === :setfield! ? _field_path(_operand_type(s, target), args) : UInt(0)
        sites = _targets(s, target, path)
        kind in (:setfield!, :memoryrefset!) || _merge!(out, _value(s, target))
    end
    deps, objects = BitSet(), Set{_Site}()
    for a in sources
        v = _value(s, a)
        reach = _reach(s, v)
        union!(deps, v.deps)
        _stored_deps!(s, deps, reach)
        # Storing a reference reads nothing: what it refers to is now held by the target
        if f.f === Base.copyto! || f.f === Base.Broadcast.materialize! ||
           f.f === LinearAlgebra.mul! ||
           !(f in _PLAIN_WRITES || f in _ATOMIC_WRITES)
            _read!(s, reach)
        end
        # The references themselves, or those that a copied array holds
        keeps && union!(objects, v.sites, _inner_objects(s, v))
    end
    # `z[I] = y` reads the array `I`
    if f.f === Base.setindex!
        for a in args[3:end]
            _holds_indices(_operand_type(s, a)) && _read!(s, _value(s, a).sites)
        end
    end
    f in _PLAIN_WRITES || (f.f === LinearAlgebra.mul! && length(args) == 3) ||
        _read!(s, sites)
    _write!(s, sites, deps, objects)
    union!(out.deps, deps)
    if f.f === Core.setfield! || f.f === Core.memoryrefset! || f in _ATOMIC_WRITES
        union!(out.sites, objects)
    end
    return nothing
end
function _merge!(out::_Value, v::_Value)
    union!(out.deps, v.deps)
    union!(out.sites, v.sites)
    return nothing
end

# A new object made of `args`: its fields, or its elements
function _container!(
        s::_MemoryFlow, out::_Value, id::Int, args::Vector{Operand}, T::TypeRef)
    memory = _holds_memory(T)
    for (k, a) in enumerate(args)
        v = _value(s, a)
        memory ?
        _store!(s, _Site(_SITE_LOCAL, id % UInt, k < 0xffff ? k % UInt : UInt(0)),
            v.deps, v.sites) :
        union!(out.deps, v.deps)
    end
    push!(out.sites, _Site(_SITE_LOCAL, id % UInt, 0))
    return nothing
end

# A call that only reads its arguments and returns new memory
function _reading_call!(s::_MemoryFlow, out::_Value, id::Int, args::Vector{Operand})
    for a in args
        v = _value(s, a)
        reach = _reach(s, v)
        union!(out.deps, v.deps)
        _stored_deps!(s, out.deps, reach)
        _read!(s, reach)
    end
    push!(out.sites, _Site(_SITE_LOCAL, id % UInt, 0))
    return nothing
end

function _is_effect_free_call(types::TypeList, config::IRDiffConfig, world::UInt)::Bool
    # As in `_call_params`
    config.boxes.type === Union{} && config.overlay === nothing || return false
    key = _Key((_raw_types(types)..., world))
    known = lock(() -> get(_EFFECT_FREE_CALLS, key, nothing), _PLAN_CACHE_LOCK)
    known === nothing || return known
    free = try
        F = types[1].type::DataType
        CC.is_effect_free(Base.infer_effects(
            F.instance, Tuple{_raw_types(types[2:end])...}; world = world))
    catch
        _rethrow_interrupt()
        false
    end
    lock(() -> (_EFFECT_FREE_CALLS[key] = free), _PLAN_CACHE_LOCK)
    return free
end

# Memory allocated elsewhere, and without shadow as far as it is known
function _is_outer(s::_MemoryFlow, x::_Site)
    return x.kind == _SITE_GLOBAL || (x.kind == _SITE_ARG && !(Int(x.id) in s.active))
end

# A function, or a type, of Julia itself, with parameters that are too: such a call runs no code of the user, and does
# not write numbers into globals (`sort!` has dozens of internal functions, which would be read one by one)
function _is_library_type(T::TypeRef)::Bool
    T.type isa DataType || return false
    root = Base.moduleroot((T.type.name::Core.TypeName).module)
    root === Base || root === Core || root === LinearAlgebra || return false
    return all(_is_library_type, _type_params(T).refs)
end

function _called_function!(s::_MemoryFlow, out::_Value, id::Int, T::TypeRef,
        callees::Vector{Operand}, types::TypeList)
    if !s.deep && !_holds_memory(T) && _is_effect_free_call(types, s.config, s.world)
        return _reading_call!(s, out, id, callees)
    end
    values = _Value[_value(s, a) for a in callees]
    # `task_local_storage(key, value)` stores the value in the task
    if types[1].type !== typeof(task_local_storage) && all(_is_library_type, types.refs) &&
       !any(v -> any(x -> _is_outer(s, x), _reach(s, v)), values)
        # It has no access to memory without shadow. It may store anything in what it receives.
        deps, objects = BitSet(), Set{_Site}()
        for v in values
            union!(deps, _all_deps(s, v))
            union!(objects, _reach(s, v))
        end
        for x in objects
            _store!(s, x, deps, objects)
        end
        union!(out.deps, deps)
        union!(out.sites, objects)
        push!(out.sites, _Site(_SITE_LOCAL, id % UInt, 0))
        return nothing
    end
    sub = _memory_summary(
        TypeRef(Tuple{_raw_types(types)...}), s.config, s.world, s.any_memory, s.suppose)
    merge!(s.objects, sub.objects)
    deps_of = BitSet[_all_deps(s, v) for v in values]
    function direct_sites(x::_Site)
        x.kind == _SITE_ARG || return Set{_Site}((x,))
        found = values[Int(x.id)].sites
        for shift in (0, 16, 32)
            field = (x.path >> shift) & 0xffff
            field == 0 && break
            found = _fields(s, found, field)
        end
        return found
    end
    # The function may have gone further: its summary does not tell apart what an element holds
    # Many accesses are to the same memory. What the loops below store is only seen at the next visit of this call: the analysis visits
    # the code until nothing changes.
    found_sites = Dict{_Site,Set{_Site}}()
    function sites_of(x::_Site)
        return get!(found_sites, x) do
            x.kind == _SITE_ARG ? _reach(s, direct_sites(x)) : direct_sites(x)
        end
    end
    for a in sub.accesses
        if a.write
            deps, objects = BitSet(), Set{_Site}()
            for p in a.deps
                union!(deps, deps_of[p])
            end
            for x in a.objects
                union!(objects, sites_of(x))
            end
            _write!(s, sites_of(a.site), deps, objects,
                a.proven ? direct_sites(a.site) : Set{_Site}())
        else
            sites = sites_of(a.site)
            _read!(s, sites, a.proven ? direct_sites(a.site) : Set{_Site}())
        end
    end
    # What the function stores and writes itself, and what it writes through an object that it receives
    if !isempty(sub.held) && !_has_forward_rule(types, s.config, s.world)
        for x in sub.held
            union!(s.held, sites_of(x))
        end
    end
    for a in sub.accesses
        a.write && a.site.kind == _SITE_ARG || continue
        received = Set{_Site}(_whole(x) for x in values[Int(a.site.id)].sites)
        for x in sites_of(a.site)
            _whole(x) in received || push!(s.held, x)
        end
    end
    for p in sub.result
        union!(out.deps, deps_of[p])
    end
    for x in sub.returned
        union!(out.sites, sites_of(x))
    end
    for (path, inner) in sub.fields, x in inner
        _store!(s, _Site(_SITE_LOCAL, id % UInt, path), BitSet(), sites_of(x))
    end
    push!(out.sites, _Site(_SITE_LOCAL, id % UInt, 0))
    return nothing
end

function _expression_flow!(s::_MemoryFlow, out::_Value, id::Int, stmt::Expr, T::TypeRef)
    if stmt.head === :new || stmt.head === :splatnew
        _container!(s, out, id, _operands(stmt.args[2:end]), T)
    elseif stmt.head === :(=)
        g = _assigned_global(stmt)
        g === nothing && return nothing
        v = _value(s, Operand(stmt.args[2]))
        _write!(
            s, Set{_Site}((_binding_site(s, g.mod, g.name),)), _all_deps(s, v), v.sites)
    elseif stmt.head === :foreigncall
        _foreign_flow!(s, out, id, stmt)
    elseif stmt.head === :call || stmt.head === :invoke
        _call_flow!(s, out, id, stmt, T)
    end
    return nothing
end
# Stands for the `Task` that runs the code, which is only known at run time
const _TASK_MEMORY = Ref{Any}(nothing)

function _foreign_flow!(s::_MemoryFlow, out::_Value, id::Int, stmt::Expr)
    args, name = _operands(stmt.args[6:end]), _foreigncall_name(stmt)
    source = name === :jl_genericmemory_copyto ? 3 : name in (:memmove, :memcpy) ? 2 : 0
    if source != 0 && length(args) >= source
        v = _value(s, args[source])
        _write!(s, _targets(s, args[1]), _all_deps(s, v), _inner_objects(s, v))
    elseif name === :jl_get_current_task
        # What a task holds, as with `task_local_storage`, outlives the call: it is like a global
        _merge!(out, _global_value(s, Constant(_TASK_MEMORY)))
    elseif name === :jl_eqtable_put && length(args) >= 3
        # `d[key] = value` for an `IdDict`: its table is modified and returned
        v = _value(s, args[3])
        _write!(s, _targets(s, args[1]), _all_deps(s, v), v.sites)
        _merge!(out, _value(s, args[1]))
    elseif !(name in _HARMLESS_FOREIGN_CALLS)
        # Another unknown one is refused when it receives active values: only its reads matter here
        _reading_call!(s, out, id, args)
        written = Set{_Site}()
        for a in _blas_outputs(stmt)
            union!(written, _targets(s, a))
        end
        _read!(s, written, written)
    end
    return nothing
end

# They return new memory, without anything of their arguments
const _NEW_MEMORY = (Core.memorynew, Base.similar, Base.zeros, Base.ones)

function _call_flow!(s::_MemoryFlow, out::_Value, id::Int, stmt::Expr, T::TypeRef)
    call = _extract_call(stmt)
    f, args = call.fn, call.args
    if f.f !== nothing && (_has_known_targets(f) || f in _ATOMIC_WRITES)
        _known_write!(s, out, f, args)
    elseif _among(f.f, (Core.getfield, Base.getfield, Core.memoryrefget, Base.getindex)) ||
           _is_dict_read(f)
        isempty(args) || _read_flow!(s, out, id, f, args, T)
    elseif f in _GLOBAL_READS && !isempty(args)
        g, _ = _accessed_global(args)
        g === nothing && return nothing
        push!(out.sites, _binding_site(s, g.mod, g.name))
        _read_binding!(s, out, T)
    elseif f.f === Core.Intrinsics.pointerset && length(args) >= 2
        v = _value(s, args[2])
        _write!(s, _targets(s, args[1]), _all_deps(s, v), Set{_Site}())
    elseif f.f === Core.Intrinsics.pointerref && !isempty(args)
        _load!(s, out, T, args, UInt(0))
    elseif f.f === Core.tuple || f.f === Base.Broadcast.broadcasted
        _container!(s, out, id, args, T)
    elseif f.f !== nothing && _is_alias_call(f, args)
        isempty(args) || _merge!(out, _value(s, args[1]))
        # `view(y, I)` reads the array `I` each time that it is used
        for a in args[2:end]
            _holds_indices(_operand_type(s, a)) && _read!(s, _value(s, a).sites)
        end
    elseif f.f === Base.copy && length(args) == 1
        _reading_call!(s, out, id, args)
        # The copy of an array of arrays holds the same arrays
        T.type <: AbstractArray && _holds_memory(TypeRef(_eltype(T.type))) &&
            _store!(s, _Site(_SITE_LOCAL, id % UInt, 0),
                BitSet(), _reach(s, _value(s, args[1])))
    elseif is_inactive_call(stmt) || _among(f.f, _NEW_MEMORY)
        push!(out.sites, _Site(_SITE_LOCAL, id % UInt, 0))
    elseif f.f isa Core.IntrinsicFunction ||
           (f.f isa Core.Builtin && !(f in _INDIRECT_CALLS))
        foreach(a -> _merge!(out, _value(s, a)), args)
    else
        _unknown_call_flow!(s, out, id, f, _called_values(f, call.callee, args), T)
    end
    return nothing
end

function _read_flow!(s::_MemoryFlow, out::_Value, id::Int, f::FuncRef,
        args::Vector{Operand}, T::TypeRef)
    if _raw(args[1]) isa SSAValue
        producer = IRStructurizer.def(s.index.defs, SSAValue(_id(args[1])))
        # The output of a control-flow operation comes with the other edges
        producer !== nothing && _statement(producer) isa ControlFlowOp && return nothing
    end
    A = _operand_type(s, args[1])
    if f.f === Base.getindex && T.type <: AbstractArray && !_keeps_references(A)
        # `x[1:2]` is a new array
        _reading_call!(s, out, id, args)
    else
        path = _among(f.f, (Core.getfield, Base.getfield)) ? _field_path(A, args) : UInt(0)
        _load!(s, out, T, args, path)
    end
    return nothing
end

# A function without a known effect: with a rule, or whose code is analysed
function _unknown_call_flow!(s::_MemoryFlow, out::_Value, id::Int, f::FuncRef,
        callees::Vector{Operand}, T::TypeRef)
    # The code of a derivative, static or not, takes care of its tape and of its shadows: as for an `OpaqueClosure`
    derivative = !isempty(callees) &&
                 _operand_type(s, callees[1]).type <: _StaticClosure
    if f.f !== nothing && !derivative && !(f in _INDIRECT_CALLS) &&
       !(f.f isa Core.OpaqueClosure)
        types = _map_types(a -> _operand_type(s, a).type, callees)
        if all(t -> t.type isa Type, types)
            via_value = f.f === _call_value || f.f === _with_precision
            rule = try
                resolve_call_rule(
                    f, TypeRef(Tuple{_raw_types(types[(via_value ? 1 : 2):end])...}),
                    s.config)
            catch
                _rethrow_interrupt()
                :recurse
            end
            rule === :inactive && return nothing
            if rule === :chainrule && !via_value &&
               !isempty(_modified_by_rule(
                   f, TypeRef(Tuple{_raw_types(types[2:end])...}), s.config, s.world))
                rule = :recurse
            end
            rule === :recurse && return _called_function!(s, out, id, T, callees, types)
        end
    end
    # The author of a rule answers for what it writes
    _reading_call!(s, out, id, callees)
    return nothing
end

function _memory_block!(s::_MemoryFlow, block::Block)
    for inst in instructions(block)
        id, stmt = inst.ssa_idx, _statement(inst)
        id in s.index.dead && continue
        if stmt isa ControlFlowOp
            is_loop = !(stmt isa IfOp)
            is_loop && push!(s.loops, id)
            for (k, b) in enumerate(_child_blocks(stmt))
                is_loop || push!(s.arms, (id, k))
                _memory_block!(s, b)
                is_loop || pop!(s.arms)
            end
            is_loop && pop!(s.loops)
            continue
        end
        s.order[] += 1
        s.current[] = id
        T = _result_type(inst)
        out = _Value()
        if stmt isa Expr
            _expression_flow!(s, out, id, stmt, T)
        else
            v = stmt isa Operand ? stmt : Operand(stmt.val)
            _merge!(out, _value(s, v))
            # A global that is not constant
            g = _global_of(v)
            g !== nothing && !isconst(g.mod, g.name) && _read_binding!(s, out, T)
        end
        _join_result!(s, _FlowKey(_ssa_key(id), 0), out, T)
    end
    return nothing
end
# `out` is the binding of a global: what was written there is read
function _read_binding!(s::_MemoryFlow, out::_Value, T::TypeRef)
    _stored_deps!(s, out.deps, out.sites)
    _has_inline_number(T) && _read!(s, out.sites)
    return nothing
end
function _join_result!(s::_MemoryFlow, key::_FlowKey, v::_Value, T::TypeRef)
    _carries_derivative(T) || empty!(v.deps)
    _holds_memory(T) || T.type <: Ptr || empty!(v.sites)
    _join!(s, key, v)
    return nothing
end

# `index.transfers` has no edge for a constant, such as a global chosen by a branch
function _constant_edges!(out::Vector{Tuple{Operand,_FlowKey}}, index::_AnalysisIndex)
    add!(x::Operand, key::_FlowKey) = _is_ref(x) || _is_undef(x) || push!(out, (x, key))
    for (id, yields) in index.yields, y in yields, k in eachindex(y.values)
        add!(Operand(y.values[k]), _FlowKey(_ssa_key(id), k))
    end
    for (id, cs) in index.loops
        op = _statement(IRStructurizer.def(index.defs, SSAValue(id))::Instruction)
        _loop_edges(add!, id, op::Union{ForOp,WhileOp,LoopOp}, cs)
    end
    return out
end

function _memory_flow(entry::Block, index::_AnalysisIndex, arg_types::TypeList,
        config::IRDiffConfig, world::UInt, deep::Bool, active::BitSet = BitSet(),
        any_memory::Bool = false, suppose::Bool = true)::_MemorySummary
    s = _MemoryFlow(
        index, arg_types, config, world, active, deep,
        suppose, any_memory, Dict{_FlowKey,_Value}(),
        Dict{_Site,Dict{UInt,BitSet}}(), Dict{_Site,Dict{UInt,Set{_Site}}}(), Set{_Site}(),
        Set{_Site}(),
        Dict{UInt,Constant}(), _MemoryAccess[],
        Int[], Tuple{Int,Int}[], Dict{_Site,Set{UInt}}(), Ref(true), Ref(false), Ref(0),
        Ref(0))
    constants = _constant_edges!(Tuple{Operand,_FlowKey}[], index)
    while s.changed[]
        s.changed[] = false
        _memory_block!(s, entry)
        for (x, key) in constants
            _edge!(s, _value(s, x), key)
        end
        for t in index.transfers
            src = t.source
            src === nothing && continue
            v = src.field == 0 && _is_arg_key(src.value) ?
                _value(s, Operand(Argument(src.value.id))) :
                get(s.values, src, nothing)
            v === nothing && continue
            guard = t.guard
            guard === nothing || _carries_derivative(guard) || continue
            _edge!(s, v, t.target)
        end
    end
    s.recording[] = true
    s.order[] = 0
    _memory_block!(s, entry)
    returned, fields, result, kept = Set{_Site}(), Dict{UInt,Set{_Site}}(), BitSet(),
    Set{_Site}()
    for v in _returned_values!(Operand[], entry)
        T = _operand_type(s, v)
        x = _value(s, v)
        _carries_derivative(T) && union!(result, _all_deps(s, x))
        _holds_memory(T) || continue
        union!(kept, _reach(s, x))
        described = Set{_Site}()
        for y in x.sites
            if y.kind != _SITE_LOCAL
                push!(returned, y)
                continue
            end
            _whole(y) in described && continue
            push!(described, _whole(y))
            for (path, inner) in get(Dict{UInt,Set{_Site}}, s.contents, _whole(y))
                union!(get!(Set{_Site}, fields, path),
                    Iterators.filter(z -> z.kind != _SITE_LOCAL, _reach(s, inner)))
            end
        end
    end
    return _MemorySummary(
        s.accesses, s.objects, returned, fields, result, kept, _held_objects(s))
end
# Forward mode does not differentiate the code of such a function, so it makes no copy of what this code stores: a rule
# looks at the derivatives that it writes into constant memory
function _has_forward_rule(types::TypeList, config::IRDiffConfig, world::UInt)::Bool
    F = types[1]
    config.forward && F.type isa DataType && isdefined(F.type, :instance) || return false
    argtypes = TypeRef(Tuple{_raw_types(types[2:end])...})
    return resolve_forward_rule(
        FuncRef(F.type.instance), argtypes.type, config, world) !== :recurse
end
function _held_objects(s::_MemoryFlow)::Set{_Site}
    held = copy(s.held)
    for v in values(s.values)
        # What is read in an object is a field of this object, or what was stored there
        length(unique!(UInt[x.id for x in v.sites])) > 1 && union!(held, v.sites)
    end
    return filter!(x -> x.kind != _SITE_LOCAL, held)
end
# The value of a control-flow operation gives access to all its outputs
function _edge!(s::_MemoryFlow, v::_Value, key::_FlowKey)
    _join!(s, key, v)
    key.field == 0 || _join!(s, _FlowKey(key.value, 0), v)
    return nothing
end

# When its code cannot be read, a function may read and write all that it receives.
function _unknown_summary(types::TypeList, any_memory::Bool, suppose::Bool)
    every = BitSet(eachindex(types))
    sites = Set{_Site}(_Site(_SITE_ARG, k % UInt, 0)
    for k in eachindex(types)
    if _is_memory_arg(types[k]) || any_memory && _holds_memory(types[k]))
    accesses = _MemoryAccess[_MemoryAccess(
                                 write, 0, x, copy(every), write ? sites : Set{_Site}(),
                                 0, Int[], Tuple{Int,Int}[],
                                 false)
                             for x in sites for write in (true, false)
                             if suppose || !write]
    return _MemorySummary(accesses, Dict{UInt,Constant}(), sites,
        Dict{UInt,Set{_Site}}(), every, Set{_Site}(), Set{_Site}())
end

# The caller only looks at the memory and at what is written there, not at where the function does it. Without this, a
# function that calls twice a function that calls twice another one, and so on, would list twice more accesses at each level.
# The objects that it allocated mean nothing for the caller.
function _for_callers!(summary::_MemorySummary)::_MemorySummary
    # A new object that it both stores and returns: for the caller, the result is what this memory holds
    for a in summary.accesses
        a.write && any(x -> x.kind == _SITE_LOCAL && x in summary.kept, a.objects) &&
            push!(summary.returned, a.site)
    end
    empty!(summary.kept)
    # A write into several objects has one access for each, with the same set of objects: numbered, it is compared once
    numbers, known = IdDict{Set{_Site},Int}(), Dict{Set{_Site},Int}()
    seen = Set{Tuple{Bool,_Site,BitSet,Int,Bool}}()
    filter!(summary.accesses) do a
        n = get!(numbers, a.objects) do
            filter!(x -> x.kind != _SITE_LOCAL, a.objects)
            get!(known, a.objects, length(known) + 1)
        end
        key = (a.write, a.site, a.deps, n, a.proven)
        key in seen && return false
        push!(seen, key)
        return true
    end
    return summary
end

function _memory_summary(tt::TypeRef, config::IRDiffConfig, world::UInt,
        any_memory::Bool = false, suppose::Bool = true)::_MemorySummary
    key = _Key((tt.type, world, config, any_memory, suppose))
    cached = lock(() -> get(_MEMORY_SUMMARIES, key, nothing), _PLAN_CACHE_LOCK)
    cached === nothing || return cached
    types = _params_from(tt.type, 1)
    # Its rule looks at the constants
    F = types[1]
    if F.type isa DataType && isdefined(F.type, :instance) &&
       _is_opaque(
           FuncRef(F.type.instance), TypeRef(Tuple{_raw_types(types[2:end])...}))
        return _unknown_summary(types, any_memory, any_memory)
    end
    in_progress = get!(() -> _Key[], task_local_storage(), :IRDiff_summaries)::Vector{_Key}
    key in in_progress && return _unknown_summary(types, any_memory, suppose)
    push!(in_progress, key)
    summary = try
        _, sci, _ = capture_structured_ir_by_type(tt.type, config; world)
        arg_types = _map_types(widen_type, sci.argtypes)
        rewrite_calls!(sci, arg_types, config)
        _for_callers!(_memory_flow(
            sci.entry, _analysis_index(sci), arg_types, config,
            world, true, BitSet(), any_memory, suppose))
    catch
        _rethrow_interrupt()
        _unknown_summary(types, any_memory, suppose)
    finally
        pop!(in_progress)
    end
    lock(() -> (_MEMORY_SUMMARIES[key] = summary), _PLAN_CACHE_LOCK)
    return summary
end

# Whether a call may modify memory that exists before it, of any kind: a counter, the state of a random generator...
#
# `rewrite_calls!` asks for it, and the summary of a function rewrites its calls: the method is not known to inference, which
# gives up on such a recursion.
function _modifies_memory(tt::TypeRef, config::IRDiffConfig, world::UInt)::Bool
    return invoke(_modifies_memory_entry, _MODIFIES_METHOD[], tt, config, world)::Bool
end
function _modifies_memory_entry(tt::TypeRef, config::IRDiffConfig, world::UInt)::Bool
    return any(a -> a.write && a.site.kind != _SITE_LOCAL,
        _memory_summary(tt, config, world, true).accesses)
end
const _MODIFIES_METHOD = Ref(only(methods(_modifies_memory_entry)))

# Whether two objects of the program share memory. Too many objects to visit: they may.
function _share_memory(a::Constant, b::Constant)::Bool
    a.value === b.value && return true
    # The value of a binding may change
    (a.value isa GlobalRef || b.value isa GlobalRef) && return true
    left = _reachable_objects(a)
    right = _reachable_objects(b)
    (left === nothing || right === nothing) && return true
    return !isdisjoint(left, right)
end
function _reachable_objects(c::Constant)::Union{Nothing,Set{UInt}}
    seen = Set{UInt}()
    work = Constant[c]
    while !isempty(work)
        x = pop!(work)
        T = TypeRef(Core.Typeof(x.value))
        _holds_memory(T) && !(T.type <: Union{Module,Type,Core.MethodInstance,Method}) ||
            continue
        if ismutabletype(T.type)
            id = UInt(objectid(x.value))
            id in seen && continue
            push!(seen, id)
            length(seen) > 1000 && return nothing
        end
        # Only builtins: the types of these objects are open
        if x.value isa Core.GenericMemory
            isbitstype(_eltype(T.type)) && continue
            # The elements of an atomic memory are not read here: anything may be there
            n = getfield(x.value, :length)::Int
            (n > 1000 || !(x.value isa Memory)) && return nothing
            for i in 1:n
                ref = Constant(Core.memoryrefnew(Core.memoryrefnew(x.value), i, true))
                Core.memoryref_isassigned(ref.value, :not_atomic, false) || continue
                push!(work, Constant(Core.memoryrefget(ref.value, :not_atomic, false)))
            end
        elseif x.value isa Core.GenericMemoryRef
            push!(work, Constant(getfield(x.value, :mem)))
        else
            for i in 1:nfields(x.value)
                isdefined(x.value, i) && push!(work, Constant(getfield(x.value, i)))
            end
        end
    end
    return seen
end

function _may_be_same(a::_Site, b::_Site, objects::Dict{UInt,Constant}, aliased::Bool)
    a.kind == b.kind || return false
    a.id == b.id && return _overlap(a.path, b.path)
    a.kind == _SITE_ARG && return aliased
    return _share_memory(objects[a.id], objects[b.id])
end

function _may_follow(read::_MemoryAccess, write::_MemoryAccess)
    any(in(write.loops), read.loops) && return true
    read.order > write.order || return false
    # Two branches of the same `if`
    return !any(
        ((op, arm),) -> any(((o, k),) -> o == op && k != arm, write.arms), read.arms)
end

function _site_description(x::_Site, objects::Dict{UInt,Constant}, arg_types::TypeList)
    if x.kind == _SITE_ARG
        x.id == 1 && return "an object captured by the function"
        return "its argument $(Int(x.id) - 1), of type `$(_show_string(arg_types[Int(x.id)].type))`, which is constant"
    end
    c = objects[x.id]
    c.value === _TASK_MEMORY && return "the storage of the task (`task_local_storage`)"
    c.value isa GlobalRef && return "the global `$(_show_string(c.value))`"
    return "a global or captured object of type `$(_show_string(Core.Typeof(c.value)))`"
end

# Whether an active value is written into memory without shadow
function _loses_derivative(a::_MemoryAccess, active::BitSet)::Bool
    return a.write && !isdisjoint(a.deps, active) &&
           (a.site.kind == _SITE_GLOBAL || !(Int(a.site.id) in active))
end
function _is_held(x::_Site, flow::_MemorySummary)::Bool
    return any(y -> _may_be_same(x, y, flow.objects, false), flow.held)
end
# The memory without shadow where an active value is written, and that may be read afterwards
function _lost_write(flow::_MemorySummary, active::BitSet, arg_types::TypeList,
        aliased::Bool, only_held::Bool)::Union{Nothing,_Site}
    escaped = union(flow.returned, values(flow.fields)...)
    for w in flow.accesses
        _loses_derivative(w, active) && (!only_held || _is_held(w.site, flow)) || continue
        read_back = any(flow.accesses) do r
            !r.write && _may_follow(r, w) &&
                # An array of integers holds no active value
                (r.site.kind == _SITE_GLOBAL ||
                 _is_memory_arg(TypeRef(arg_types[Int(r.site.id)].type))) &&
                _may_be_same(r.site, w.site, flow.objects, aliased)
        end || any(x -> _may_be_same(x, w.site, flow.objects, aliased), escaped)
        read_back && return w.site
    end
    return nothing
end
# When the code writes directly into constant memory, forward mode looks at the derivative when it runs, and only throws if
# it is not zero. Once this memory is stored in an object that has a tangent (a structure, a tuple, a `Ref`, the box of a
# variable), or when a variable is either this memory or another one, the tangent holds a copy of it: a read of the memory
# itself would miss what is written in this copy.
function _check_forward_writes(sci::StructuredIRCode, active::BitSet, arg_types::TypeList,
        config::IRDiffConfig, world::UInt)
    isempty(active) && return nothing
    index = _analysis_index(sci)
    # A write that is only supposed is not a reason to refuse: the rest of forward mode does not need this analysis
    first_flow = _memory_flow(
        sci.entry, index, arg_types, config, world, false, active, false, false)
    any(a -> _loses_derivative(a, active) && _is_held(a.site, first_flow),
        first_flow.accesses) ||
        return nothing
    flow = _memory_flow(
        sci.entry, index, arg_types, config, world, true, active, false, false)
    lost = _lost_write(flow, active, arg_types, config.aliased, true)
    lost === nothing || _throw_constant_write(lost, flow.objects, arg_types, "forward")
    return nothing
end

# Returns the writes and the reads found, or `nothing` when no argument is active
function _check_constant_writes(sci::StructuredIRCode, activities, arg_types::TypeList,
        config::IRDiffConfig, world::UInt, index::_AnalysisIndex)::Union{
        Nothing,_MemorySummary}
    active = BitSet(k for k in eachindex(arg_types) if activities[k] != ACT_CONST)
    isempty(active) && return nothing
    loses(a::_MemoryAccess) = _loses_derivative(a, active)
    # Most functions stop here
    first_flow = _memory_flow(sci.entry, index, arg_types, config, world, false, active)
    if !any(loses, first_flow.accesses)
        any(a -> a.write && a.site.kind == _SITE_GLOBAL, first_flow.accesses) ||
            return first_flow
        return _memory_flow(sci.entry, index, arg_types, config, world, true, active)
    end
    flow = _memory_flow(sci.entry, index, arg_types, config, world, true, active)
    lost = _lost_write(flow, active, arg_types, config.aliased, false)
    lost === nothing || _throw_constant_write(lost, flow.objects, arg_types, "reverse")
    return flow
end
# Forward mode finds the writes into constant memory when the code runs, except through an array that has a tangent and is
# stored there: whether a function may write a derivative into such an array, or gives it to its caller, which may.
function _loses_stored_memory(entry::Block, active::BitSet, arg_types::TypeList,
        config::IRDiffConfig, world::UInt, index::_AnalysisIndex)::Bool
    flow = _memory_flow(entry, index, arg_types, config, world, true, active)
    kept = Set{_Site}(_whole(x) for x in flow.kept)
    for w in flow.accesses
        w.write && (w.site.kind == _SITE_GLOBAL || !(Int(w.site.id) in active)) || continue
        isdisjoint(w.deps, active) || return true
        for x in w.objects
            (x.kind == _SITE_LOCAL ? _whole(x) in kept :
             x.kind == _SITE_ARG && Int(x.id) in active) && return true
        end
    end
    return false
end
@noinline function _throw_constant_write(
        x::_Site, objects::Dict{UInt,Constant}, arg_types::TypeList, mode::String)
    F = TypeRef(arg_types[1].type)
    label = F.type isa DataType && F.type <: Function ?
            String((F.type.name::Core.TypeName).singletonname::Symbol) :
            _show_string(F.type)
    g = x.kind == _SITE_GLOBAL ? _global_of(Operand(objects[x.id].value)) : nothing
    if g !== nothing && !isconst(g.mod, g.name) &&
       !Base.isconcretetype(TypeRef(Core.get_binding_type(g.mod, g.name)).type)
        throw(ArgumentError("IRDiff $mode mode cannot differentiate `$label`: the type of the global \
            `$(_show_string(g))` is not known at compile time, so neither is the function that receives it. Declare it \
            `const`, or pass it as an argument."))
    end
    throw(ArgumentError("IRDiff $mode mode cannot differentiate `$label`: a value that depends on the \
        differentiated arguments is written into memory without derivative, and may be read afterwards. This memory is \
        $(_site_description(x, objects, arg_types)). Give this buffer to the function as an argument and pass it as \
        `DI.Cache`, instead of a global, a captured variable or a `DI.Constant`. If you cannot change the arguments, \
        define an `EnzymeRules.$mode` or `ChainRulesCore.$(mode == "forward" ? "frule" : "rrule")` rule for the \
        function that writes and reads it."))
end
