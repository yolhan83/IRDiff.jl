# Tools that keep the compiler part of IRDiff analysable statically (see `test/jet/runtests.jl`)
#
# The code that IRDiff transforms holds operands, types and functions of any kind. They are opaque values here: looked
# at with `isa`, `===` and `<:`, received with `@nospecialize`, and never used to choose a method, except by the
# functions of the last section.

#=============================================================================
 Types as data
=============================================================================#

# Parameters of `T`, none for what is not a `DataType`
function _params(@nospecialize(T))::Core.SimpleVector
    u = Base.unwrap_unionall(T)
    _is_type_kind(u) && return Core.svec(Base.type_parameter(u))
    return u isa DataType ? u.parameters : Core.svec()
end
# Julia 1.14: `Type{X}` is a `Core.TypeEq`, and `Core.TypeEgal{X}` (the type of `X` alone) is its form in signatures
@static if isdefined(Core, :TypeEgal)
    _is_type_kind(@nospecialize(u)) = u isa Core.TypeEq || u isa Core.TypeEgal
else
    _is_type_kind(@nospecialize(u)) = false
end

"""
    TypeList(Ts)
    TypeList[A, B]

List of types, each one given as a `TypeRef`.
"""
struct TypeList <: AbstractVector{TypeRef}
    refs::Vector{TypeRef}
    TypeList(refs::Vector{TypeRef}) = new(refs)
end
TypeList() = TypeList(TypeRef[])
function TypeList(@nospecialize(Ts::Tuple))
    refs = TypeRef[]
    for i in 1:nfields(Ts)
        push!(refs, TypeRef(getfield(Ts, i)))
    end
    return TypeList(refs)
end
Base.getindex(::Type{TypeList}, @nospecialize(Ts...)) = TypeList(Ts)
Base.size(ts::TypeList) = size(ts.refs)
Base.IndexStyle(::Type{TypeList}) = IndexLinear()
Base.getindex(ts::TypeList, i::Int) = ts.refs[i]
Base.getindex(ts::TypeList, r::UnitRange{Int}) = TypeList(ts.refs[r])
Base.getindex(ts::TypeList, r::AbstractVector{Int}) = TypeList(ts.refs[r])
Base.copy(ts::TypeList) = TypeList(copy(ts.refs))
function Base.setindex!(ts::TypeList, @nospecialize(T), i::Int)
    ts.refs[i] = TypeRef(T)
    return ts
end
Base.push!(ts::TypeList, @nospecialize(T)) = (push!(ts.refs, TypeRef(T)); ts)
Base.append!(ts::TypeList, us::TypeList) = (append!(ts.refs, us.refs); ts)
Base.filter(f::F, ts::TypeList) where {F} = TypeList(filter(f, ts.refs))
Base.pop!(ts::TypeList) = pop!(ts.refs)
Base.vcat(ts::TypeList, us::TypeList...) = TypeList(vcat(ts.refs, (u.refs for u in us)...))

# `[f(x) for x in xs]` for an `f` that gives types
function _map_types(f::F, xs) where {F}
    refs = TypeRef[]
    for x in xs
        push!(refs, TypeRef(f(x)))
    end
    return TypeList(refs)
end

# The types themselves, to write `Tuple{_raw_types(ts)...}`
_raw_types(ts::TypeList)::Vector{Any} = Any[r.type for r in ts.refs]
_tuple_type(ts::TypeList) = Core.apply_type(Tuple, _raw_types(ts)...)

"""
    TypeMap()

Types of the statements of some code, by number.
"""
struct TypeMap
    refs::Dict{Int,TypeRef}
end
TypeMap() = TypeMap(Dict{Int,TypeRef}())
Base.getindex(m::TypeMap, i::Int) = m.refs[i].type::Type
function Base.get(m::TypeMap, i::Int, @nospecialize(default::Type))::Type
    r = get(m.refs, i, nothing)
    return r === nothing ? default : r.type::Type
end
function Base.setindex!(m::TypeMap, @nospecialize(T), i::Int)
    m.refs[i] = close_type(TypeRef(widen_type(T)))
    return m
end
Base.haskey(m::TypeMap, i::Int) = haskey(m.refs, i)
Base.keys(m::TypeMap) = keys(m.refs)

function _collect_ssa_types(sci::StructuredIRCode)
    types = TypeMap()
    _collect_ssa_types!(types, sci.entry)
    return types
end

# A place (slot of the tape, position in a list) with its type
struct TypedIndex
    index::Int
    type::TypeRef
    TypedIndex(index::Int, @nospecialize(T)) = new(index, TypeRef(T))
end
# `i, T = typed_index`
@inline Base.indexed_iterate(t::TypedIndex, i::Int, state = 1) = i == 1 ? (t.index, 2) :
                                                                 (t.type, 3)
Base.iterate(t::TypedIndex, i::Int = 1) = i > 2 ? nothing : Base.indexed_iterate(t, i)
Base.length(::TypedIndex) = 2

"""
    close_type(T::TypeRef)::TypeRef

`T` with its free parameters bound: `Vector{S} where S` for the `Vector{S}` that inference may give for a value, when it only
knows a bound of `S`. It holds the same values, but Julia can choose a method for it: in `f(::Type{T}) where {T}`, the
parameter `T` is not defined for a type with free parameters. A `Union` stays one: its members are closed.
"""
function close_type(T::TypeRef)::TypeRef
    T.type isa Type && Base.has_free_typevars(T.type) || return T
    T.type isa Union &&
        return TypeRef(Union{_raw_types(_map_types(close_type, _union_members(T)))...})
    while Base.has_free_typevars(T.type)
        vars = _free_typevars(T)
        # `S <: Vector{E}` before `E`, on which it depends
        i = findfirst(v -> !any(w -> _depends_on(w, v), vars), vars)
        i === nothing && return TypeRef(Any)
        T = TypeRef(UnionAll(vars[i].type::TypeVar, T.type))
    end
    return T
end
# In no particular order, and the same one several times on Julia 1.13
_free_typevars(T::TypeRef)::TypeList = _map_types(
    identity, ccall(:jl_find_free_typevars, Vector{Any}, (Any,), T.type))
# Whether the bounds of the parameter `w` hold `v`
function _depends_on(w::TypeRef, v::TypeRef)::Bool
    w == v && return false
    bounds = TypeList[(w.type::TypeVar).lb, (w.type::TypeVar).ub]
    return any(b -> v in _free_typevars(b), bounds)
end

# Parameters of `T` from the `k`-th one on
function _params_from(@nospecialize(T), k::Int)::TypeList
    ps = _params(T)
    return _map_types(i -> ps[i], k:length(ps))
end

function _extract_type(@nospecialize(x))::Type
    x isa TypeRef && return _extract_type(x.type)
    x isa Type && return x
    x isa Core.Const && return typeof(x.val)
    return Any
end

# Types of the fields of `T`, `Any` for those that depend on a free parameter
function _field_types(@nospecialize(T))::TypeList
    return _map_types(i -> _extract_type(fieldtype(T, i)), 1:fieldcount(T))
end

# The parameters of `T` that are types: `Matrix{Float64}` also has the integer `2`
function _type_params(T::TypeRef)::TypeList
    ts = TypeList()
    for p in _params(T.type)
        p isa Union{Type,TypeVar,Core.TypeofVararg} && push!(ts, p)
    end
    return ts
end

# `Array` for `Vector{Float64}`
function _wrapper(T::TypeRef)
    t = T.type
    return t isa DataType ? t.name.wrapper : t
end
_union_members(T::TypeRef)::TypeList = TypeList((Base.uniontypes(T.type)...,))

_field_symbols(T::TypeRef)::Vector{Symbol} = Symbol[fieldname(T.type::DataType, i)::Symbol
                                                    for i in 1:fieldcount(T.type)]
_module_of(T::TypeRef)::Module = parentmodule(T.type::DataType)

# The same, with the free parameters
_raw_field_types(@nospecialize(T))::TypeList = _map_types(
    i -> fieldtype(T, i), 1:fieldcount(T))

"""
    _type_list(argtypes)::TypeList

Types of the arguments of a call, given as a tuple type, a tuple or a list of types.
"""
function _type_list(@nospecialize(argtypes))::TypeList
    argtypes isa TypeList && return _map_types(_extract_type, argtypes)
    argtypes isa Tuple &&
        return _map_types(i -> _extract_type(getfield(argtypes, i)), 1:nfields(argtypes))
    ps = _params(argtypes)
    return _map_types(i -> _extract_type(ps[i]), 1:length(ps))
end

#=============================================================================
 Operands
=============================================================================#

# Functions as members of a closed list
_functions(fs)::IdSet{FuncRef} = IdSet{FuncRef}(Any[FuncRef(f) for f in fs])
# The function when it is a global name that could not be read, or a type
function _known_global(f::FuncRef)::Union{Nothing,GlobalRef}
    g = f.f
    return g isa GlobalRef && isdefined(g.mod, g.name) ? g : nothing
end
function _is_type_below(f::FuncRef, @nospecialize(S::Type))::Bool
    T = f.f
    return T isa Type && T <: S
end

# `f in fs` for functions and types: compared by identity
function _among(@nospecialize(f), @nospecialize(fs::Tuple))::Bool
    for i in 1:nfields(fs)
        f === getfield(fs, i) && return true
    end
    return false
end

#=============================================================================
 Structured code
=============================================================================#

"""
    _child_blocks(op)::Vector{Block}

Regions of a control-flow operation.
"""
function _child_blocks(@nospecialize(op::ControlFlowOp))::Vector{Block}
    op isa IfOp && return Block[op.then_region, op.else_region]
    op isa ForOp && return Block[op.body]
    op isa WhileOp && return Block[op.before, op.after]
    op isa LoopOp && return Block[op.body]
    if op isa TryOp
        handler = op.handler
        return handler === nothing ? Block[op.body] : Block[op.body, handler]
    end
    throw(ArgumentError("IRDiff does not know this control-flow operation"))
end

@inline function _walk_child_blocks(f::F, @nospecialize(op::ControlFlowOp)) where {F}
    foreach(f, _child_blocks(op))
    return nothing
end

#=============================================================================
 One method for each function of the differentiated program
=============================================================================#

# `g(f, args...)` for the `f` of `fs` that `fn` is, `default` when it is none of them. The method of `g` is chosen by
# comparisons with known functions: the compiler part has no dynamic call (`test/static.jl`, `test/jet`). The
# comparisons are generated: a recursion on `fs` would make inference give up on the functions that call it.
@generated function _with_function(g::G, fn::FuncRef, fs::Tuple, default,
        args::Vararg{Any,N}) where {G,N}
    # Without a splat, so that `test/static.jl` follows these calls
    xs = [:(args[$i]) for i in 1:N]
    tests = [:(fn.f === fs[$k] && return g(fs[$k], $(xs...))) for k in 1:fieldcount(fs)]
    return quote
        $(tests...)
        return default
    end
end

#=============================================================================
 Dictionaries
=============================================================================#

"""
    _Key(parts)

Key of a cache, made of parts whose types vary (methods, types, activities). Two keys are the same when their parts are
identical (`===`), so that neither `hash` nor `==` is chosen at run time.
"""
struct _Key
    parts::Tuple
end
Base.hash(k::_Key, h::UInt) = hash(objectid(k.parts), h)
Base.:(==)(a::_Key, b::_Key) = a.parts === b.parts

# `d[key] = value` for an abstract `V`: no version of `setindex!` for each type of value
function _put!(d::Dict{K,V}, key::K, @nospecialize(value)) where {K,V}
    v = value::V
    @invoke setindex!(d::Dict{K,V}, v::V, key::K)
    return nothing
end

#=============================================================================
 Boundary with open code

 The only places where a method is chosen at run time: functions that packages extend, the compiler of Julia, and
 objects whose type is made by IRDiff itself (closures, plans). The type of the result is checked when it is
 known. `test/jet` verifies that the rest of the compiler part has no dynamic call, and no other `invokelatest`.
=============================================================================#

# The compiler of Julia
_widenconst(@nospecialize(T))::Type = Base.invokelatest(CC.widenconst, T)::Type
function _generate_closure(
        world::UInt, @nospecialize(sig), @nospecialize(rt_lb), @nospecialize(rt),
        src::Core.CodeInfo, nargs::Int, do_compile::Bool, @nospecialize(env...))::Core.OpaqueClosure
    return Base.invoke_in_world(world, Base.Experimental.generate_opaque_closure,
        sig, rt_lb, rt, src, nargs, false, env...;
        mod = IRDiff, do_compile = do_compile, isinferred = false)::Core.OpaqueClosure
end
function _return_type(@nospecialize(f), @nospecialize(tt), world::UInt)
    Base.invokelatest(CC.return_type, f, tt, world)
end

# Result of the call of signature `tt`
function _return_type(@nospecialize(tt::Type))
    Base.invokelatest(
        CC.return_type, tt, get_world_counter())
end

# Rules defined by packages
function _enzyme_forward_dispatch(f::FuncRef, tt::TypeRef, R::TypeRef,
        active::Vector{Bool}, width::Int, world::UInt)::Symbol
    return Base.invokelatest(_select_enzyme_forward, f.f, tt.type, R.type,
        Tuple(active), width, world)::Symbol
end

# See `modifies` and `behaves_like`
function _declared_positions(f::FuncRef, argtypes::TypeRef)::Vector{Int}
    return Int[k + 1
               for k in Base.invokelatest(modifies, f.f, argtypes.type)::Tuple{Vararg{Int}}]
end
function _is_opaque(f::FuncRef, argtypes::TypeRef)::Bool
    return Base.invokelatest(is_opaque, f.f, argtypes.type)::Bool
end
# See `reads_back`
function _reads_back(f::FuncRef, argtypes::TypeRef)::Bool
    return Base.invokelatest(reads_back, f.f, argtypes.type)::Bool
end
# See `is_of_the_item`
_is_of_the_item(f::FuncRef)::Bool = Base.invokelatest(is_of_the_item, f.f)::Bool
# See `kernel_derivative`
function _is_unsupported(@nospecialize(unsupported), @nospecialize(call))::Bool
    return Base.invokelatest(unsupported, call)::Bool
end
function _similar_call(f::FuncRef, argtypes::TypeRef)::SimilarCall
    return Base.invokelatest(behaves_like, f.f, argtypes.type)::SimilarCall
end
function _has_matching_method(
        f::FuncRef, argtypes::TypeRef, by_extension::Bool)::Bool
    return any(m -> !by_extension || m.module !== IRDiff, methods(f.f, argtypes.type))
end

_has_inactive_rule(@nospecialize(f))::Bool = Base.invokelatest(
    EnzymeRules.is_inactive, f)::Bool
_is_registered_chainrule(@nospecialize(f), @nospecialize(tt))::Bool = Base.invokelatest(
    _is_imported_chainrule, f, tt)::Bool
_has_ignored_rules(@nospecialize(f), @nospecialize(tt))::Bool = Base.invokelatest(
    _is_ignored_rule, f, tt)::Bool
function _has_inactive_kwarg(@nospecialize(F), @nospecialize(tt))::Bool
    isdefined(EnzymeCore.EnzymeRules, :inactive_kwarg) || return false
    return Base.invokelatest(hasmethod, EnzymeCore.EnzymeRules.inactive_kwarg,
        Tuple{F,_params(tt)...})::Bool
end

# Types and values defined by packages
_convert(@nospecialize(T), @nospecialize(x)) = Base.invokelatest(convert, T, x)
_zero_of(@nospecialize(T)) = Base.invokelatest(zero, T)
function _promote_op(@nospecialize(f), @nospecialize(Ts...))
    Base.invokelatest(Base.promote_op, f, Ts...)
end
_show_string(@nospecialize(x))::String = Base.invokelatest(repr, x)::String
# A rule of ChainRules of another package, taken without `@import_chainrule`: IRDiff may differentiate the code of the
# function, which is often faster. One warning for each function and types of arguments.
function _warn_chainrule(config::IRDiffConfig, F::FuncRef, tt::TypeRef)
    config.chainrules_warn || return nothing
    is_imported_chainrule(F, tt) && return nothing
    (config.forward ? has_frule(F, tt, config; user_only = true) :
     has_chainrule(F, tt, config; user_only = true)) || return nothing
    return _warn_rule(F, tt, config.forward, true)
end
function _warn_rule(F::FuncRef, tt::TypeRef, forward::Bool, is_used::Bool)::Nothing
    return _warn(_RuleWarning(F, tt, forward, is_used))
end
# Every warning goes through `_warn`: the logger is chosen by the user, and its type is not known
struct _RuleWarning
    F::FuncRef
    argtypes::TypeRef
    forward::Bool
    is_used::Bool
end
struct _BoxWarning
    name::String
    place::String
end
function _warn(w::Union{_RuleWarning,_BoxWarning})::Nothing
    Base.invokelatest(_emit_warning, w)
    return nothing
end
function _emit_warning(w::_RuleWarning)
    emit = w.is_used ? _emit_chainrule_warning : _emit_ignored_rule_warning
    return emit(w.F.f, w.argtypes.type, w.forward)
end
function _emit_ignored_rule_warning(f, argtypes, forward::Bool)
    sig, rule = _warning_signature(f, argtypes), forward ? "frule" : "rrule"
    @warn "IRDiff does not use the `$(rule)` of `$(sig)`: this function modifies an argument that the code uses "*
          "elsewhere, which a rule of ChainRules cannot describe. IRDiff tries to differentiate the code of the function "*
          "instead. If that fails, give a copy to the function, or write a rule of `EnzymeRules`. To remove this "*
          "warning: `IRDiff.@ignore_rules $(sig)`, or `chainrules_warn = false` in the backend." maxlog=1 _id=hash((
        f, argtypes, forward, :modifies))
    return nothing
end
# An `rrule` whose result has another type than that of the call
function _rrule_type_error(F::FuncRef, tt::TypeRef, R::TypeRef, T::TypeRef)::Nothing
    Base.invokelatest(_throw_rrule_type, F.f, tt.type, R.type, T.type)
    return nothing
end
function _warning_signature(f, argtypes)::String
    m = parentmodule(f)
    name = m === Base || m === Core || m === Main ? string(nameof(f)) :
           string(m, ".", nameof(f))
    return name * "(" *
           join(
               ("::" * string(T isa DataType ? nameof(T) : T) for T in argtypes.parameters),
               ", ") * ")"
end
function _emit_chainrule_warning(f, argtypes, forward::Bool)
    sig = _warning_signature(f, argtypes)
    rule = forward ? "frule" : "rrule"
    @warn "IRDiff uses the `$(rule)` of `$(sig)`. IRDiff may differentiate the code of this function, which is "*
          "often faster: try `IRDiff.@ignore_rules $(sig)`. To keep the rule without this warning, name it with "*
          "`IRDiff.@import_chainrule $(sig)`, or pass `chainrules_warn = false` to the backend." maxlog=1 _id=hash(
        (f, argtypes, forward))
    return nothing
end
function _emit_warning(w::_BoxWarning)
    @warn "The variable `$(w.name)`, captured by the closure at $(w.place), is assigned more than once: Julia keeps it in a box, "*
          "without its type. This can slow down your code and its derivative. Give another name to the new value, or use a `Ref`, or a loop instead of the "*
          "closure. To remove this warning: `boxes_warn = false` in the backend." maxlog=1 _id=hash((
        w.name, w.place, :box))
    return nothing
end
_error_string(@nospecialize(e))::String = Base.invokelatest(sprint, showerror, e)::String

# The parameters of a type, or the types of its fields, may have free parameters
_inactive(@nospecialize(T))::Bool = Base.invokelatest(
    is_inactive_type, close_type(TypeRef(T)).type)::Bool
_activity(@nospecialize(T))::ActivityKind = Base.invokelatest(
    classify_type, close_type(TypeRef(T)).type)::ActivityKind
_eltype(@nospecialize(T)) = Base.invokelatest(eltype, close_type(TypeRef(T)).type)
_keytype(@nospecialize(T)) = Base.invokelatest(keytype, close_type(TypeRef(T)).type)
_valtype(@nospecialize(T)) = Base.invokelatest(valtype, close_type(TypeRef(T)).type)
_fieldnames(@nospecialize(T))::Tuple = Base.invokelatest(fieldnames, T)::Tuple
# Build an object whose type depends on the code that was compiled
# The closure that runs, whose type depends on the code
_closure(mc::MistyClosure)::Core.OpaqueClosure = mc.oc
# The strict check of the generated code (`src/compiler/strict.jl`), which only runs when `IRDIFF_STRICT` is set
function _check_strict(mc::MistyClosure, kind::String, tt::TypeRef)::Nothing
    Base.invokelatest(check_strict, mc.oc, kind, tt.type)
    return nothing
end
_construct(@nospecialize(T), @nospecialize(args...)) = Base.invokelatest(T, args...)
