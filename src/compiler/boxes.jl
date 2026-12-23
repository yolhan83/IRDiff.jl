#=============================================================================
 Variables that a closure assigns

 Julia keeps such a variable in a `Core.Box`, which does not know its type: all that reads it is then of type `Any`. The type
 of all that is written in the variable is found here by inference, and each read is checked against it, as if the user had
 declared the variable with this type. A variable whose writes are not all known, or have many types, is left as it is.
=============================================================================#

@inline _read_box(::Type{T}, b::Core.Box) where {T} = Core.getfield(b, :contents)::T
@inline _read_box(::Type, x) = Core.getfield(x, :contents)
# Only in the code of a search. Inference sees the type of `v`: see `CC.InferenceState` below.
@inline _write_box(::Val, b, v) = Core.setfield!(b, :contents, v)

# Rounds of a search: each one may give a type to variables that depend on those of the round before
const _MAX_BOX_ROUNDS = 8
const _MAX_BOX_TYPES = 3

function _calls_core(src::Core.CodeInfo, st::Expr, name::Symbol)::Bool
    st.head === :call || return false
    f = st.args[1]
    f isa SSAValue && (f = src.code[f.id])
    return f isa GlobalRef && f.name === name &&
           (f.mod === Core || f.mod === Base ||
            isdefined(f.mod, name) && getglobal(f.mod, name) === getfield(Core, name))
end

_box_key(m::Module, name::Symbol) = Symbol(string(m), '.', name)
# The name of the variable whose box is `x`, or `nothing`. The functions that share a box are in the same module, and give it
# the same name. Variables of the same name share their types, which can only make them wider.
function _box_name(src::Core.CodeInfo, m::Method, @nospecialize(x))::Union{Nothing,Symbol}
    x isa SSAValue && (x = src.code[x.id])
    name = if x isa Core.SlotNumber
        src.slotnames[x.id]
    elseif x isa Expr && length(x.args) == 3 && _calls_core(src, x, :getfield) &&
           x.args[3] isa QuoteNode
        x.args[3].value
    else
        nothing
    end
    name isa Symbol || return nothing
    return _box_key(m.module, name)
end

# The access of a box that the lowered statement makes: `(call, is_write)`
function _box_access(
        src::Core.CodeInfo, @nospecialize(stmt))::Union{Nothing,Tuple{Expr,Bool}}
    stmt isa Expr && stmt.head === :(=) && (stmt = stmt.args[2])
    stmt isa Expr && length(stmt.args) in (3, 4) || return nothing
    field = stmt.args[3]
    field isa QuoteNode && field.value === :contents || return nothing
    length(stmt.args) == 3 && _calls_core(src, stmt, :getfield) && return (stmt, false)
    length(stmt.args) == 4 && _calls_core(src, stmt, :setfield!) && return (stmt, true)
    return nothing
end

# The type found for the variable `name`, or `Any`
function _box_type(boxes::TypeRef, name::Symbol)::TypeRef
    boxes.type === Union{} && return TypeRef(Any)
    i = findfirst(==(name), _field_symbols(boxes))
    return i === nothing ? TypeRef(Any) : _raw_field_types(boxes.type)[i]
end

function _box_type(types::TypeList)::TypeRef
    all(T -> isconcretetype(T.type), types) || return TypeRef(Any)
    length(types) > _MAX_BOX_TYPES && return TypeRef(Any)
    return TypeRef(Union{_raw_types(types)...})
end

function _type_boxes!(src::Core.CodeInfo, m::Method, interp::IRDiffInterpreter)
    search = interp.search
    for i in eachindex(src.code)
        stmt = src.code[i]
        access = _box_access(src, stmt)
        access === nothing && continue
        call, is_write = access
        name = _box_name(src, m, call.args[2])
        new = if is_write
            search === nothing && continue
            # Any variable could be written here
            name === nothing && (search.failed = true; continue)
            Expr(:call, GlobalRef(IRDiff, :_write_box),
                QuoteNode(Val(name)), call.args[2], call.args[4])
        else
            name === nothing && continue
            T = search !== nothing ? _box_type(get(search.types, name, TypeList())) :
                _box_type(interp.config.boxes, name)
            T.type === Any && continue
            Expr(:call, GlobalRef(IRDiff, :_read_box), QuoteNode(T.type), call.args[2])
        end
        src.code[i] = stmt isa Expr && stmt.head === :(=) ? Expr(:(=), stmt.args[1], new) :
                      new
    end
    return nothing
end

# Records the type `T` for the variable `name`
function _add_box_type!(search::_BoxSearch, name::Symbol, T::TypeRef)
    types = get!(() -> TypeList(), search.types, name)
    for u in _union_members(T)
        any(t -> t.type === u.type, types) && continue
        push!(types, u)
        search.changed = true
    end
    return nothing
end

# The closures that `src` makes, those that they make, and the variables that each one writes. Inference does not see the
# writes of a closure that is only called by a dynamic call.
function _add_writers!(search::_BoxSearch, src::Core.CodeInfo, world::UInt)
    for stmt in src.code
        _add_closures!(search, stmt, world)
    end
    return nothing
end
function _add_closures!(search::_BoxSearch, @nospecialize(x), world::UInt)
    if x isa Expr
        for a in x.args
            _add_closures!(search, a, world)
        end
        return nothing
    end
    x isa QuoteNode && (x = x.value)
    if x isa GlobalRef
        startswith(string(x.name), '#') && isdefined(x.mod, x.name) || return nothing
        x = getglobal(x.mod, x.name)
    end
    x isa Type && x !== Union{} && x <: Function || return nothing
    F = Base.unwrap_unionall(x)
    F isa DataType && startswith(string(F.name.name), '#') || return nothing
    matches = Base._methods_by_ftype(Tuple{x,Vararg{Any}}, -1, world)
    matches isa Vector || return nothing
    for match in matches
        m = (match::Core.MethodMatch).method
        haskey(search.writers, m) && continue
        names = search.writers[m] = Symbol[]
        isdefined(m, :source) || continue
        src = Base.uncompressed_ir(m)::Core.CodeInfo
        for stmt in src.code
            access = _box_access(src, stmt)
            access !== nothing && access[2] || continue
            name = _box_name(src, m, access[1].args[2])
            name === nothing ? (search.failed = true) : push!(names, name)
        end
        _add_writers!(search, src, world)
    end
    return nothing
end

# Each function that is inferred goes through this method: the accesses of its boxes are replaced in its lowered code
function CC.InferenceState(
        result::CC.InferenceResult, cache_mode::UInt8, interp::IRDiffInterpreter)
    world = CC.get_inference_world(interp)
    mi = result.linfo
    src = CC.retrieve_code_info(mi, world)
    src === nothing && return nothing
    m, search = mi.def, interp.search
    if m isa Method && (search !== nothing || interp.config.boxes.type !== Union{})
        if search !== nothing
            types = _params(mi.specTypes)
            types[1] === typeof(_write_box) && _add_box_type!(
                search, _params(types[2])[1]::Symbol, TypeRef(types[4]))
            push!(search.visited, m)
            _add_writers!(search, src, world)
        end
        _type_boxes!(src, m, interp)
    end
    CC.maybe_validate_code(mi, src, "lowered")
    return CC.InferenceState(result, src, cache_mode, interp)
end

# Whether the code makes a box, or calls a function that returns a closure with one
function _makes_box(ir::IRCode)::Bool
    for i in 1:length(ir.stmts)
        inst = ir[SSAValue(i)]
        stmt = _statement(inst[:stmt])
        stmt isa Expr || continue
        head = stmt.head
        T = TypeRef(widen_type(inst[:type]))
        head === :new && T.type === Core.Box && return true
        head === :invoke && T.type isa DataType && T.type <: Function &&
            Base.isconcretetype(T.type) &&
            any(F -> F.type === Core.Box, _raw_field_types(T.type)) && return true
    end
    return false
end

# The types of the boxed variables of the function `mi` and of all that it calls, as a `NamedTuple` type
function _find_boxes(mi::MethodInstance, config::IRDiffConfig, world::UInt)::TypeRef
    old = config.boxes
    search = _BoxSearch()
    if old.type !== Union{}
        names, types = _field_symbols(old), _raw_field_types(old.type)
        for i in eachindex(names)
            _add_box_type!(search, names[i], types[i])
        end
    end
    for _ in 1:_MAX_BOX_ROUNDS
        search.changed = false
        # A new interpreter: its cache is that of the search, which has other types now
        search = _BoxSearch(
            search.types, Set{Method}(), Dict{Method,Vector{Symbol}}(), false, false)
        _infer_ir(IRDiffInterpreter(config; world, search), mi)
        search.failed && return old
        search.changed && continue
        for (m, names) in search.writers
            m in search.visited && continue
            for name in names
                _add_box_type!(search, name, TypeRef(Any))
            end
        end
        search.changed || return _box_types(search)
    end
    return old
end
function _box_types(search::_BoxSearch)::TypeRef
    names = Symbol[]
    types = TypeList()
    for name in sort!(collect(keys(search.types)))
        T = _box_type(search.types[name])
        T.type === Any && continue
        push!(names, name)
        push!(types, T)
    end
    isempty(names) && return TypeRef(Union{})
    return TypeRef(NamedTuple{(names...,),Tuple{_raw_types(types)...}})
end

#=
 Warning

 Only for the code of the user, who can change it: the boxes of the package where the differentiated function is defined.
 Those that Julia removes, because it inlines the closure, cost nothing and are not in the optimized code.
=#

# The modules of the functions that the user differentiates, the last one for the current preparation
function _user_modules()::Vector{Module}
    return get!(() -> Module[], task_local_storage(), :IRDiff_user_modules)::Vector{Module}
end
function _module_of_function(F::TypeRef)::Module
    T = TypeRef(Base.unwrap_unionall(F.type))
    return T.type isa DataType ? _module_of(T) : Core
end

function _warn_boxes(
        ir::IRCode, mi::MethodInstance, config::IRDiffConfig, world::UInt)::Nothing
    config.boxes_warn || return nothing
    modules = _user_modules()
    isempty(modules) && return nothing
    root = Base.moduleroot(last(modules))
    for i in 1:length(ir.stmts)
        inst = ir[SSAValue(i)]
        stmt = _statement(inst[:stmt])
        stmt isa Expr && stmt.head in (:new, :invoke) || continue
        F = TypeRef(widen_type(inst[:type]))
        F.type isa DataType && F.type <: Function && Base.isconcretetype(F.type) || continue
        Base.moduleroot(_module_of_function(F)) === root || continue
        types, names = _raw_field_types(F.type), _field_symbols(F)
        for k in eachindex(names)
            types[k].type === Core.Box || continue
            _warn(_BoxWarning(String(names[k]), _place_of_closure(F, mi, world)))
        end
    end
    return nothing
end
function _place_of_closure(F::TypeRef, mi::MethodInstance, world::UInt)::String
    found = CC.findall(
        Tuple{F.type,Vararg{Any}}, CC.InternalMethodTable(world); limit = -1)
    m = found === nothing || isempty(found) ? mi.def::Method :
        (found[1]::Core.MethodMatch).method
    return string(m.file::Symbol, ":", Int(m.line))
end
