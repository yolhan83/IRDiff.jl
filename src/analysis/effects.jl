#=============================================================================
 Arguments modified or returned by a call

 The analysis must know which arrays a call writes into, and whether the array that it returns is one of those that
 it received: their derivative flows through that memory. The rules
 of IRDiff answer for the functions of Base and LinearAlgebra; for any other function, its own code is read.
=============================================================================#

# `closed`: those of `mutated` that receive nothing of the other arguments. They hold a derivative only if they already did.
const _CallParams = @NamedTuple{
    mutated::Vector{Int}, returned::Vector{Int}, closed::Vector{Int}}
const _CALL_PARAMS_CACHE = Dict{_Key,_CallParams}()
_clear_call_effects!() = (empty!(_CALL_PARAMS_CACHE); nothing)

# Functions whose targets are known by `_mutating_target_and_sources`
_has_known_targets(f::FuncRef) = f in _KNOWN_MUTATING || _is_dict_write(f)
const _KNOWN_MUTATING = _functions([
    Base.setindex!, Core.setfield!, Base.setfield!, Core.memoryrefset!, Base.copyto!, Base.fill!,
    LinearAlgebra.mul!, Base.Broadcast.materialize!, LinearAlgebra.lmul!, LinearAlgebra.rmul!,
    LinearAlgebra.axpy!, LinearAlgebra.axpby!, _push!, _pop!, _assign!,
    _set_entry!, _set_region!])
# Those of the dictionaries: the calls that give access to what they hold, and that modify them
_is_dict_read(f::FuncRef) = f.f === _dict_value
function _is_dict_write(f::FuncRef)
    f.f === _dict_set! || f.f === _dict_delete! || f.f === _dict_empty!
end

function _is_memory_arg(T::TypeRef)
    (T = TypeRef(widen_type(T.type));
    T.type isa Union ? any(_is_memory_arg, _union_members(T)) :
    _holds_memory(T) && !_inactive(T.type) &&
        !(T.type <: Function && fieldcount(T.type) == 0))
end

# A pointer gives access to the memory of the array that it comes from. The reverse of `y[I]` reads the integers of `I`.
function _reaches_memory(T::TypeRef)
    widen_type(T.type) <: Ptr || _is_memory_arg(T) || _holds_indices(T) || _views_bits(T)
end

# The function of the task that the statement creates
function _task_function(
        @nospecialize(stmt::Statement), args::Vector{Operand})::Union{Nothing,Operand}
    _makes_task(stmt) || return nothing
    return stmt isa Expr && stmt.head === :foreigncall ? Operand(stmt.args[6]) : args[1]
end

# Foreign calls that write only through their first argument, and those that write nothing
const _FOREIGN_COPIES = (:memcpy, :memmove, :memset, :jl_genericmemory_copyto)
const _FOREIGN_READS = (:jl_genericmemory_copy_slice, :memchr, :strlen, :memhash_seed,
    :memhash32_seed, :jl_ptr_to_array_1d, :jl_ptr_to_array)
# The memory that a statement writes directly, through a pointer or in foreign code. What foreign code does is unknown:
# it may write everything that it receives.
function _raw_writes(@nospecialize(stmt::Statement), f::FuncRef, args::Vector{Operand})
    f.f === Core.Intrinsics.pointerset && return args[1:1]
    (_is_unknown_foreign_call(stmt) || _is_llvmcall(stmt)) || return Operand[]
    _is_llvmcall(stmt) && return args[4:end]
    name = _foreigncall_name(stmt)
    name in _FOREIGN_READS && return Operand[]
    values = _operands((stmt::Expr).args[6:end])
    return name in _FOREIGN_COPIES ? values[1:1] : values
end

"""
    collect_call_effects(sci, arg_types, config, world) -> (; mutated_args, returned_args, closed_args)

For each call (the known functions aside), the arguments that it may modify, those whose memory may be in its result, and
those that it modifies without giving them anything of the other arguments.
"""
function collect_call_effects(
        sci::StructuredIRCode, arg_types::TypeList, config::IRDiffConfig, world::UInt,
        ssa_types::TypeMap = _collect_ssa_types(sci))
    out = (mutated_args = Dict{Int,Vector{Operand}}(),
        returned_args = Dict{Int,Vector{Operand}}(),
        closed_args = Dict{Int,Vector{Operand}}())
    _collect_call_effects!(out, sci.entry, arg_types, ssa_types, config, world)
    return out
end

# Calls through which another function is called, chosen when the program runs
const _INDIRECT_CALLS = _functions([getfield(Core, name)
                                    for name in (:_apply_iterate, :_call_latest,
                                            :_call_in_world, :_call_in_world_total, :invoke,
                                            :invokelatest, :invoke_in_world)
                                    if isdefined(Core, name)])
function _hides_callee(
        f::FuncRef, callee::Operand, arg_types::TypeList, ssa_types)::Bool
    f.f === nothing || return f in _INDIRECT_CALLS
    _raw(callee) === nothing && return false
    T = TypeRef(widen_type(_orig_type(callee, arg_types, ssa_types).type))
    return !Base.isconcretetype(T.type) && !Base.isType(T.type)
end

function _collect_call_effects!(
        out, block::Block, arg_types::TypeList, ssa_types, config, world)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                _collect_call_effects!(out, b, arg_types, ssa_types, config, world)
            end
            continue
        end
        call = _extract_call(stmt)
        f, callee, args = call.fn, call.callee, call.args
        if _hides_callee(f, callee, arg_types, ssa_types)
            # The code that runs is not known: any array that it receives may be modified
            hidden = filter(
                a -> _reaches_memory(_orig_type(a, arg_types, ssa_types)), args)
            isempty(hidden) || (out.mutated_args[inst.ssa_idx] = hidden)
            continue
        end
        # The code that contains it is refused, provided that the call which leads to it is known to write something
        if _is_atomic_update(stmt) && any(
            a -> _carries_derivative(_orig_type(a, arg_types, ssa_types)), args[2:end])
            out.mutated_args[inst.ssa_idx] = args[1:1]
            continue
        end
        # A new task runs its function: it modifies what this function modifies
        run = _task_function(stmt, args)
        if run !== nothing
            T = _orig_type(run, arg_types, ssa_types)
            p = _call_params(TypeRef(Tuple{T.type}), config, world)
            isempty(p.mutated) || (out.mutated_args[inst.ssa_idx] = Operand[run])
            out.returned_args[inst.ssa_idx] = isempty(p.returned) ? Operand[] : Operand[run]
            continue
        end
        (f.f === nothing || f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction ||
         _has_known_targets(f) ||
         f.f isa Core.OpaqueClosure || is_inactive_call(stmt) || _is_alias_call(f, args) ||
         _is_alloc_fn(f)) && continue
        callees = _called_values(f, callee, args)
        via_value = f.f === _call_value || f.f === _with_precision
        types = _map_types(
            (a) -> _orig_type(a, arg_types, ssa_types).type, callees)
        any(_reaches_memory, types) || continue
        all(T -> T.type isa Type, types) || continue
        rule = try
            resolve_call_rule(
                f, TypeRef(Tuple{_raw_types(types[(via_value ? 1 : 2):end])...}), config)
        catch
            _rethrow_interrupt()
            :recurse
        end
        # A rule of ChainRules does not say what its function modifies
        if rule === :chainrule && !via_value
            types_of_args = TypeRef(Tuple{_raw_types(types[2:end])...})
            isempty(_modified_by_rule(f, types_of_args, config, world)) || (rule = :recurse)
        end
        params = if rule === :recurse
            p = _call_params(TypeRef(Tuple{_raw_types(types)...}), config, world)
            out.returned_args[inst.ssa_idx] = callees[p.returned]
            isempty(p.closed) || (out.closed_args[inst.ssa_idx] = callees[p.closed])
            p.mutated
        elseif rule === :rule
            argtypes = TypeRef(Tuple{_raw_types(types[2:end])...})
            like = _similar_call(f, argtypes)
            p = _declared_writes(f, argtypes, like, config, world)
            if like.signature.type !== Union{}
                out.returned_args[inst.ssa_idx] = callees[p.returned]
                isempty(p.closed) || (out.closed_args[inst.ssa_idx] = callees[p.closed])
            end
            filter(k -> _is_memory_arg(types[k]), p.mutated)
        elseif rule === :enzyme
            # The rule does not say it
            findall(_is_memory_arg, types)
        else
            Int[]
        end
        isempty(params) || (out.mutated_args[inst.ssa_idx] = callees[params])
    end
    return nothing
end

# The same for a function with a rule of IRDiff: positions among the function and its arguments
function _declared_writes(
        f::FuncRef, argtypes::TypeRef, like::SimilarCall, config::IRDiffConfig,
        world::UInt)::_CallParams
    like.signature.type === Union{} && return (
        mutated = _declared_positions(f, argtypes), returned = Int[], closed = Int[])
    p = _call_params(like.signature, config, world)
    # The first one is the function itself
    function places(ks)
        Int[like.positions[k - 1] + 1
            for k in ks if k > 1 && like.positions[k - 1] > 0]
    end
    return (mutated = places(p.mutated), returned = places(p.returned),
        closed = places(p.closed))
end

# Positions of the arguments of the call `tt` that its code may modify, and of those that it may return
function _call_params(tt::TypeRef, config::IRDiffConfig, world::UInt)::_CallParams
    types = _params_from(tt.type, 1)
    every = findall(_reaches_memory, types)
    key = _Key((tt.type, world, config))
    cached = lock(
        () -> get(_CALL_PARAMS_CACHE, key, nothing), _PLAN_CACHE_LOCK)
    cached === nothing || return cached
    effects = try
        F = types[1].type::DataType
        # Julia does not know the types of the boxed variables: it may see an error where the code that runs has none
        # It does not know the functions of a device either.
        config.boxes.type === Union{} && config.overlay === nothing &&
            CC.is_effect_free(Base.infer_effects(
                F.instance, Tuple{_raw_types(types[2:end])...}; world = world))
    catch
        _rethrow_interrupt()
        false
    end
    in_progress = get!(() -> _Key[], task_local_storage(), :IRDiff_reading)::Vector{_Key}
    key in in_progress && return (
        mutated = effects ? Int[] : every, returned = every, closed = Int[])
    push!(in_progress, key)
    params = try
        _, sci, ret_type = capture_structured_ir_by_type(tt.type, config; world)
        arg_types = _map_types(widen_type, sci.argtypes)
        rewrite_calls!(sci, arg_types, config)
        defs = IRStructurizer.defs(sci)
        ssa_types = _collect_ssa_types(sci)
        carried = _carried_values!(Dict{IRKey,Vector{Operand}}(), sci.entry)
        calls, returns, closed_calls = collect_call_effects(
            sci, arg_types, config, world, ssa_types)
        for idx in keys(ssa_types)
            _collect_stored!(carried, idx, defs, calls)
        end
        found, closed = Set{Int}(), Set{Int}()
        # The fields of a task belong to the scheduler: what its function captures is not modified with them
        is_task(t::Operand) = _orig_type(t, arg_types, ssa_types).type === Task
        effects || for idx in keys(ssa_types)
            stmt = _statement(IRStructurizer.def(defs, SSAValue(idx))::Instruction)
            call = _extract_call(stmt)
            f, args = call.fn, call.args
            targets = if haskey(calls, idx)
                own = get(closed_calls, idx, Operand[])
                for t in own
                    _collect_closed!(closed, found, Operand[t], t, defs, arg_types,
                        ssa_types, returns, every, carried)
                end
                filter(t -> !any(o -> _raw(o) === _raw(t), own), calls[idx])
            elseif f.f !== nothing && _has_known_targets(f)
                _, kind = _is_mutating_call(f)
                t, sources = _mutating_target_and_sources(kind, args)
                # With the target among the values: `x[i] = y[i]` gives to `x` something of another argument
                _raw(t) === nothing || is_task(t) ||
                    _collect_closed!(closed, found, Operand[t, sources...], t, defs,
                        arg_types, ssa_types, returns, every, carried)
                continue
            else
                writes = _raw_writes(stmt, f, args)
                if stmt isa Expr && stmt.head === :foreigncall
                    _makes_task(stmt) && continue
                    for t in writes
                        is_task(t) && continue
                        _collect_closed!(closed, found, _operands(stmt.args[6:end]), t,
                            defs, arg_types, ssa_types, returns, every, carried)
                    end
                    continue
                end
                writes
            end
            for t in targets
                is_task(t) && continue
                _collect_origins!(
                    found, t, defs, arg_types, ssa_types, returns, every, carried,
                    Set{IRKey}())
            end
        end
        returned = Set{Int}()
        if _reaches_memory(ret_type)
            objects = Set{IRKey}()
            for v in _returned_values!(Operand[], sci.entry)
                seen = Set{IRKey}()
                _collect_origins!(returned, v, defs, arg_types, ssa_types, returns,
                    every, carried, seen)
                union!(objects, seen)
            end
            _collect_containers!(returned, objects, defs, arg_types, ssa_types, calls,
                returns, every, carried)
        end
        setdiff!(closed, found)
        (mutated = sort!(filter(in(every), collect(union(found, closed)))),
            returned = sort!(filter(in(every), collect(returned))),
            closed = sort!(filter(in(every), collect(closed))))
    catch e
        e isa InterruptException && rethrow()
        (mutated = effects ? Int[] : every, returned = every, closed = Int[])
    finally
        pop!(in_progress)
    end
    lock(() -> (_CALL_PARAMS_CACHE[key] = params), _PLAN_CACHE_LOCK)
    return params
end

# The arguments in which the function stores one of the `objects` that it returns, as in `(b = zeros(2); push!(l, b); b)`: for
# the caller, the result is a part of them
function _collect_containers!(found::Set{Int}, objects::Set{IRKey}, defs,
        arg_types::TypeList, ssa_types, calls, returns, every, carried)
    any(_is_ssa_key, objects) || return nothing
    for idx in keys(ssa_types)
        call = _extract_call(_statement(IRStructurizer.def(
            defs, SSAValue(idx))::Instruction))
        is_mut, _, targets, sources = _mutation(call.fn, call.args, idx, calls)
        is_mut || continue
        # A new list: that of `calls` belongs to the analysis
        targets = filter(
            t -> _keeps_references(_orig_type(t, arg_types, ssa_types)), targets)
        isempty(targets) && continue
        stored = Set{IRKey}()
        for x in sources
            _collect_origins!(Set{Int}(), x, defs, arg_types, ssa_types, returns, every,
                carried, stored)
        end
        any(k -> _is_ssa_key(k) && k in objects, stored) || continue
        for t in targets
            _collect_origins!(found, t, defs, arg_types, ssa_types, returns, every,
                carried, Set{IRKey}())
        end
    end
    return nothing
end

function _collect_defs!(defs::Dict{Int,Statement}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            foreach(b -> _collect_defs!(defs, b), _child_blocks(stmt))
        end
        defs[inst.ssa_idx] = stmt
    end
    return defs
end

function _returned_values!(out::Vector{Operand}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        stmt isa ControlFlowOp &&
            foreach(b -> _returned_values!(out, b), _child_blocks(stmt))
    end
    term = terminator(block)
    term isa ReturnNode && isdefined(term, :val) && push!(out, Operand(term.val))
    return out
end

# The values that the statement may store in a container, kept together in `carried`
const _STORED = _arg_key(0)
function _collect_stored!(carried::Dict{IRKey,Vector{Operand}}, idx::Int, defs, calls)
    stmt = _statement(IRStructurizer.def(defs, SSAValue(idx))::Instruction)
    stmt isa Expr || return nothing
    (; fn, callee, args) = _extract_call(stmt)
    values = if stmt.head === :foreigncall
        _is_unknown_foreign_call(stmt) ? _operands(stmt.args[6:end]) : Operand[]
    elseif haskey(calls, idx)
        _called_values(fn, callee, args)
    elseif fn.f !== nothing && _has_known_targets(fn)
        args[2:end]
    else
        Operand[]
    end
    append!(get!(Vector{Operand}, carried, _STORED), values)
    return nothing
end

# Whether other memory may be stored in a `T` after it was made
function _stores_memory(T::TypeRef)::Bool
    T = TypeRef(widen_type(T.type))
    T.type isa DataType || return _holds_memory(T)
    T.type <: Union{Array,Core.GenericMemory,Core.GenericMemoryRef} &&
        return _is_memory_arg(TypeRef(_eltype(T.type)))
    return ismutabletype(T.type) && any(_is_memory_arg, _raw_field_types(T.type))
end

# The values that each variable, and each result, of the loops may have
function _carried_values!(carried::Dict{IRKey,Vector{Operand}}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        stmt isa ControlFlowOp || continue
        if stmt isa Union{ForOp,WhileOp,LoopOp}
            _loop_edges(inst.ssa_idx, stmt, carries(stmt)) do v, key
                push!(get!(Vector{Operand}, carried, key.value), v)
            end
        end
        foreach(b -> _carried_values!(carried, b), _child_blocks(stmt))
    end
    return carried
end

# Values that a block passes to the rest of the code
function _passed_values(block::Block)::Vector{Operand}
    term = terminator(block)
    return term isa Union{YieldOp,ContinueOp,BreakOp} ? _operands(term.values) :
           term isa ConditionOp ? _operands(term.args) : Operand[]
end

# Whether all that a `T` holds with a derivative is one array of numbers, itself or behind wrappers such as a view. The parts
# of another value may exchange derivatives: with `s.v[1] = s.a`, the array `s.v` receives the one of `s.a`, and the caller,
# which may have made `s` of a constant array and of an active number, must know it.
function _is_one_array(T::TypeRef)::Bool
    T = TypeRef(widen_type(T.type))
    T.type isa DataType && Base.isconcretetype(T.type) || return false
    T.type <: Union{Array,Core.GenericMemory,Core.GenericMemoryRef} &&
        return !_holds_memory(TypeRef(_eltype(T.type)))
    isstructtype(T.type) && !ismutabletype(T.type) || return false
    parts = filter(_carries_derivative, _field_types(T.type).refs)
    return length(parts) == 1 && _is_one_array(parts[1])
end

# The arguments that `target` may be are modified from `values` alone: `closed` when these come from one argument, which is
# one array, and from nothing else that may hold a derivative, `found` otherwise
function _collect_closed!(
        closed::Set{Int}, found::Set{Int}, values::Vector{Operand}, target::Operand, defs,
        arg_types::TypeList, ssa_types, returns, every, carried)
    from = Set{Int}()
    seen = Set{IRKey}()
    alone = all(
                v -> _only_arguments!(from, v, defs, arg_types, ssa_types, carried, seen),
                values) &&
            length(from) <= 1 && all(k -> _is_one_array(arg_types[k]), from)
    _collect_origins!(alone ? closed : found, target, defs, arg_types, ssa_types,
        returns, every, carried, Set{IRKey}())
    return nothing
end

# Whether what `v` holds with a derivative is known to come from arguments only, which are added to `from`. An object of
# the function may have received anything: only addresses, parts of the arguments and numbers computed from them are
# followed. An argument that receives something else elsewhere in the function is in `found`, which wins over `closed`.
function _only_arguments!(from::Set{Int}, v::Operand, defs, arg_types::TypeList,
        ssa_types, carried::Dict{IRKey,Vector{Operand}}, seen::Set{IRKey})::Bool
    function follow(x::Operand)
        _only_arguments!(
            from, x, defs, arg_types, ssa_types, carried, seen)
    end
    _raw(v) isa PiNode && return follow(_pi_val(v))
    _carries_derivative(_orig_type(v, arg_types, ssa_types)) || return true
    _raw(v) isa Argument && (push!(from, _id(v)); return true)
    if _raw(v) isa BlockArgument
        # A variable of a loop, as `x` in `x = setindex!(x, v, i)`
        key = _barg_key(_id(v))
        key in seen && return true
        push!(seen, key)
        return haskey(carried, key) && all(follow, carried[key])
    end
    _raw(v) isa SSAValue || return !(_raw(v) isa GlobalRef)
    _ssa_key(_id(v)) in seen && return true
    push!(seen, _ssa_key(_id(v)))
    inst = IRStructurizer.def(defs, SSAValue(_id(v)))
    inst === nothing && return false
    stmt = _statement(inst)
    stmt isa Operand && return follow(stmt)
    stmt isa PiNode && return follow(Operand(stmt.val))
    stmt isa Expr || return false
    call = _extract_call(stmt)
    f, args = call.fn, call.args
    if stmt.head === :foreigncall
        _foreigncall_name(stmt) in _SAME_MEMORY || return false
        args = _operands(stmt.args[6:end])
        # The address of a reference made for a number without derivative, as those of the sizes given to BLAS
        length(args) >= 1 &&
            !_carries_derivative(_orig_type(args[1], arg_types, ssa_types)) && return true
    elseif !(f in _PARTS_OF_ARGUMENTS || _is_arithmetic(f) || _is_alias_call(f, args) ||
             # They return their target, or the value that they store
             f.f !== nothing && _has_known_targets(f))
        return false
    end
    # The first argument of `bitcast` is a type, without derivative
    return all(follow, args)
end
# Calls whose result is a part of what they receive, or its address
const _PARTS_OF_ARGUMENTS = _functions([
    Core.getfield, Core.memoryrefnew, Core.memoryrefget, Base.getindex, Base.copy, Base.pointer])
# `llvmcall` and `cglobal` give access to memory that is not among their arguments
function _is_arithmetic(f::FuncRef)
    f.f isa Core.IntrinsicFunction &&
        !_among(f.f, (Core.Intrinsics.llvmcall, Core.Intrinsics.cglobal))
end

# Foreign calls whose result is the address of what they receive, or an array at this address
const _SAME_MEMORY = (:jl_value_ptr, :jl_array_ptr, :jl_ptr_to_array_1d, :jl_ptr_to_array)

# Arguments whose memory the value `v` may be, or be part of
function _collect_origins!(
        found::Set{Int}, v::Operand, defs, arg_types::TypeList, ssa_types, returns,
        every, carried::Dict{IRKey,Vector{Operand}}, seen::Set{IRKey})
    # What a loop passes on: the values that it starts from, and those of its iterations
    function _collect_carried!(key::IRKey)
        haskey(carried, key) || return union!(found, every)
        key in seen && !_is_ssa_key(key) && return found
        push!(seen, key)
        for x in carried[key]
            _collect_origins!(
                found, x, defs, arg_types, ssa_types, returns, every, carried, seen)
        end
        return found
    end
    if _raw(v) isa Argument
        push!(found, _id(v))
        _stores_memory(arg_types[_id(v)]) && _collect_carried!(_STORED)
    elseif _raw(v) isa BlockArgument
        _holds_memory(TypeRef(widen_type(_barg_type(v).type))) || return nothing
        _collect_carried!(_barg_key(_id(v)))
    elseif _raw(v) isa SSAValue
        _ssa_key(_id(v)) in seen && return nothing
        push!(seen, _ssa_key(_id(v)))
        T = TypeRef(widen_type(get(ssa_types, _id(v), Any)))
        T.type <: Ptr || _holds_memory(T) || return nothing
        _stores_memory(T) && _collect_carried!(_STORED)
        inst = IRStructurizer.def(defs, SSAValue(_id(v)))
        inst === nothing && return nothing
        stmt = _statement(inst)
        if stmt isa PiNode
            _collect_origins!(
                found, Operand(stmt.val), defs, arg_types,
                ssa_types, returns, every, carried, seen)
        elseif stmt isa IfOp
            for b in _child_blocks(stmt), x in _passed_values(b)
                _collect_origins!(
                    found, x, defs, arg_types, ssa_types, returns, every, carried, seen)
            end
        elseif stmt isa ControlFlowOp
            _collect_carried!(_ssa_key(_id(v)))
        elseif haskey(returns, _id(v))
            for x in returns[_id(v)]
                _collect_origins!(
                    found, x, defs, arg_types, ssa_types, returns, every, carried, seen)
            end
        elseif stmt isa Operand
            _collect_origins!(
                found, stmt, defs, arg_types, ssa_types, returns, every, carried, seen)
        elseif stmt isa Expr
            call = _extract_call(stmt)
            f, args = call.fn, call.args
            vals = stmt.head === :new ? _operands(stmt.args[2:end]) :
                   stmt.head === :foreigncall && _foreigncall_name(stmt) in _SAME_MEMORY ?
                   _operands(stmt.args[6:end]) : args
            # The rules of IRDiff return new arrays
            f.f === nothing || f.f isa Core.Builtin || _is_alias_call(f, args) ||
                f.f === Base.getindex || _is_dict_read(f) ||
                f.f === Core.tuple || _has_known_targets(f) ||
                resolve_call_rule(f,
                    TypeRef(Tuple{_raw_types(_map_types(
                        (a) -> widen_type(_orig_type(a, arg_types, ssa_types).type),
                        args))...}),
                    IRDiffConfig()) === :recurse || return nothing
            (f.f === Core.memorynew ||
             f.f !== nothing && _is_alloc_fn(f) && f.f !== Core.tuple) && return nothing
            for a in vals
                _collect_origins!(
                    found, a, defs, arg_types, ssa_types, returns, every, carried, seen)
            end
        end
    end
    return nothing
end

# Only total arithmetic on primitive values. An effect-free load can still
# observe writes through an alias. In reverse, a speculative product with
# an arbitrary factor could also turn a zero adjoint into 0 * Inf.
function _invariant_arithmetic(inst::Instruction, reverse::Bool)
    _pure_terminating(inst) || return false
    st = _statement(inst)
    st isa Expr && st.head === :call && length(st.args) in (2, 3) || return false
    callee = Operand(st.args[1])
    if _raw(callee) isa GlobalRef
        isconst(_global_mod(callee), _global_name(callee)) || return false
    end
    f = _resolve_fn_obj(_raw(callee))
    T = _result_type(inst)
    if T.type === Float64 || T.type === Float32 || T.type === Float16
        f.f === Core.Intrinsics.neg_float && return length(st.args) == 2
        length(st.args) == 3 || return false
        (f.f === Core.Intrinsics.add_float || f.f === Core.Intrinsics.sub_float) &&
            return true
        f.f === Core.Intrinsics.mul_float || return false
        return !reverse ||
               any(_finite_literal, _operands(st.args[2:end]))
    end
    return (T.type === Int || T.type === UInt || T.type === Int32 || T.type === UInt32) &&
           length(st.args) == 3 &&
           (f.f === Core.Intrinsics.add_int ||
            f.f === Core.Intrinsics.sub_int || f.f === Core.Intrinsics.mul_int)
end

function _finite_literal(v::Operand)
    return _raw(v) isa Union{Float16,Float32,Float64} &&
           isfinite(_raw(v)::Union{Float16,Float32,Float64})
end
