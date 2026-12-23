#=============================================================================
 Arguments modified or returned by a call

 The analysis must know which arrays a call writes into, and whether the array that it returns is one of those that
 it received: their derivative flows through that memory. The rules
 of IRDiff answer for the functions of Base and LinearAlgebra; for any other function, its own code is read.
=============================================================================#

const _CallParams = @NamedTuple{mutated::Vector{Int}, returned::Vector{Int}}
const _CALL_PARAMS_CACHE = Dict{_Key,_CallParams}()
_clear_call_effects!() = (empty!(_CALL_PARAMS_CACHE); nothing)

# Functions whose targets are known by `_mutating_target_and_sources`
_has_known_targets(f::FuncRef) = f in _KNOWN_MUTATING || _is_dict_write(f)
const _KNOWN_MUTATING = _functions([
    Base.setindex!, Core.setfield!, Base.setfield!, Core.memoryrefset!, Base.copyto!, Base.fill!,
    LinearAlgebra.mul!, Base.Broadcast.materialize!, LinearAlgebra.lmul!, LinearAlgebra.rmul!,
    LinearAlgebra.axpy!, LinearAlgebra.axpby!, _push!, _pop!, _assign!])
# Those of the dictionaries: the calls that give access to what they hold, and that modify them
_is_dict_read(f::FuncRef) = f.f === _dict_value
function _is_dict_write(f::FuncRef)
    f.f === _dict_set! || f.f === _dict_delete! || f.f === _dict_empty!
end

# Functions of IRDiff with an `EnzymeRules` rule that only read their arguments. The rule of a package may modify them.
function _only_reads(f::FuncRef)::Bool
    return f.f === _solve || f.f === _rsolve || f.f === _logdet || f.f === _pinv_mul ||
           f.f === _pinv_adj_mul || f.f === _qr || f.f === _qmul || f.f === _qtmul ||
           f.f === _gpu_reduce
end

function _is_memory_arg(T::TypeRef)
    (T = TypeRef(widen_type(T.type));
    T.type isa Union ? any(_is_memory_arg, _union_members(T)) :
    _holds_memory(T) && !_inactive(T.type) &&
        !(T.type <: Function && fieldcount(T.type) == 0))
end

"""
    collect_call_effects(sci, arg_types, config, world) -> (; mutated_args, returned_args)

For each call (the known functions aside), the arguments that it may modify and those whose memory may be in its
result.
"""
function collect_call_effects(
        sci::StructuredIRCode, arg_types::TypeList, config::IRDiffConfig, world::UInt,
        ssa_types::TypeMap = _collect_ssa_types(sci))
    out = (mutated_args = Dict{Int,Vector{Operand}}(),
        returned_args = Dict{Int,Vector{Operand}}())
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
                a -> _is_memory_arg(_orig_type(a, arg_types, ssa_types)), args)
            isempty(hidden) || (out.mutated_args[inst.ssa_idx] = hidden)
            continue
        end
        # The code that contains it is refused, provided that the call which leads to it is known to write something
        if _is_atomic_update(stmt) && any(
            a -> _carries_derivative(_orig_type(a, arg_types, ssa_types)), args[2:end])
            out.mutated_args[inst.ssa_idx] = args[1:1]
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
        any(_is_memory_arg, types) || continue
        all(T -> T.type isa Type, types) || continue
        rule = try
            resolve_call_rule(
                f, TypeRef(Tuple{_raw_types(types[(via_value ? 1 : 2):end])...}), config)
        catch
            _rethrow_interrupt()
            :recurse
        end
        params = if rule === :recurse
            p = _call_params(TypeRef(Tuple{_raw_types(types)...}), config, world)
            out.returned_args[inst.ssa_idx] = callees[p.returned]
            p.mutated
        elseif rule === :enzyme && !_only_reads(f)
            findall(_is_memory_arg, types)
        else
            Int[]
        end
        isempty(params) || (out.mutated_args[inst.ssa_idx] = callees[params])
    end
    return nothing
end

# Positions of the arguments of the call `tt` that its code may modify, and of those that it may return
function _call_params(tt::TypeRef, config::IRDiffConfig, world::UInt)::_CallParams
    types = _params_from(tt.type, 1)
    every = findall(_is_memory_arg, types)
    key = _Key((tt.type, world, config))
    cached = lock(
        () -> get(_CALL_PARAMS_CACHE, key, nothing), _PLAN_CACHE_LOCK)
    cached === nothing || return cached
    effects = try
        F = types[1].type::DataType
        CC.is_effect_free(Base.infer_effects(
            F.instance, Tuple{_raw_types(types[2:end])...}; world = world))
    catch
        _rethrow_interrupt()
        false
    end
    in_progress = get!(() -> _Key[], task_local_storage(), :IRDiff_reading)::Vector{_Key}
    key in in_progress && return (mutated = effects ? Int[] : every, returned = every)
    push!(in_progress, key)
    params = try
        _, sci, ret_type = capture_structured_ir_by_type(tt.type, config; world)
        arg_types = _map_types(widen_type, sci.argtypes)
        rewrite_calls!(sci, arg_types, TypeRef(config.numbers.type), config.verify_ir)
        defs = IRStructurizer.defs(sci)
        ssa_types = _collect_ssa_types(sci)
        calls, returns = collect_call_effects(sci, arg_types, config, world, ssa_types)
        found = Set{Int}()
        effects || for idx in keys(ssa_types)
            stmt = _statement(IRStructurizer.def(defs, SSAValue(idx))::Instruction)
            call = _extract_call(stmt)
            f, args = call.fn, call.args
            targets = if haskey(calls, idx)
                calls[idx]
            elseif f.f !== nothing && _has_known_targets(f) && !isempty(args)
                args[1:1]
            else
                continue
            end
            for t in targets
                _collect_origins!(
                    found, t, defs, arg_types, ssa_types, returns, every, Set{Int}())
            end
        end
        returned = Set{Int}()
        _is_memory_arg(ret_type) && for v in _returned_values!(Operand[], sci.entry)
            _collect_origins!(
                returned, v, defs, arg_types, ssa_types, returns, every, Set{Int}())
        end
        (mutated = sort!(filter(in(every), collect(found))),
            returned = sort!(filter(in(every), collect(returned))))
    catch e
        e isa InterruptException && rethrow()
        (mutated = effects ? Int[] : every, returned = every)
    finally
        pop!(in_progress)
    end
    lock(() -> (_CALL_PARAMS_CACHE[key] = params), _PLAN_CACHE_LOCK)
    return params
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

# Values that a block passes to the rest of the code
function _passed_values(block::Block)::Vector{Operand}
    term = terminator(block)
    return term isa Union{YieldOp,ContinueOp,BreakOp} ? _operands(term.values) :
           term isa ConditionOp ? _operands(term.args) : Operand[]
end

# Arguments whose memory the value `v` may be, or be part of
function _collect_origins!(
        found::Set{Int}, v::Operand, defs, arg_types::TypeList, ssa_types, returns, every, seen::Set{Int})
    if _raw(v) isa Argument
        push!(found, _id(v))
    elseif _raw(v) isa BlockArgument
        union!(found, every)
    elseif _raw(v) isa SSAValue
        _id(v) in seen && return nothing
        push!(seen, _id(v))
        _holds_memory(TypeRef(widen_type(get(ssa_types, _id(v), Any)))) || return nothing
        inst = IRStructurizer.def(defs, SSAValue(_id(v)))
        inst === nothing && return nothing
        stmt = _statement(inst)
        if stmt isa PiNode
            _collect_origins!(
                found, Operand(stmt.val), defs, arg_types, ssa_types, returns, every, seen)
        elseif stmt isa IfOp
            for b in _child_blocks(stmt), x in _passed_values(b)
                _collect_origins!(
                    found, x, defs, arg_types, ssa_types, returns, every, seen)
            end
        elseif stmt isa ControlFlowOp
            union!(found, every)
        elseif haskey(returns, _id(v))
            for x in returns[_id(v)]
                _collect_origins!(
                    found, x, defs, arg_types, ssa_types, returns, every, seen)
            end
        elseif stmt isa Operand
            _collect_origins!(found, stmt, defs, arg_types, ssa_types, returns, every, seen)
        elseif stmt isa Expr
            call = _extract_call(stmt)
            f, args = call.fn, call.args
            vals = stmt.head === :new ? _operands(stmt.args[2:end]) : args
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
                    found, a, defs, arg_types, ssa_types, returns, every, seen)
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
