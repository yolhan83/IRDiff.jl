#=============================================================================
 Activity: which values have a derivative, and how it is represented (`ActivityKind`)
=============================================================================#

# Whether the value has a shadow
_has_shadow(act::ActivityKind)::Bool = act == ACT_DUPLICATED || act == ACT_MIXED
_has_cotangent(act::ActivityKind)::Bool = act == ACT_ACTIVE || act == ACT_MIXED

# Whether the numbers stored in a `T` are all `AbstractFloat`
function _has_only_floats(T::TypeRef)::Bool
    Base.isconcretetype(T.type) || return false
    (_inactive(T.type) || T.type <: Union{AbstractFloat,Complex{<:AbstractFloat}}) &&
        return true
    T.type <: Real && return false
    T.type <: Union{AbstractArray,Base.RefValue} &&
        !_has_only_floats(TypeRef(_eltype(T.type))) && return false
    T.type <: Union{Array,Core.GenericMemory,Core.GenericMemoryRef} &&
        return _has_only_floats(TypeRef(_eltype(T.type)))
    return isstructtype(T.type) && fieldcount(T.type) > 0 &&
           all(_has_only_floats, _field_types(T.type))
end

# Activity allowed by the type of a value. When the derivative is taken with respect to dual `numbers`, the plain
# floats do not depend on them.
function _type_activity(T::TypeRef, numbers::TypeRef)::ActivityKind
    numbers.type === Union{} && return _activity(T.type)
    return _has_only_floats(TypeRef(widen_type(T.type))) ? ACT_CONST : _activity(T.type)
end

@inline function _constrain_by_type(a::ActivityKind, type_act::ActivityKind)::ActivityKind
    (type_act == ACT_CONST || a == ACT_CONST) && return ACT_CONST
    type_act == ACT_ACTIVE && return ACT_ACTIVE
    return type_act
end

@inline function _val_activity(
        val::Operand,
        arg_activities::Vector{ActivityKind},
        ssa_activities::Dict{Int,ActivityKind},
        blockarg_activities::Dict{Int,ActivityKind}
)::ActivityKind
    if _raw(val) isa SSAValue
        return get(ssa_activities, _id(val), ACT_CONST)
    elseif _raw(val) isa BlockArgument
        return get(blockarg_activities, _id(val), ACT_CONST)
    elseif _raw(val) isa Argument
        n = _id(val)
        return (1 <= n <= length(arg_activities)) ? arg_activities[n] : ACT_CONST
    elseif _raw(val) isa PiNode
        return _val_activity(
            _pi_val(val), arg_activities, ssa_activities, blockarg_activities)
    end
    return ACT_CONST
end

struct _Activities <: _ForwardFact
    work::_AnalysisWork
    roots::_MemoryRoots
    args::Vector{ActivityKind}
    ssas::Dict{Int,ActivityKind}
    variables::Dict{Int,ActivityKind}            # block arguments
    memory::Dict{IRKey,ActivityKind}             # by root
    outputs::Dict{Int,Vector{ActivityKind}}      # of branches and loops
    numbers::TypeRef                             # see `_type_activity`
    mutated_args::Dict{Int,Vector{Operand}}      # arguments that a call modifies, when that is not known by its name
    closed_args::Dict{Int,Vector{Operand}}       # those that receive nothing of the other arguments
    arg_types::TypeList
end
function _Activities(roots::_MemoryRoots, args::Vector{ActivityKind}, numbers::TypeRef,
        mutated_args::Dict{Int,Vector{Operand}}, closed_args::Dict{Int,Vector{Operand}},
        arg_types::TypeList)
    p = _Activities(roots.work, roots, args, Dict{Int,ActivityKind}(),
        Dict{Int,ActivityKind}(), Dict{IRKey,ActivityKind}(),
        Dict{Int,Vector{ActivityKind}}(), numbers, mutated_args, closed_args,
        arg_types)
    for (k, act) in enumerate(args)
        _has_shadow(act) && (p.memory[_arg_key(k)] = act)
    end
    return p
end

_known(p::_Activities, v::Operand)::ActivityKind = _val_activity(
    v, p.args, p.ssas, p.variables)
# Of the memory that the value gives access to
function _memory_activity(p::_Activities, v::Operand)::ActivityKind
    act = ACT_CONST
    for r in _known(p.roots, v)
        act = join_activity(act, get(p.memory, r, ACT_CONST))
    end
    return act
end
_known_or_memory(p::_Activities, v::Operand)::ActivityKind = join_activity(
    _known(p, v), _memory_activity(p, v))
function _any_activity(p::_Activities, vals::AbstractVector{Operand})::ActivityKind
    act = ACT_CONST
    for v in vals
        act = join_activity(act, _known_or_memory(p, v))
    end
    return act
end
# An object that receives active values, even after its creation
_own_memory(p::_Activities, idx::Int)::ActivityKind = get(
    p.memory, _ssa_key(idx), ACT_CONST)

# Whether the join says something new; the key exists afterwards
function _join!(acts::Dict{Int,ActivityKind}, id::Int, act::ActivityKind)::Bool
    old = get(acts, id, ACT_CONST)
    acts[id] = join_activity(old, act)
    return acts[id] != old
end
function _join_variable!(p::_Activities, a::BlockArgument, act::ActivityKind)
    _join!(p.variables, a.id, act) && _notify!(p.work, p.work.users, _barg_key(a.id))
    return nothing
end
function _join_memory!(p::_Activities, r::IRKey, act::ActivityKind)
    old = get(p.memory, r, ACT_CONST)
    new = join_activity(old, act)
    if new != old
        p.memory[r] = new
        _notify!(p.work, p.work.readers, r)
        _is_ssa_key(r) && _enqueue!(p.work, r.id)
    end
    return nothing
end
_unknown(::_Activities) = ACT_CONST
function _join_output!(p::_Activities, idx::Int, k::Int, act::ActivityKind)::Bool
    outs = p.outputs[idx]
    old = outs[k]
    outs[k] = join_activity(old, act)
    return outs[k] != old
end
function _region_result!(p::_Activities, idx::Int, T::TypeRef)::Bool
    act = reduce(join_activity, p.outputs[idx]; init = ACT_CONST)
    return _join!(p.ssas, idx, _constrain_by_type(act, _type_activity(T, p.numbers)))
end
function _unreachable!(p::_Activities, idx::Int)
    get!(p.ssas, idx, ACT_CONST)
    return nothing
end

function _transfer!(p::_Activities, inst::Instruction)::Bool
    idx, stmt = inst.ssa_idx, _statement(inst)
    type_act = _type_activity(_result_type(inst), p.numbers)
    act = if stmt isa PiNode
        _known_or_memory(p, Operand(stmt.val))
    elseif stmt isa Operand
        _is_ref(stmt) ? _known_or_memory(p, stmt) : ACT_CONST
    elseif stmt isa Expr
        if stmt.head === :call || stmt.head === :invoke
            _call_activity!(p, idx, stmt)
        elseif stmt.head === :new || stmt.head === :splatnew
            join_activity(
                _own_memory(p, idx), _any_activity(p, _operands(stmt.args[2:end])))
        elseif stmt.head === :tuple
            _any_activity(p, _operands(stmt.args))
        else
            reduce(join_activity,
                ActivityKind[_known(p, a) for a in _operands(stmt.args)];
                init = _own_memory(p, idx))
        end
    else
        ACT_CONST
    end
    # A view of differentiated memory has a shadow, even where its type also holds numbers
    is_view = _has_shadow(act) && type_act != ACT_CONST &&
              extract_call_target(stmt)[1] in _ALIAS_CALLS
    return _join!(
        p.ssas, idx, is_view ? ACT_DUPLICATED : _constrain_by_type(act, type_act))
end

# Of the result of a call, before the limit that its type sets. The memory that it modifies becomes active.
function _call_activity!(p::_Activities, idx::Int, stmt::Expr)::ActivityKind
    callee, args = extract_call_target(stmt)
    is_mut, kind, targets, sources = _mutation(callee, args, idx, p.mutated_args)
    if is_mut
        _activate_targets!(p, kind, _open_targets(p.closed_args, idx, targets), sources)
        _activate_stored!(p, targets, sources)
        # The builtins return the value that they store
        kind === :memoryrefset! &&
            return length(args) >= 2 ? _known(p, args[2]) : ACT_CONST
        kind === :setfield! && return length(args) >= 3 ? _known(p, args[3]) : ACT_CONST
        return _any_activity(p, kind === :generic_mut! ? vcat(targets, sources) : targets)
    elseif _among(callee.f, (Core.getfield, Base.getfield)) && length(args) >= 2
        obj, fld = args[1], Operand(_unwrap_quote(_raw(args[2])))
        if _raw(obj) isa SSAValue && haskey(p.outputs, _id(obj)) && _raw(fld) isa Int
            outs = p.outputs[_id(obj)]
            return 1 <= _int(fld) <= length(outs) ? outs[_int(fld)] : ACT_CONST
        end
        return _known_or_memory(p, obj)
    elseif callee.f === Core.tuple
        return _any_activity(p, args)
    elseif _among(callee.f, (Core.ifelse, Base.ifelse)) && length(args) >= 3
        return join_activity(_known(p, args[2]), _known(p, args[3]))
    elseif is_inactive_call(stmt)
        # New memory, such as a copy without derivative, may receive differentiated values later
        return _own_memory(p, idx)
    elseif _is_alias_call(callee, args) && !isempty(args)
        return _known_or_memory(p, args[1])
    end
    return join_activity(_own_memory(p, idx), _any_activity(p, args))
end
# The targets of a call that may receive a derivative from its other arguments
function _open_targets(closed_args::Dict{Int,Vector{Operand}}, idx::Int,
        targets::Vector{Operand})::Vector{Operand}
    haskey(closed_args, idx) || return targets
    closed = closed_args[idx]
    return filter(t -> !any(c -> _raw(c) === _raw(t), closed), targets)
end
function _value_type(p::_Activities, v::Operand)::TypeRef
    _raw(v) isa Argument && return TypeRef(widen_type(p.arg_types[_id(v)].type))
    _raw(v) isa SSAValue && return TypeRef(widen_type(get(p.work.index.types, _id(v), Any)))
    return TypeRef(widen_type(_barg_type(v).type))
end
function _activate_targets!(p::_Activities, kind::Symbol, targets::Vector{Operand},
        sources::Vector{Operand})
    any(s -> _known_or_memory(p, s) != ACT_CONST, sources) || return nothing
    for target in targets, r in _known(p.roots, target)
        # `sortperm!(I, x)` depends on `x`, but the integers of `I` have no derivative
        _raw(target) isa IRRef && _inactive(_value_type(p, target).type) && continue
        # A conservative call summary can list a whole aggregate
        # as writable. Its constant input fields have no shadow.
        kind === :generic_mut! && _is_arg_key(r) && p.args[r.id] == ACT_CONST && continue
        _join_memory!(p, r, ACT_DUPLICATED)
    end
    return nothing
end

# A new object stored in a container that has a shadow (an argument, or a local container that reaches one) may also be
# reached through the result or another alias. It needs one shadow for all of them, even if nothing gives it a derivative here.
function _activate_stored!(
        p::_Activities, targets::Vector{Operand}, sources::Vector{Operand})
    for t in targets
        # A global is not among the arguments
        _raw(t) isa IRRef && _keeps_references(_value_type(p, t)) || continue
        _has_shadow(_memory_activity(p, t)) || continue
        for x in sources, r in _known(p.roots, x)
            _is_ssa_key(r) || continue
            T = TypeRef(get(p.work.index.types, r.id, Any))
            _has_shadow(_type_activity(T, p.numbers)) &&
                _join_memory!(p, r, ACT_DUPLICATED)
        end
    end
    return nothing
end

# An `OpaqueClosure` created inside the function has an inactive type, so active captures would lose their derivative silently.
function _check_new_opaque_closures(acts::_Activities, index::_AnalysisIndex)
    for inst in index.expressions
        inst.ssa_idx in index.dead && continue
        stmt = _statement(inst)::Expr
        stmt.head === :new_opaque_closure || continue
        for a in _operands(stmt.args[6:end])
            _known_or_memory(acts, a) != ACT_CONST && throw(ArgumentError(
                "IRDiff reverse mode cannot differentiate an `OpaqueClosure` created inside the function \
                 that captures an active value. Use a regular closure instead."))
        end
    end
    return nothing
end

#=============================================================================
 Usefulness: from the result back to the values on which it depends. The others lose their activity.
=============================================================================#

struct _Usefulness
    work::_AnalysisWork
    acts::_Activities
    ssas::Set{Int}
    variables::Set{Int}
    memory::Set{IRKey}
    record_calls::Set{Int}
    fields::Dict{Int,Set{Int}}       # useful results of a branch or of a loop that is not useful as a whole
end
function _Usefulness(acts::_Activities)
    args = Set{IRKey}(_arg_key(k) for (k, act) in enumerate(acts.args) if _has_shadow(act))
    return _Usefulness(
        acts.work, acts, Set{Int}(), Set{Int}(), args, Set{Int}(), Dict{Int,Set{Int}}())
end

function _mark_ssa!(u::_Usefulness, id::Int)
    if !(id in u.ssas)
        push!(u.ssas, id)
        _needed!(u.work, _ssa_key(id))
    end
    return nothing
end
function _mark_variable!(u::_Usefulness, id::Int)
    if !(id in u.variables)
        push!(u.variables, id)
        _needed!(u.work, _barg_key(id))
    end
    return nothing
end
function _mark!(u::_Usefulness, v::Operand)
    _raw(v) isa PiNode && return _mark!(u, _pi_val(v))
    act = _known(u.acts, v)
    act == ACT_CONST && return nothing
    if _raw(v) isa SSAValue
        id = _id(v)
        # A projection must not narrow a previous demand for the entire tuple.
        if !(id in u.work.whole)
            push!(u.work.whole, id)
            push!(u.ssas, id)
            _needed!(u.work, _ssa_key(id))
        end
    elseif _raw(v) isa BlockArgument
        _mark_variable!(u, _id(v))
    end
    if _has_shadow(act)
        for r in _known(u.acts.roots, v)
            r in u.memory && continue
            push!(u.memory, r)
            _notify!(u.work, u.work.writers, r)
        end
    end
    return nothing
end
_mark!(u::_Usefulness, vals::Vector{Operand}) = foreach(v -> _mark!(u, v), vals)

# Marks the values returned, and gives their activity
function _mark_returns!(u::_Usefulness, block::Block)::ActivityKind
    act = ACT_CONST
    term = terminator(block)
    if term isa ReturnNode && isdefined(term, :val)
        act = _known(u.acts, Operand(term.val))
        _mark!(u, Operand(term.val))
    end
    for inst in instructions(block)
        stmt = _statement(inst)
        stmt isa ControlFlowOp || continue
        for region in _child_blocks(stmt)
            act = join_activity(act, _mark_returns!(u, region))
        end
    end
    return act
end

function _visit!(u::_Usefulness, code::Union{Block,Instruction})
    is_block = code isa Block
    for inst in Iterators.reverse(code isa Block ? collect(instructions(code)) : (code,))
        idx, stmt = inst.ssa_idx, _statement(inst)
        push!(u.work.ready, idx)
        idx in u.work.index.dead && continue
        if stmt isa IfOp
            for y in u.work.index.yields[idx]
                _mark_outputs!(u, idx, _operands(y.values))
            end
            if is_block
                _visit!(u, stmt.then_region)
                _visit!(u, stmt.else_region)
            end
        elseif stmt isa Union{ForOp,WhileOp,LoopOp}
            _visit_loop!(u, idx, stmt, is_block)
        else
            _mark_operands!(u, inst)
        end
    end
    return nothing
end

_is_useful_output(u::_Usefulness, idx::Int, k::Int)::Bool = idx in u.work.whole ||
                                                            haskey(u.fields, idx) &&
                                                            k in u.fields[idx]
function _mark_outputs!(u::_Usefulness, idx::Int, vals::Vector{Operand})
    for (k, v) in enumerate(vals)
        _is_useful_output(u, idx, k) && !_is_undef(v) && _mark!(u, v)
    end
    return nothing
end

function _visit_loop!(
        u::_Usefulness, idx::Int, op::Union{ForOp,WhileOp,LoopOp}, regions::Bool)
    loop = u.work.index.loops[idx]
    if op isa ForOp
        for (k, c) in enumerate(loop)
            a = body_arg(c)
            _is_useful_output(u, idx, k) && _known(u.acts, Operand(a)) != ACT_CONST &&
                _mark_variable!(u, a.id)
        end
    else
        foreach(vals -> _mark_outputs!(u, idx, vals), _exit_values(op, loop))
    end
    if op isa WhileOp
        vals = _operands((terminator(op.before)::ConditionOp).args)
        for k in 1:min(length(vals), length(op.after.args))
            after_arg(loop[k]).id in u.variables && _mark!(u, vals[k])
        end
    end
    for t in loop.terminators
        _continues(op, t) || continue
        for k in 1:min(length(loop), length(t.values))
            body_arg(loop[k]).id in u.variables &&
                _mark!(u, Operand(term_value(loop[k], t)))
        end
    end
    if regions
        _visit!(u, op isa WhileOp ? op.after : op.body)
        op isa WhileOp && _visit!(u, op.before)
    end
    for c in loop
        body_arg(c).id in u.variables && _mark!(u, Operand(init_value(c)))
    end
    return nothing
end

function _mark_operands!(u::_Usefulness, inst::Instruction)
    idx, stmt = inst.ssa_idx, _statement(inst)
    callee, args = extract_call_target(stmt)
    is_mut, _, targets, sources = _mutation(callee, args, idx, u.acts.mutated_args)
    # What is written in useful memory, or an opaque closure called with active arguments (it may write a global)
    if is_mut && any(t -> _is_useful_target(u, t), targets)
        _mark_ssa!(u, idx)
        _mark!(u, vcat(targets, sources))
    elseif callee.f isa _OpaqueFunction && !isempty(args) &&
           _carries_opaque_record(_orig_type(
               args[1], u.acts.arg_types, u.work.index.types)) &&
           _is_derivative_code(TypeRef(typeof(callee.f))) &&
           any(a -> _known_or_memory(u.acts, a) != ACT_CONST, @view args[2:end])
        # A generated pass can write a dependency even when its only output
        # is an inactive tape. Keep both its arguments and its reverse pass.
        push!(u.record_calls, idx)
        _mark_ssa!(u, idx)
        _mark!(u, args)
    elseif callee.f === augmented_rule && length(args) == 4 &&
           _resolve_fn_obj(_raw(args[2])).f === _run_opaque
        # The opaque record carries dependencies through its tape, even when the
        # caller discards the primal result. Its type alone cannot expose them.
        _mark_ssa!(u, idx)
        _mark!(u, args)
    elseif callee.f === _run_opaque && length(args) >= 2 &&
           any(a -> _known_or_memory(u.acts, a) != ACT_CONST, @view args[2:end])
        _mark_ssa!(u, idx)
        _mark!(u, args)
    end
    idx in u.ssas || return nothing
    if stmt isa PiNode
        _mark!(u, Operand(stmt.val))
    elseif stmt isa Operand
        _is_ref(stmt) && _mark!(u, stmt)
    elseif callee.f !== nothing
        if _among(callee.f, (Core.getfield, Base.getfield)) && length(args) >= 2
            _mark_field!(u, args[1], Operand(_unwrap_quote(_raw(args[2]))))
        else
            _mark!(u, args)
        end
    elseif stmt isa Expr
        is_new = stmt.head === :new || stmt.head === :splatnew
        _mark!(u, _operands(stmt.args[(is_new ? 2 : 1):end]))
    end
    return nothing
end
function _is_useful_target(u::_Usefulness, target::Operand)::Bool
    for r in _known(u.acts.roots, target)
        r in u.memory && return true
    end
    return _raw(target) isa SSAValue && _id(target) in u.ssas ||
           _raw(target) isa BlockArgument && _id(target) in u.variables
end
# Only one result of a branch or of a loop
function _mark_field!(u::_Usefulness, obj::Operand, fld::Operand)
    _raw(obj) isa SSAValue && _raw(fld) isa Int && _known(u.acts, obj) != ACT_CONST ||
        return _mark!(u, obj)
    _mark_ssa!(u, _id(obj))
    fields = get!(Set{Int}, u.fields, _id(obj))
    if !(_int(fld) in fields)
        push!(fields, _int(fld))
        _needed!(u.work, _ssa_key(_id(obj)))
    end
    return nothing
end

# A value that gives access to useful memory keeps its activity
function _downgrade_unuseful!(u::_Usefulness)
    p = u.acts
    reaches(roots, act) = _has_shadow(act) && any(r -> r in u.memory, roots)
    for (id, act) in p.ssas
        act == ACT_CONST || id in u.ssas ||
            reaches(_known(p.roots, Operand(SSAValue(id))), act) ||
            (p.ssas[id] = ACT_CONST)
    end
    for (id, act) in p.variables
        act == ACT_CONST || id in u.variables ||
            reaches(get(p.roots.variables, id, IRKey[_barg_key(id)]), act) ||
            (p.variables[id] = ACT_CONST)
    end
    return nothing
end
