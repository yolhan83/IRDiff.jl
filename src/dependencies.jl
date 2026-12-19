# A snapshot of the rewritten IR. UseRef identifies an operand slot but not its
# owning transfer. Associate each operand with its instruction, and each exit
# operand with the region that consumes it (not necessarily its parent IfOp).
const _Consumers = Dict{IRKey,Vector{Int}}
struct _AnalysisIndex
    defs::IRStructurizer.DefIndex
    types::TypeMap
    users::_Consumers
    owners::Dict{Int,Int}
end

function _depend!(users::_Consumers, v::Operand, id::Int)
    _raw(v) isa PiNode && return _depend!(users, _pi_val(v), id)
    key = _ir_key(v)
    key === nothing && return nothing
    ids = get!(Vector{Int}, users, key)
    (isempty(ids) || last(ids) != id) && push!(ids, id)
    return nothing
end

function _analysis_index(sci::StructuredIRCode)
    index = _AnalysisIndex(
        IRStructurizer.defs(sci), TypeMap(), _Consumers(), Dict{Int,Int}())
    IRStructurizer.walk(sci) do inst, _
        id, stmt = inst.ssa_idx, _statement(inst)
        index.types[id] = _result_type(inst).type
        if stmt isa Expr
            for v in _operands(stmt.args)
                _depend!(index.users, v, id)
            end
        elseif stmt isa PiNode || stmt isa Operand
            _depend!(index.users, stmt isa PiNode ? Operand(stmt.val) : stmt, id)
        elseif stmt isa IfOp
            _depend!(index.users, Operand(stmt.condition), id)
            for region in _child_blocks(stmt)
                t = terminator(region)
                t isa YieldOp || continue
                for v in _operands(t.values)
                    _depend!(index.users, v, id)
                end
            end
        elseif stmt isa Union{ForOp,WhileOp,LoopOp}
            cs = carries(stmt)
            for c in cs
                _depend!(index.users, Operand(init_value(c)), id)
                index.owners[body_arg(c).id] = id
                # The final carry itself is a ForOp output.
                stmt isa ForOp && _depend!(index.users, Operand(body_arg(c)), id)
            end
            if stmt isa WhileOp
                for a in stmt.after.args
                    index.owners[a.id] = id
                end
            elseif stmt isa ForOp
                index.owners[stmt.iv_arg.id] = id
            end
            for t in cs.terminators
                t isa Union{ConditionOp,ContinueOp,BreakOp,YieldOp} || continue
                for v in _operands(operands(t))
                    _depend!(index.users, v, id)
                end
            end
        end
    end
    return index
end

# The first sweep follows structured program order. Only instructions already
# visited can be stale. Removing an id on enqueue coalesces repeated changes.
struct _AnalysisWork
    index::_AnalysisIndex
    readers::_Consumers
    writers::_Consumers
    whole::Set{Int}
    ready::Set{Int}
    pending::Vector{Int}
end
function _AnalysisWork(index::_AnalysisIndex)
    _AnalysisWork(index, _Consumers(), _Consumers(), Set{Int}(), Set{Int}(), Int[])
end

function _enqueue!(w::_AnalysisWork, id::Int)
    if id in w.ready
        delete!(w.ready, id)
        push!(w.pending, id)
    end
    return nothing
end
function _notify!(w::_AnalysisWork, users::_Consumers, k::IRKey)
    ids = get(users, k, nothing)
    ids === nothing && return nothing
    for id in ids
        _enqueue!(w, id)
    end
    return nothing
end
function _needed!(w::_AnalysisWork, k::IRKey)
    if _is_ssa_key(k)
        _enqueue!(w, k.id)
    elseif _is_barg_key(k)
        _enqueue!(w, get(w.index.owners, k.id, 0))
    end
    _notify!(w, w.writers, k)
    return nothing
end

function _solve!(transfer::F, w::_AnalysisWork, entry::Block, args...) where {F}
    transfer(w, entry, args...)
    while !isempty(w.pending)
        id = pop!(w.pending)
        inst = IRStructurizer.def(w.index.defs, SSAValue(id))::Instruction
        transfer(w, inst, args...)
    end
    empty!(w.ready)
    return nothing
end

# Alias sets are stable by the time activity starts. A store can activate
# earlier reads through any alias. Conversely a useful root needs its writers.
function _memory_dependencies!(
        w::_AnalysisWork, sci::StructuredIRCode, ssa_roots, ba_roots, mutated_args)
    IRStructurizer.walk(sci) do inst, _
        id = inst.ssa_idx
        stmt = _statement(inst)
        stmt isa Expr || return
        callee, args = extract_call_target(stmt)
        callee.f === nothing && !haskey(mutated_args, id) && return
        mut, _, targets, _ = _mutation(callee, args, id, mutated_args)
        mut || return
        for target in targets
            _depend!(w.writers, target, id)
            for r in _get_roots(target, ssa_roots, ba_roots)
                ids = get!(Vector{Int}, w.writers, r)
                (isempty(ids) || last(ids) != id) && push!(ids, id)
                get!(Vector{Int}, w.readers, r)
            end
        end
    end
    isempty(w.readers) && return nothing
    for (key, ids) in w.index.users
        roots = _is_ssa_key(key) ? get(ssa_roots, key.id, nothing) :
                _is_barg_key(key) ? get(ba_roots, key.id, nothing) : nothing
        for r in (roots === nothing ? (key,) : roots)
            readers = get(w.readers, r, nothing)
            readers === nothing || append!(readers, ids)
        end
    end
    return nothing
end
