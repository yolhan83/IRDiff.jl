#=============================================================================
 Propagation of a fact from the operands of the statements to their results, through branches and loops. `_MemoryRoots`
 and `_Activities` say what the fact is, by their methods of:
   _known(p, v)               the fact about the value `v`
   _unknown(p)                a new fact about a result, before anything is known
   _join_variable!(p, a, x)   the variable `a` of a loop may be a value of fact `x`
   _join_output!(p, idx, k, x) so may the result `k` of the branch or of the loop `idx`: whether that says something new
   _region_result!(p, idx, T) after its results have changed, the same for the statement itself
   _transfer!(p, inst)        any other statement
   _unreachable!(p, idx)      a statement that only leads to an error
=============================================================================#

abstract type _ForwardFact end

function _visit!(p::P, code::Union{Block,Instruction}) where {P<:_ForwardFact}
    w = p.work
    is_block = code isa Block
    for inst in (code isa Block ? instructions(code) : (code,))
        idx = inst.ssa_idx
        push!(w.ready, idx)
        if idx in w.index.dead
            _unreachable!(p, idx)
            continue
        end
        stmt = _statement(inst)
        # A single statement is visited again when one of its operands changes: its regions have their own visits
        changed = if stmt isa IfOp
            if is_block
                _visit!(p, stmt.then_region)
                _visit!(p, stmt.else_region)
            end
            _join_outputs!(
                p, idx, Vector{Operand}[_operands(y.values)
                                        for y in w.index.yields[idx]]) |
            _region_result!(p, idx, _result_type(inst))
        elseif stmt isa Union{ForOp,WhileOp,LoopOp}
            _visit_loop!(p, idx, stmt, is_block) |
            _region_result!(p, idx, _result_type(inst))
        else
            _transfer!(p, inst)
        end
        changed && _notify!(w, w.users, _ssa_key(idx))
    end
    return nothing
end

function _visit_loop!(p::P, idx::Int, op::Union{ForOp,WhileOp,LoopOp},
        regions::Bool)::Bool where {P<:_ForwardFact}
    loop = p.work.index.loops[idx]
    # The index holds no memory and has no derivative
    op isa ForOp && _join_variable!(p, op.iv_arg, _unknown(p))
    for c in loop
        _join_variable!(p, body_arg(c), _known(p, Operand(init_value(c))))
    end
    if op isa WhileOp
        regions && _visit!(p, op.before)
        cond = terminator(op.before)::ConditionOp
        for k in 1:min(length(loop), length(op.after.args), length(cond.args))
            _join_variable!(p, after_arg(loop[k]), _known(p, Operand(cond.args[k])))
        end
    end
    regions && _visit!(p, op isa WhileOp ? op.after : op.body)
    for t in loop.terminators
        _continues(op, t) || continue
        for k in 1:min(length(loop), length(t.values))
            _join_variable!(
                p, body_arg(loop[k]), _known(p, Operand(term_value(loop[k], t))))
        end
    end
    return _join_outputs!(p, idx, _exit_values(op, loop))
end

# Whether the terminator starts the next iteration
_continues(::Union{ForOp,LoopOp}, @nospecialize(t))::Bool = t isa ContinueOp
_continues(::WhileOp, @nospecialize(t))::Bool = t isa ContinueOp || t isa YieldOp

# The results of the loop, for each way to leave it
function _exit_values(::ForOp, loop::IRStructurizer.LoopCarries)
    return Vector{Operand}[Operand[Operand(body_arg(c)) for c in loop]]
end
function _exit_values(op::WhileOp, ::IRStructurizer.LoopCarries)
    return Vector{Operand}[_operands((terminator(op.before)::ConditionOp).args)]
end
# A differentiated loop can return more or fewer values than it carries.
function _exit_values(::LoopOp, loop::IRStructurizer.LoopCarries)
    return Vector{Operand}[_operands(t.values) for t in loop.terminators if t isa BreakOp]
end

function _join_outputs!(
        p::P, idx::Int, exits::Vector{Vector{Operand}})::Bool where {P<:_ForwardFact}
    outs = get!(() -> typeof(_unknown(p))[], p.outputs, idx)
    changed = false
    for vals in exits, (k, v) in enumerate(vals)
        while length(outs) < k
            push!(outs, _unknown(p))
        end
        _is_undef(v) || (changed |= _join_output!(p, idx, k, _known(p, v)))
    end
    return changed
end
