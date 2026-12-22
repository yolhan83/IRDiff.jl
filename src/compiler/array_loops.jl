# `for v in x` over an array carries the element, the next index and the test of the end from one iteration to the next,
# and the reverse pass records all of them. Such a loop becomes the counted loop `for i in 1:length(x)` that reads
# `x[i]` first: only the shape of the code counts, and any doubt leaves the loop as it is.

# The statement that computes `v` when it is in `block`
function _loop_stmt(block::Block, v::Operand)::Statement
    _raw(v) isa SSAValue && haskey(block.body, _id(v)) || return Operand(nothing)
    return _statement(block.body[_id(v)].stmt)
end
# The arguments of the call of `f` that computes `v`
function _loop_args(
        block::Block, v::Operand, f::FuncRef, n::Int)::Union{Nothing,Vector{Operand}}
    (; fn, args) = _extract_call(_loop_stmt(block, v))
    return fn.f === f.f && length(args) == n ? args : nothing
end
_same(a::Operand, b::Operand)::Bool = _raw(a) === _raw(b)
# `getfield(%idx, k)` gives `(idx, k)`
function _field_of(@nospecialize(st::Statement))::Union{Nothing,Tuple{Int,Int}}
    (; fn, args) = _extract_call(st)
    fn.f === Core.getfield && length(args) == 2 || return nothing
    _raw(args[1]) isa SSAValue && _int(args[2]) > 0 || return nothing
    return (_id(args[1]), _int(args[2]))
end
# Types of the arguments of a call whose method is known
function _invoke_types(call::CallParts)::TypeList
    mi = call.mi
    mi isa Core.MethodInstance && return _params_from(mi.specTypes, 2)
    mi isa Core.CodeInstance && mi.def isa Core.MethodInstance || return TypeList()
    return _params_from((mi.def::Core.MethodInstance).specTypes, 2)
end
# Whether the call reads, or writes when `write`, an entry of an `Array`
function _is_entry_call(@nospecialize(st::Statement), write::Bool)::Bool
    call = _extract_call(st)
    call.fn.f === (write ? Base.setindex! : Base.getindex) && call.is_invoke || return false
    types = _invoke_types(call)
    length(types) == length(call.args) >= 2 || return false
    A = types[1]
    A.type isa DataType && A.type <: Array || return false
    write || return length(types) == 2 && types[2].type === Int
    # The conversion of a number runs no other code
    E, T = TypeRef(_params(A.type)[1]), types[2]
    return E.type isa DataType && isbitstype(E.type) && T.type isa DataType &&
           isbitstype(T.type)
end

function _count_uses(block::Block, key::IRKey)::Int
    return _count_uses!(block, key, Operand(nothing), false)
end
# Number of times that `block` uses the value `key`, replaced by `new` when `replace`
function _count_uses!(block::Block, key::IRKey, new::Operand, replace::Bool)::Int
    replace = replace && _ir_key(new) !== key
    n = Ref(0)
    # In 0.8.1 walk_uses! exposes the immutable ConditionOp.condition as a
    # mutable field. Rebuild that terminator first, keeping its argument slots.
    if replace
        for b in IRStructurizer.eachblock(block)
            t = terminator(b)
            if t isa ConditionOp && _ir_key(Operand(t.condition)) === key
                b.terminator = ConditionOp(_raw(new), t.args)
                n[] += 1
            end
        end
    end
    IRStructurizer.walk_uses!(block) do use
        if _ir_key(Operand(use[])) === key
            n[] += 1
            replace && (use[] = _raw(new))
        end
        return nothing
    end
    return n[]
end

# IRStructurizer adds reads of fields without their flags
function _has_no_effect(@nospecialize(st::Statement), flag::UInt32)::Bool
    st isa PiNode && return true
    st isa Operand && return _raw(st) isa Union{Nothing,IRRef,GlobalRef,QuoteNode,Number}
    st isa Expr || return false
    return (flag & CC.IR_FLAG_EFFECT_FREE) != 0 || st.head === :boundscheck ||
           _extract_call(st).fn.f === Core.getfield
end
# Whether running `block` cannot change the size of an array. Writing an entry does not.
function _keeps_sizes(block::Block)::Bool
    for j in eachindex(block.body.stmts)
        st = _statement(block.body.stmts[j])
        if st isa ControlFlowOp
            for b in _child_blocks(st)
                _keeps_sizes(b) || return false
            end
        elseif !_has_no_effect(st, block.body.flags[j]) && !_is_entry_call(st, true)
            return false
        end
    end
    return true
end
function _have_no_effect(block::Block, from::Int, to::Int)::Bool
    for j in from:to
        _has_no_effect(_statement(block.body.stmts[j]), block.body.flags[j]) ||
            return false
    end
    return true
end

# Whether `block` computes the number `v` of entries of the array `A`, with the statements added to `ids`
function _is_array_length!(ids::Vector{Int}, block::Block, v::Operand, A::Operand)::Bool
    _raw(v) isa Int && return true
    factors = _loop_args(block, v, FuncRef(Base.mul_int), 2)
    if factors !== nothing
        for a in factors
            _is_array_length!(ids, block, a, A) || return false
        end
    else
        dim = _loop_args(block, v, FuncRef(Core.getfield), 2)
        (dim === nothing || _int(dim[2]) == 0) && return false
        size_args = _loop_args(block, dim[1], FuncRef(Core.getfield), 2)
        size_args === nothing && return false
        (_same(size_args[1], A) && _raw(size_args[2]) isa QuoteNode) || return false
        _quote_value(size_args[2]) === :size || return false
        _id(dim[1]) in ids || push!(ids, _id(dim[1]))
    end
    _id(v) in ids || push!(ids, _id(v))
    return true
end
# The length `n` when `cond` is the test `i - 1 < n` without sign
function _tested_length!(
        ids::Vector{Int}, block::Block, cond::Operand, i::Operand)::Union{Nothing,Operand}
    lt = _loop_args(block, cond, FuncRef(Base.ult_int), 2)
    lt === nothing && return nothing
    a = _loop_args(block, lt[1], FuncRef(Base.bitcast), 2)
    b = _loop_args(block, lt[2], FuncRef(Base.bitcast), 2)
    (a === nothing || b === nothing) && return nothing
    before = _loop_args(block, a[2], FuncRef(Base.sub_int), 2)
    before === nothing && return nothing
    (_same(before[1], i) && _int(before[2]) == 1) || return nothing
    push!(ids, _id(cond), _id(lt[1]), _id(lt[2]), _id(a[2]))
    return b[2]
end

# An `if` that gives the entry `index` of an array, the next index and a flag, or only the flag when no entry is left
struct _NextEntry
    array::Operand
    index::Operand
    entry::Int                 # positions in what the `if` gives
    next::Int
    flag::Int
    done::Bool                 # value of the flag when no entry is left
    read::Int                  # statement that reads the entry
end
function _next_entry(op::IfOp)::Union{Nothing,_NextEntry}
    a, b = op.then_region, op.else_region
    ta, tb = terminator(a), terminator(b)
    (ta isa YieldOp && tb isa YieldOp && isempty(b.body.stmts)) || return nothing
    found, left = _operands(ta.values), _operands(tb.values)
    length(found) == length(left) == 3 || return nothing
    entry = next = flag = read = 0
    done = false
    for k in 1:3
        if _raw(found[k]) === false && _raw(left[k]) === true
            flag, done = k, true
        elseif _raw(found[k]) === true && _raw(left[k]) === false
            flag, done = k, false
        elseif !_is_undef(left[k])
            return nothing
        elseif _is_entry_call(_loop_stmt(a, found[k]), false)
            entry, read = k, _id(found[k])
        else
            next = k
        end
    end
    (entry == 0 || next == 0 || flag == 0) && return nothing
    array, index = _extract_call(_loop_stmt(a, found[entry])).args
    step = _loop_args(a, found[next], FuncRef(Base.add_int), 2)
    if step === nothing
        _int(index) > 0 && _int(found[next]) == _int(index) + 1 || return nothing
    else
        _same(step[1], index) && _int(step[2]) == 1 || return nothing
    end
    length(a.body.stmts) == (step === nothing ? 1 : 2) || return nothing
    return _NextEntry(array, index, entry, next, flag, done, read)
end

# Whether the loop `%idx` of `block` starts with the entry `v` of `A` read at the index 1 and the next index `i`, and
# nothing has written in memory since
function _starts_at_first(
        block::Block, idx::Int, v::Operand, i::Operand, A::Operand)::Bool
    b, stop = block, idx
    while true
        last_j = b.body.pos_by_idx[stop] - 1
        fv, fi = _field_of(_loop_stmt(b, v)), _field_of(_loop_stmt(b, i))
        if fv !== nothing && fi !== nothing
            fv[1] == fi[1] || return false
            st = _loop_stmt(b, Operand(SSAValue(fv[1])))
            st isa IfOp || return false
            e = _next_entry(st)
            e === nothing && return false
            (_same(e.array, A) && _int(e.index) == 1 && e.entry == fv[2] &&
             e.next == fi[2]) ||
                return false
            return _have_no_effect(b, b.body.pos_by_idx[fv[1]] + 1, last_j)
        end
        _have_no_effect(b, 1, last_j) || return false
        # The `if` that holds `b`: in a loop, the entry would be read once for all the iterations
        b.parent isa Block || return false
        p = b.parent::Block
        stop = 0
        for j in eachindex(p.body.stmts)
            st = _statement(p.body.stmts[j])
            st isa IfOp && (st.then_region === b || st.else_region === b) &&
                (stop = p.body.ssa_idxes[j])
        end
        stop == 0 && return false
        b = p
    end
end

function _add_statement!(to::IRStructurizer.SSAMap, idx::Int,
        @nospecialize(st::Statement), T::TypeRef, flag::UInt32)
    push!(to.ssa_idxes, idx)
    push!(to.stmts, _raw_statement(st))
    push!(to.types, T.type)
    push!(to.flags, flag)
    to.pos_by_idx[idx] = length(to.ssa_idxes)
    return nothing
end
# Copy of the statement `j` of `from` at the end of `to`
function _copy_statement!(to::IRStructurizer.SSAMap, from::IRStructurizer.SSAMap, j::Int)
    _add_statement!(to, from.ssa_idxes[j], _statement(from.stmts[j]),
        TypeRef(from.types[j]), from.flags[j])
    return nothing
end

# A loop over the entries of an array, recognised in the original code
struct _ArrayLoop
    loop::LoopOp
    inner::IfOp                     # reads the next entry
    next::_NextEntry
    pos_v::Int                      # carried variables: the entry, and the next index
    pos_i::Int
    length::Operand
    replaced::Vector{Int}           # statements of the body that the counted loop does not need
    length_ids::Vector{Int}         # those that compute the length
    next_vals::Vector{Operand}      # values given to the next iteration
end

function _count_array_loop!(sci::StructuredIRCode, block::Block, idx::Int, op::LoopOp)::Bool
    p = _match_array_loop(block, idx, op)
    p === nothing && return false
    iv = BlockArgument(sci.max_arg_idx + 1, Int)
    body = _counted_body(p, block, iv)
    body === nothing && return false
    sci.max_arg_idx += 1
    sci.max_ssa_idx += 1
    _replace_array_loop!(block, idx, p, body, iv, sci.max_ssa_idx)
    return true
end

function _other_variables(p::_ArrayLoop)
    filter(
        k -> k != p.pos_v && k != p.pos_i, 1:length(p.next_vals))
end

function _match_array_loop(block::Block, idx::Int, op::LoopOp)::Union{Nothing,_ArrayLoop}
    body = op.body
    m = body.body
    isempty(m.stmts) && return nothing
    # The body ends with: continue when an entry is left, break otherwise
    last_if = _statement(m.stmts[end])
    last_if isa IfOp || return nothing
    a, b = last_if.then_region, last_if.else_region
    (isempty(a.body.stmts) && isempty(b.body.stmts)) || return nothing
    ta, tb = terminator(a), terminator(b)
    stops_on = ta isa BreakOp    # value of the condition that ends the loop
    cont = stops_on ? tb : ta
    brk = stops_on ? ta : tb
    (cont isa ContinueOp && brk isa BreakOp) || return nothing
    next_vals, last_vals = _operands(cont.values), _operands(brk.values)
    ids = Int[m.ssa_idxes[end]]  # statements that go away
    flag = Operand(last_if.condition)
    negated = _loop_args(body, flag, FuncRef(Base.not_int), 1)
    if negated !== nothing
        push!(ids, _id(flag))
        flag = negated[1]
        stops_on = !stops_on
    end
    f = _field_of(_loop_stmt(body, flag))
    f === nothing && return nothing
    inner_idx = f[1]
    inner = _loop_stmt(body, Operand(SSAValue(inner_idx)))
    inner isa IfOp || return nothing
    e = _next_entry(inner)
    (e === nothing || e.flag != f[2] || e.done != stops_on) && return nothing
    push!(ids, inner_idx)

    pos_v, pos_i = _carried_positions!(ids, m, inner_idx, e, next_vals)
    (pos_v == 0 || pos_i == 0) && return nothing
    arg_i = Operand(body.args[pos_i])
    A = e.array
    _same(e.index, arg_i) || return nothing
    (_raw(A) isa Argument || _raw(A) isa SSAValue && !haskey(m, _id(A))) || return nothing
    len = _tested_length!(ids, body, Operand(inner.condition), arg_i)
    len === nothing && return nothing
    len_ids = Int[]
    _is_array_length!(len_ids, body, len, A) || return nothing
    append!(ids, len_ids)
    init = _operands(op.init_values)
    _starts_at_first(block, idx, init[pos_v], init[pos_i], A) || return nothing
    p = _ArrayLoop(op, inner, e, pos_v, pos_i, len, ids, len_ids, next_vals)
    return _results_unchanged(block, idx, p, last_vals) ? p : nothing
end

# Positions of the carried entry and of the carried index, 0 when the loop uses the output of `%inner_idx` otherwise
function _carried_positions!(ids::Vector{Int}, m::IRStructurizer.SSAMap, inner_idx::Int,
        e::_NextEntry, next_vals::Vector{Operand})::Tuple{Int,Int}
    pos_v = pos_i = 0
    for j in eachindex(m.stmts)
        fj = _field_of(_statement(m.stmts[j]))
        (fj === nothing || fj[1] != inner_idx) && continue
        push!(ids, m.ssa_idxes[j])
        for k in eachindex(next_vals)
            _ir_key(next_vals[k]) === _ssa_key(m.ssa_idxes[j]) || continue
            if fj[2] == e.entry && pos_v == 0
                pos_v = k
            elseif fj[2] == e.next && pos_i == 0
                pos_i = k
            else
                return (0, 0)
            end
        end
    end
    return (pos_v, pos_i)
end

# The counted loop gives the values of the next iteration, not those of the last one: where they differ, nothing may
# use them
function _results_unchanged(
        block::Block, idx::Int, p::_ArrayLoop, last_vals::Vector{Operand})::Bool
    n_fields = 0
    m = block.body
    for j in eachindex(m.stmts)
        fj = _field_of(_statement(m.stmts[j]))
        (fj === nothing || fj[1] != idx) && continue
        n_fields += 1
        k = fj[2]
        (k != p.pos_v && k != p.pos_i && _same(last_vals[k], p.next_vals[k])) ||
            _count_uses(block, _ssa_key(m.ssa_idxes[j])) == 0 || return false
    end
    return _count_uses(block, _ssa_key(idx)) == n_fields
end

# The read of the entry `iv`, then the rest of the body
function _counted_body(
        p::_ArrayLoop, block::Block, iv::BlockArgument)::Union{Nothing,Block}
    old, e, keep = p.loop.body, p.next, _other_variables(p)
    source = p.inner.then_region.body
    read_j = source.pos_by_idx[e.read]
    read = _statement(source.stmts[read_j])::Expr
    body = Block(BlockArgument[old.args[k] for k in keep], IRStructurizer.SSAMap(),
        ContinueOp(_raws(p.next_vals[keep])), block)
    _copy_statement!(body.body, source, read_j)
    body.body.stmts[1] = Expr(:invoke, read.args[1], read.args[2], _raw(e.array), iv)
    for j in eachindex(old.body.stmts)
        old.body.ssa_idxes[j] in p.replaced || _copy_statement!(body.body, old.body, j)
    end
    _count_uses(body, _barg_key(old.args[p.pos_i].id)) == 0 || return nothing
    for i in p.replaced
        _count_uses(body, _ssa_key(i)) == 0 || return nothing
    end
    _keeps_sizes(body) || return nothing
    _count_uses!(body, _barg_key(old.args[p.pos_v].id), Operand(SSAValue(e.read)), true)
    return body
end

# `upper` is a new statement: the bound of the loop
function _replace_array_loop!(block::Block, idx::Int, p::_ArrayLoop, body::Block,
        iv::BlockArgument, upper::Int)
    keep, old, inner = _other_variables(p), block.body, p.loop.body.body
    new_map = IRStructurizer.SSAMap()
    for j in eachindex(old.stmts)
        if old.ssa_idxes[j] == idx
            # The length is computed before the loop
            for l in eachindex(inner.stmts)
                inner.ssa_idxes[l] in p.length_ids && _copy_statement!(new_map, inner, l)
            end
            _add_statement!(new_map, upper, Expr(:call, Base.add_int, _raw(p.length), 1),
                TypeRef(Int), UInt32(0))
            types = _map_types(
                k -> widen_type(_barg_type(Operand(p.loop.body.args[k])).type), keep)
            loop = ForOp(1, SSAValue(upper), 1, iv, body,
                _raws(_operands(p.loop.init_values)[keep]))
            _add_statement!(
                new_map, idx, loop, TypeRef(Tuple{_raw_types(types)...}), old.flags[j])
            continue
        end
        fj = _field_of(_statement(old.stmts[j]))
        if fj === nothing || fj[1] != idx
            _copy_statement!(new_map, old, j)
        elseif fj[2] in keep
            _copy_statement!(new_map, old, j)
            new_map.stmts[end] = Expr(
                :call, Core.getfield, SSAValue(idx), count(<=(fj[2]), keep))
        end
    end
    block.body = new_map
    IRStructurizer.fix_parents!(block)
    return nothing
end

"""
    _count_array_loops!(sci) -> sci

Turn the loops over the entries of an array into counted loops (see the top of `array_loops.jl`).
"""
function _count_array_loops!(sci::StructuredIRCode, verify::Bool = true)::StructuredIRCode
    _count_array_loops!(sci, sci.entry) && verify && _verify_structured_ir(sci)
    return sci
end
function _count_array_loops!(sci::StructuredIRCode, block::Block)::Bool
    changed = false
    for idx in copy(block.body.ssa_idxes)
        haskey(block.body, idx) || continue # a field of a loop that has changed
        st = _statement(block.body[idx].stmt)
        st isa ControlFlowOp || continue
        for b in _child_blocks(st)
            _count_array_loops!(sci, b) && (changed = true)
        end
        st isa LoopOp && _count_array_loop!(sci, block, idx, st) && (changed = true)
    end
    return changed
end

# A counted inner loop may thread outer buffers through every iteration,
# unchanged. Their contents can change, but their identities cannot. When
# there are no loop results, capture the outer bindings directly.
function _capture_invariant_args!(sci::StructuredIRCode, verify::Bool)
    changed = Ref(false)
    IRStructurizer.walk(sci) do inst, block
        op = _statement(inst)
        op isa ForOp || return
        bound = _loop_args(block, Operand(op.upper), FuncRef(Base.add_int), 2)
        if bound !== nothing && all(a -> _raw(a) isa Int, bound)
            op.upper = _int(bound[1]) + _int(bound[2])
            changed[] = true
        end
        isempty(op.init_values) && return
        cs = carries(op)
        length(cs.terminators) == 1 || return
        term = only(cs.terminators)
        term isa ContinueOp && length(term.values) == length(cs) || return
        if _result_type(inst).type !== Tuple{}
            for c in cs
                arg, src = body_arg(c), Operand(init_value(c))
                arg.type === Int && _raw(src) isa BlockArgument &&
                    _barg_type(src).type === Int || continue
                _ir_key(Operand(term_value(c, term))) === _barg_key(arg.id) || continue
                _count_uses!(op.body, _barg_key(arg.id), src, true)
                changed[] = true
            end
            return
        end
        for c in cs
            arg, src = body_arg(c), Operand(init_value(c))
            _raw(src) isa BlockArgument && _barg_type(src).type === arg.type || return
            _ir_key(Operand(term_value(c, term))) === _barg_key(arg.id) || return
        end
        for c in cs
            _count_uses!(op.body, _barg_key(body_arg(c).id), Operand(init_value(c)), true)
        end
        filter!(_ -> false, cs)
        changed[] = true
    end
    changed[] && verify && _verify_structured_ir(sci)
    return nothing
end

# Work inside out. A direct operand of a well-scoped instruction outside
# the whole loop dominates the loop. Never speculate across an IfOp or
# between the two regions of a WhileOp. Moving in program order makes
# earlier hoisted definitions available to later members of a chain.
function _hoist_invariants!(sci::StructuredIRCode, verify::Bool, reverse::Bool)
    loops = Instruction[]
    IRStructurizer.walk(sci) do inst, _
        _statement(inst) isa Union{ForOp,WhileOp,LoopOp} && push!(loops, inst)
    end
    isempty(loops) && return 0
    unsafe = _maybe_undef_values(sci)
    moved = 0
    for target in Iterators.reverse(loops)
        op = _statement(target)::Union{ForOp,WhileOp,LoopOp}
        for block in blocks(op), inst in collect(instructions(block))
            _invariant_arithmetic(inst, reverse) || continue
            st = _statement(inst)::Expr
            ok = true
            for i in 2:length(st.args)
                v = Operand(st.args[i])
                _raw(v) isa Union{Int,UInt,Int32,UInt32,Float16,Float32,Float64} && continue
                if !(_raw(v) isa IRRef) || _ir_key(v) in unsafe ||
                   !IRStructurizer.is_defined_outside(_raw(v), op)
                    ok = false
                    break
                end
            end
            ok || continue
            IRStructurizer.move_before!(inst, target)
            moved += 1
        end
    end
    moved > 0 && verify && _verify_structured_ir(sci)
    return moved
end
