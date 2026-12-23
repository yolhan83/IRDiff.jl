#=============================================================================
 Which shadows the tasks of a `Threads.@threads` loop may share in the reverse pass

 The reverse of a read adds to the shadow of the element read, and two tasks may read the same one. The reverse of a
 write only touches the element written, which belongs to one task: otherwise the program itself has a data race. So a
 captured array is, for the reverse pass,

   - `:shared`, when each element that has a derivative to receive belongs to one task. Either the task also writes the
     element that it reads, as in `y[i] = 2y[i]`; or the index read contains the index that the task writes in another
     array, as in `y[i] = f(x[i], A[i, j])`: no other task writes `y[i]`, so none has this `i`;
   - `:private`, when it is only read: each task adds to a copy, and the copies are summed after the loop;
   - `:unknown` otherwise. The tasks then run one after the other.

 Only the accesses to an array by its indices are followed, in the body and in the functions that it calls. Anything
 else (a view, a field, a rule) may keep the shadow on the tape, where a private copy would not replace it.
=============================================================================#

struct _EntryAccess
    array::Int                                  # position among the captured values
    index::Union{Nothing,Vector{Operand}}       # `nothing`: known in the function called only
    write::Bool
    proves::Bool                                # executed each time that the statement at `place` is
    place::Vector{Tuple{Block,Int}}             # the statement in each of the blocks that contain it
end

struct _LoopAccesses
    config::IRDiffConfig
    world::UInt
    accesses::Vector{_EntryAccess}
    unknown::Set{Int}
end

function _is_bits_array(T::TypeRef)::Bool
    return T.type isa DataType && T.type <: Array && isbitstype(_params(T.type)[1])
end
const _NumberArray = Array{<:Union{Base.IEEEFloat,Complex{<:Base.IEEEFloat}}}

# The values of the function called, as seen from the body of the loop. `place` is that of the call in the body.
struct _CalledFrame
    arrays::Dict{IRKey,Int}
    values::Union{Nothing,Vector{Operand}}      # the arguments, `nothing` when the body of the loop does not have them
    place::Union{Nothing,Vector{Tuple{Block,Int}}}
end

function _array_entry(call::CallParts, types::TypeList)::Union{Nothing,Vector{Operand}}
    write = call.fn.f === Base.setindex!
    write || call.fn.f === Base.getindex || return nothing
    first_index = write ? 3 : 2
    length(call.args) >= first_index || return nothing
    A = types[1]
    A.type isa DataType && A.type <: Array || return nothing
    all(k -> types[k].type === Int, first_index:length(types)) || return nothing
    n = length(types) - first_index + 1
    n == 1 || n == _params(A.type)[2]::Int || return nothing
    return call.args[first_index:end]
end

function _follow_arrays!(c::_LoopAccesses, sci::StructuredIRCode, frame::_CalledFrame,
        depth::Int)
    arg_types = _map_types(widen_type, sci.argtypes)
    ssa_types = _collect_ssa_types(sci)
    uses = Dict{IRKey,Int}(key => 0 for key in keys(frame.arrays))
    _follow_block!(
        c, sci.entry, frame, uses, Tuple{Block,Int}[], arg_types, ssa_types, depth)
    # Stored, returned, carried by a loop...
    for (key, array) in frame.arrays
        _count_uses(sci.entry, key) == uses[key] || push!(c.unknown, array)
    end
    return nothing
end
function _follow_block!(
        c::_LoopAccesses, block::Block, frame::_CalledFrame, uses::Dict{IRKey,Int},
        outer::Vector{Tuple{Block,Int}}, arg_types::TypeList, ssa_types, depth::Int)
    for (k, inst) in enumerate(instructions(block))
        place = push!(copy(outer), (block, k))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for region in _child_blocks(stmt)
                _follow_block!(c, region, frame, uses, place, arg_types, ssa_types, depth)
            end
        elseif stmt isa Expr
            _follow_call!(c, stmt, frame, uses, place, arg_types, ssa_types, depth)
        end
    end
    return nothing
end

function _follow_call!(
        c::_LoopAccesses, stmt::Expr, frame::_CalledFrame, uses::Dict{IRKey,Int},
        place::Vector{Tuple{Block,Int}}, arg_types::TypeList, ssa_types, depth::Int)
    stmt.head === :call || stmt.head === :invoke || return nothing
    call = _extract_call(stmt)
    tracked = Tuple{Int,Int}[]                  # position in the call, captured array
    for (k, a) in enumerate(call.args)
        key = _ir_key(a)
        array = key === nothing ? 0 : get(frame.arrays, key, 0)
        array == 0 || push!(tracked, (k, array))
    end
    isempty(tracked) && return nothing
    types = _map_types(a -> widen_type(_orig_type(a, arg_types, ssa_types).type), call.args)
    known = _known_uses!(c, call, stmt, frame, tracked, place, types, depth)
    for (k, _) in tracked
        known && (uses[_ir_key(call.args[k])::IRKey] += 1)
    end
    return nothing
end
# Whether nothing but entries of the arrays is used by this call
function _known_uses!(c::_LoopAccesses, call::CallParts, stmt::Expr, frame::_CalledFrame,
        tracked::Vector{Tuple{Int,Int}}, place::Vector{Tuple{Block,Int}}, types::TypeList,
        depth::Int)::Bool
    is_inactive_call(stmt) && return true
    f, args = call.fn, call.args
    f.f === Core.getfield && length(args) >= 2 &&
        return _symbol_name(_raw(args[2])) === :size
    index = _array_entry(call, types)
    if index !== nothing
        length(tracked) == 1 && tracked[1][1] == 1 || return false
        push!(c.accesses,
            _EntryAccess(tracked[1][2], _seen_from_body(frame, index),
                f.f === Base.setindex!, frame.place === nothing || _always_reached(place),
                frame.place === nothing ? place : frame.place))
        return true
    end
    if _reads_only(call, types)
        for (_, array) in tracked
            push!(c.accesses, _EntryAccess(array, nothing, false, false, place))
        end
        return true
    end
    (f.f === nothing || f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction) &&
        return false
    return _follow_function!(c, call, frame, tracked, place, types, depth)
end
# `x[a:b]`, `sum(x)` and `sum(abs2, x)`: the reverse adds to the shadow that it receives, and the tape holds no other
function _reads_only(call::CallParts, types::TypeList)::Bool
    f, args = call.fn, call.args
    f.f === Base.getindex && return types[1].type <: Array
    f.f === sum || return false
    length(args) == 1 && return types[1].type <: Array
    return length(args) == 2 && types[2].type <: Array &&
           _resolve_fn_obj(_raw(args[1])).f === abs2
end
# In a function called: whether each call executes the statement
function _always_reached(place::Vector{Tuple{Block,Int}})::Bool
    length(place) == 1 || return false
    block, at = place[1]
    for (i, inst) in enumerate(instructions(block))
        stmt = _statement(inst)
        i < at && stmt isa ControlFlowOp && _may_leave(stmt) && return false
    end
    return true
end
function _seen_from_body(frame::_CalledFrame, index::Vector{Operand})
    frame.place === nothing && return index
    values = frame.values
    values === nothing && return nothing
    all(i -> _raw(i) isa Argument, index) || return nothing
    return Operand[values[_id(i)] for i in index]
end

function _follow_function!(c::_LoopAccesses, call::CallParts, frame::_CalledFrame,
        tracked::Vector{Tuple{Int,Int}}, place::Vector{Tuple{Block,Int}}, types::TypeList,
        depth::Int)::Bool
    depth < 8 || return false                   # recursion
    f = call.fn
    argtypes = TypeRef(_tuple_type(types))
    tt = TypeRef(Tuple{Core.Typeof(f.f),_raw_types(types)...})
    Base.isdispatchtuple(tt.type) || return false
    _safe_resolve_call_rule(f, argtypes, c.config) === :recurse || return false
    _, sci, _ = _capture_reverse(tt, c.config, c.world, f, argtypes)
    length(sci.argtypes) == length(types) + 1 || return false
    rewrite_calls!(sci, _map_types(widen_type, sci.argtypes),
        TypeRef(c.config.numbers.type), c.config.verify_ir)
    arrays = Dict{IRKey,Int}(_arg_key(k + 1) => array for (k, array) in tracked)
    in_body = frame.place === nothing
    values = in_body ? Operand[Operand(nothing); call.args] : nothing
    _follow_arrays!(c, sci,
        _CalledFrame(arrays, values, in_body ? place : frame.place), depth + 1)
    return true
end

#=
 The proof
=#

# Whether the block that contains `op` may end before the statements that follow `op`
function _may_leave(@nospecialize(op::ControlFlowOp))::Bool
    op isa TryOp && return true
    for block in _child_blocks(op)
        t = terminator(block)
        t isa ReturnNode && return true
        op isa IfOp && !(t isa YieldOp) && return true
        for inst in instructions(block)
            stmt = _statement(inst)
            # `break` and `continue` only leave the loop that contains them
            stmt isa ControlFlowOp &&
                (op isa IfOp ? _may_leave(stmt) : _may_return(stmt)) &&
                return true
        end
    end
    return false
end
function _may_return(@nospecialize(op::ControlFlowOp))::Bool
    op isa TryOp && return true
    for block in _child_blocks(op)
        terminator(block) isa ReturnNode && return true
        for inst in instructions(block)
            stmt = _statement(inst)
            stmt isa ControlFlowOp && _may_return(stmt) && return true
        end
    end
    return false
end
# Whether the task that executes `read` always executes `write` too, with the same values
function _always_with(write::_EntryAccess, read::_EntryAccess)::Bool
    block, at = write.place[end]
    for (b, k) in read.place
        b === block || continue
        at <= k && return true
        for (i, inst) in enumerate(instructions(block))
            stmt = _statement(inst)
            k <= i < at && stmt isa ControlFlowOp && _may_leave(stmt) && return false
        end
        return true
    end
    return false
end

# The positions of the index `written` in the index `read`
function _positions(written::Vector{Operand}, read::Vector{Operand})::Vector{Int}
    out = Int[]
    for w in written
        k = findfirst(r -> _same(w, r), read)
        k === nothing && return Int[]
        push!(out, k)
    end
    return out
end
function _same_index(a::Vector{Operand}, b::Vector{Operand})
    length(a) == length(b) &&
        all(k -> _same(a[k], b[k]), eachindex(a))
end

function _is_owned(
        array::Int, writes::Vector{_EntryAccess}, reads::Vector{_EntryAccess})::Bool
    others = _EntryAccess[]
    for r in reads
        index = r.index
        index === nothing && return false
        any(writes) do w
            w.array == array && _same_index(w.index::Vector{Operand}, index) &&
                _always_with(w, r)
        end || push!(others, r)
    end
    isempty(others) && return true
    # All the tasks must find their index in the same way, in the same array
    n = length(others[1].index::Vector{Operand})
    all(r -> length(r.index::Vector{Operand}) == n, others) || return false
    for witness in writes
        positions = _positions(
            witness.index::Vector{Operand}, others[1].index::Vector{Operand})
        isempty(positions) && continue
        all(others) do r
            any(writes) do w
                w.array == witness.array && _always_with(w, r) &&
                    _positions(w.index::Vector{Operand}, r.index::Vector{Operand}) ==
                    positions
            end
        end && return true
    end
    return false
end

# Not a literal index, nor a captured one: all the tasks may write the same flag, as `found[1] = true`
function _differs_by_task(i::Operand)
    _raw(i) isa SSAValue || _raw(i) isa BlockArgument ||
        _raw(i) === Argument(3)
end

# How the tasks may use the shadow of each captured value, or `nothing` when they must run one after the other
function _shared_shadows(sci::StructuredIRCode, activities::Vector{ActivityKind},
        overwrites::Bool, config::IRDiffConfig, world::UInt)::Union{Nothing,Vector{Symbol}}
    first_captured = 4                          # after `_loop_task`, the body and `tid`
    n = length(sci.argtypes) - first_captured + 1
    types = _map_types(k -> widen_type(sci.argtypes[k + first_captured - 1]), 1:n)
    active = Bool[activities[k + first_captured - 1] in (ACT_DUPLICATED, ACT_MIXED)
                  for k in 1:n]
    all(k -> !active[k] || types[k].type <: _NumberArray, 1:n) || return nothing
    c = _LoopAccesses(config, world, _EntryAccess[], Set{Int}())
    arrays = Dict{IRKey,Int}(_arg_key(k + first_captured - 1) => k
    for k in 1:n if types[k].type isa DataType && types[k].type <: Array)
    _follow_arrays!(c, sci, _CalledFrame(arrays, nothing, nothing), 0)
    writes = filter(c.accesses) do a
        index = a.index
        a.write && a.proves && index !== nothing && any(_differs_by_task, index)
    end
    kinds = Symbol[]
    for k in 1:n
        if !active[k]
            # The reverse pass may put back the whole object, with what the other tasks have written
            overwrites && !isbitstype(types[k].type) &&
                (k in c.unknown || !_is_bits_array(types[k])) && return nothing
            push!(kinds, :none)
            continue
        end
        k in c.unknown && return nothing
        reads = filter(a -> a.array == k && !a.write, c.accesses)
        if _is_owned(k, writes, reads)
            push!(kinds, :shared)
        elseif any(a -> a.array == k && a.write, c.accesses)
            return nothing
        else
            push!(kinds, :private)
        end
    end
    return kinds
end
