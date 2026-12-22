# Calls replaced in the original code before it is differentiated in forward mode, as `rewrite_calls!` does in reverse
# mode

function _is_fwd_rewritable_dict(
        f::FuncRef, types::TypeList, R::TypeRef)::Bool
    _is_dict_type(f) && return _is_inactive_key_dict(R)
    _is_iddict_iteration(f, types) && return true
    f in _DICT_CALLS || return false
    any(_is_dict, types) || return false
    return all(T -> !_is_dict(T) || _is_inactive_key_dict(T), types) &&
           (!_is_dict(R) || _is_inactive_key_dict(R))
end

function _rewrite_forward_calls!(
        sci::StructuredIRCode, arg_types::TypeList, verify::Bool = true)
    _rewrite_splats!(sci, arg_types)
    verify && _verify_structured_ir(sci)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    _rewrite_forward_block!(sci.entry, arg_types, ssa_types)
    verify && _verify_structured_ir(sci)
    return sci
end

function _rewrite_forward_block!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _rewrite_forward_block!(b, arg_types, ssa_types), stmt)
            continue
        end
        call = _extract_call(stmt)
        fn, callee, args = call.fn, call.callee, call.args
        _raw(callee) === nothing && continue
        if fn.f === nothing
            F = _orig_type(callee, arg_types, ssa_types)
            if Base.issingletontype(F.type)
                fn = FuncRef(F.type.instance)
            elseif Base.isType(F.type)
                fn = FuncRef(_params(F.type)[1])
            end
        end
        fn.f === nothing && continue
        types = _map_types(a -> widen_type(_orig_type(a, arg_types, ssa_types).type), args)
        new = _rewritten_forward_call(_CallSite(
            block, inst, fn, args, types, TypeRef(Number), arg_types, ssa_types))
        new === nothing || _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

const _FORWARD_REWRITTEN = (
    _mapslices_body, Base.sum, Base.Broadcast.materialize, Base.map,
    Base.mapreduce, Core.kwcall)

function _rewritten_forward_call(c::_CallSite)::Union{Nothing,Expr,Operand}
    fn, args, types = c.fn, c.args, c.types
    # Families of functions, with a condition of their own
    _is_fwd_rewritable_dict(fn, types, _result_type(c)) &&
        return _rewritten_dict_call(fn, args, types, _result_type(c))
    new = _rewritten_qr_call(fn, args, types)
    new === nothing || return new
    _is_sort_call(fn, types) && types[2].type === typeof(sort) &&
        return _call(_sort_loop, c)
    _is_precision_call(fn, types) &&
        return Expr(:call, _with_precision, _raw(args[end]), _raw(args[1]))
    return _with_function(_forward_rewritten, fn, _FORWARD_REWRITTEN, nothing, c)
end

_forward_rewritten(::typeof(_mapslices_body), c::_CallSite) = _rewritten(_mapslices_body, c)
function _forward_rewritten(::typeof(Base.sum), c::_CallSite)
    return _nargs(c) == 2 && _is_sum_over_arrays(c.types[1], c.types[2]) ?
           _call(_sum_loop, c) : nothing
end
# Differentiate the element constructor once for the whole batch.
function _forward_rewritten(::typeof(Base.Broadcast.materialize), c::_CallSite)
    return _nargs(c) == 1 && _is_array_broadcast(c.types[1]) &&
           _has_struct_elements(c.types[1], c.numbers) ? _call(_broadcast_loop, c) : nothing
end
# A loop calls the plan directly. The generic map rule looks it up per lane.
function _forward_rewritten(::typeof(Base.map), c::_CallSite)
    n = _nargs(c)
    n in (2, 3) || return nothing
    F, T = c.types[1], c.types[2]
    in_loop = _is_active_function(F) && all(_is_plain_array, c.types[2:n]) ||
              n == 2 && T.type <: Array && _is_struct_array(T, c.numbers) ||
              n == 2 && T.type <: StridedArray && _is_mapped_sum(F, T)
    return in_loop ? _call(_map_loop, c) : nothing
end
# The same sequential loops as the reverse pass (see the note above `_irc_mapreduce`), so both modes share the
# summation order.
_forward_rewritten(::typeof(Base.mapreduce), c::_CallSite) = _looped(Base.mapreduce, c)
function _forward_rewritten(::typeof(Core.kwcall), c::_CallSite)
    _looped_initial_mapreduce(
        c.args, c.types)
end
