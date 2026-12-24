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
        sci::StructuredIRCode, arg_types::TypeList, config::IRDiffConfig)
    config.overlay === nothing || _take_memory!(sci, arg_types)
    verify = config.verify_ir
    _rewrite_splats!(sci, arg_types)
    verify && _verify_structured_ir(sci)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    _rewrite_forward_block!(sci.entry, arg_types, ssa_types, config)
    verify && _verify_structured_ir(sci)
    return sci
end

function _rewrite_forward_block!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap, config::IRDiffConfig)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(
                b -> _rewrite_forward_block!(b, arg_types, ssa_types, config), stmt)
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
        site = _CallSite(
            block, inst, fn, args, types, TypeRef(Number), config, arg_types, ssa_types)
        with_rules = _keep_gpu_rules!(site)
        new = _rewritten_forward_call(site)
        with_rules && new === nothing && (new = Expr(:call, fn.f, _raws(args)...))
        new === nothing || _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

const _FORWARD_REWRITTEN = (
    _mapslices_body, Base.sum, Base.Broadcast.materialize, Base.Broadcast.materialize!, Base.map,
    Base.mapreduce, Core.kwcall)

function _rewritten_forward_call(c::_CallSite)::Union{Nothing,Expr,Operand}
    fn, args, types = c.fn, c.args, c.types
    reduced = _rewritten_gpu_reduction(c)
    reduced === nothing || return reduced
    replaced = _rewritten_base_call(c, true)
    replaced === nothing || return replaced
    # Families of functions, with a condition of their own
    _is_fwd_rewritable_dict(fn, types, _result_type(c)) &&
        return _rewritten_dict_call(fn, args, types, _result_type(c))
    new = _rewritten_qr_call(fn, args, types)
    new === nothing || return new
    _is_sort_call(fn, types) && types[2].type === typeof(sort) &&
        return _call(_sort_loop, c)
    new = _rewritten_spectral_call(fn, args, types)
    new === nothing || return new
    new = _rewritten_sparse_write(fn, args, types)
    new === nothing || return new
    new = _rewritten_random_fill(fn, args, types)
    new === nothing || return new
    _is_sort_algorithm(fn, types) && return _call(_sort_by_places!, c)
    follows = _with_rules!(c)
    follows === nothing || return follows
    _is_precision_call(fn, types) &&
        return Expr(:call, _with_precision, _raw(args[end]), _raw(args[1]))
    counted = _counted_reduction_of_parent(c)
    counted === nothing || return counted
    new = _with_function(_forward_rewritten, fn, _FORWARD_REWRITTEN, nothing, c)
    _check_counted_calls(c, new !== nothing)
    return new
end

# `sum(f, x)`, `maximum(f, x; dims = 1)`, `map!(f, y, x)`... where `f` follows a rule of its own (see `own_rules.jl`)
const _MAPPED_REDUCTIONS = (Base.sum, Base.prod, Base.maximum, Base.minimum, Base.extrema)
function _with_rules!(c::_CallSite)::Union{Nothing,Expr}
    n, types = _nargs(c), c.types
    fn, at = c.fn, 1
    if fn.f === Core.kwcall && n >= 4
        K = types[2]
        K.type isa DataType && isdefined(K.type, :instance) || return nothing
        fn, at = FuncRef(K.type.instance), 3
    end
    from = _among(fn.f, _MAPPED_REDUCTIONS) ? at + 1 :
           fn.f === Base.mapreduce || fn.f === Base.map! ? at + 2 : 0
    0 < from <= n || return nothing
    F, arrays = types[at], types[from:n]
    all(_is_plain_array, arrays) && !_is_active_function(F) || return nothing
    elements = _map_types(A -> _eltype(A.type), arrays)
    _follows_own_rule(
        TypeRef(Tuple{F.type,_raw_types(elements)...}), c.config, get_world_counter()) ||
        return nothing
    if fn.f === Base.map!
        return at == 1 && _is_plain_array(types[2]) ? _call(_map_loop!, c) : nothing
    end
    # The loop that replaces the others already does
    fn.f === Base.mapreduce && at == 1 && n == 3 && return nothing
    args = copy(c.args)
    args[at] = _insert_before!(
        c, Expr(:call, _WithRules, _raw(args[at])), TypeRef(_WithRules{F.type}))
    return Expr(:call, c.fn.f, _raws(args)...)
end

_forward_rewritten(::typeof(_mapslices_body), c::_CallSite) = _rewritten(_mapslices_body, c)
function _forward_rewritten(::typeof(Base.sum), c::_CallSite)
    _nargs(c) == 2 || return nothing
    F, T = c.types[1], c.types[2]
    _adds_arrays(F, T) && return _sequential_sum(c)
    return _is_sum_over_arrays(F, T) ? _call(_sum_loop, c) : nothing
end
# A broadcast over a matrix with a structure, by a function that has both a state and a derivative of its own
function _repeats_active_function(B::TypeRef)::Bool
    return B.type isa DataType &&
           B.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle} &&
           !_is_array_broadcast(B) && !_type_contains_gpu(B) && _has_active_function(B) &&
           _elements_change(B)
end
# Differentiate the element constructor once for the whole batch.
function _forward_rewritten(::typeof(Base.Broadcast.materialize), c::_CallSite)
    _nargs(c) == 1 || return nothing
    B = c.types[1]
    _is_array_broadcast(B) && _has_struct_elements(B, c.numbers) &&
        return _call(_broadcast_loop, c)
    R = _result_type(c)
    if _broadcast_follows_rule(B, c.config)
        _is_array_broadcast(B) && return _call(_broadcast_loop, c)
        B.type <: _StructuredBroadcast && Base.isconcretetype(_eltype(R.type)) &&
            return Expr(:call, _structured_broadcast, _eltype(R.type), _raw(c.args[1]))
        B.type <: Base.Broadcast.Broadcasted{Base.Broadcast.Style{Tuple}} &&
            return _call(_broadcast_loop, c)
    end
    R.type <: AbstractArray && _runs_once_with_boxes(B, TypeRef(_eltype(R.type)), c) &&
        return Expr(:call, _broadcast_once, nothing, _raw(c.args[1]))
    # The rule runs one broadcast per direction, the code of LinearAlgebra a single one
    _repeats_active_function(B) && _computes_all(B) && return _full_broadcast(c)
    _repeats_active_function(B) && B.type <: _StructuredBroadcast &&
        Base.isconcretetype(_eltype(R.type)) &&
        return Expr(:call, _structured_broadcast, _eltype(R.type), _raw(c.args[1]))
    # Other arrays that can be modified, such as those of a package
    if _repeats_active_function(B) && !(B.type <: _StructuredBroadcast) &&
       R.type <: AbstractArray && !isbitstype(R.type)
        types = TypeRef(Tuple{Type{_eltype(R.type)},B.type})
        !_has_own_loop(FuncRef(copy), TypeList((B.type,)), B) &&
            _inferred_type(c, FuncRef(_broadcast_like), types).type === R.type &&
            return Expr(:call, _broadcast_like, _eltype(R.type), _raw(c.args[1]))
        _refuse_own_loop(B, R, c.config)
    end
    # The rules for dense arrays call the function once per element
    return _runs_once(B) && !_is_array_broadcast(B) ?
           Expr(:call, _broadcast_once, nothing, _raw(c.args[1])) : nothing
end
function _forward_rewritten(::typeof(Base.Broadcast.materialize!), c::_CallSite)
    if _nargs(c) == 2 && _broadcast_follows_rule(c.types[2], c.config)
        _is_plain_array(c.types[1]) && return _rewritten_store(c, _broadcast_loop)
        c.types[2].type <: _StructuredBroadcast && return _call(_structured_store!, c)
    end
    _nargs(c) == 2 && !_is_plain_array(c.types[1]) &&
        _runs_once_with_boxes(c.types[2], TypeRef(_eltype(c.types[1].type)), c) &&
        return _rewritten_store(c, _broadcast_once)
    if _nargs(c) == 2 && _repeats_active_function(c.types[2])
        D, B = c.types[1], c.types[2]
        # Each element of a dense array is computed
        (_is_plain_array(D) || !_has_own_loop(FuncRef(copyto!), c.types, B)) &&
            return _rewritten_store(c, _broadcast_loop)
        B.type <: _StructuredBroadcast && return _call(_structured_store!, c)
        _refuse_own_loop(B, D, c.config)
    end
    return _nargs(c) == 2 && _runs_once(c.types[2]) && !_is_array_broadcast(c.types[2]) ?
           _rewritten_store(c, _broadcast_once) : nothing
end
# A loop calls the plan directly. The generic map rule looks it up per lane.
function _forward_rewritten(::typeof(Base.map), c::_CallSite)
    _is_gpu_map(c) && return _call(_map_broadcast, c)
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
    counted = _counted_call(c)
    return counted === nothing ? _looped_initial_mapreduce(c.args, c.types) : counted
end
