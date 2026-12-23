#=============================================================================
 Forward Pass Emitter
=============================================================================#

function _needs_tbr_push(
        ctx::DiffContext,
        ssa_idx::Int,
        typ::TypeRef,
        extra_tbr::Set{Int}
)::Bool
    wt = TypeRef(widen_type(typ.type))
    (wt.type === Nothing || isbitstype(wt.type) && sizeof(wt.type) == 0) && return false
    (ssa_idx in ctx.analysis.tbr_ssas || ssa_idx in extra_tbr) && return true
    # The analysis is exact for numbers; rules may need any array or struct that they were called with
    return ssa_idx in ctx.rev_needed && (_holds_memory(wt) || _is_boxed_number(wt)) &&
           !(wt.type <: Union{Core.GenericMemory,Core.GenericMemoryRef})
end

# Whether a value of the abstract type `T` may carry a derivative
function _may_be_active(T::TypeRef)::Bool
    T.type isa Union &&
        return _may_be_active(TypeRef(T.type.a)) || _may_be_active(TypeRef(T.type.b))
    Base.isconcretetype(T.type) && return _activity(T.type) != ACT_CONST
    # A type of the user, too: its subtypes may hold numbers, and `_activity` does not look at them
    return !_inactive(T.type)
end

@noinline _throw_lost_shadow(T::TypeRef, place::String) = throw(ArgumentError(
    "IRDiff reverse mode lost track of the derivative of an argument of type $(T.type) in $place. Was it read from a \
     container that does not know its type, such as a `Vector{Any}`, a `Dict{Symbol,Any}` or a field without a concrete \
     type? Use a tuple, a `NamedTuple` or a struct with concrete fields instead. Otherwise, please report it as a bug."))

# A rule writes the derivative with respect to an array in its shadow: without it, it would be lost silently
function _check_shadows(ctx::DiffContext, am::AdjointMap, idx::Int,
        fn::FuncRef, args::Vector{Operand}, act::ActivityKind,
        dy::Operand)
    (act == ACT_CONST || fn.f === nothing || fn.f === Core.tuple ||
     _is_shadow_view(ctx, fn, args)) && return nothing
    _raw(dy) === nothing && _raw(get_shadow(am, Operand(SSAValue(idx)))) === nothing &&
        return nothing
    for a in args
        a_act = _orig_activity(a, ctx.analysis)
        (a_act == ACT_DUPLICATED || a_act == ACT_MIXED) &&
            _raw(get_shadow(am, a)) === nothing ||
            continue
        T = _orig_type(a, ctx.arg_types, ctx.ssa_types)
        shadow_type_for_arg(T, a_act) === Nothing && continue
        _throw_lost_shadow(T, "the call of `$(fn.f)`")
    end
    return nothing
end

# The activity of a value is deduced from its type: an abstract one would lose the derivative silently
function _check_nested_reverse(argtypes::TypeRef)
    any(T -> T.type isa Type && T.type <: Union{AutoIRDiff,ADPrep,CompiledADPlan},
        _params_from(argtypes.type, 1)) && throw(ArgumentError(
        "IRDiff does not support reverse mode over its own reverse mode. Use `AutoIRDiff()` alone or \
        `SecondOrder(AutoIRDiffForward(), AutoIRDiff())` for second derivatives, and `AutoIRDiffForward()` for a \
        derivative inside a function differentiated with `AutoIRDiff()`."))
    return nothing
end

# The compiler of Julia forgets the type of a result that is not used
function _result_type_of_call(
        ctx::DiffContext, fn::FuncRef, args::Vector{Operand}, typ::TypeRef)::TypeRef
    typ.type === Any || return typ
    return TypeRef(infer_return_type(fn,
        Tuple{_raw_types(_map_types(
            (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type, args))...}, ctx.world))
end

function _check_result_type(
        ctx::DiffContext, fn::FuncRef, args::Vector{Operand}, typ::TypeRef, act::ActivityKind)
    (act != ACT_CONST || typ.type === Union{} || Base.isconcretetype(typ.type) ||
     fn.f isa Core.Builtin) && return nothing
    (fn.f === nothing || !any(a -> _orig_activity(a, ctx.analysis) != ACT_CONST, args)) &&
        return nothing
    typ = _result_type_of_call(ctx, fn, args, typ)
    Base.isconcretetype(typ.type) && return nothing
    argtypes = TypeRef(Tuple{_raw_types(_map_types(
        (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type, args))...})
    (!_may_be_active(typ) || is_enzyme_inactive(fn, argtypes)) && return nothing
    throw(ArgumentError("IRDiff reverse mode needs type-stable code: the call of `$(fn.f)` with arguments \
        $(argtypes.type) returns a value of type `$(typ.type)`. `@code_warntype` shows where the types are lost."))
end

function _check_rrule_type(ctx, fn::FuncRef, call_argtypes::TypeRef, typ::TypeRef)::Nothing
    cr_tt = TypeRef(Tuple{
        IRDiffRuleConfig,Core.Typeof(fn.f),_params(call_argtypes.type)...})
    inferred = TypeRef(infer_return_type(FuncRef(chainrule_fwd), cr_tt.type, ctx.world))
    inferred.type isa DataType && inferred.type <: Tuple &&
        length(_params(inferred.type)) == 2 ||
        return nothing
    R = TypeRef(_tuple_element_type(inferred, 1))
    # A wider inferred type, as a `Union` of `getproperty`, may still hold the result of the call
    typeintersect(R.type, widen_type(typ.type)) === Union{} || return nothing
    _rrule_type_error(fn, call_argtypes, R, typ)
    return nothing
end

# The reverse call can itself be differentiated. Keep the concrete annotations
# available to that pass, without assuming that Const{AbstractType} is the
# annotation constructed from a value of an abstract type.
function _annotation_type(@nospecialize(A), t::TypeRef)::TypeRef
    return Base.isdispatchelem(t.type) ? TypeRef(A{t.type}) : TypeRef(Any)
end

# A call that only modifies its arguments is active, but the `nothing` that it returns is not
function _return_annotation(
        ctx::DiffContext, act::ActivityKind, fn::FuncRef, args::Vector{Operand}, typ::TypeRef)
    if typ.type === Any
        typ = _result_type_of_call(ctx, fn, args, typ)
        # The activity found for `Any` is that of a number: `ldiv!(F, y)` returns the array `y`
        act = _constrain_by_type(act, _type_activity(typ, TypeRef(ctx.config.numbers.type)))
    end
    _inactive(typ.type) && return EnzymeCore.Const{typ.type}
    return act == ACT_ACTIVE ? EnzymeCore.Active{typ.type} :
           act == ACT_DUPLICATED ? EnzymeCore.Duplicated{typ.type} :
           EnzymeCore.Const{typ.type}
end

# Use the callee selected by inference for an invoke. For a call, look up the
# matching method in the plan's world only when a dual argument needs the check.
function _calls_number_method(call::CallParts, args::TypeRef, numbers::TypeRef, world::UInt)
    numbers.type === Union{} && return false
    owner = nothing
    for arg in _params_from(args.type, 1)
        arg.type isa DataType && arg.type <: numbers.type || continue
        if owner === nothing
            mi = call.mi
            if mi isa Core.CodeInstance
                mi = mi.def::Core.MethodInstance
            end
            if mi === nothing
                mi = resolve_method_instance(
                    Tuple{Core.Typeof(call.fn.f),_params(args.type)...}, world)
            end
            owner = (mi.def::Method).module
        end
        parentmodule(arg.type::DataType) === owner && return true
    end
    return false
end

# The caller of a function that returns an array goes on with its shadow, which may be that of an argument. It
# is left on the tape, in the slot of kind `:ret_shadow`.
function _return_shadow_slot(layout::TapeLayout)
    findfirst(s -> s.kind === :ret_shadow, layout.slots)
end

function _push_return_shadow!(
        ctx::DiffContext, fwd_b::SCIBuilder, block::Block, am::AdjointMap,
        v::Operand)
    act = ctx.analysis.ret_activity
    (act == ACT_DUPLICATED || act == ACT_MIXED) || return nothing
    T = TypeRef(shadow_type_for_arg(_orig_type(v, ctx.arg_types, ctx.ssa_types), act))
    T.type === Nothing && return nothing
    slot = _return_shadow_slot(fwd_b.tape_layout)
    slot === nothing && (slot = add_slot!(fwd_b.tape_layout, T, :ret_shadow))
    emit_push!(fwd_b, block, slot, T, _shadow_value!(fwd_b, block, am, v, T))
    return nothing
end

function _remap_stmt_fwd(am::AdjointMap, @nospecialize(stmt::Statement))::Statement
    if stmt isa Expr
        return Expr(
            stmt.head, Any[_raw(resolve_val(am, a)) for a in _operands(stmt.args)]...)
    elseif stmt isa PiNode
        return PiNode(_raw(resolve_val(am, Operand(stmt.val))), stmt.typ)
    elseif stmt isa Operand
        return resolve_val(am, stmt)
    else
        return stmt
    end
end

# Throw paths still execute primal code. Rebuild nested regions with fresh ids,
# without introducing shadows, counters or tape writes.
function _throw_region!(b::SCIBuilder, parent::Block, outer::AdjointMap, src::Block)
    am = _copy_map(outer)
    dst = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, parent)
    for arg in src.args
        fresh = next_barg!(b, TypeRef(arg.type))
        push!(dst.args, fresh)
        am.val_map[arg] = Operand(fresh)
    end
    for inst in instructions(src)
        stmt = _throw_stmt!(b, dst, am, _statement(inst))
        am.val_map[SSAValue(inst.ssa_idx)] = Operand(emit!(
            b, dst, stmt, _result_type(inst)))
    end
    t = terminator(src)
    if t isa Union{YieldOp,BreakOp,ContinueOp}
        dst.terminator = typeof(t)(_raws([resolve_val(am, v) for v in _operands(t.values)]))
    elseif t isa ConditionOp
        dst.terminator = ConditionOp(_raw(resolve_val(am, Operand(t.condition))),
            _raws([resolve_val(am, v) for v in _operands(t.args)]))
    elseif t isa ReturnNode && isdefined(t, :val)
        dst.terminator = ReturnNode(_raw(resolve_val(am, Operand(t.val))))
    else
        dst.terminator = t
    end
    return dst
end

function _throw_stmt!(b::SCIBuilder, parent::Block, am::AdjointMap,
        @nospecialize(op::Statement))::Statement
    if op isa IfOp
        return IfOp(_raw(resolve_val(am, Operand(op.condition))),
            _throw_region!(b, parent, am, op.then_region),
            _throw_region!(b, parent, am, op.else_region))
    elseif op isa Union{ForOp,WhileOp,LoopOp}
        init = [resolve_val(am, v) for v in _operands(op.init_values)]
        if op isa ForOp
            iv = next_barg!(b, TypeRef(op.iv_arg.type))
            inner = _copy_map(am)
            inner.val_map[op.iv_arg] = Operand(iv)
            return ForOp(_raw(resolve_val(am, Operand(op.lower))),
                _raw(resolve_val(am, Operand(op.upper))), _raw(resolve_val(
                    am, Operand(op.step))),
                iv, _throw_region!(b, parent, inner, op.body), _raws(init))
        elseif op isa WhileOp
            return WhileOp(_throw_region!(b, parent, am, op.before),
                _throw_region!(b, parent, am, op.after), _raws(init))
        end
        return LoopOp(_throw_region!(b, parent, am, op.body), _raws(init))
    end
    return _remap_stmt_fwd(am, op)
end

# A call with a rule of `EnzymeRules` may modify the arrays that it receives, whose old values the reverse of the code
# before it reads: they are copied before the call, and put back after the reverse of the rule
function _rule_arrays(ctx::DiffContext, args::Vector{Operand})::Vector{Int}
    return findall(args) do a
        T = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
        T.type <: AbstractArray && _is_memory_arg(T)
    end
end
function _save_rule_arrays!(ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap,
        idx::Int, args::Vector{Operand})
    ks = _rule_arrays(ctx, args)
    isempty(ks) && return nothing
    vals = Operand[resolve_val(am, args[k]) for k in ks]
    ts = Any[widen_type(_orig_type(args[k], ctx.arg_types, ctx.ssa_types).type) for k in ks]
    T = TypeRef(widen_type(infer_return_type(
        FuncRef(_save_arrays), Tuple{ts...}, ctx.world)))
    (T.type === Any || T.type === Union{}) && (T = TypeRef(Tuple))
    saved = emit!(
        b, block, Expr(:call, GlobalRef(IRDiff, :_save_arrays), _raws(vals)...), T)
    b.has_overwrites = true
    slot = add_slot!(b.tape_layout, T, :overwrite)
    ctx.ow_slots[idx] = TypedIndex(slot, T.type)
    emit_push!(b, block, slot, T, Operand(saved))
    return nothing
end
function _restore_rule_arrays!(
        ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap,
        idx::Int, args::Vector{Operand})
    saved = emit_pop!(b, block, ctx.ow_slots[idx]...)
    vals = Operand[resolve_val(am, args[k]) for k in _rule_arrays(ctx, args)]
    emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_restore_arrays!), saved, _raws(vals)...),
        TypeRef(Nothing))
    return nothing
end
_save_arrays(xs::AbstractArray...) = map(copy, xs)
function _restore_arrays!(saved::Tuple, xs::AbstractArray...)
    foreach(copyto!, xs, saved)
    return nothing
end

# Start the reverse pass from the cotangent of the returned value (third argument of the reverse closure)
function _seed_return!(
        ctx::DiffContext, rev_b::SCIBuilder, block::Block, am::AdjointMap, ret_v::Operand)
    act = ctx.analysis.ret_activity
    act == ACT_CONST && return nothing
    T = _orig_type(ret_v, ctx.arg_types, ctx.ssa_types)
    dret, dsh = Argument(3), Argument(3)
    if act == ACT_MIXED
        dret = emit_getfield!(
            rev_b, block, Operand(Argument(3)), 1, TypeRef(cotangent_type(T.type)))
        dsh = emit_getfield!(
            rev_b, block, Operand(Argument(3)), 2, TypeRef(_mixed_fshadow_type(T)))
    end
    if act != ACT_DUPLICATED
        # The function may return values of several types: the cotangent of this one may come as `nothing`
        C = TypeRef(cotangent_type(T.type))
        dret = emit!(
            rev_b, block, Expr(:call, GlobalRef(IRDiff, :_nothing_cotangent), C.type, dret), C)
        accum_adj!(rev_b, block, am, ret_v, Operand(dret), T)
    end
    act == ACT_ACTIVE && return nothing
    if _raw(ret_v) isa SSAValue && haskey(ctx.shadow_tbr_slots, _id(ret_v)) &&
       !haskey(am.shadows, ret_v)
        slot, et = ctx.shadow_tbr_slots[_id(ret_v)]
        am.shadows[ret_v] = Operand(emit_pop!(rev_b, block, slot, et))
    end
    sh = get_shadow(am, ret_v)
    slot = _return_shadow_slot(rev_b.tape_layout)
    if _raw(sh) === nothing && slot !== nothing
        # Nothing else in the reverse pass uses this shadow, as that of a tuple made for the result: the forward pass has
        # left it for the caller
        S = TypeRef(shadow_type_for_arg(T, act))
        sh = Operand(emit!(rev_b, block,
            Expr(:call, GlobalRef(IRDiff, :_return_shadow), Argument(2), Val(slot)), S))
    end
    _raw(sh) === nothing ||
        emit!(
            rev_b, block, Expr(:call, GlobalRef(IRDiff, :_seed_shadow!), _raw(sh), dsh),
            TypeRef(Nothing))
    return nothing
end

# The caller may pass the shadow itself: it already holds the cotangent
@inline _seed_shadow!(sh, dsh) = (sh === dsh || accumulate_tangent!(sh, dsh); nothing)
