#=============================================================================
 Plan Compilation & Cache Integration
=============================================================================#

"""
    compile_ad_plan(
        f, argtypes::Type{<:Tuple}, activities::Tuple, config::IRDiffConfig=IRDiffConfig();
        world::UInt=get_world_counter(),
    )::CompiledADPlan

Capture, analyze, differentiate, lower, and compile `f` into concrete forward & reverse
`MistyClosure`s packaged in an immutable `CompiledADPlan`.
"""
function compile_ad_plan(
        @nospecialize(f),
        @nospecialize(argtypes::Type{<:Tuple}),
        activities::Tuple,
        config::IRDiffConfig = IRDiffConfig();
        world::UInt = get_world_counter()
)::CompiledADPlan
    full_acts = _normalize_activities(f, argtypes, activities)
    return compile_ad_plan_by_type(
        Tuple{Core.Typeof(f),argtypes.parameters...}, full_acts, config; world, f = FuncRef(f), argtypes)
end

# A function that has a rule or is rewritten before differentiation is wrapped as a single call,
# also when it is the outermost one
function _capture_reverse(tt::TypeRef, config::IRDiffConfig, world::UInt,
        f::FuncRef, argtypes::TypeRef)
    F = TypeRef(_params(tt.type)[1])
    fn = F.type isa DataType && isdefined(F.type, :instance) ? FuncRef(F.type.instance) :
         (Base.isType(F.type) ? FuncRef(_params(F.type)[1]) : FuncRef(nothing))
    if fn.f !== nothing && !(fn.f isa Core.Builtin)
        arg_ts = _map_types(widen_type, _params_from(argtypes.type, 1))
        if _safe_resolve_call_rule(fn, argtypes, config) !== :recurse ||
           _is_float_part(fn, arg_ts) ||
           _rounding_call(fn, arg_ts) !== nothing
            R = TypeRef(infer_return_type(fn, argtypes.type, world))
            mi = resolve_method_instance(tt.type, world)
            _track_code_instance!(mi, IRDiffInterpreter(config; world = world))
            return mi, _single_call_sci(fn, tt, R), TypeRef(widen_type(R.type)), config
        elseif _is_dict_call(fn, F, arg_ts)
            R = TypeRef(infer_return_type(fn, argtypes.type, world))
            wR = TypeRef(widen_type(R.type))
            dummy_args = Any[Argument(i) for i in 2:length(_params(tt.type))]
            if _rewritten_dict_call(fn, _operands(dummy_args), arg_ts, wR) !== nothing
                mi = resolve_method_instance(tt.type, world)
                _track_code_instance!(mi, IRDiffInterpreter(config; world = world))
                return mi, _single_call_sci(fn, tt, R), wR, config
            end
        end
    end
    return _capture_with_boxes(tt.type, config, world, f, argtypes.type)
end

function _array_reduction(call::CallParts, key::IRKey)::Bool
    args = call.args
    if length(args) == 1
        return _among(call.fn.f, (sum, maximum, minimum)) && _ir_key(args[1]) === key
    end
    return call.fn.f === sum && length(args) == 2 && _ir_key(args[2]) === key &&
           _resolve_fn_obj(_raw(args[1])).f === abs2
end

# A wrapper that passes its arguments straight through to an array producer
# and reduces the result can share the producer's structured body. This keeps
# the intermediate array local and avoids a second tape for each direction.
function _fold_array_reduction(sci::StructuredIRCode, config::IRDiffConfig, world::UInt)
    body = sci.entry.body
    length(body.stmts) == 2 || return sci
    term = terminator(sci.entry)
    term isa ReturnNode && isdefined(term, :val) &&
        _ir_key(Operand(term.val)) === _ssa_key(body.ssa_idxes[2]) || return sci
    array = TypeRef(body.types[1])
    array.type <: _NormArray && isconcretetype(array.type) || return sci
    reduce = _extract_call(_statement(body.stmts[2]))
    _array_reduction(reduce, _ssa_key(body.ssa_idxes[1])) || return sci
    producer = _extract_call(_statement(body.stmts[1]))
    producer.is_invoke && producer.fn.f isa Function &&
        Base.issingletontype(typeof(producer.fn.f)) || return sci
    length(producer.args) + 1 == length(sci.argtypes) || return sci
    for i in eachindex(producer.args)
        _ir_key(producer.args[i]) === _arg_key(i + 1) || return sci
    end
    types = _map_types(widen_type, sci.argtypes[2:end])
    tt = TypeRef(Tuple{typeof(producer.fn.f),_raw_types(types)...})
    args = TypeRef(_tuple_type(types))
    _safe_resolve_call_rule(producer.fn, args, config) === :recurse || return sci
    # A deliberate invoke of a less specific method must keep its target.
    target = producer.mi
    target isa Core.CodeInstance && !(target.def isa MethodInstance) && return sci
    mi = target isa Core.CodeInstance ? (target.def::MethodInstance) : target
    mi isa MethodInstance && mi.specTypes === tt.type || return sci
    captured, child, result, _ = _capture_reverse(tt, config, world, producer.fn, args)
    captured === mi && result.type === array.type || return sci
    length(child.argtypes) == length(sci.argtypes) || return sci
    ret = terminator(child.entry)
    ret isa ReturnNode && isdefined(ret, :val) && ret.val isa SSAValue || return sci
    _count_uses(child.entry, _arg_key(1)) == 0 || return sci
    child.argtypes[1] = sci.argtypes[1]
    # Preserve the selected reduction method and the caller's result type.
    stmt = _statement(body.stmts[2])
    stmt isa Expr || return sci
    op = copy(stmt)
    op.args[end] = ret.val
    child.max_ssa_idx += 1
    _add_statement!(
        child.entry.body, child.max_ssa_idx, op, TypeRef(body.types[2]), body.flags[2])
    child.entry.terminator = ReturnNode(SSAValue(child.max_ssa_idx))
    config.verify_ir && _verify_structured_ir(child)
    return child
end

"""
    compile_ad_plan_by_type(tt, full_acts, config; world)::CompiledADPlan

Same as `compile_ad_plan`, for a full call signature `Tuple{typeof(f), argtypes...}`.
"""
function compile_ad_plan_by_type(
        @nospecialize(tt::Type{<:Tuple}),
        @nospecialize(full_acts::Tuple),
        config::IRDiffConfig = IRDiffConfig();
        world::UInt = get_world_counter(),
        f::FuncRef = FuncRef(_params(tt)[1]),
        @nospecialize(argtypes=_tuple_type(_params_from(tt, 2))),
        outer_config::IRDiffConfig = config
)::CompiledADPlan
    discard = config.discard_result
    config = _with_discarded_result(config, false)
    config = _without_own_rule(f, TypeRef(argtypes), config, world)
    mi, sci, ret_type, config = _capture_reverse(
        TypeRef(tt), config, world, f, TypeRef(argtypes))
    discard || (sci = _fold_array_reduction(sci, config, world))
    if discard && sci.entry.terminator isa ReturnNode
        sci.entry.terminator = ReturnNode(nothing)
        ret_type = TypeRef(Nothing)
    end
    arg_types = _map_types(widen_type, sci.argtypes)
    rewrite_calls!(sci, arg_types, config)
    # Reverse over forward already has a differentiated carry layout.
    if isempty(arg_types) || !(arg_types[1].type <: _ForwardClosure)
        _capture_invariant_args!(sci, config.verify_ir)
        _hoist_invariants!(sci, config.verify_ir, true)
    end
    index = _analysis_index(sci)
    config = _without_unsafe_rules(sci, arg_types, index.types, config, world)
    effects = collect_call_effects(sci, arg_types, config, world, index.types)
    analysis = analyze_structured_ir(
        sci, ActivityKind[a for a in full_acts],
        _active_numbers(
            TypeRef(config.numbers.type), TypeRef(tt), full_acts);
        effects...,
        config.aliased, config.restore_inputs, index)

    N = length(sci.argtypes)
    shadow_types = _map_types(
        i -> shadow_type_for_arg(arg_types[i], analysis.arg_activities[i]), 1:N)

    sci_fwd, sci_rev, tape_layout, has_overwrites = differentiate_structured_ir(
        sci,
        analysis,
        analysis.arg_activities,
        arg_types,
        shadow_types,
        ret_type.type,
        config;
        world = world, index = index, effects.mutated_args,
        effects.closed_args
    )

    ir_fwd = lower_to_ir(sci_fwd, config.verify_ir)
    ir_rev = lower_to_ir(sci_rev, config.verify_ir)
    fwds_mc = make_misty_closure(ir_fwd; verify = config.verify_ir, world = world)
    rev_mc = make_misty_closure(ir_rev; verify = config.verify_ir, world = world)
    _check_strict(fwds_mc, "reverse plan (forward pass)", TypeRef(tt))
    _check_strict(rev_mc, "reverse plan (reverse pass)", TypeRef(tt))
    register_closure_source!(fwds_mc.oc, sci_fwd)
    register_closure_source!(rev_mc.oc, sci_rev)

    gradient_mc = _derivative_closure(
        sci_fwd, FuncRef(fwds_mc), ret_type, false, config, world)
    act_tup = full_acts
    return _construct(
        CompiledADPlan,
        mi,
        world,
        act_tup,
        outer_config,
        sci,
        fwds_mc,
        gradient_mc.f,
        rev_mc,
        tape_layout,
        TypeRef(sci_fwd.argtypes[2]), # first argument after the closure itself
        analysis.ret_activity,
        ret_type,
        has_overwrites
    )
end

"""
    get_or_compile_plan(
        f, argtypes::Type{<:Tuple}, activities::Tuple, config::IRDiffConfig=IRDiffConfig();
        world::UInt=get_world_counter(),
    )::CompiledADPlan

Look up a cached `CompiledADPlan` by `(MethodInstance, world, activities, config)` or compile and cache on miss.
"""
function get_or_compile_plan(
        @nospecialize(f),
        @nospecialize(argtypes::Type{<:Tuple}),
        activities::Tuple,
        config::IRDiffConfig = IRDiffConfig();
        world::UInt = get_world_counter()
)::CompiledADPlan
    full_acts = _normalize_activities(f, argtypes, activities)
    tt = Tuple{Core.Typeof(f),argtypes.parameters...}
    numbers = _cached_number_types(tt, world).type
    if numbers !== Union{}
        config = _with_numbers(config, TypeRef(numbers))
    end
    modules = _user_modules()
    push!(modules, _module_of_function(TypeRef(Core.Typeof(f))))
    try
        return get_or_compile_plan_by_type(
            tt, full_acts, config; world, f = FuncRef(f), argtypes)
    finally
        pop!(modules)
    end
end

# `hcat(xs...)` may join nothing, which leaves the rest of the code without types. When this code cannot be differentiated,
# the call is supposed to join something, and throws when it runs otherwise.
function _compile_joined_splats(
        tt::TypeRef, acts::Vector{ActivityKind}, config::IRDiffConfig,
        world::UInt, f::FuncRef, argtypes::TypeRef)::CompiledADPlan
    try
        return compile_ad_plan_by_type(
            tt.type::Type{<:Tuple}, Tuple(acts), config; world, f)
    catch
        _rethrow_interrupt()
        config.nonempty_splats && rethrow()
        _, sci = _capture_reverse(tt, config, world, f, argtypes)
        _joins_splats(sci) || rethrow()
        # The plan keeps the configuration that was asked for, which identifies it
        return compile_ad_plan_by_type(
            tt.type::Type{<:Tuple}, Tuple(acts), _derived_config(
                config; nonempty_splats = true);
            world, f, outer_config = config)
    end
end

function get_or_compile_plan_by_type(
        @nospecialize(tt::Type{<:Tuple}),
        @nospecialize(full_acts::Tuple),
        config::IRDiffConfig = IRDiffConfig();
        world::UInt = get_world_counter(),
        f::FuncRef = FuncRef(_params(tt)[1]),
        @nospecialize(argtypes=_tuple_type(_params_from(tt, 2)))
)::CompiledADPlan
    mi = resolve_method_instance(tt, world)
    notes = _RULE_NOTES[]
    notes === nothing || return _noted_plan(
        notes, _Key((mi, full_acts, config)), TypeRef(tt), world) do
        _compile_and_store_plan(
            tt, mi, full_acts, config, world, f, TypeRef(argtypes))
    end::CompiledADPlan
    cached = lookup_plan(mi, world, full_acts, config)
    cached !== nothing && return cached
    return _compile_and_store_plan(
        tt, mi, full_acts, config, world, f, TypeRef(argtypes))
end
function _compile_and_store_plan(@nospecialize(tt::Type{<:Tuple}), mi::MethodInstance,
        @nospecialize(full_acts::Tuple), config::IRDiffConfig, world::UInt, f::FuncRef,
        argtypes::TypeRef)::CompiledADPlan
    stack = _start_compilation!(_Key((mi, full_acts)), mi)
    try
        cis = Core.CodeInstance[]
        plan = @_collect_cis cis _compile_joined_splats(TypeRef(tt),
            collect(ActivityKind, full_acts), config, world, f, argtypes)
        store_plan!(plan, cis)
        _propagate_cis!(cis)
        return plan
    finally
        pop!(stack)
    end
end

# The tape of a call holds those of the calls that it makes: its type would be infinite for a recursive function
const _MAX_CALL_DEPTH = 200

function _start_compilation!(key::_Key, mi::MethodInstance)::Vector{_Key}
    stack = get!(() -> _Key[], task_local_storage(), :IRDiff_compiling)::Vector{_Key}
    if key in stack || length(stack) >= _MAX_CALL_DEPTH
        throw(ArgumentError("IRDiff reverse mode does not support recursive functions: `$(mi.def)` \
            calls itself. Write it with a loop, define a rule for it, or use `AutoIRDiffForward()`."))
    end
    return push!(stack, key)
end
