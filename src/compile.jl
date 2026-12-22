# Module 4 & 7: Compilation Pipeline, Caching & Zero-Allocation Public AD API

#=============================================================================
 Activity Normalization & Shadow Allocation Helpers
=============================================================================#

@inline _unwrap_arg(x) = x
@inline _unwrap_arg(x::EnzymeCore.Const) = x.val
@inline _unwrap_arg(x::EnzymeCore.Active) = x.val
@inline _unwrap_arg(x::EnzymeCore.Duplicated) = x.val
@inline _unwrap_arg(x::EnzymeCore.DuplicatedNoNeed) = x.val
@inline _unwrap_arg(x::EnzymeCore.MixedDuplicated) = x.val

@inline _arg_activity(x) = classify_type(Core.Typeof(x))

# Activity of the argument to differentiate, asked when the derivative is prepared
function _input_activity(@nospecialize(x))::ActivityKind
    T = Core.Typeof(x)
    _hides_activity(TypeRef(T)) &&
        throw(ArgumentError("IRDiff reverse mode cannot differentiate \
$(_hidden_message(TypeRef(T))). Give concrete types to the fields of the argument, for example with type parameters."))
    return classify_type(T)
end
@inline _arg_activity(::EnzymeCore.Const) = ACT_CONST
@inline _arg_activity(::EnzymeCore.Active) = ACT_ACTIVE
@inline _arg_activity(::EnzymeCore.Duplicated) = ACT_DUPLICATED
@inline _arg_activity(::EnzymeCore.DuplicatedNoNeed) = ACT_DUPLICATED
@inline _arg_activity(::EnzymeCore.MixedDuplicated) = ACT_MIXED

@inline _make_arg_shadow(x, act::ActivityKind) = act == ACT_DUPLICATED ? make_shadow(x) :
                                                 (act == ACT_MIXED ? extract_fshadow(x) :
                                                  nothing)

@inline _make_arg_shadow(x::EnzymeCore.Duplicated, ::ActivityKind) = x.dval
@inline _make_arg_shadow(x::EnzymeCore.DuplicatedNoNeed, ::ActivityKind) = x.dval
@inline _make_arg_shadow(x::EnzymeCore.MixedDuplicated, ::ActivityKind) = x.dval[]

function _normalize_activities(
        @nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}), activities::Tuple)
    n_user = length(argtypes.parameters)
    if length(activities) == n_user
        f_act = classify_type(Core.Typeof(f))
        return (f_act, activities...)
    elseif length(activities) == n_user + 1
        return activities
    else
        throw(ArgumentError(
            "Expected $(n_user) or $(n_user + 1) activities for $(f) with $(n_user) arguments, got $(length(activities))"
        ))
    end
end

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
            return mi, _single_call_sci(fn, tt, R), TypeRef(widen_type(R.type))
        elseif _is_dict_call(fn, F, arg_ts)
            R = TypeRef(infer_return_type(fn, argtypes.type, world))
            wR = TypeRef(widen_type(R.type))
            dummy_args = Any[Argument(i) for i in 2:length(_params(tt.type))]
            if _rewritten_dict_call(fn, _operands(dummy_args), arg_ts, wR) !== nothing
                mi = resolve_method_instance(tt.type, world)
                _track_code_instance!(mi, IRDiffInterpreter(config; world = world))
                return mi, _single_call_sci(fn, tt, R), wR
            end
        end
    end
    return capture_structured_ir_by_type(
        tt.type, config; world, f, argtypes = argtypes.type)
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
    captured, child, result = _capture_reverse(tt, config, world, producer.fn, args)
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
        @nospecialize(argtypes=_tuple_type(_params_from(tt, 2)))
)::CompiledADPlan
    outer_config = config
    discard = config.discard_result
    config = _with_discarded_result(config, false)
    mi, sci, ret_type = _capture_reverse(TypeRef(tt), config, world, f, TypeRef(argtypes))
    discard || (sci = _fold_array_reduction(sci, config, world))
    if discard && sci.entry.terminator isa ReturnNode
        sci.entry.terminator = ReturnNode(nothing)
        ret_type = TypeRef(Nothing)
    end
    arg_types = _map_types(widen_type, sci.argtypes)
    rewrite_calls!(sci, arg_types, TypeRef(config.numbers.type), config.verify_ir)
    # Reverse over forward already has a differentiated carry layout.
    if isempty(arg_types) || !(arg_types[1].type <: _ForwardClosure)
        _capture_invariant_args!(sci, config.verify_ir)
        _hoist_invariants!(sci, config.verify_ir, true)
    end
    index = _analysis_index(sci)
    analysis = analyze_structured_ir(
        sci, ActivityKind[a for a in full_acts],
        _active_numbers(
            TypeRef(config.numbers.type), TypeRef(tt), full_acts);
        collect_call_effects(
            sci, arg_types, config, world, index.types)...,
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
        world = world, index = index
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
    return get_or_compile_plan_by_type(
        tt, full_acts, config; world, f = FuncRef(f), argtypes)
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
    cached = lookup_plan(mi, world, full_acts, config)
    cached !== nothing && return cached
    stack = _start_compilation!(_Key((mi, full_acts)), mi)
    try
        cis = Core.CodeInstance[]
        plan = @_collect_cis cis compile_ad_plan_by_type(
            tt, full_acts, config; world, f, argtypes)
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

#=============================================================================
 Preparation (ADPrep)
=============================================================================#

# Set by `static_prep(prepare, args...)`
const _STATIC_PREPARATION = Base.ScopedValues.ScopedValue(false)

"""
    prepare_ad(f, args...; activities=nothing, config=IRDiffConfig())::ADPrep

Compile (or retrieve from cache) the AD plan for `f(args...)` and preallocate
shadows and a reusable typed `Tape`.
"""
function prepare_ad(
        @nospecialize(f),
        args...;
        activities = nothing,
        config::IRDiffConfig = IRDiffConfig(),
        inplace::Bool = config.discard_result
)::ADPrep
    raw_args = map(_unwrap_arg, args)
    raw_f = _unwrap_arg(f)
    all_raw = (raw_f, raw_args...)
    N = length(all_raw)

    full_acts = if activities === nothing
        (_arg_activity(f), map(_arg_activity, args)...)
    else
        _normalize_activities(
            raw_f, Tuple{map(Core.Typeof, raw_args)...}, Tuple(activities))
    end

    argtypes = Tuple{map(Core.Typeof, raw_args)...}
    plan = get_or_compile_plan(raw_f, argtypes, full_acts, config)
    all_wrapped = (f, args...)
    shadows = ntuple(i -> _make_arg_shadow(all_wrapped[i], plan.activities[i]), N)
    tape = _empty_tape(plan.tape_type.type)
    prep = inplace ? ADPrep(plan, shadows, tape, Val(true)) :
           ADPrep(plan, shadows, tape, Val(false))
    return _STATIC_PREPARATION[] ? static_prep(prep) : prep
end

#=============================================================================
 Hot-Path Execution (Zero-Allocation, Strictly Type-Stable)
=============================================================================#

@inline _default_dret(::Nothing) = nothing
@inline _default_dret(y::Real) = is_inactive_type(typeof(y)) ? nothing : one(y)
@inline _default_dret(y::Complex{<:AbstractFloat}) = one(y)
@inline _default_dret(y) = nothing

@noinline _throw_no_default_dret(::Type{T}) where {T} = throw(ArgumentError(
    "IRDiff reverse mode: no default output cotangent seed is defined for a primal result of type $T. " *
    "Reverse-mode `derivative`/`gradient` seed the output cotangent with one for scalar (Number) results " *
    "only. For a non-scalar active result, provide an explicit output cotangent (e.g. via `pullback`/" *
    "`value_and_pullback` or `jacobian`) or define a rule for this function."))

@inline function _resolve_dret(plan::AbstractReverseADPlan, y, dret)
    plan.ret_activity == ACT_MIXED && return mixed_cotangent(y, dret)
    if dret === nothing
        d = _default_dret(y)
        # B1: an active non-scalar result has no default seed. Fail with an explicit, documented
        # ArgumentError instead of a silent zero seed (`_zero_bits`) or an internal TypeError
        # inside the reverse opaque closure. Inactive (CONST) results and Number results keep
        # the pre-existing behaviour (nothing seed / one seed).
        if d === nothing && plan.ret_activity != ACT_CONST && !(y isa Number)
            _throw_no_default_dret(typeof(y))
        end
        return d
    end
    return _structural(dret)
end

@inline _call_ad(mc::MistyClosure, args::Vararg{Any,N}) where {N} = mc.oc(args...)

# Cotangent of the result that the reverse pass `oc` takes: `nothing` when the result is constant, and zero when there
# is none for a result made of numbers
@inline _fit_dret(mc::MistyClosure, dret) = _fit_dret(mc.oc, dret)
@inline _fit_dret(oc::Core.OpaqueClosure{A}, dret) where {A} = _fit_dret(
    fieldtype(A, 2), dret)
@inline _fit_dret(::Type{Nothing}, dret) = nothing
@inline _fit_dret(::Type{D}, dret) where {D} = dret
@inline _fit_dret(::Type{D}, ::Nothing) where {D} = isbitstype(D) ? _zero_bits(D) :
                                                    ((Nothing <: D) ? nothing :
                                                     _throw_dret_mismatch(D))
@inline _fit_dret(::Type{Nothing}, ::Nothing) = nothing
@inline _fit_dret(::Type{BigFloat}, ::Nothing) = zero(BigFloat)

@noinline _throw_dret_mismatch(::Type{D}) where {D} = throw(ArgumentError(
    "IRDiff reverse mode: the reverse pass expects an output cotangent of type $D, but none was " *
    "provided and no default seed exists for that type. Provide an explicit output cotangent " *
    "(e.g. via `pullback`/`value_and_pullback`) or define a rule for this function."))

"""
    execute_ad!(prep::ADPrep, dret_in, f, args...)

Execute forward and reverse AD passes on `prep` with zero heap allocations.
Returns `(y, grads, prep.shadows)`.
"""
@inline function execute_ad!(prep::ADPrep, dret_in, f::F, args::Vararg{Any,N}) where {F,N}
    return _execute_ad!(prep.plan.fwds_mc, prep, dret_in, f, args...)
end

@inline function _execute_ad!(
        fw, prep::ADPrep, dret_in, f::F, args::Vararg{Any,N}) where {F,N}
    reset!(prep.tape)
    zero_shadow!(prep.shadows)
    y = _call_ad(fw, prep.tape, f, args..., prep.shadows...)
    dret = _resolve_dret(prep.plan, y, dret_in)
    rev = prep.plan.rev_mc
    grads = _call_ad(rev, prep.tape, _fit_dret(rev, dret), f, args..., prep.shadows...)
    return (y, grads, prep.shadows)
end

@inline function execute_inplace_ad!(
        prep::ADPrep, dy, f!::F, y, args::Vararg{Any,N}) where {F,N}
    reset!(prep.tape)
    zero_shadow!(prep.shadows)
    _call_ad(prep.plan.fwds_mc, prep.tape, f!, y, args..., prep.shadows...)
    accumulate_natural!(prep.shadows[2], dy)
    rev = prep.plan.rev_mc
    grads = _call_ad(
        rev, prep.tape, _fit_dret(rev, nothing), f!, y, args..., prep.shadows...)
    return (y, grads, prep.shadows)
end

@inline _extract_arg_grad(::Nothing, ::Nothing, x) = zero_rgrad(Core.Typeof(x))
@inline _extract_arg_grad(g, ::Nothing, x) = g
@inline _extract_arg_grad(::Nothing, sh, x) = make_shadow_copy(sh)
@inline _extract_arg_grad(::Nothing, sh::Union{_SymmetricMatrix,_UnitTriangular}, x) = _natural(sh)
@inline _extract_arg_grad(g, sh, x) = reconstruct_mixed_tangent(sh, g, Core.Typeof(x))

@inline make_shadow_copy(::Nothing) = nothing
@inline make_shadow_copy(x::Number) = x
@inline make_shadow_copy(x::AbstractArray) = copy(x)
@inline make_shadow_copy(x::Base.RefValue) = Ref(make_shadow_copy(x[]))
@inline make_shadow_copy(x::Tuple) = map(make_shadow_copy, x)
@inline make_shadow_copy(x::NamedTuple) = map(make_shadow_copy, x)
@inline make_shadow_copy(x) = deepcopy(x)

@inline function _store_grad!(dst::AbstractArray, ::Nothing, sh::AbstractArray)
    copyto!(dst, sh isa _SymmetricMatrix ? _natural(sh) : sh)
    return dst
end
@inline function _store_grad!(dst::AbstractArray, g::AbstractArray, ::Nothing)
    copyto!(dst, g)
    return dst
end
@inline function _store_grad!(dst::AbstractArray, ::Nothing, ::Nothing)
    fill!(dst, zero(eltype(dst)))
    return dst
end
@inline function _store_grad!(dst::Base.RefValue, g, ::Nothing)
    dst[] = g
    return dst
end
@inline function _store_grad!(dst::Base.RefValue, ::Nothing, sh::Base.RefValue)
    dst[] = sh[]
    return dst
end
@inline function _store_grad!(dst::Base.RefValue, ::Nothing, sh)
    dst[] = sh
    return dst
end
@inline function _store_grad!(dst, ::Nothing, sh)
    zero_shadow!(dst)
    accumulate_tangent!(dst, sh)
    return dst
end
@inline function _store_grad!(dst, g, ::Nothing)
    zero_shadow!(dst)
    accumulate_tangent!(dst, g)
    return dst
end
@inline _store_grad!(dst::Base.RefValue, ::Nothing, ::Nothing) = zero_shadow!(dst)
@inline function _store_grad!(dst, ::Nothing, ::Nothing)
    zero_shadow!(dst)
    return dst
end
@inline function _store_grad!(dst, g, sh)
    zero_shadow!(dst)
    accumulate_tangent!(dst, reconstruct_mixed_tangent(sh, g, Core.Typeof(dst)))
    return dst
end

@inline function _multi_rev_step!(
        prep::ADPrep,
        ptrs::Tuple,
        dy_b,
        f::F,
        args::Tuple
) where {F}
    restore_ptrs!(prep.tape, ptrs)
    zero_shadow!(prep.shadows)
    rev = prep.plan.rev_mc
    grads_b = _call_ad(
        rev, prep.tape, _fit_dret(rev, _structural(dy_b)), f, args..., prep.shadows...)
    return (grads_b, make_shadow_copy(prep.shadows))
end

@inline function _multi_full_step!(
        prep::ADPrep,
        dy_b,
        f::F,
        args::Tuple
) where {F}
    _, grads_b, sh_b = execute_ad!(prep, dy_b, f, args...)
    return (grads_b, make_shadow_copy(sh_b))
end

# Whether the reverse pass can run several times after one forward pass. It cannot when it uses up what was
# recorded: the tapes of the functions called, and those of the `EnzymeRules`, which may undo a mutation.
@inline function _can_reverse_again(plan::AbstractReverseADPlan)::Bool
    plan.has_overwrites && return false
    for s in plan.tape_layout.slots
        s.kind === :sub_tape && return false
        s.kind === :enzyme_tape && return false
    end
    return true
end

@inline function execute_multi_pullback!(
        prep::ADPrep, dys::NTuple{B,Any}, f::F, args::Vararg{Any,N}) where {B,F,N}
    B == 0 && return (f(args...), ())
    if _can_reverse_again(prep.plan)
        reset!(prep.tape)
        zero_shadow!(prep.shadows)
        y = _call_ad(prep.plan.fwds_mc, prep.tape, f, args..., prep.shadows...)
        ptrs = checkpoint_ptrs(prep.tape)
        results = ntuple(b -> _multi_rev_step!(prep, ptrs, dys[b], f, args), Val(B))
        return (y, results)
    else
        res1 = execute_ad!(prep, dys[1], f, args...)
        y = res1[1]
        r1 = (res1[2], make_shadow_copy(res1[3]))
        rest = ntuple(b -> _multi_full_step!(prep, dys[b + 1], f, args), Val(B - 1))
        return (y, (r1, rest...))
    end
end

#=============================================================================
 Public High-Level AD API (ADTypes / DifferentiationInterface-aligned)
=============================================================================#

function prepare_pullback(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())::ADPrep
    acts = (ACT_CONST, _arg_activity(x), map(_arg_activity, contexts)...)
    return prepare_ad(f, x, contexts...; activities = acts, config = IRDiffConfig(backend))
end

"""
    prepare_pullback_inplace(f!, y, x, contexts...; backend=AutoIRDiff()) -> ADPrep

Prepare a reverse-mode pullback for an in-place function `f!(y, x, contexts...)`.
"""
function prepare_pullback_inplace(
        f!, y, x, contexts...; backend::AutoIRDiff = AutoIRDiff())::ADPrep
    acts = (ACT_CONST, ACT_DUPLICATED, _arg_activity(x), map(_arg_activity, contexts)...)
    cfg = _with_discarded_result(IRDiffConfig(backend), true)
    return prepare_ad(
        f!, y, x, contexts...; activities = acts, config = cfg, inplace = true)
end

function prepare_gradient(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())::ADPrep
    acts = (ACT_CONST, _arg_activity(x), map(_arg_activity, contexts)...)
    return prepare_ad(f, x, contexts...; activities = acts, config = IRDiffConfig(backend))
end

# --- Value and Pullback ---

@inline function value_and_pullback(prep::ADPrep, f, x, dy)
    y, grads, shadows = execute_ad!(prep, dy, f, x)
    dx = _extract_arg_grad(grads[2], shadows[2], x)
    return (y, dx)
end

@inline function value_and_pullback(prep::ADPrep, f, x, dy, contexts...)
    if _is_inplace(prep)
        # In-place f!(y, x, contexts_rest...) where signature is (prep, f!, y, x, dy, contexts_rest...)
        y_arg = x
        x_arg = dy
        dy_arg = contexts[1]
        rest = Base.tail(contexts)
        y_out, grads, shadows = execute_inplace_ad!(prep, dy_arg, f, y_arg, x_arg, rest...)
        dx = _extract_arg_grad(grads[3], shadows[3], x_arg)
        return (y_out, dx)
    else
        y, grads, shadows = execute_ad!(prep, dy, f, x, contexts...)
        dx = _extract_arg_grad(grads[2], shadows[2], x)
        return (y, dx)
    end
end

@inline function value_and_pullback!(prep::ADPrep, dx, f, x, dy)
    y, grads, shadows = execute_ad!(prep, dy, f, x)
    _store_grad!(dx, grads[2], shadows[2])
    return (y, dx)
end

@inline function value_and_pullback!(prep::ADPrep, dx, f, x, dy, contexts...)
    if _is_inplace(prep)
        y_arg = x
        x_arg = dy
        dy_arg = contexts[1]
        rest = Base.tail(contexts)
        y_out, grads, shadows = execute_inplace_ad!(prep, dy_arg, f, y_arg, x_arg, rest...)
        _store_grad!(dx, grads[3], shadows[3])
        return (y_out, dx)
    else
        y, grads, shadows = execute_ad!(prep, dy, f, x, contexts...)
        _store_grad!(dx, grads[2], shadows[2])
        return (y, dx)
    end
end

function value_and_pullback(f, x, dy, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_pullback(f, x, contexts...; backend = backend)
    return value_and_pullback(prep, f, x, dy, contexts...)
end

@inline pullback(prep::ADPrep, f, x, dy, contexts...) = value_and_pullback(
    prep, f, x, dy, contexts...)[2]

@inline pullback!(prep::ADPrep, dx, f, x, dy, contexts...) = value_and_pullback!(
    prep, dx, f, x, dy, contexts...)[2]

function pullback(f, x, dy, contexts...; backend::AutoIRDiff = AutoIRDiff())
    return value_and_pullback(f, x, dy, contexts...; backend = backend)[2]
end

function pullback!(dx, f, x, dy, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_pullback(f, x, contexts...; backend = backend)
    return pullback!(prep, dx, f, x, dy, contexts...)
end

# --- Value and Gradient ---

@inline function value_and_gradient(
        prep::ADPrep, f::F, x, contexts::Vararg{
            Any,C}) where {F,C}
    y, grads, shadows = execute_ad!(prep, nothing, f, x, contexts...)
    grad = _extract_arg_grad(grads[2], shadows[2], x)
    return (y, grad)
end

@inline function value_and_gradient!(
        prep::ADPrep, grad, f::F, x, contexts::Vararg{Any,C}) where {F,C}
    y, grads, shadows = execute_ad!(prep, nothing, f, x, contexts...)
    _store_grad!(grad, grads[2], shadows[2])
    return (y, grad)
end

function value_and_gradient(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_gradient(f, x, contexts...; backend = backend)
    return value_and_gradient(prep, f, x, contexts...)
end

@inline function gradient(prep::ADPrep, f::F, x, contexts::Vararg{Any,C}) where {F,C}
    _, grads, shadows = _execute_ad!(
        prep.plan.gradient_mc, prep, nothing, f, x, contexts...)
    return _extract_arg_grad(grads[2], shadows[2], x)
end

@inline function gradient!(prep::ADPrep, grad, f::F, x, contexts::Vararg{Any,C}) where {F,C}
    _, grads, shadows = _execute_ad!(
        prep.plan.gradient_mc, prep, nothing, f, x, contexts...)
    _store_grad!(grad, grads[2], shadows[2])
    return grad
end

function gradient(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_gradient(f, x, contexts...; backend = backend)
    return gradient(prep, f, x, contexts...)
end

function gradient!(grad, f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_gradient(f, x, contexts...; backend = backend)
    return gradient!(prep, grad, f, x, contexts...)
end
