#=============================================================================
 Forward mode inside code differentiated by IRDiff

 The plan of a derivative is looked up at run time, but its arguments follow from types: the inference of the
 outer differentiation finds the plan, and then differentiates its closure like any other function.
=============================================================================#

# They return new memory filled with zeros
@inline function forward_rule(::typeof(_arbitrary_value), xs::Tuple{Type}, dxs::Tuple)
    y = _arbitrary_value(xs[1])
    return (
        y, forward_tangent_type(typeof(y)) === Nothing ? nothing : _arbitrary_value(xs[1]))
end
# Entries of arrays that become undefined
for f in _UNSETINDEX_FUNCTIONS
    @eval @inline function forward_rule(::typeof($f), xs::Tuple, dxs::Tuple)
        y = _unsetindex!(xs...)
        dxs[1] === nothing || _unsetindex!(dxs[1], xs[2:end]...)
        return (y, dxs[1])
    end
end
# Constant memory recorded by a reverse pass, then written back: the tangent of this memory is recorded and written
# back with it, without reading the `IdDict` that holds the objects through forward mode
@inline _save_tangent(x, dx) = _save_content(to_component(x, dx))
@inline _save_tangent(::_SharedObject, dx) = nothing   # a global has no tangent
@inline function forward_rule(::typeof(_save_memory), xs::Tuple, dxs::Tuple)
    return (_save_memory(xs...), map(_save_tangent, xs, dxs))
end
@inline function forward_rule(::typeof(_restore_memory!), xs::Tuple{Tuple}, dxs::Tuple)
    _restore_memory!(xs[1])
    dxs[1] === nothing || _restore_tangents!(dxs[1])
    return (nothing, nothing)
end
function _restore_tangents!(saved::Tuple)
    foreach(s -> s === nothing || _restore_memory!(s), saved)
    return nothing
end
for f in (make_shadow, _zero_immutable_shadow)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{Any}, dxs::Tuple) = (
    y = $f(xs[1]); (y, zero_tangent(y)))
    @eval @inline function augmented_rule(
            config::ReverseConfig, ::typeof($f), xs::Tuple{Any}, ::Tuple)
        y = $f(xs[1])
        return (y, result_shadow(config, y), nothing)
    end
    @eval @inline function reverse_rule(config::ReverseConfig, ::typeof($f), dy, _,
            xs::Tuple{Any}, ::Tuple)
        return (by_value(config, 1) ? zero_rgrad(Core.Typeof(xs[1])) : nothing,)
    end
end
for f in (zero_tangent, zero_component, _zero_shared, _is_fwd_inactive, zero_tangent_batch,
    _check_const_write, _is_zero_tangent)
    push!(_INACTIVE_CALLS, FuncRef(f))
    @eval EnzymeRules.inactive(::typeof($f), args...) = nothing
end

# As in _reverse_plan, honour the world of the calling closure.
@noinline _forward_plan(@nospecialize(tt), @nospecialize(mask::Tuple), config::IRDiffConfig) = get_or_compile_forward_plan(
    tt, mask, config; world = Base.tls_world_age())
@noinline _entry_forward_plan(@nospecialize(tt), @nospecialize(mask::Tuple), config::IRDiffConfig) = _checked_forward_plan(
    tt, mask, config; world = Base.tls_world_age())

# Julia 1.14 also passes the world of the inference
@static if hasmethod(CC.update_valid_age!, Tuple{CC.AbsIntState,UInt,CC.WorldRange})
    function _update_valid_age!(sv::CC.AbsIntState, world::UInt)
        CC.update_valid_age!(
            sv, world, CC.WorldRange(world, world))
    end
else
    function _update_valid_age!(sv::CC.AbsIntState, world::UInt)
        CC.update_valid_age!(
            sv, CC.WorldRange(world, world))
    end
end
# Inference may reuse a caller without entering _known_call again. A folded
# plan depends on dispatch and on the bodies of its callees, even if its type
# stays unchanged. Record those edges in Julia as well as in our plan cache.
struct _PlanDependencies <: CC.CallInfo
    cis::Vector{Core.CodeInstance}
end
function CC.add_edges_impl(edges::Vector{Any}, info::_PlanDependencies)
    for ci in info.cis
        CC.add_one_edge!(edges, ci)
    end
    return nothing
end

function _known_plan(@nospecialize(plan), cis::Vector{Core.CodeInstance},
        sv::CC.AbsIntState, world::UInt)
    _propagate_cis!(cis)
    _update_valid_age!(sv, world)
    info = CC.MethodResultPure(_PlanDependencies(cis))
    return CC.Future(CC.CallMeta(CC.Const(plan), Union{}, CC.EFFECTS_TOTAL, info))
end

# What IRDiff infers itself, `nothing` for the other calls
function _known_call(interp::IRDiffInterpreter, @nospecialize(f), arginfo::CC.ArgInfo,
        sv::CC.AbsIntState)
    if f === _reverse_plan && length(arginfo.argtypes) == 5
        fn, tt, acts, config = map(_constant_value, arginfo.argtypes[2:end])
        if fn !== nothing && tt !== nothing && acts !== nothing && config !== nothing
            cis = Core.CodeInstance[]
            plan = @_collect_cis cis get_or_compile_plan(
                something(fn), something(tt)::Type{<:Tuple},
                something(acts)::Tuple, something(config)::IRDiffConfig; world = interp.world)
            return _known_plan(plan, cis, sv, interp.world)
        end
    end
    if (f === _forward_plan || f === _entry_forward_plan) && length(arginfo.argtypes) == 4
        tt, mask, config = _constant_value(arginfo.argtypes[2]),
        _constant_value(arginfo.argtypes[3]), _constant_value(arginfo.argtypes[4])
        if tt !== nothing && mask !== nothing && config !== nothing
            compile = f === _forward_plan ? get_or_compile_forward_plan :
                      _checked_forward_plan
            cis = Core.CodeInstance[]
            plan = @_collect_cis cis compile(
                something(tt)::Type{<:Tuple}, something(mask)::_Mask,
                something(config)::IRDiffConfig; world = interp.world)
            return _known_plan(plan, cis, sv, interp.world)
        end
    end
    if f === Core._apply_iterate && interp.config.nonempty_splats &&
       length(arginfo.argtypes) == 4
        joined = _constant_value(arginfo.argtypes[3])
        R = joined === nothing ? TypeRef(Union{}) :
            _joined_type(
            FuncRef(something(joined)), TypeRef(widen_type(arginfo.argtypes[4])))
        R.type === Union{} ||
            return CC.Future(CC.CallMeta(R.type, Any, CC.Effects(), CC.NoCallInfo()))
    end
    return nothing
end
# Julia 1.14 passes the types of the variables, `vtypes`, before `sv`
@static if hasmethod(CC.abstract_call_known,
    Tuple{CC.AbstractInterpreter,Any,CC.ArgInfo,CC.StmtInfo,Nothing,CC.AbsIntState,Int})
    function CC.abstract_call_known(
            interp::IRDiffInterpreter, @nospecialize(f), arginfo::CC.ArgInfo,
            si::CC.StmtInfo, vtypes::Union{CC.VarTable,Nothing}, sv::CC.AbsIntState,
            max_methods::Int = CC.get_max_methods(interp, f, sv))
        known = _known_call(interp, f, arginfo, sv)
        known === nothing || return known
        return @invoke CC.abstract_call_known(
            interp::CC.AbstractInterpreter, f::Any, arginfo::CC.ArgInfo,
            si::CC.StmtInfo, vtypes::Union{CC.VarTable,Nothing}, sv::CC.AbsIntState,
            max_methods::Int)
    end
else
    function CC.abstract_call_known(
            interp::IRDiffInterpreter, @nospecialize(f), arginfo::CC.ArgInfo,
            si::CC.StmtInfo, sv::CC.AbsIntState, max_methods::Int = CC.get_max_methods(
                interp, f, sv))
        known = _known_call(interp, f, arginfo, sv)
        known === nothing || return known
        return @invoke CC.abstract_call_known(
            interp::CC.AbstractInterpreter, f::Any, arginfo::CC.ArgInfo,
            si::CC.StmtInfo, sv::CC.AbsIntState, max_methods::Int)
    end
end

function _constant_value(@nospecialize(T))::Union{Nothing,Some{Any}}
    T isa CC.Const && return Some{Any}(T.val)
    T isa DataType && T <: Type && !(T.parameters[1] isa TypeVar) &&
        return Some{Any}(T.parameters[1])
    T isa DataType && isdefined(T, :instance) && return Some{Any}(T.instance)
    if T isa CC.PartialStruct
        fields = Any[]
        for field in T.fields
            val = _constant_value(field)
            val === nothing && return nothing
            push!(fields, something(val))
        end
        typ = widen_type(T)
        return Some{Any}(typ <: Tuple ? (fields...,) : _construct(typ, fields...))
    end
    return nothing
end

function _tangent_batch_width(T::TypeRef)::Int
    T.type isa DataType && T.type <: TangentBatch && length(_params(T.type)) >= 1 &&
        _params(T.type)[1] isa Int && return _params(T.type)[1]::Int
    return 1
end

# Inference can correlate the primal and tangent components of a forward
# closure result into a union of pairs. Reverse-over-forward must instead see
# independent components: runtime activity can select a different path from
# the one suggested by the static tangent types.
function _independent_forward_result(@nospecialize(T))
    T isa Union || return nothing
    members = Base.uniontypes(T)
    isempty(members) && return nothing
    primals = Any[]
    tangents = Any[]
    for member in members
        member isa DataType && member <: Tuple || return nothing
        params = _params(member)
        length(params) == 2 || return nothing
        push!(primals, params[1])
        push!(tangents, params[2])
    end
    return Tuple{Union{primals...},Union{tangents...}}
end

function _widen_forward_call_results!(sci::StructuredIRCode)
    IRStructurizer.walk(sci) do inst, _
        stmt = inst[:stmt]
        stmt isa Expr || return nothing
        stmt.head === :call || return nothing
        isempty(stmt.args) && return nothing
        callee = stmt.args[1]
        callee isa _AbstractForwardClosure || return nothing
        wide = _independent_forward_result(inst[:type])
        wide === nothing || (inst[:type] = wide)
        return nothing
    end
    return sci
end

# Structured IR and return type of the call `tt` of a `_ForwardClosure`
function _forward_closure_source(@nospecialize(tt), config::IRDiffConfig, world::UInt)
    C = TypeRef(_params(tt)[1])
    types = _params_from(tt, 2)
    n = length(types) ÷ 2
    mask = ntuple(i -> types[n + i].type !== Nothing, n)
    inner_width = 1
    for i in 1:n
        w = _tangent_batch_width(types[n + i])
        w > 1 && (inner_width = w; break)
    end
    inner = IRDiffConfig(chainrules_fallback = config.chainrules_fallback,
        verify_ir = config.verify_ir, forward = true, width = inner_width,
        enzyme_rules = config.enzyme_rules, chainrules_warn = config.chainrules_warn,
        boxes_warn = config.boxes_warn)
    plan = types[1].type <: Core.OpaqueClosure ? nothing :
           get_or_compile_forward_plan(
        Tuple{_raw_types(types[1:n])...}, mask, inner; world = world)
    if plan === nothing || !(plan.closure isa C.type)
        config.forward && throw(ArgumentError(
            "IRDiff forward mode could not recover the inner forward closure from its signature"))
        throw(ArgumentError(
            "IRDiff reverse mode cannot differentiate this derivative computed by `AutoIRDiffForward`: use \
            `SecondOrder(AutoIRDiffForward(), AutoIRDiff())`"))
    end
    sci = copy(closure_source(_opaque_closure(plan)))
    sci.argtypes[1] = C.type
    resize!(sci.argtypes, 2n + 1)   # without the trailing argument of `_ForwardClosure`
    # In a second forward pass, keep each possible result paired with its
    # own materialized tangent. A tuple of independent unions loses that
    # information, e.g. for a reduction with an inactive initial value.
    if config.forward && plan.ret_type.type isa Union
        result = TypeRef(Union{})
        for m in _union_members(plan.ret_type)
            result = TypeRef(Union{
                result.type,Tuple{m.type,forward_tangent_type(m.type, inner_width)}})
        end
        return sci, result
    end
    result = TypeRef(_closure_result_type(C))
    if !config.forward
        _widen_forward_call_results!(sci)
        wide = _independent_forward_result(result.type)
        wide === nothing || (result = TypeRef(wide))
    end
    return sci, result
end
_opaque_closure(plan::ForwardADPlan) = getfield(plan.closure, 1)::Core.OpaqueClosure
