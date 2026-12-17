# Thread-safe compilation plan cache for IRDiff.jl

const _PLAN_CACHE_LOCK = ReentrantLock()

# Every plan has its own type. Plans are stored in a box and looked up without closures, otherwise Julia compiles
# `lock`, `setindex!`... again for each plan: this took longer than the differentiation itself.
struct _CachedPlan
    plan::Any
    world::UInt
    cis::Vector{Core.CodeInstance}
    function _CachedPlan(@nospecialize(plan), world::UInt, cis::Vector{Core.CodeInstance})
        return new(plan, world, cis)
    end
end

#=============================================================================
 Rule World Tracking & CodeInstance Propagation
=============================================================================#

const _LAST_RULE_CHECK_WORLD = Ref{UInt}(UInt(0))
const _LAST_RULE_MAX_WORLD = Ref{UInt}(UInt(0))

function _max_pw_entry(d::Core.TypeMapEntry, world::UInt, mx::UInt)::UInt
    while true
        f = d.func
        if f isa Method
            w = f.primary_world
            w <= world && w > mx && (mx = w)
        end
        nxt = d.next
        nxt isa Core.TypeMapEntry || break
        d = nxt
    end
    return mx
end

function _max_pw_mem(mem::Memory{Any}, world::UInt, mx::UInt)::UInt
    n = length(mem)
    @inbounds for i in 2:2:n
        isassigned(mem, i) || continue
        ei = mem[i]
        if ei isa Core.TypeMapEntry
            mx = _max_pw_entry(ei, world, mx)
        elseif ei isa Core.TypeMapLevel
            mx = _max_pw_level(ei, world, mx)
        elseif ei isa Memory{Any}
            mx = _max_pw_mem(ei, world, mx)
        end
    end
    return mx
end

function _max_pw_level(x::Core.TypeMapLevel, world::UInt, mx::UInt)::UInt
    a1 = x.arg1
    a1 isa Memory{Any} && (mx = _max_pw_mem(a1, world, mx))
    t1 = x.targ
    t1 isa Memory{Any} && (mx = _max_pw_mem(t1, world, mx))
    n1 = x.name1
    n1 isa Memory{Any} && (mx = _max_pw_mem(n1, world, mx))
    tn = x.tname
    tn isa Memory{Any} && (mx = _max_pw_mem(tn, world, mx))
    ls = x.list
    ls isa Core.TypeMapEntry && (mx = _max_pw_entry(ls, world, mx))
    an = x.any
    an isa Core.TypeMapEntry && (mx = _max_pw_entry(an, world, mx))
    return mx
end

function _scan_rule_world_fallback(world::UInt)::UInt
    mx = UInt(0)
    for fn in (ChainRulesCore.rrule, ChainRulesCore.frule,
        EnzymeCore.EnzymeRules.augmented_primal, EnzymeCore.EnzymeRules.reverse,
        EnzymeCore.EnzymeRules.forward, EnzymeCore.EnzymeRules.inactive,
        EnzymeCore.EnzymeRules.inactive_type, _is_imported_chainrule, jvp)
        for m in methods(fn)
            w = m.primary_world
            w <= world && w > mx && (mx = w)
        end
    end
    return mx
end

function _scan_rule_world(world::UInt)::UInt
    defs = isdefined(Core, :methodtable) ? Core.methodtable.defs : nothing
    defs isa Core.TypeMapLevel || return _scan_rule_world_fallback(world)
    t1 = typeof(ChainRulesCore.rrule).name
    t2 = typeof(ChainRulesCore.frule).name
    t3 = typeof(EnzymeCore.EnzymeRules.augmented_primal).name
    t4 = typeof(EnzymeCore.EnzymeRules.reverse).name
    t5 = typeof(EnzymeCore.EnzymeRules.forward).name
    t6 = typeof(EnzymeCore.EnzymeRules.inactive).name
    t7 = typeof(EnzymeCore.EnzymeRules.inactive_type).name
    t8 = typeof(_is_imported_chainrule).name
    t9 = typeof(jvp).name
    mx = UInt(0)
    for field in (defs.arg1, defs.name1)
        field isa Memory{Any} || continue
        n = length(field)
        @inbounds for i in 1:2:n
            isassigned(field, i) || continue
            k = field[i]
            if k === t1 || k === t2 || k === t3 || k === t4 || k === t5 ||
               k === t6 || k === t7 || k === t8 || k === t9
                isassigned(field, i + 1) || continue
                v = field[i + 1]
                if v isa Core.TypeMapEntry
                    mx = _max_pw_entry(v, world, mx)
                elseif v isa Core.TypeMapLevel
                    mx = _max_pw_level(v, world, mx)
                elseif v isa Memory{Any}
                    mx = _max_pw_mem(v, world, mx)
                end
            end
        end
    end
    # IRDiff defines rules itself: none found means the tables have another layout (Julia 1.14)
    return mx == 0 ? _scan_rule_world_fallback(world) : mx
end

# Caller must hold `_PLAN_CACHE_LOCK`.
function _latest_rule_world_locked(world::UInt)::UInt
    if world == _LAST_RULE_CHECK_WORLD[] && world != UInt(0)
        return _LAST_RULE_MAX_WORLD[]
    end
    mx = _scan_rule_world(world)
    _LAST_RULE_CHECK_WORLD[] = world
    _LAST_RULE_MAX_WORLD[] = mx
    return mx
end

function _latest_rule_world(world::UInt)::UInt
    lock(_PLAN_CACHE_LOCK)
    try
        return _latest_rule_world_locked(world)
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
end

@inline function _entry_is_valid(entry::_CachedPlan, world::UInt, rule_world::UInt)::Bool
    entry.world >= rule_world || return false
    for ci in entry.cis
        (ci.min_world <= world <= ci.max_world) || return false
    end
    return true
end

function _ci_stack()::Vector{Vector{Core.CodeInstance}}
    return get!(
        () -> Vector{Core.CodeInstance}[],
        task_local_storage(),
        :IRDiff_ci_stack
    )::Vector{Vector{Core.CodeInstance}}
end

function _push_ci!(dst::Vector{Core.CodeInstance}, ci::Core.CodeInstance)
    for existing in dst
        existing === ci && return nothing
    end
    push!(dst, ci)
    return nothing
end

function _propagate_cis!(cis::Vector{Core.CodeInstance})
    stack = _ci_stack()
    isempty(stack) && return nothing
    dst = stack[end]
    for ci in cis
        _push_ci!(dst, ci)
    end
    return nothing
end

# Runs `compile`, and gathers in `cis` the code that it depends on. A macro and not a
# function: the closure would have another type for each call.
macro _collect_cis(cis, compile)
    return quote
        local stack = _ci_stack()
        push!(stack, $(esc(cis)))
        try
            $(esc(compile))
        finally
            pop!(stack)
        end
    end
end

#=============================================================================
 Plan Cache Operations
=============================================================================#

@noinline function _cached_plan(cache::Dict{_Key,_CachedPlan}, key::_Key, world::UInt)
    lock(_PLAN_CACHE_LOCK)
    try
        entry = get(cache, key, nothing)
        entry === nothing && return nothing
        rule_world = _latest_rule_world_locked(world)
        if _entry_is_valid(entry, world, rule_world)
            _propagate_cis!(entry.cis)
            return entry.plan
        end
        return nothing
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
end

@noinline function _store_plan!(
        cache::Dict{_Key,_CachedPlan}, key::_Key, @nospecialize(plan), world::UInt, cis::Vector{Core.CodeInstance})
    entry = _CachedPlan(plan, world, cis)
    lock(_PLAN_CACHE_LOCK)
    try
        cache[key] = entry
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
    return nothing
end

# By method, activities and configuration
const _PLAN_CACHE = Dict{_Key,_CachedPlan}()

# Structured IR of the generated closures, so that they can be differentiated again. Keyed by the `Method`
# of the closure, which lives as long as the closure does.
const _CLOSURE_SOURCES = WeakKeyDict{Method,StructuredIRCode}()

function register_closure_source!(
        @nospecialize(oc::Core.OpaqueClosure), sci::StructuredIRCode)
    (_CLOSURE_SOURCES[oc.source::Method] = sci; oc)
end

function closure_source(@nospecialize(oc::Core.OpaqueClosure))::StructuredIRCode
    sci = get(_CLOSURE_SOURCES, oc.source, nothing)
    sci === nothing && throw(ArgumentError(
        "IRDiff cannot differentiate an `OpaqueClosure` that it did not generate"))
    return sci
end

function lookup_plan(
        mi::Core.MethodInstance, world::UInt, @nospecialize(activities::Tuple),
        config::IRDiffConfig)::Union{Nothing,CompiledADPlan}
    return _cached_plan(_PLAN_CACHE, _Key((mi, activities, config)), world)
end

function store_plan!(
        @nospecialize(plan::CompiledADPlan),
        cis::Vector{Core.CodeInstance} = Core.CodeInstance[])
    if isempty(cis) && plan.mi.def isa Method
        ci = CC.typeinf_ext_toplevel(
            IRDiffInterpreter(plan.config; world = plan.world_age),
            plan.mi, CC.SOURCE_MODE_NOT_REQUIRED)
        ci isa Core.CodeInstance && push!(cis, ci)
    end
    _store_plan!(
        _PLAN_CACHE, _Key((plan.mi, plan.activities, plan.config)), plan, plan.world_age, cis)
    return plan
end

function clear_plan_cache!()
    lock(_PLAN_CACHE_LOCK) do
        empty!(_PLAN_CACHE)
        empty!(_FWD_PLAN_CACHE)
        empty!(_OPAQUE_PLAN_CACHE)
        for c in _OPAQUE_FAST_CACHES
            @atomic c.slot = nothing
        end
        empty!(_FWD_RULE_CACHE)
        empty!(_CALL_PARAMS_CACHE)
        empty!(_CLOSURE_SOURCES)
        lock(_STATIC_LOCK) do
            empty!(_STATIC_MEMO)
        end
        _LAST_RULE_CHECK_WORLD[] = UInt(0)
        _LAST_RULE_MAX_WORLD[] = UInt(0)
    end
    return nothing
end

function is_plan_valid(plan::CompiledADPlan)::Bool
    world = Base.get_world_counter()
    cur_mi = try
        resolve_method_instance(plan.mi.specTypes, world)
    catch
        nothing
    end
    cur_mi === plan.mi || return false
    key = _Key((plan.mi, plan.activities, plan.config))
    lock(_PLAN_CACHE_LOCK)
    try
        rule_world = _latest_rule_world_locked(world)
        plan.world_age >= rule_world || return false
        entry = get(_PLAN_CACHE, key, nothing)
        if entry !== nothing && entry.plan === plan
            return _entry_is_valid(entry, world, rule_world)
        end
        return plan.world_age == world
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
end

function plan_cache_size()::Int
    lock(_PLAN_CACHE_LOCK) do
        length(_PLAN_CACHE)
    end
end
