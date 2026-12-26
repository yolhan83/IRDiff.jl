# Thread-safe compilation plan cache for IRDiff.jl

const _PLAN_CACHE_LOCK = ReentrantLock()

# Only cache complete traversals. A recursive result depends on the fields already
# visited, and the answer for a Real may change with a new inactive_type method.
const _NUMBER_TYPES = IdDict{Type,Tuple{UInt,TypeRef}}()

function _cached_number_types(@nospecialize(tt::Type), world::UInt)
    lock(_PLAN_CACHE_LOCK)
    try
        entry = get(_NUMBER_TYPES, tt, nothing)
        entry !== nothing && entry[1] == world && return entry[2]
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
    # Reflection can call user code. Keep it outside the lock.
    result = TypeRef(number_types(tt))
    lock(_PLAN_CACHE_LOCK)
    try
        _NUMBER_TYPES[tt] = (world, result)
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
    return result
end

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

# The last world in which a rule was defined: a plan compiled before it may miss the rule. `methods` is public; the
# tables of methods that it reads change with each version of Julia
function _scan_rule_world(world::UInt)::UInt
    return maximum(map(fn -> _last_method_world(fn, world),
        (ChainRulesCore.rrule, ChainRulesCore.frule,
            EnzymeCore.EnzymeRules.augmented_primal, EnzymeCore.EnzymeRules.reverse,
            EnzymeCore.EnzymeRules.forward, EnzymeCore.EnzymeRules.inactive,
            EnzymeCore.EnzymeRules.inactive_noinl,
            EnzymeCore.EnzymeRules.inactive_type, EnzymeCore.EnzymeRules.inactive_kwarg,
            _is_imported_chainrule, _is_ignored_rule,
            augmented_rule, reverse_rule, keep, modifies, behaves_like,
            reads_back, is_opaque, forward_rule)))
end
# One call per function, whose type is then known. `methods` of one function among several made the compiler of
# Julia 1.13 crash once a package had added a method to `methods`, as ObjectiveC does
function _last_method_world(fn::F, world::UInt)::UInt where {F<:Function}
    mx = UInt(0)
    for m in methods(fn)
        w = m.primary_world
        w <= world && w > mx && (mx = w)
    end
    return mx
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

# The closures of a plan run in the world of the plan: it does not stand for an older one, whatever the bounds of its
# `CodeInstance`s are, since a call that is resolved when the program runs would see newer methods.
@inline function _entry_is_valid(entry::_CachedPlan, world::UInt, rule_world::UInt)::Bool
    rule_world <= entry.world <= world || return false
    for ci in entry.cis
        (ci.min_world <= world <= ci.max_world) || return false
        # A CodeInstance can remain callable by invoke after ordinary dispatch
        # has switched to a replacement or a more specific method.
        world == entry.world && continue
        ci.owner isa IRDiffCacheOwner || continue
        mi = CC.get_ci_mi(ci)::MethodInstance
        mi.def isa Method || continue
        mi.def.is_for_opaque_closure && continue
        _only_method(TypeRef(mi.specTypes), mi.def, world) || return false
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
# Used only during compilation, to propagate demand through a tail call.
const _DERIVATIVE_CALLS = WeakKeyDict{Method,FuncRef}()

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
        ci = _infer_dependency(
            IRDiffInterpreter(plan.config; world = plan.world_age), plan.mi)
        ci isa Core.CodeInstance && push!(cis, ci)
    end
    _store_plan!(
        _PLAN_CACHE, _Key((plan.mi, plan.activities, plan.config)), plan, plan.world_age, cis)
    return plan
end

# Each file that owns a cache has such a function, called by `clear_plan_cache!` with `_PLAN_CACHE_LOCK` held
function _clear_plans!()
    empty!(_PLAN_CACHE)
    empty!(_NUMBER_TYPES)
    empty!(_CLOSURE_SOURCES)
    empty!(_DERIVATIVE_CALLS)
    _LAST_RULE_CHECK_WORLD[] = UInt(0)
    _LAST_RULE_MAX_WORLD[] = UInt(0)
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
