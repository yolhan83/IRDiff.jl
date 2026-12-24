#=============================================================================
 What `find_rules(f, args...; recursive = true)` notes during a compilation

 The strategy of each call is noted where the compiler takes it: the report says what the derivative does, not what another analysis
 would guess. Without a report, a compilation only finds that there is nothing to fill.
=============================================================================#

mutable struct _NotedCall
    const f::FuncRef
    const argtypes::TypeRef
    const kind::Symbol
    plan::Int           # what the code of the function calls, in `_RuleNotes.calls`; 0 when it has a rule
end
struct _RuleNotes
    calls::Vector{Vector{_NotedCall}}   # of each plan, the first one being the caller of the differentiated function
    plans::Dict{_Key,Tuple{Int,_CachedPlan}}
    open::Vector{Int}                   # the plans being compiled
end
function _RuleNotes()
    return _RuleNotes([_NotedCall[]], Dict{_Key,Tuple{Int,_CachedPlan}}(), [1])
end
const _RULE_NOTES = Base.ScopedValues.ScopedValue{Union{Nothing,_RuleNotes}}(nothing)

function _note_call!(f::FuncRef, argtypes::TypeRef, kind::Symbol)
    notes = _RULE_NOTES[]
    # A broadcast whose functions have their derivatives is already noted (`compiler/derived_functions.jl`)
    notes === nothing || kind === :const || f.f === nothing ||
        kind === :rule && _holds_rule_function(argtypes) ||
        f.f isa Union{Core.Builtin,Core.IntrinsicFunction} ||
        _note_call!(notes, f, argtypes, kind)
    return nothing
end
function _note_call!(
        notes::_RuleNotes, f::FuncRef, argtypes::TypeRef, kind::Symbol)::_NotedCall
    calls = notes.calls[notes.open[end]]
    for call in calls
        call.f.f === f.f && call.argtypes.type === argtypes.type && call.kind === kind &&
            return call
    end
    call = _NotedCall(f, argtypes, kind, 0)
    push!(calls, call)
    return call
end

# The plan of the call `tt`: compiled once for each report, since a plan found in the cache would not say what it calls
function _noted_plan(
        compile::C, notes::_RuleNotes, key::_Key, tt::TypeRef, world::UInt) where {C}
    F = TypeRef(_params(tt.type)[1])
    f = Base.issingletontype(F.type) ? FuncRef(F.type.instance) :
        Base.isType(F.type) ? FuncRef(_params(F.type)[1]) : FuncRef(F.type)
    argtypes = TypeRef(_tuple_type(_params_from(tt.type, 2)))
    call = _note_call!(notes, f, argtypes, :recurse)
    known = get(notes.plans, key, nothing)
    if known === nothing
        push!(notes.calls, _NotedCall[])
        k = length(notes.calls)
        push!(notes.open, k)
        known = try
            (k, _CachedPlan(compile(), world, Core.CodeInstance[]))
        finally
            pop!(notes.open)
        end
        notes.plans[key] = known
    end
    call.plan = known[1]
    return known[2].plan
end
