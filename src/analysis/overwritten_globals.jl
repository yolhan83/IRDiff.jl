#=============================================================================
 Global memory that the program overwrites

 The reverse of `s = sum(K .* y)` reads the global `K`: when the program modifies `K` afterwards, here or in a function
 that it calls, its content is recorded first, as for a constant argument (`overwrites.jl`). A global outlives the call:
 the reverse pass leaves it as the function did.
=============================================================================#

# Adds to `analysis.constant_overwrites` the statements that overwrite a global that the reverse of an earlier statement
# may read, and returns these globals
function _record_overwritten_globals!(analysis::AnalysisResult, sci::StructuredIRCode,
        flow::Union{Nothing,_MemorySummary}, config::IRDiffConfig)::Vector{Operand}
    globals = Operand[]
    flow === nothing && return globals
    writes = filter(a -> a.write && a.site.kind == _SITE_GLOBAL, flow.accesses)
    isempty(writes) && return globals
    defs = _collect_defs!(Dict{Int,Statement}(), sci.entry)
    reads = filter(flow.accesses) do a
        !a.write && a.site.kind == _SITE_GLOBAL &&
            _is_read_by_reverse(analysis, a.idx, defs)
    end
    for w in writes
        object = flow.objects[w.site.id]
        stmt = defs[w.idx]
        # The assignment of a variable leaves the memory that it held alone
        (object.value === _TASK_MEMORY || stmt isa Expr && stmt.head === :(=)) && continue
        same = filter(
            r -> _may_be_same(r.site, w.site, flow.objects, config.aliased), reads)
        followed = any(r -> _may_follow(w, r), same)
        # The reverse of a function that reads the global, then writes it, puts back the old content by itself
        followed || any(r -> r.idx == w.idx, same) || continue
        whole = Operand(_construct(_SharedObject, object.value))
        _push_new!(globals, whole)
        followed || continue
        call = _extract_call(stmt)
        saved = get!(Vector{Operand}, analysis.constant_overwrites, w.idx)
        if _has_known_targets(call.fn)
            for x in _known_target(call.fn, call.args)
                _push_new!(saved, _is_constant_object(x) ? whole : x)
            end
        else
            _push_new!(saved, whole)
        end
    end
    return globals
end

function _push_new!(xs::Vector{Operand}, x::Operand)
    any(y -> _raw(y) === _raw(x), xs) || push!(xs, x)
    return nothing
end

# An object written in the code itself, which `copy(::StructuredIRCode)` duplicates
function _is_constant_object(x::Operand)
    return !(_raw(x) isa Union{SSAValue,Argument,BlockArgument,GlobalRef})
end

# Whether the statement has a reverse, which may need what it read
function _is_read_by_reverse(
        analysis::AnalysisResult, idx::Int, defs::Dict{Int,Statement})::Bool
    idx in analysis.mutating_calls && return true
    is_active(v::Operand) = _orig_activity(v, analysis) != ACT_CONST
    is_active(Operand(SSAValue(idx))) && return true
    return any(is_active, _extract_call(defs[idx]).args)
end
