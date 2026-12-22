#=============================================================================
 Strict check of the generated code

 With the environment variable `IRDIFF_STRICT` set to `warn`, `error` or `report`, every closure that IRDiff compiles is
 inspected after inference: a call resolved only when the program runs, a used value of type Any, a boxed variable or a jump to the latest world
 (`invokelatest`) is reported. A job of the CI runs the tests with it and lists what it finds. It costs nothing when the variable is not set.
=============================================================================#

# The type of a captured variable that is assigned again. Not written out: `test/closure_stability.jl` looks for it in
# the code of every method of IRDiff
const _BOX = getfield(Core, :Box)

const _STRICT_DYNAMIC_ENTRIES = (
    Base.invokelatest, Core._call_latest, Base.invoke_in_world, Core._call_in_world, forward_call)

# The dynamic points of the typed code of `oc`, one line each
function strict_report(oc::Core.OpaqueClosure)::Vector{String}
    sig = typeof(oc).parameters[1]
    found = String[]
    results = Base.code_typed(oc, sig)
    isempty(results) && return ["no typed code"]
    ci = first(only(results))::Core.CodeInfo
    # Only count values that are actually read. Statements without a result
    # (including control flow) may also have an Any entry in ssavaluetypes.
    reported = BitSet()
    for st in ci.code
        # gc_preserve_end consumes an opaque compiler token, not Julia data.
        st isa Expr && st.head === :gc_preserve_end && continue
        for ref in CC.userefs(st)
            v = ref[]
            if v isa SSAValue && ci.ssavaluetypes[v.id] === Any && !(v.id in reported)
                push!(reported, v.id)
                push!(found, "Any value %$(v.id)")
            end
        end
        st isa Expr || continue
        if st.head === :call
            # A builtin, or a closure of a known type (another plan), is called directly
            G = _strict_callee_type(st.args[1], ci)
            (G <: Union{Core.Builtin,Core.IntrinsicFunction} ||
             (G <: Core.OpaqueClosure && isconcretetype(G))) ||
                push!(found, "dynamic call `$(_strict_show(st))`")
        elseif st.head === :new && st.args[1] === _BOX
            push!(found, "boxed variable")
        end
        # `forward_call` picks its rule or plan from the types met at run time
        if st.head in (:call, :invoke)
            g = _strict_callee(st.args[st.head === :invoke ? 2 : 1], ci)
            g in _STRICT_DYNAMIC_ENTRIES &&
                push!(found, "call resolved at run time `$(_strict_show(st))`")
        end
    end
    return found
end

function _strict_callee(g, ci::Core.CodeInfo)
    g isa GlobalRef && return isdefined(g.mod, g.name) ? getglobal(g.mod, g.name) : nothing
    # Julia 1.14: a constant global is referred to by its binding partition
    _is_const_partition(g) && return Base.partition_restriction(g)
    g isa Core.SSAValue && return ci.ssavaluetypes[g.id]
    g isa QuoteNode && return g.value
    return g
end
function _strict_callee_type(g, ci::Core.CodeInfo)
    g isa Core.SSAValue && return Core.Compiler.widenconst(ci.ssavaluetypes[g.id])
    g isa Core.Argument && return Core.Compiler.widenconst(ci.slottypes[g.n])
    return Core.Typeof(_strict_callee(g, ci))
end
_strict_show(st::Expr) = first(replace(sprint(show, st), '\n' => ' '), 160)

# Called for each closure that IRDiff compiles: `kind` and the signature `tt` name it in the message. `IRDIFF_STRICT`:
# `warn` logs a warning, `error` throws, `report` only writes to the file named by `IRDIFF_STRICT_REPORT` (also written
# in the other modes when it is set): one line per finding, `kind<TAB>signature<TAB>finding`
const _STRICT_REPORT_LOCK = ReentrantLock()
#
# Each closure has its own type: without `@nospecialize`, Julia compiles this function again for each of them, which
# took almost half of the time of a first Hessian, even with the check disabled.
function check_strict(
        @nospecialize(oc::Core.OpaqueClosure), kind::String, @nospecialize(tt))
    mode = get(ENV, "IRDIFF_STRICT", "")
    mode in ("warn", "error", "report") || return nothing
    found = unique(strict_report(oc))
    isempty(found) && return nothing
    path = get(ENV, "IRDIFF_STRICT_REPORT", "")
    if !isempty(path)
        sig = replace(string(tt), '\t' => ' ', '\n' => ' ')
        lock(_STRICT_REPORT_LOCK)
        try
            open(path, "a") do io
                for line in found
                    println(io, kind, '\t', sig, '\t', line)
                end
            end
        finally
            unlock(_STRICT_REPORT_LOCK)
        end
    end
    msg = "IRDiff strict check: the $(kind) of $(tt) is not static:\n  " *
          join(found, "\n  ")
    mode == "error" && error(msg)
    mode == "warn" && @warn msg maxlog=1000
    return nothing
end
