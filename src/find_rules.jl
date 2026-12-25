#=============================================================================
 Which rules exist for a call, and which ones a derivative takes
=============================================================================#

"""
    AvailableRule

One way to differentiate a call, in the result of [`find_rules`](@ref):
- `source`: `:inactive` (no derivative), `:IRDiff`, `:EnzymeRules`, `:ChainRules`, or `:code` when IRDiff differentiates the code of
  the function;
- `used`: whether IRDiff takes it;
- `method`: the method that defines the rule, or `nothing`.
"""
struct AvailableRule
    source::Symbol
    used::Bool
    method::Union{Nothing,Method}
end

"""
    CallRules

Result of [`find_rules`](@ref) for the call of `f` with arguments of types `argtypes`:
- `rules`: a vector of [`AvailableRule`](@ref). The first one is the one that IRDiff uses;
- `calls`: with `recursive = true`, the `CallRules` of the calls made by the code of `f`;
- `hidden`: the number of these calls that are left out, because they only have a rule of IRDiff;
- `mode`: `:reverse` or `:forward`.
"""
struct CallRules
    f::Any
    argtypes::Type
    rules::Vector{AvailableRule}
    calls::Vector{CallRules}
    hidden::Int
    mode::Symbol
end

const _RULE_SOURCES = Dict(:inactive => :inactive, :rule => :IRDiff, :primitive => :IRDiff,
    :enzyme => :EnzymeRules, :transposed_enzyme => :EnzymeRules, :chainrule => :ChainRules,
    :transposed_chainrule => :ChainRules, :recurse => :code)

"""
    find_rules(f, args...; backend = AutoIRDiff(), recursive = false, hide_irdiff = true) -> CallRules

The rules that exist for the call `f(args...)`, the one that IRDiff uses to differentiate it first. The others follow in the order of priority of
[Which rule is used](@ref). `f` is not called. With `backend = AutoIRDiffForward()`, the rules are those of the forward mode. The
rules that the options of `backend` turn off (`enzyme_rules = false`, `chainrules_fallback = false`) are left out.

With `recursive = true`, the derivative of `f(args...)` is compiled, and the result also has the calls made by the code of `f` and
of the functions that it calls, with the rule that IRDiff took for each of them. A small function that Julia inlines does not
appear, but the calls that it makes do. The calls on constants and the operations of the language, such as the reads
of an array, are left out. So are the calls for which the only rule is that of IRDiff, unless `hide_irdiff = false`.

# Examples

```julia
find_rules(sin, 1.0)
find_rules(loss, model, x; recursive = true)

find_rules(sin, 1.0).rules[1].source    # :IRDiff
```
"""
function find_rules(
        f, args...; backend::Union{AutoIRDiff,AutoIRDiffForward} = AutoIRDiff(),
        recursive::Bool = false, hide_irdiff::Bool = true)::CallRules
    # The report says which rules of ChainRules are used
    config = _derived_config(IRDiffConfig(backend); chainrules_warn = false)
    fn, xs = _unwrap_arg(f), map(_unwrap_arg, args)
    argtypes = Tuple{map(Core.Typeof, xs)...}
    hasmethod(fn, argtypes) || throw(MethodError(fn, xs))
    kind = _call_strategy(FuncRef(fn), TypeRef(argtypes), config)
    recursive && kind === :recurse ||
        return _call_rules(FuncRef(fn), TypeRef(argtypes), kind, config, CallRules[], 0)
    notes = _RuleNotes()
    acts = map(_arg_activity, args)
    # A closure is constant, as in a gradient
    Base.ScopedValues.with(_RULE_NOTES => notes) do
        config.forward ?
        _checked_forward_plan(Tuple{Core.Typeof(fn),argtypes.parameters...},
            (false, map(!=(ACT_CONST), acts)...), config) :
        get_or_compile_plan(fn, argtypes, (ACT_CONST, acts...), config)
    end
    return _call_rules(
        only(notes.calls[1]), notes, config, hide_irdiff, Dict{Int,Vector{CallRules}}())
end

# What IRDiff does when it differentiates `f` itself. The reverse mode first replaces some calls by a function of IRDiff, whatever
# their other rules: `A \ b` by `_solve_dense(A, b)`.
function _call_strategy(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig)::Symbol
    config.forward && return resolve_forward_rule(f, argtypes.type, config)
    kind = resolve_call_rule(f, argtypes, config)
    kind === :recurse && return kind
    tt = TypeRef(Tuple{Core.Typeof(f.f),_params(argtypes.type)...})
    R = TypeRef(infer_return_type(f, argtypes.type, get_world_counter()))
    sci = _single_call_sci(f, tt, R)
    rewrite_calls!(sci, _map_types(widen_type, sci.argtypes), config)
    stmts = sci.entry.body.stmts
    kept = length(stmts) == 1 && _extract_call(_statement(stmts[1])).fn.f === f.f
    return kept ? kind : :rule
end

# The calls of a plan are shared by all the calls that have this plan
function _call_rules(
        noted::_NotedCall, notes::_RuleNotes, config::IRDiffConfig, hide::Bool,
        known::Dict{Int,Vector{CallRules}})::CallRules
    noted.plan == 0 &&
        return _call_rules(noted.f, noted.argtypes, noted.kind, config, CallRules[], 0)
    all = notes.calls[noted.plan]
    calls = get(known, noted.plan, nothing)
    if calls === nothing
        calls = CallRules[_call_rules(c, notes, config, hide, known) for c in all]
        hide && filter!(!_has_only_own_rule, calls)
        known[noted.plan] = calls
    end
    return _call_rules(noted.f, noted.argtypes, noted.kind, config, calls,
        length(all) - length(calls))
end
function _has_only_own_rule(c::CallRules)
    isempty(c.calls) && length(c.rules) == 1 &&
        c.rules[1].source === :IRDiff
end
function _call_rules(f::FuncRef, argtypes::TypeRef, kind::Symbol, config::IRDiffConfig,
        calls::Vector{CallRules}, hidden::Int)::CallRules
    used = _RULE_SOURCES[kind]
    found = _existing_rules(f, argtypes, config, used)
    k = findfirst(r -> r[1] === used, found)
    rules = [AvailableRule(used, true, k === nothing ? nothing : found[k][2])]
    for (source, method) in found
        source === used || push!(rules, AvailableRule(source, false, method))
    end
    return CallRules(
        f.f, argtypes.type, rules, calls, hidden, config.forward ? :forward : :reverse)
end

# The rules that the options of the backend allow, in the order of priority
function _existing_rules(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig, used::Symbol)
    found = Tuple{Symbol,Union{Nothing,Method}}[]
    forward = config.forward && !config.reverse_rules
    is_enzyme_inactive(f, argtypes) && push!(found, (:inactive, nothing))
    own = config.forward ? has_forward_rule(f, argtypes) :
          has_rule(f, argtypes) || has_primitive_rule(f, argtypes.type)
    own && push!(found, (:IRDiff, nothing))
    # The rules of a call with keywords, `kwcall(keywords, f, args...)`, are those of `f` that accept them
    keywords = TypeRef(Nothing)
    if f.f === Core.kwcall
        types = _params(argtypes.type)
        Base.issingletontype(types[2]) || return found
        keywords, f = TypeRef(types[1]), FuncRef(types[2].instance)
        argtypes = TypeRef(Tuple{types[3:end]...})
    end
    enzyme = forward ?
             _enzyme_forward_rule(f, argtypes, !config.enzyme_rules, keywords, 0) :
             config.enzyme_rules ? _enzyme_rule(f, argtypes, keywords) : nothing
    enzyme === nothing || push!(found, (:EnzymeRules, enzyme))
    imported = is_imported_chainrule(f, argtypes)
    imported || config.chainrules_fallback || return found
    imported || !(forward ? _frule_declines(f, argtypes) : _rrule_declines(f, argtypes)) ||
        return found
    F, ts = Core.Typeof(f.f), _params(argtypes.type)
    find = forward ? _concrete_frule : _concrete_rrule
    heads = forward ? ((Tuple,), (IRDiffForwardRuleConfig, Tuple)) :
            ((), (IRDiffRuleConfig,))
    for head in heads
        m = find(TypeRef(Tuple{head...,F,ts...}), length(head) + 2, false)
        m === nothing && continue
        keywords.type === Nothing || _accepts_keywords(m, keywords) || continue
        push!(found, (:ChainRules, m))
        break
    end
    # A rule imported by its name comes first
    imported &&
        sort!(found; by = r -> r[1] === :ChainRules ? 1 : 2, alg = Base.Sort.DEFAULT_STABLE)
    return found
end

#=
 Display. It reads as well without colors, which are those that every terminal has.
=#

const _SOURCE_STYLES = (
    IRDiff = ("IRDiff", :green), EnzymeRules = ("EnzymeRules", :magenta),
    ChainRules = ("ChainRules", :cyan), code = ("its code", :yellow),
    inactive = ("no derivative", :light_black))
const _LABEL_WIDTH = 60

_clip(s::String, n::Int) = textwidth(s) <= n ? s : string(first(s, n - 1), "…")
function _function_name(@nospecialize(f))
    f isa Function && return string(nameof(f))
    return f isa Type ? _clip(sprint(show, f; context = :compact => true), 40) :
           string(nameof(typeof(f)))
end
# The types of broadcasts and closures may take pages
function _short_type(@nospecialize(T))
    if T isa DataType && T <: Base.Broadcast.Broadcasted
        F = fieldtype(T, :f)
        F <: _Derived && (F = fieldtype(F, :f))
        return string(Base.issingletontype(F) ? _function_name(F.instance) : "f", ".(…)")
    end
    T isa DataType && T <: Function && Base.issingletontype(T) &&
        return _function_name(T.instance)
    return string("::", _clip(sprint(show, T; context = :compact => true), 40))
end
function _call_label(c::CallRules)::String
    f, types, keywords = c.f, collect(Any, _params(c.argtypes)), ""
    if f === Core.kwcall     # `kwcall(keywords, f, args...)`
        keywords = string("; ", join(fieldnames(types[1]), ", "))
        F = types[2]
        f = Base.issingletontype(F) ? F.instance : F
        types = types[3:end]
    end
    return string(
        _function_name(f), "(", join(map(_short_type, types), ", "), keywords, ")")
end
function _print_source(io::IO, r::AvailableRule, width::Int = 0)
    name, color = _SOURCE_STYLES[r.source]
    printstyled(io, name; color, bold = r.used)
    print(io, " "^max(0, width - textwidth(name)))
    return nothing
end
function _rule_place(r::AvailableRule)::String
    m = r.method
    return m === nothing ? "" :
           string(m.module, ", ", basename(string(m.file)), ":", m.line)
end
_print_faint(io::IO, s) = printstyled(io, s; color = :light_black)

function Base.show(io::IO, c::CallRules)
    print(io, _call_label(c), ": ")
    _print_source(io, c.rules[1])
    return nothing
end
function Base.show(io::IO, ::MIME"text/plain", c::CallRules)
    printstyled(io, _call_label(c); bold = true)
    _print_faint(io, ", $(c.mode) mode")
    if isempty(c.calls) && c.hidden == 0
        for (k, r) in enumerate(c.rules)
            print(io, "\n  ", k, ". ")
            place = _rule_place(r)
            _print_source(io, r, isempty(place) && !r.used ? 0 : 13)
            r.used ? print(io, "  used") : isempty(place) || print(io, "      ")
            isempty(place) || _print_faint(io, "  " * place)
        end
        return nothing
    end
    lines = _TreeLine[]
    hidden = c.hidden + _tree_lines!(lines, c.calls, "", Base.IdSet{Vector{CallRules}}())
    width = maximum(l -> textwidth(l.branch) + textwidth(l.label), lines; init = 0)
    for l in lines
        print(io, "\n")
        _print_faint(io, l.branch)
        print(io, l.label, " ")
        _print_faint(io, "·"^(width + 2 - textwidth(l.branch) - textwidth(l.label)))
        print(io, " ")
        place = l.again ? "(shown above)" : _rule_place(l.call.rules[1])
        _print_source(io, l.call.rules[1], isempty(place) ? 0 : 13)
        isempty(place) || _print_faint(io, "  " * place)
    end
    print(io, "\n")
    for source in keys(_SOURCE_STYLES)
        n = count(l -> l.call.rules[1].source === source, lines)
        n == 0 && continue
        print(io, "\n  ", lpad(n, 3), "  ")
        _print_source(io, AvailableRule(source, true, nothing))
    end
    if hidden > 0
        print(io, "\n  ", lpad(hidden, 3), "  ")
        _print_faint(io, "hidden, only a rule of IRDiff: `hide_irdiff = false` shows them")
    end
    return nothing
end

struct _TreeLine
    branch::String
    label::String
    call::CallRules
    again::Bool     # its calls are already in the tree
end
# Returns the number of calls that are hidden below these ones
function _tree_lines!(lines::Vector{_TreeLine}, calls::Vector{CallRules}, indent::String,
        shown::Base.IdSet{Vector{CallRules}})::Int
    hidden = 0
    for (k, c) in enumerate(calls)
        last = k == length(calls)
        again = c.calls in shown
        branch = string(indent, last ? "└─ " : "├─ ")
        label = _clip(_call_label(c), max(20, _LABEL_WIDTH - textwidth(branch)))
        push!(lines, _TreeLine(branch, label, c, again && !isempty(c.calls)))
        again && continue
        push!(shown, c.calls)
        hidden += c.hidden +
                  _tree_lines!(lines, c.calls, indent * (last ? "   " : "│  "), shown)
    end
    return hidden
end
