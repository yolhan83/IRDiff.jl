# `find_rules`: the rules of a call, and those that a derivative takes
using Test
using IRDiff
using ChainRulesCore
using LinearAlgebra
import EnzymeCore
import EnzymeCore.EnzymeRules
import DifferentiationInterface as DI

_fr_chain(x::Float64) = x^3
function ChainRulesCore.rrule(::typeof(_fr_chain), x::Float64)
    return _fr_chain(x), d -> (NoTangent(), 3d * x^2)
end
_fr_both(x::Float64) = x^3
ChainRulesCore.rrule(::typeof(_fr_both), x::Float64) = (x^3, d -> (NoTangent(), 3d * x^2))
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_fr_both)}, ::Type, x::EnzymeCore.Annotation{Float64})
    y = EnzymeRules.needs_primal(config) ? _fr_both(x.val) : nothing
    return EnzymeRules.AugmentedReturn(y, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_fr_both)}, d::EnzymeCore.Active, tape,
        x::EnzymeCore.Annotation{Float64})
    return (3d.val * x.val^2,)
end
# A wrong rule for a function that has one in IRDiff, on a type of this file
struct _FrVector <: AbstractVector{Float64}
    v::Vector{Float64}
end
Base.size(x::_FrVector) = size(x.v)
Base.getindex(x::_FrVector, i::Int) = x.v[i]
function EnzymeRules.forward(
        ::EnzymeRules.FwdConfig, ::EnzymeCore.Const{typeof(sum)}, ::Type,
        x::EnzymeCore.Annotation{_FrVector}; dims = :)
    error("the rule of EnzymeRules is used")
end
_fr_imported(x::Float64) = _fr_both(x)
ChainRulesCore.rrule(::typeof(_fr_imported), x::Float64) = rrule(_fr_both, x)
IRDiff.@import_chainrule _fr_imported(::Float64)
_fr_ignored(x::Float64) = x^2
ChainRulesCore.rrule(::typeof(_fr_ignored), x::Float64) = (x^2, d -> (NoTangent(), 2d * x))
IRDiff.@ignore_rules _fr_ignored(::Float64)
_fr_forward(x::Float64) = x^2
ChainRulesCore.frule((_, d), ::typeof(_fr_forward), x::Float64) = (x^2, 2x * d)

@noinline _fr_inner(x) = _fr_chain(x[1]) + sum(abs2, x)
@noinline _fr_middle(x) = _fr_inner(x) * _fr_both(x[2])
_fr_outer(x) = _fr_middle(x) + sin(x[1]) + _fr_inner(2 .* x)
_fr_power(x, n) = n == 0 ? sum(x) : _fr_power(x .* x, n - 1)

_fr_sources(c) = [r.source for r in c.rules]
_fr_show(c) = sprint(show, MIME"text/plain"(), c)
function _fr_all(c, found = IRDiff.CallRules[])
    push!(found, c)
    foreach(d -> _fr_all(d, found), c.calls)
    return found
end

@testset "The rules of a call" begin
    forward = AutoIRDiffForward()
    for (f, backend, sources) in (
        (_fr_chain, AutoIRDiff(), [:ChainRules]), (_fr_chain, forward, [:code]),
        (_fr_forward, AutoIRDiff(), [:code]), (_fr_forward, forward, [:ChainRules]),
        (_fr_both, AutoIRDiff(), [:EnzymeRules, :ChainRules]),
        (_fr_both, AutoIRDiff(enzyme_rules = false), [:ChainRules]),
        (_fr_both, AutoIRDiff(chainrules_fallback = false), [:EnzymeRules]),
        (sin, AutoIRDiff(chainrules_fallback = false), [:IRDiff]),
        (sin, AutoIRDiffForward(chainrules_fallback = false), [:IRDiff]),
        # A rule imported by its name is used all the same
        (_fr_imported, AutoIRDiff(chainrules_fallback = false), [:ChainRules]),
        (_fr_imported, AutoIRDiff(), [:ChainRules]),
        (_fr_ignored, AutoIRDiff(), [:code, :ChainRules]),
        (_fr_power, AutoIRDiff(), [:code]),
        (sin, AutoIRDiff(), [:IRDiff, :ChainRules]), (sin, forward, [:IRDiff, :ChainRules]))
        args = f === _fr_power ? ([1.0], 2) : (0.5,)
        c = find_rules(f, args...; backend)
        @test _fr_sources(c) == sources
        @test [r.used for r in c.rules] == [true; falses(length(sources) - 1)]
        @test isempty(c.calls)
    end
    # The methods, to go to the rule
    chain, enzyme = find_rules(_fr_chain, 0.5).rules[1], find_rules(_fr_both, 0.5).rules[1]
    @test chain.method === which(rrule, (typeof(_fr_chain), Float64))
    @test enzyme.method.module === @__MODULE__
    @test find_rules(println, 0.5).rules[1].source === :inactive
    @test_throws MethodError find_rules(_fr_chain, "a")
    @test find_rules(sin, 0.5; backend = forward).mode === :forward
    @test occursin("1. EnzymeRules", _fr_show(find_rules(_fr_both, 0.5)))
    @test occursin("2. ChainRules", _fr_show(find_rules(_fr_both, 0.5)))
end

# IRDiff replaces some calls by its own functions before it looks for a rule: both reports must agree. They do not for a function
# that Julia inlines and that has a rule of ChainRules, such as `sort`: the rule is only used when it is differentiated itself.
@testset "One call, and the same call in some code" begin
    A, v = [2.0 0.3; 0.4 1.7], [0.5, 0.7]
    for backend in (AutoIRDiff(), AutoIRDiffForward()),
        (f, args...) in ((\, A, v), (*, A, A), (*, A, v), (sum, v), (sum, sin, v),
            (norm, v), (det, A), (inv, A), (maximum, v), (dot, v, v), (sin, 0.5),
            (_fr_both, 0.5), (_fr_ignored, 0.5))

        used = find_rules(f, args...; backend).rules[1].source
        c = find_rules((xs...) -> f(xs...), args...; backend, recursive = true,
            hide_irdiff = false)
        # Not there: it was replaced, or inlined when it has no rule in this mode
        found = filter(d -> d.f === f, c.calls)
        @test used === (isempty(found) ? (f in (_fr_ignored, _fr_both) ? :code : :IRDiff) :
               found[1].rules[1].source)
    end
end

@testset "The rules of IRDiff come before those of EnzymeRules" begin
    x, backend = [1.0, 2.0], AutoIRDiffForward()
    for c in (find_rules(sum, _FrVector(x); backend),
        find_rules(Core.kwcall, (; dims = 1), sum, _FrVector(x); backend))
        @test _fr_sources(c)[1:2] == [:IRDiff, :EnzymeRules]
    end
    @test DI.gradient(x -> 2sum(_FrVector(x)), backend, x) == [2, 2]
    @test DI.gradient(x -> 2sum(_FrVector(x); dims = 1)[1], backend, x) == [2, 2]
end

@testset "The rules that a derivative takes" begin
    x = [0.5, 0.7]
    c = find_rules(_fr_outer, x; recursive = true)
    @test c.f === _fr_outer && _fr_sources(c) == [:code]
    middle = only(filter(d -> d.f === _fr_middle, c.calls))
    @test Set(d.f for d in middle.calls) == Set([_fr_inner, _fr_both])
    @test only(filter(d -> d.f === _fr_both, middle.calls)).rules[1].source === :EnzymeRules
    inner = only(filter(d -> d.f === _fr_inner, c.calls))
    @test inner.calls[1].f === _fr_chain && _fr_sources(inner.calls[1]) == [:ChainRules]
    # A plan is described once
    @test inner.calls === only(filter(d -> d.f === _fr_inner, middle.calls)).calls
    @test count("shown above", _fr_show(c)) == 1

    # A call is hidden when IRDiff has the only rule: `sin` has another one
    own(d) = _fr_sources(d) == [:IRDiff]
    whole = find_rules(_fr_outer, x; recursive = true, hide_irdiff = false)
    @test !any(own, _fr_all(c)) && any(own, _fr_all(whole))
    @test any(d -> d.f === sin, c.calls)
    @test c.hidden == count(own, whole.calls) && whole.hidden == 0
    @test occursin("only a rule of IRDiff", _fr_show(c))
    @test !occursin("only a rule of IRDiff", _fr_show(whole))

    # The report does not depend on what was compiled before, nor changes the derivatives
    g = DI.gradient(_fr_outer, AutoIRDiff(chainrules_warn = false), x)
    @test _fr_show(find_rules(_fr_outer, x; recursive = true)) == _fr_show(c)
    @test DI.gradient(_fr_outer, AutoIRDiff(chainrules_warn = false), x) == g
    @test IRDiff._RULE_NOTES[] === nothing

    # The lines are aligned, short enough for a terminal, and the same with and without colors
    c = find_rules(x -> sum(_fr_chain.(x .* 2)) + _fr_outer(x), x; recursive = true)
    text = _fr_show(c)
    tree = filter(l -> occursin("─ ", l), split(text, '\n'))
    @test length(tree) > 5
    @test allequal(textwidth(first(split(l, r"(?<=·) "))) for l in tree)
    @test all(l -> textwidth(l) <= 110, tree)
    @test !any(endswith(' '), split(text, '\n'))
    @test occursin("_fr_chain.(…)", text) && !occursin("Broadcasted{", text)
    colored = sprint(show, MIME"text/plain"(), c; context = :color => true)
    @test colored != text && replace(colored, r"\e\[[0-9;]*m" => "") == text

    # Forward mode, with a function that calls itself
    c = find_rules(_fr_power, x, 2; recursive = true, backend = AutoIRDiffForward())
    @test any(d -> d.f === _fr_power, c.calls)
    # A broadcast follows the rule of its function, and keywords are shown as such
    c = find_rules(x -> sum(_fr_chain.(x); dims = 1)[1], x; recursive = true)
    @test any(d -> d.f === _fr_chain && d.rules[1].source === :ChainRules, _fr_all(c))
    c = find_rules(Core.kwcall, (; dims = 1), sum, x)
    @test startswith(_fr_show(c), "sum(::Vector{Float64}; dims), reverse mode")
    @test last(_fr_sources(c)) === :ChainRules
    # What cannot be differentiated says so, as the derivative does
    @test_throws ArgumentError find_rules(_fr_power, x, 2; recursive = true)
    @test IRDiff._RULE_NOTES[] === nothing
end
