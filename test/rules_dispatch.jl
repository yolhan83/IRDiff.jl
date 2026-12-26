# Rule dispatch, EnzymeRules/ChainRules priorities, ComponentArrays, and hvcat.
module RulesDispatchTests
using Test
using IRDiff
using LinearAlgebra
using JLArrays
using FiniteDifferences
using ForwardDiff
using ChainRulesCore
using EnzymeCore
import DifferentiationInterface as DI

const _AUDIT_FDM = central_fdm(5, 1)
# These tests check rules of ChainRules on purpose: no warning for them
const _AUDIT_R = AutoIRDiff(chainrules_warn = false)
const _AUDIT_F = AutoIRDiffForward(chainrules_warn = false)

@testset "hvcat of numbers" begin
    F, R = AutoIRDiffForward(), AutoIRDiff()
    x = [0.7, 1.3]
    for f in (x -> det([x[1] 1.0; 2.0 x[2]]), x -> sum([x[1] 2; 3 x[2]; x[2] 1] * x))
        g = FiniteDifferences.grad(_AUDIT_FDM, f, x)[1]
        H = FiniteDifferences.jacobian(_AUDIT_FDM, y -> DI.gradient(f, R, y), x)[1]
        @test DI.gradient(f, R, x) ≈ g
        @test DI.gradient(f, F, x) ≈ g
        for b in (DI.SecondOrder(F, R), DI.SecondOrder(R, F), DI.SecondOrder(F, F))
            @test DI.hessian(f, b, x)≈H rtol=1e-6
        end
    end
    @test_throws DimensionMismatch IRDiff._hvcat_loop((2, 1), 1.0, 2.0, 3.0)
end

# A rule of `EnzymeRules` may modify the arrays that it receives (`Duplicated`): the reverse of the code before the call
# needs their old values. A rule of ChainRules may not (as in Zygote); it may modify arrays of its own.
_audit_clear(y) = (a = y[1]; fill!(y, 0.0); 0.0 * a)
_audit_sum_sq(y) = (z = similar(y); z .= y .^ 2; sum(z))
function EnzymeCore.EnzymeRules.augmented_primal(
        config, ::EnzymeCore.Const{typeof(_audit_clear)},
        ::Type{<:EnzymeCore.Active}, y::EnzymeCore.Duplicated)
    r = _audit_clear(y.val)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        EnzymeCore.EnzymeRules.needs_primal(config) ? r : nothing, nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof(_audit_clear)},
        dret::EnzymeCore.Active, tape, y::EnzymeCore.Duplicated)
    fill!(y.dval, 0.0)
    return (nothing,)
end
function ChainRulesCore.rrule(::typeof(_audit_sum_sq), y)
    return _audit_sum_sq(y), d -> (NoTangent(), 2d .* y)
end

@testset "Rule for a function that modifies its argument" begin
    x = [1.0, 2.0, 3.0]
    @test DI.gradient(
        x -> (y = copy(x); s = sum(y .^ 2); s + _audit_clear(y)), AutoIRDiff(), x) ≈
          2x
    @test DI.gradient(x -> sum(x) + _audit_sum_sq(x), _AUDIT_R, x) ≈ 1 .+ 2x
end

# `enzyme_rules = false`: the rules of `EnzymeRules` of other packages are ignored, and the code is differentiated
_audit_twice(x) = 2x
function EnzymeCore.EnzymeRules.augmented_primal(
        config, ::EnzymeCore.Const{typeof(_audit_twice)},
        ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        EnzymeCore.EnzymeRules.needs_primal(config) ? 2x.val : nothing, nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof(_audit_twice)},
        dret::EnzymeCore.Active, tape, x::EnzymeCore.Active)
    return (5 * dret.val,)     # wrong on purpose: tells whether the rule was used
end
function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof(_audit_twice)},
        ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated)
    return EnzymeCore.Duplicated(2x.val, 5x.dval)
end

@testset "enzyme_rules = false" begin
    f(x) = sum(abs2, x) + _audit_twice(x[1])
    x = [1.0, 2.0]
    @test DI.gradient(f, AutoIRDiff(), x) ≈ [7.0, 4.0]
    @test DI.gradient(f, AutoIRDiff(; enzyme_rules = false), x) ≈ [4.0, 4.0]
    @test DI.gradient(f, AutoIRDiffForward(), x) ≈ [7.0, 4.0]
    @test DI.gradient(f, AutoIRDiffForward(; enzyme_rules = false), x) ≈ [4.0, 4.0]
    # The rules of IRDiff itself stay
    @test DI.gradient(
        x -> sum(abs2, [3.0 1.0; 1.0 2.0] \ x), AutoIRDiff(; enzyme_rules = false), x) ≈
          DI.gradient(x -> sum(abs2, [3.0 1.0; 1.0 2.0] \ x), AutoIRDiff(), x)
end

# Which rule is used: `@import_chainrule` before `EnzymeRules`, `@ignore_rules` for none. Each rule is wrong on purpose
# (the function is `2x`): the derivative tells which one is used.
for (name, k_enzyme, k_chain) in (
    (:_audit_rule_e, 5, 7), (:_audit_rule_i, 5, 7), (:_audit_rule_n, 5, 7))
    @eval begin
        $name(x) = 2x
        function EnzymeCore.EnzymeRules.augmented_primal(config,
                ::EnzymeCore.Const{typeof($name)}, ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active)
            return EnzymeCore.EnzymeRules.AugmentedReturn(
                EnzymeCore.EnzymeRules.needs_primal(config) ? 2x.val : nothing, nothing, nothing)
        end
        function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof($name)},
                dret::EnzymeCore.Active, tape, x::EnzymeCore.Active)
            return ($k_enzyme * dret.val,)
        end
        function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof($name)},
                ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated)
            return EnzymeCore.Duplicated(2x.val, $k_enzyme * x.dval)
        end
        ChainRulesCore.rrule(::typeof($name), x::Float64) = (
            2x, d -> (NoTangent(), $k_chain * d))
        ChainRulesCore.frule((_, dx), ::typeof($name), x::Float64) = (2x, $k_chain * dx)
    end
end
IRDiff.@import_chainrule _audit_rule_i
IRDiff.@ignore_rules _audit_rule_n

@testset "Rule priority: @import_chainrule, @ignore_rules" begin
    for (f, k) in ((_audit_rule_e, 5), (_audit_rule_i, 7), (_audit_rule_n, 2))
        g(x) = f(x[1]) + x[2]^2
        x = [1.0, 2.0]
        @test DI.gradient(g, AutoIRDiff(), x) ≈ [k, 4.0]
        @test DI.gradient(g, AutoIRDiffForward(), x) ≈ [k, 4.0]
    end
    @test IRDiff.ignores_rules(
        IRDiff.FuncRef(_audit_rule_n), IRDiff.TypeRef(Tuple{Float64}))
    @test !IRDiff.ignores_rules(
        IRDiff.FuncRef(_audit_rule_i), IRDiff.TypeRef(Tuple{Float64}))
end

# Structs whose constructor checks or changes its fields: a cotangent, built field by field, must not go through it
struct _CheckedPair
    p::Tuple{Float64,Float64}
    k::Float64
    _CheckedPair(p, k) = (p[1] > 0 || error("negative"); new(p, min(k, 1.0)))
end
struct _CheckedArray
    v::Vector{Float64}
    k::Float64
    _CheckedArray(v, k) = (k > 0 || error("negative"); new(v, k))
end
@noinline _read_checked(b::_CheckedPair) = b.k * b.p[1] - 3b.p[2]
@noinline _read_checked(b::_CheckedArray) = b.k * sum(b.v)
function ChainRulesCore.rrule(::typeof(_read_checked), b::_CheckedPair)
    T = Tuple{Float64,Float64}
    return _read_checked(b),
    d -> (ChainRulesCore.NoTangent(),
        ChainRulesCore.Tangent{_CheckedPair}(;
            p = ChainRulesCore.Tangent{T}(d * b.k, -3d), k = d * b.p[1]))
end
function ChainRulesCore.rrule(::typeof(_read_checked), b::_CheckedArray)
    return _read_checked(b),
    d -> (ChainRulesCore.NoTangent(),
        ChainRulesCore.Tangent{_CheckedArray}(;
            v = fill(d * b.k, length(b.v)), k = d * sum(b.v)))
end
_checked_pair(x) = _read_checked(_CheckedPair((x[1], x[2]), x[3]))
_checked_array(x) = _read_checked(_CheckedArray(x[1:2], x[3]))
@testset "Rules for structs with a constructor of their own" begin
    R = AutoIRDiff(chainrules_warn = false)
    @test DI.gradient(_checked_pair, R, [2.0, 3.0, -0.5]) == [-0.5, -3, 2]
    @test DI.gradient(_checked_pair, R, [5.0, 3.0, 0.5]) == [0.5, -3, 5]
    @test DI.gradient(_checked_array, R, [-2.0, -3.0, 0.5]) == [0.5, 0.5, -5]
end

struct _OrderedEndpoints
    a::Float64
    b::Float64
    function _OrderedEndpoints(a, b)
        a < b || throw(DomainError((a, b)))
        return new(a, b)
    end
end

@testset "Cotangents are independent of primal ordering" begin
    endpoints = _OrderedEndpoints(0.0, 1.0)
    d = ChainRulesCore.Tangent{_OrderedEndpoints}(; a = 2.0, b = -2.0)
    dx = IRDiff._active_tangent_to_value(endpoints, d)
    @test (dx.a, dx.b) == (2.0, -2.0)
end

for (name, widths) in ((:_audit_four, (4,)), (:_audit_eight, (8,)), (:_audit_both, (4, 8)))
    @eval $name(x) = x^2
    for w in widths
        @eval function EnzymeCore.EnzymeRules.forward(
                ::EnzymeCore.EnzymeRules.FwdConfig{A,B,$w},
                ::EnzymeCore.Const{typeof($name)}, ::Type{<:EnzymeCore.BatchDuplicated},
                x::EnzymeCore.BatchDuplicated{Float64,$w}) where {A,B}
            return EnzymeCore.BatchDuplicated(x.val^2, map(d -> $w * d, x.dval))
        end
    end
end

@testset "Automatic gradient width respects all rules" begin
    auto = AutoIRDiffForward()
    fixed = AutoIRDiffForward(chunksize = 12)
    loss(z) = _audit_both(sum(z))
    common(z) = _audit_four(z[1]) + _audit_both(z[end])
    conflict(z) = _audit_four(z[1]) + _audit_eight(z[end])
    for (n, w) in ((6, 4), (12, 8), (17, 8))
        x = ones(n)
        p = DI.prepare_gradient(loss, auto, x)
        @test length(p.seeds) == w
        @test DI.gradient(loss, p, auto, x) == fill(w, n)
        @test DI.gradient(loss, p, auto, -x) == fill(w, n)
    end
    x = ones(12)
    @test DI.pick_batchsize(auto, 12) === DI.pick_batchsize(fixed, 12)
    @test_throws IRDiff.EnzymeWidthError DI.prepare_gradient(loss, fixed, x)
    @test DI.gradient(loss, AutoIRDiffForward(chunksize = 4), x) == fill(4, 12)
    @test DI.gradient(common, auto, x) == [4; zeros(10); 4]
    @test_throws "No common automatic batch width" DI.prepare_gradient(conflict, auto, x)
    @test_throws IRDiff.EnzymeWidthError DI.pushforward(loss, auto, x, (x, x))
end

@noinline _audit_noinline_constant(x) = x * x
function EnzymeCore.EnzymeRules.inactive_noinl(
        ::typeof(_audit_noinline_constant), ::Float64)
    nothing
end

@inline _audit_width_two(x) = x * x
function EnzymeCore.EnzymeRules.forward(
        ::EnzymeCore.EnzymeRules.FwdConfig{A,B,2},
        ::EnzymeCore.Const{typeof(_audit_width_two)},
        ::Type{<:EnzymeCore.BatchDuplicated},
        x::EnzymeCore.BatchDuplicated{Float64,2}) where {A,B}
    return EnzymeCore.BatchDuplicated(x.val^2, map(d -> 23d, x.dval))
end

@inline _audit_lane(x) = x * x
function EnzymeCore.EnzymeRules.forward(
        ::EnzymeCore.EnzymeRules.FwdConfig{A,B,1},
        ::EnzymeCore.Const{typeof(_audit_lane)}, ::Type{<:EnzymeCore.Duplicated},
        x::EnzymeCore.Duplicated{Float64}) where {A,B}
    return EnzymeCore.Duplicated(x.val^2, 13 * x.dval)
end

@noinline _audit_writes(x) = (x[1] += 1; x[1])
function EnzymeCore.EnzymeRules.forward(
        config, ::EnzymeCore.Const{typeof(_audit_writes)},
        ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated{Vector{Float64}})
    return EnzymeCore.Duplicated(_audit_writes(x.val), x.dval[1])
end

@testset "EnzymeRules inlining and width" begin
    x = [3.0]
    dirs = ([1.0], [2.0])
    f(z) = _audit_width_two(z[1])
    g(z) = _audit_noinline_constant(z[1]) + z[1]
    b = AutoIRDiffForward()
    @test_throws IRDiff.EnzymeWidthError DI.pushforward(f, b, x, (dirs[1],))
    @test DI.pushforward(f, b, x, dirs) == (23.0, 46.0)
    @test_throws IRDiff.EnzymeWidthError DI.pushforward(f, b, x, (dirs..., x))
    @test DI.pushforward(f, AutoIRDiffForward(enzyme_rules = false), x, dirs) == (6.0, 12.0)
    @test DI.pushforward(g, b, x, dirs) == (1.0, 2.0)
    @test DI.gradient(g, AutoIRDiff(), x) == [1.0]
    h(z) = _audit_lane(z[1])
    p = @test_logs (:warn, r"width 2.*scalar rule") DI.prepare_pushforward(h, b, x, dirs)
    @test_logs begin
        @test DI.pushforward(h, p, b, x, dirs) == (13.0, 26.0)
        @test DI.pushforward(h, p, b, x, reverse(dirs)) == (26.0, 13.0)
    end
    @test_throws ArgumentError DI.pushforward(_audit_writes, b, x, dirs)
    @test x == [3.0]
end

# A rule of `EnzymeRules` reads `overwritten(config)`: one entry for the function and for each argument, as in Enzyme
_audit_ow(x, y) = x * y
function EnzymeCore.EnzymeRules.augmented_primal(
        config, ::EnzymeCore.Const{typeof(_audit_ow)},
        ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active, y::EnzymeCore.Active)
    length(EnzymeCore.EnzymeRules.overwritten(config)) == 3 || error("overwritten")
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        EnzymeCore.EnzymeRules.needs_primal(config) ? x.val * y.val : nothing, nothing,
        EnzymeCore.EnzymeRules.overwritten(config)[2] ? x.val : nothing)
end
function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof(_audit_ow)},
        dret::EnzymeCore.Active, tape, x::EnzymeCore.Active, y::EnzymeCore.Active)
    return (y.val * dret.val, x.val * dret.val)
end
@testset "overwritten(config) for a rule of EnzymeRules" begin
    @test DI.gradient(x -> _audit_ow(x[1], x[2]), AutoIRDiff(), [3.0, 2.0]) ≈ [2.0, 3.0]
end

# Deliberately distinct factors reveal which rule ran (scalar, batch or Julia body).
for (name, declared) in ((:_audit_kw_on, true), (:_audit_kw_off, false))
    @eval begin
        $name(x; scale = 1.0, offset = 0, shift = 0) = scale * x + offset + shift
        function EnzymeCore.EnzymeRules.augmented_primal(
                config, ::EnzymeCore.Const{typeof($name)},
                ::Type{<:EnzymeCore.Active}, x::EnzymeCore.Active; scale = 1.0)
            return EnzymeCore.EnzymeRules.AugmentedReturn(
                EnzymeCore.EnzymeRules.needs_primal(config) ? scale * x.val : nothing,
                nothing, nothing)
        end
        function EnzymeCore.EnzymeRules.reverse(config, ::EnzymeCore.Const{typeof($name)},
                dret::EnzymeCore.Active, tape, x::EnzymeCore.Active; scale = 1.0)
            return (100 * scale * dret.val,)
        end
        function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof($name)},
                ::Type{<:EnzymeCore.Duplicated}, x::EnzymeCore.Duplicated; scale = 1.0, shift = 0)
            return EnzymeCore.Duplicated(scale * x.val + shift, 100 * scale * x.dval)
        end
        $declared && (function EnzymeCore.EnzymeRules.inactive_kwarg(
                ::typeof($name), args...; kwargs...)
            nothing
        end)
    end
end

function EnzymeCore.EnzymeRules.forward(config, ::EnzymeCore.Const{typeof(_audit_kw_off)},
        ::Type{<:EnzymeCore.BatchDuplicated}, x::EnzymeCore.BatchDuplicated; scale = 1.0)
    return EnzymeCore.BatchDuplicated(scale * x.val, map(d -> 200 * scale * d, x.dval))
end

@testset "EnzymeRules keyword dispatch" begin
    x = [3.0, 1.0]
    for b in (AutoIRDiff(), AutoIRDiffForward())
        @test DI.gradient(x -> _audit_kw_on(x[1]; scale = 2.0) + x[2], b, x) ≈ [200.0, 1.0]
        @test DI.gradient(x -> _audit_kw_off(x[1]; scale = 2.0) + x[2], b, x) ≈ [2.0, 1.0]
        @test DI.gradient(x -> _audit_kw_off(x[1]; scale = x[2]), b, x) ≈ [1.0, 3.0]
        @test DI.gradient(x -> _audit_kw_off(x[1]; offset = 2), b, x) ≈ [1.0, 0.0]
    end
    dirs = ([1.0, 1.0], [2.0, 4.0])
    b = AutoIRDiffForward()
    @test DI.gradient(x -> _audit_kw_off(x[1]; scale = 2), AutoIRDiff(), x) == [200.0, 0.0]
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = 2), b, x, (dirs[1],)) == (200.0,)
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = 2, shift = 3), b, x, dirs) ==
          (200.0, 400.0)
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = 2), b, x, dirs) == (400.0, 800.0)
    @test DI.pushforward(x -> _audit_kw_on(x[1]; scale = 2), b, x, dirs) == (200.0, 400.0)
    @test DI.pushforward(x -> _audit_kw_off(x[1]; scale = x[2]), b, x, dirs) == (4.0, 14.0)
    for backend in (
        AutoIRDiff(; enzyme_rules = false), AutoIRDiffForward(; enzyme_rules = false))
        @test DI.gradient(x -> _audit_kw_off(x[1]; scale = 2), backend, x) ≈ [2.0, 0.0]
    end
end

# Rules of the form that `Enzyme.@import_rrule` writes: every annotation is a type variable, and the rule gives a shadow in a `Ref`
# whenever the configuration asks for one. The factor 10 tells that the rule is used.
import EnzymeCore.EnzymeRules
_audit_imported(x::Float64) = x^2
_audit_imported(x::Vector{Float64}) = x .^ 2
function EnzymeRules.augmented_primal(config, f::FA, ::Type{R}, x::AN;
        kwargs...) where {R,FA<:EnzymeCore.Annotation{<:typeof(_audit_imported)},
        AN<:EnzymeCore.Annotation{<:Union{Float64,Vector{Float64}}}}
    y = f.val(x.val)
    shadow = !EnzymeRules.needs_shadow(config) ? nothing :
             y isa Number ? Ref(zero(y)) : zero(y)
    tape = (shadow, copy(x.val))
    return EnzymeRules.augmented_rule_return_type(config, R){typeof(tape)}(y, shadow, tape)
end
function EnzymeRules.reverse(config, ::FA, d::EnzymeCore.Active, tape, x::AN;
        kwargs...) where {FA<:EnzymeCore.Annotation{<:typeof(_audit_imported)},
        AN<:EnzymeCore.Annotation{Float64}}
    return (x isa EnzymeCore.Active ? 20 * tape[2] * d.val : nothing,)
end
function EnzymeRules.reverse(config, ::FA, ::Type{<:EnzymeCore.Duplicated}, tape, x::AN;
        kwargs...) where {FA<:EnzymeCore.Annotation{<:typeof(_audit_imported)},
        AN<:EnzymeCore.Annotation{Vector{Float64}}}
    x isa EnzymeCore.Const || (x.dval .+= 20 .* tape[2] .* tape[1])
    return (nothing,)
end

@testset "EnzymeRules made by a macro" begin
    x = [0.5, 0.7]
    for (f, expected) in ((x -> _audit_imported(x[1]), [10.0, 0.0]),
        (x -> sum(_audit_imported(x)), 20x), (x -> sum(_audit_imported.(x)), 20x),
        (x -> _audit_imported(x[1]) * _audit_imported(3.0), [90.0, 0.0]))
        @test DI.gradient(f, AutoIRDiff(), x) ≈ expected
    end
    rule = find_rules(_audit_imported, 0.5).rules[1]
    @test rule.source === :EnzymeRules && rule.used
end

# The result of an `rrule` that shares the memory of an argument, and in which the code writes later: the rule does not
# see the write. An explicit error, which names `@ignore_rules`; with it, the code of the function is differentiated.
_audit_first2(x) = view(x, 1:2)
function ChainRulesCore.rrule(::typeof(_audit_first2), x)
    pb(dy) = (NoTangent(), [unthunk(dy); zeros(length(x) - 2)])
    return _audit_first2(x), pb
end
_audit_fresh2(x) = x[1:2]
function ChainRulesCore.rrule(::typeof(_audit_fresh2), x)
    pb(dy) = (NoTangent(), [unthunk(dy); zeros(length(x) - 2)])
    return _audit_fresh2(x), pb
end
_audit_view_write(x) = (w = copy(x); _audit_first2(w)[1] = x[3] * 3; sum(w .^ 2))

@testset "rrule whose result shares the memory of an argument" begin
    x = [0.7, 1.3, -0.4]
    # Read only: the rule applies
    @test DI.gradient(x -> sum(_audit_first2(x) .^ 2), _AUDIT_R, x) ≈ [1.4, 2.6, 0.0]
    # A new array, in which the code writes: the rule applies
    @test DI.gradient(
        x -> (y = _audit_fresh2(x); y[1] = x[3]; sum(y .^ 2)), _AUDIT_R, x) ≈
          [0.0, 2.6, -0.8]
    err = try
        DI.gradient(_audit_view_write, _AUDIT_R, x)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("@ignore_rules", err.msg) &&
          occursin("_audit_first2", err.msg)
    IRDiff.@ignore_rules _audit_first2(::Vector{Float64})
    @test DI.gradient(_audit_view_write, AutoIRDiff(), x) ≈ [0.0, 2.6, 20 * -0.4]
end

# ComponentArrays: its rules for ChainRules, written for Zygote, do not see a write in the array; the extension of
# IRDiff ignores them, and the code is differentiated
using ComponentArrays: ComponentArrays, ComponentVector, getdata
const _AUDIT_U = ComponentVector(a = 0.7, b = [1.3, -0.4], c = (d = 0.5, e = [0.2, 0.9]))
const _AUDIT_W = [1.0 0.5; -0.3 2.0]
const _AUDIT_CA = [
    "fields" => u -> u.a * sum(u.b) + u.c.d^2 * u.c.e[2],
    "matrix times a field" => u -> sum(_AUDIT_W * u.b .+ u.c.e) * u.a,
    "write in a field" => u -> (w = copy(u); w.b[1] = w.a * 3; w.c.d = u.b[2]; sum(w .^ 2)),
    "write in the data" => u -> (w = copy(u); getdata(w)[1] = u.b[2] * 3; sum(w .^ 2)),
    "similar" => u -> (w = similar(u); w .= 2 .* u; w.a * sum(w.c.e))
]

@testset "ComponentArrays" begin
    FR = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff())
    @testset "$name" for (name, f) in _AUDIT_CA
        g = grad(central_fdm(5, 1), f, _AUDIT_U)[1]
        @test DI.gradient(f, AutoIRDiff(), _AUDIT_U) ≈ g
        @test DI.gradient(f, AutoIRDiffForward(), _AUDIT_U) ≈ g
        @test DI.hessian(f, FR, _AUDIT_U) ≈
              jacobian(
            central_fdm(5, 1), v -> DI.gradient(f, AutoIRDiffForward(), v), _AUDIT_U)[1]
    end
end

# A rule of ChainRules of another package, taken without `@import_chainrule`: one warning, which names
# `@ignore_rules`; none with `chainrules_warn = false` or for a rule named with `@import_chainrule`
_audit_warn_sq(x) = x^2
function ChainRulesCore.rrule(::typeof(_audit_warn_sq), x)
    (_audit_warn_sq(x), dy -> (NoTangent(), 2x * dy))
end
ChainRulesCore.frule((_, dx), ::typeof(_audit_warn_sq), x) = (_audit_warn_sq(x), 2x * dx)
_audit_warn_imp(x) = x^2
function ChainRulesCore.rrule(::typeof(_audit_warn_imp), x)
    (_audit_warn_imp(x), dy -> (NoTangent(), 2x * dy))
end
IRDiff.@import_chainrule _audit_warn_imp(::Float64)

@testset "Warning for a rule of ChainRules" begin
    x = [3.0, 1.0]
    f = x -> _audit_warn_sq(x[1]) + x[2]
    @test_logs (:warn, r"@ignore_rules .*_audit_warn_sq\(::Float64\)") DI.gradient(
        f, AutoIRDiff(), x)
    @test_logs (:warn, r"`frule` of `.*_audit_warn_sq") DI.gradient(
        f, AutoIRDiffForward(), x)
    g = x -> _audit_warn_sq(x[1]) * x[2]
    @test_logs DI.gradient(g, AutoIRDiff(chainrules_warn = false), x)
    @test_logs DI.gradient(x -> _audit_warn_imp(x[1]), AutoIRDiff(), x)
end

# An `rrule` whose result has another type than that of the call (NNlib gives an array for `broadcasted(relu, x)`):
# an explicit error, which names `@ignore_rules`
_audit_pair(x) = (x[1], x[2] * 2)
function ChainRulesCore.rrule(::typeof(_audit_pair), x)
    return [x[1], x[2] * 2], dy -> (NoTangent(), [dy[1], 2 * dy[2]])
end

@testset "rrule whose result has another type" begin
    x = [0.7, 1.3]
    f = x -> (p = _audit_pair(x); p[1] * p[2])
    err = try
        DI.gradient(f, AutoIRDiff(chainrules_warn = false), x)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("@ignore_rules ", err.msg) &&
          occursin("_audit_pair(::Array)", err.msg)
    IRDiff.@ignore_rules _audit_pair(::Vector{Float64})
    @test DI.gradient(f, AutoIRDiff(), x) ≈ [2.6, 1.4]
end

# Forward mode: a reduction with `dims` and an `init` of the type of the numbers (NNlib for `softmax`), or with an
# operator of `FastMath`
@testset "Reduction with dims and init in forward mode" begin
    x = collect(range(-1.3, 1.7; length = 12))
    fs = [x -> sum(maximum(reshape(x, 3, 4); dims = 1, init = -Inf) .^ 2),
        x -> sum(Base.FastMath.@fastmath maximum(reshape(x, 3, 4); dims = 2)),
        x -> sum(sum(reshape(x, 3, 4) .^ 2; dims = 1, init = 0.0))]
    for f in fs, b in (AutoIRDiffForward(), AutoIRDiffForward(chunksize = 3))
        @test DI.gradient(f, b, x) ≈ grad(central_fdm(5, 1), f, x)[1]
    end
end

end # module
