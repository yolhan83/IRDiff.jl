# Regression tests for all cases uncovered in the 2026-12-16 code audit (CODE_AUDIT.md)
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

# Module-level helpers for rule / name-shadowing / EnzymeRules / inactive_type tests
@noinline _audit_throw_dart(x) = x^3

struct _AuditMixed
    a::Float64
    v::Vector{Float64}
end
# Nested immutable structs: inference used to give up on the recursion over their fields
struct _AuditLeaf
    a::Float64
    n::Int
end
struct _AuditNest
    x::_AuditLeaf
    y::Tuple{_AuditLeaf,Float32}
end
struct _AuditBuffers
    v::Vector{Float64}
    leaf::_AuditLeaf
end
struct _AuditTwoBuffers
    v::Vector{Float64}
    w::Vector{Float64}
end
@noinline _audit_er_mixed(m::_AuditMixed) = m.a * sum(m.v)
function EnzymeCore.EnzymeRules.augmented_primal(
        ::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_audit_er_mixed)},
        ::Type{<:EnzymeCore.Active},
        m::EnzymeCore.MixedDuplicated{_AuditMixed}
)
    return EnzymeCore.EnzymeRules.AugmentedReturn(_audit_er_mixed(m.val), nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfigWidth{1},
        ::EnzymeCore.Const{typeof(_audit_er_mixed)},
        dr::EnzymeCore.Active,
        ::Nothing,
        m::EnzymeCore.MixedDuplicated{_AuditMixed}
)
    da = dr.val * sum(m.val.v)
    m.dval[].v .+= dr.val * m.val.a
    m.dval[] = _AuditMixed(m.dval[].a + da, m.dval[].v)
    return (nothing,)
end

module _AuditShadowBase
using ChainRulesCore
for fn in (:length, :size, :getindex, :axes, :eltype, :iterate, :foo)
    @eval begin
        $fn(x::Float64) = 2x
        ChainRulesCore.rrule(::typeof($fn), x::Float64) = (
            2x, d -> (NoTangent(), 100.0 * d))
        ChainRulesCore.frule((_, dx), ::typeof($fn), x::Float64) = (2x, 100.0 * dx)
    end
end
end

struct _AuditPair
    a::Float64
    b::Float64
end
Base.getindex(p::_AuditPair, i::Int) = i == 1 ? p.a : p.b
function ChainRulesCore.rrule(::typeof(getindex), p::_AuditPair, i::Int)
    return (
        p[i], d -> (NoTangent(), Tangent{_AuditPair}(a = 100.0 * d, b = 0.0), NoTangent()))
end
function ChainRulesCore.frule((_, dp, _), ::typeof(getindex), p::_AuditPair, i::Int)
    return (p[i], 100.0 * dp.a)
end

_audit_bang!(x) = x^2
ChainRulesCore.rrule(::typeof(_audit_bang!), x) = (x^2, d -> (NoTangent(), 100.0 * d))
ChainRulesCore.frule((_, dx), ::typeof(_audit_bang!), x) = (x^2, 100.0 * dx)

module _AuditImportLib
using ChainRulesCore
q!(x) = x^2
ChainRulesCore.rrule(::typeof(q!), x) = (x^2, d -> (NoTangent(), 100.0 * d))
end
_audit_import_caller(x) = _AuditImportLib.q!(x) + 0.0

struct _AuditInactiveCfg
    a::Float64
end
EnzymeCore.EnzymeRules.inactive_type(::Type{_AuditInactiveCfg}) = true

@testset "Code Audit Regressions" begin
    w4 = [1.0, 2.0, 3.0, 4.0]
    x4 = [0.3, 0.5, 0.7, 0.9]

    function check_both(f, x; ref = nothing, second_order = false)
        r = ref === nothing ? FiniteDifferences.grad(_AUDIT_FDM, f, x)[1] : ref
        gr = DI.gradient(f, _AUDIT_R, x)
        gf = DI.gradient(f, _AUDIT_F, x)
        @test Array(gr)≈Array(r) rtol=1e-6 atol=1e-7
        @test Array(gf)≈Array(r) rtol=1e-6 atol=1e-7
        # Prepared twice at two different points
        pr = DI.prepare_gradient(f, _AUDIT_R, x)
        pf = DI.prepare_gradient(f, _AUDIT_F, x)
        @test Array(DI.gradient(f, pr, _AUDIT_R, x))≈Array(r) rtol=1e-6 atol=1e-7
        @test Array(DI.gradient(f, pf, _AUDIT_F, x))≈Array(r) rtol=1e-6 atol=1e-7
        x2 = x .+ 0.13
        r2 = ref === nothing ? FiniteDifferences.grad(_AUDIT_FDM, f, x2)[1] : nothing
        if r2 !== nothing
            @test Array(DI.gradient(f, pr, _AUDIT_R, x2))≈Array(r2) rtol=1e-6 atol=1e-7
            @test Array(DI.gradient(f, pf, _AUDIT_F, x2))≈Array(r2) rtol=1e-6 atol=1e-7
        end
        if second_order
            H_ref = ForwardDiff.hessian(f, x)
            @test DI.hessian(f, DI.SecondOrder(_AUDIT_F, _AUDIT_R), x)≈H_ref rtol=1e-5 atol=1e-6
            @test DI.hessian(f, DI.SecondOrder(_AUDIT_R, _AUDIT_F), x)≈H_ref rtol=1e-5 atol=1e-6
        end
    end

    @testset "1. Slice & array writes (setindex!)" begin
        check_both(x -> (a = copy(x); b = x[1:3]; a[2:4] = b; sum(a .* w4)),
            x4; second_order = true)
        check_both(
            x -> (a = copy(x); a[2:4] = a[1:3]; sum(a .* w4)), x4; second_order = true)
        check_both(x -> (a = copy(x); a[2:4] = a[1:3] .* 2; sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); a[2:4] = 2 .* view(a, 1:3); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); a[[1, 3]] = x[1:2] .* 3; sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); a[[1, 1, 3]] = x[1:3] .* 2; sum(a .* w4)), x4)
        check_both(
            x -> (a = copy(x); a[[true, false, true, false]] = x[1:2] .* 3; sum(a .* w4)),
            x4)
        check_both(x -> (a = zeros(4); a[:] = x .* 3; sum(a .* w4)), x4)
        check_both(x -> (a = zeros(4); v = view(a, 1:4); v[:] = x .* 3; sum(a .* w4)), x4)
        check_both(
            x -> (A = copy(reshape(x, 2, 2));
            A[:, 2] = A[:, 1] .* 2;
            sum(A .*
                [1.0 2; 3 4])), x4)
        check_both(
            x -> (A = zeros(2, 2); A[1, :] = x[1:2]; sum(A .* [1.0 2; 3 4])), x4)
        check_both(
            x -> (A = zeros(2, 4);
            A[:, 1] = x[1:2];
            for j in 2:4
                A[:, j] = A[:, j - 1] .* x[3]
            end;
            sum(A)), x4)
    end

    @testset "2. Overlapping views, broadcast, copyto!, mul!" begin
        check_both(
            x -> (a = copy(x); @views(a[2:4].=a[1:3] .^ 2); sum(a .* w4)), x4; second_order = true)
        check_both(x -> (a = copy(x); @views(a[1:3].=a[2:4] .* x[1]); sum(a .* w4)), x4)
        check_both(
            x -> (a = copy(x); copyto!(view(a, 2:4), view(a, 1:3)); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); copyto!(a, 2, x, 1, 3); sum(a .* w4)), x4)
        check_both(
            x -> (a = copy(x);
            M = [1.0 2.0; 3.0 4.0];
            mul!(view(a, 3:4), M, view(a, 1:2));
            sum(a .* w4)), x4)
        check_both(
            x -> (u = copy(x);
            for _ in 1:3
                @views u[2:(end - 1)] .= u[2:(end - 1)] .+
                                         0.1 .* (u[1:(end - 2)] .- 2 .* u[2:(end - 1)] .+
                                          u[3:end])
            end;
            sum(abs2, u)), x4; second_order = true)
        # Unreduced seeds from a5.jl (8, 50, 97, 134)
        x8 = [0.35, 0.52, 0.71, 0.44, 0.63, 0.81, 0.49, 0.67]
        check_both(
            x -> (a = x[1:4] .* 1.0;
            b = x[5:8] .* 1.0;
            c = x[3] + 0.1;
            b = a .* b;
            @views a[2:4] .= b[1:3] .* c;
            c = a[1] * b[2];
            sum(a .* w4) + sum(abs2, b) + c^2), x8)
        check_both(
            x -> (a = x[1:4] .* 1.0;
            b = x[5:8] .* 1.0;
            c = dot(a, b) * 0.1;
            if c > 0.5
                a .= a .* 2
            else
                b .= b .+ a
            end;
            sum(a .* w4) + sum(abs2, b) + c^2), x8)
        check_both(
            x -> (a = x[1:4] .* 1.0;
            b = x[5:8] .* 1.0;
            M = reshape(x[1:4], 2, 2) .+ 0.2;
            c = x[3] + 0.1;
            @views M[:, 2] .= M[:, 1] .* c;
            a .+= b;
            w2 = reshape(a, 2, 2);
            M .= M .+ w2;
            sum(a .* w4) + sum(abs2, b) + sum(M .* [0.3 0.2; 0.7 0.1]) + c^2), x8)
        # Multi-cotangent pullback on overlapping views
        f_vec(x) = (a = copy(x); @views(a[2:4].=a[1:3] .^ 2); a)
        dy1, dy2 = [1.0, 2.0, 3.0, 4.0], [4.0, -1.0, 0.5, 2.0]
        _, (g1, g2) = DI.value_and_pullback(f_vec, _AUDIT_R, x4, (dy1, dy2))
        @test g1≈DI.gradient(x -> dot(f_vec(x), dy1), _AUDIT_F, x4) rtol=1e-6
        @test g2≈DI.gradient(x -> dot(f_vec(x), dy2), _AUDIT_F, x4) rtol=1e-6
    end

    @testset "3–7. throw prefix, EnzymeRules mixed struct, axpy!/axpby!/lmul!/rmul!, reduce(vcat), map(Union)" begin
        # Bug #3: @noinline function whose name starts with `throw`
        f_td(x) = (y = _audit_throw_dart(x); z = y * 2; z + x)
        @test DI.derivative(f_td, _AUDIT_R, 2.0) ≈ 25.0
        @test DI.derivative(f_td, _AUDIT_F, 2.0) ≈ 25.0

        # Bug #4: EnzymeRules with mixed struct (number + array)
        check_both(x -> _audit_er_mixed(_AuditMixed(x[1], x)), x4)

        # Bug #5: axpy!, axpby!, lmul!, rmul!
        check_both(
            x -> (a = copy(x); axpy!(2.0, x, a); sum(a .* w4)), x4; second_order = true)
        check_both(
            x -> (a = copy(x); axpy!(x[2], view(a, 1:3), view(a, 2:4)); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); axpby!(2.0, x, x[1], a); sum(a .* w4)),
            x4; second_order = true)
        check_both(
            x -> (a = copy(x); axpby!(x[1], view(a, 1:3), x[2], view(a, 2:4)); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); lmul!(x[2], a); sum(a .* w4)), x4)
        check_both(x -> (a = copy(x); rmul!(a, x[2]); sum(a .* w4)), x4)

        # Bug #6: reduce(vcat, ...) and stack
        check_both(x -> sum(abs2, reduce(vcat, [x[1:2], x[3:4]])), x4)
        check_both(x -> sum(abs2, stack([x[1:2], x[3:4]])), x4)

        # Keep the loop-carried offset even though it has no derivative.
        function offset_copy(x)
            y = zero(x)
            i = 1
            for part in (x[1:2], x[3:4])
                part[1] > 4 && break
                copyto!(y, i, part)
                i += length(part)
            end
            return sum(abs2, y)
        end
        @test DI.gradient(offset_copy, _AUDIT_R, x4) ≈ 2x4
        @test DI.gradient(offset_copy, _AUDIT_R, [1.0, 2.0, 5.0, 6.0]) ≈
              [2.0, 4.0, 0.0, 0.0]

        # Nested control flow in the dimension error must retain its primal operands.
        @test_throws DimensionMismatch DI.gradient(
            x -> sum(abs2, stack([x[1:1], x[2:3]])), _AUDIT_R, x4)

        # Bug #7: map with Union result (forward) & extrema (both)
        f_mapu(x) = sum(map(y -> y > 0.5 ? y : 1, x))
        @test DI.gradient(f_mapu, _AUDIT_F, [0.3, 0.7]) ≈ [0.0, 1.0]
        check_both(x -> (e = extrema(x); e[2] * 2 - e[1]), x4)
    end

    @testset "8–11. Scalar edge cases, singular det, ties" begin
        for b in (_AUDIT_R, _AUDIT_F)
            @test DI.derivative(y -> rem(1.0, y), b, 0.1) ≈ -9.0
            @test DI.derivative(y -> mod(1.0, y), b, 0.1) ≈ -9.0
            @test DI.derivative(y -> rem(-1.0, y), b, 0.1) ≈ 9.0
            @test DI.derivative(y -> mod(-1.0, y), b, 0.1) ≈ 10.0
            @test DI.derivative(y -> atan(y, 1e-200), b, 1e-200)≈0.5e200 rtol=1e-12
            @test DI.derivative(y -> 1e-250 / y, b, 1e-200)≈-1e150 rtol=1e-12
            @test DI.derivative(sqrt, b, 0.0) == Inf
            @test DI.gradient(x -> sum(sqrt.(x)), b, [0.0, 1.0]) == [Inf, 0.5]
            @test DI.gradient(x -> sum(sqrt.(x) .* 2 .+ 1), b, [0.0, 1.0]) == [Inf, 1.0]
            @test DI.derivative(x -> max(x, x), b, 1.0) == 1.0
            @test DI.gradient(x -> max(x[1], x[2]), b, [1.0, 1.0]) == [0.5, 0.5]
            @test DI.gradient(x -> min(x[1], x[2]), b, [1.0, 1.0]) == [0.5, 0.5]
            # Singular determinant & maximum ties on CPU and JLArray
            A_sing = [1.0 2.0; 2.0 4.0]
            @test DI.gradient(det, b, A_sing)≈[4.0 -2.0; -2.0 1.0] rtol=1e-12
            @test Array(DI.gradient(det, b, JLArray(A_sing)))≈[4.0 -2.0; -2.0 1.0] rtol=1e-12
            M_tie = [1.0 1.0; 0.0 0.0]
            @test DI.gradient(maximum, b, M_tie) ≈ [0.5 0.5; 0.0 0.0]
            @test Array(DI.gradient(maximum, b, JLArray(M_tie))) ≈ [0.5 0.5; 0.0 0.0]
        end
    end

    @testset "Rules by function identity, @import_chainrule, inactive_type, const pullback" begin
        for fn in (
            _AuditShadowBase.length, _AuditShadowBase.size, _AuditShadowBase.getindex,
            _AuditShadowBase.axes, _AuditShadowBase.eltype, _AuditShadowBase.iterate,
            _AuditShadowBase.foo)
            @test DI.derivative(x -> fn(x) + 0.0, _AUDIT_R, 3.0) == 100.0
            @test DI.derivative(x -> fn(x) + 0.0, _AUDIT_F, 3.0) == 100.0
        end
        @test DI.derivative(x -> _AuditPair(x, 2.0)[1], _AUDIT_R, 3.0) == 100.0
        @test DI.derivative(x -> _AuditPair(x, 2.0)[1], _AUDIT_F, 3.0) == 100.0
        @test DI.derivative(x -> _audit_bang!(x), _AUDIT_R, 3.0) == 100.0
        @test DI.derivative(x -> _audit_bang!(x), _AUDIT_F, 3.0) == 100.0

        # @import_chainrule after a first gradient with chainrules_fallback=false
        b_no_cr = AutoIRDiff(; chainrules_fallback = false)
        @test DI.derivative(_audit_import_caller, b_no_cr, 3.0) ≈ 6.0
        @eval @import_chainrule _AuditImportLib.q!
        @test Base.invokelatest(DI.derivative, _audit_import_caller, b_no_cr, 3.0) == 100.0

        # EnzymeRules.inactive_type on a concrete user struct
        @test IRDiff.is_inactive_type(_AuditInactiveCfg)
        @test IRDiff._is_fwd_inactive(_AuditInactiveCfg)
        @test IRDiff.classify_type(_AuditInactiveCfg) == ACT_CONST

        # Native value_and_pullback on a constant-result function with context
        f_const(x, c) = 1.0
        p_const = IRDiff.prepare_pullback(f_const, [1.0, 2.0], [3.0, 4.0])
        y_c, g_c = IRDiff.value_and_pullback(p_const, f_const, [1.0, 2.0], 1.0, [3.0, 4.0])
        @test y_c == 1.0
        @test g_c == [0.0, 0.0]
    end

    @testset "Fused broadcast single-pass reverse & 8-factor loop" begin
        f_bc8(xs) = sum(@. sin(xs[1]) * cos(xs[2]) * cos(xs[3]) * cos(xs[4]) *
                           cos(xs[5]) * cos(xs[6]) * cos(xs[7]) * cos(xs[8]))
        xs = ntuple(k -> collect(range(0.1 * k, step = 0.01, length = 32)), 8)
        yr, gr = IRDiff.value_and_gradient(f_bc8, xs)
        @test yr ≈ f_bc8(xs)
        for k in 1:8
            @test gr[k]≈DI.gradient(v -> f_bc8(Base.setindex(xs, v, k)), _AUDIT_F, xs[k]) rtol=1e-10
        end

        function f_lp8(xs)
            s = 0.0
            for i in eachindex(xs[1])
                p = sin(xs[1][i])
                p *= cos(xs[2][i])
                p *= cos(xs[3][i])
                p *= cos(xs[4][i])
                p *= cos(xs[5][i])
                p *= cos(xs[6][i])
                p *= cos(xs[7][i])
                p *= cos(xs[8][i])
                s += p
            end
            return s
        end
        plp = IRDiff.prepare_gradient(f_lp8, xs)
        ylp, glp = IRDiff.value_and_gradient(plp, f_lp8, xs)
        @test ylp ≈ f_lp8(xs)
        for k in 1:8
            @test glp[k]≈gr[k] rtol=1e-10
        end
        function _alloc_exec(p, f::F, xs_arg) where {F}
            IRDiff.execute_ad!(p, 1.0, f, xs_arg)
            return @allocated IRDiff.execute_ad!(p, 1.0, f, xs_arg)
        end
        @test _alloc_exec(plp, f_lp8, xs) == 0
    end

    @testset "Unified scalar table, Float32 accuracy, and world-age cache" begin
        # Unary functions unified across reverse and forward
        for fn in (sinpi, cospi, tanpi, rad2deg, deg2rad)
            ref_d = _AUDIT_FDM(fn, 0.37)
            ref_g = FiniteDifferences.grad(_AUDIT_FDM, v -> sum(fn.(v)), [0.23, 0.41])[1]
            for b in (_AUDIT_R, _AUDIT_F)
                @test DI.derivative(fn, b, 0.37)≈ref_d rtol=1e-8
                @test DI.gradient(v -> sum(fn.(v)), b, [0.23, 0.41])≈ref_g rtol=1e-8
            end
        end

        # Float32 summation accuracy on 10^6 elements (blocked iterative summation)
        X32 = fill(Float32(0.5), 10^6)
        for f32 in (
            x -> mapreduce(abs2, +, x),
            x -> sum(sum(x; dims = 1)),
            x -> (c = x[1]; sum(y -> y * c, x))
        )
            v_ad, _ = DI.value_and_gradient(f32, _AUDIT_R, X32)
            v_ref = f32(X32)
            @test abs(v_ad - v_ref) / abs(v_ref) < 2e-6
        end

        # Smart world-age cache: unrelated definitions keep plan valid and cache size stable
        k_cache(x) = sum(sin.(x) .* x)
        xc = [0.2, 0.4, 0.6, 0.8]
        p_cache = IRDiff.prepare_gradient(k_cache, xc)
        sz_before = IRDiff.plan_cache_size()
        @eval _audit_unrelated_fn_1() = 1
        @test Base.invokelatest(IRDiff.is_plan_valid, p_cache.plan)
        g_after = Base.invokelatest(DI.gradient, k_cache, AutoIRDiff(), xc)
        @test g_after ≈ ForwardDiff.gradient(k_cache, xc)
        @test IRDiff.plan_cache_size() == sz_before
    end

    @testset "Static typing of shadows and of the compiler maps" begin
        leaf = _AuditLeaf(1.0, 2)
        nest = _AuditNest(leaf, (leaf, 3.0f0))
        @test @inferred(IRDiff.zero_rgrad(_AuditLeaf)) isa Any
        @test @inferred(IRDiff.zero_rgrad(_AuditNest)) isa Any
        buf = _AuditBuffers([1.0, 2.0], leaf)
        dbuf = @inferred IRDiff.make_shadow(buf)
        @test dbuf.v == [0.0, 0.0] && dbuf.v !== buf.v
        dbuf.v .= 1
        @inferred IRDiff.zero_shadow!(dbuf)
        @test dbuf.v == [0.0, 0.0]

        # Only a struct that may hold the same array twice pays for an `IdDict`
        @test !IRDiff._may_share(_AuditBuffers)
        @test IRDiff._may_share(_AuditTwoBuffers)
        shadow_bytes(x) = (IRDiff.make_shadow(x); @allocated IRDiff.make_shadow(x))
        zeros_bytes(v) = (zero(v); @allocated zero(v))
        @test shadow_bytes(buf) <= zeros_bytes(buf.v) + 2 * sizeof(_AuditBuffers)
        v = [1.0, 2.0]
        d2 = @inferred IRDiff.make_shadow(_AuditTwoBuffers(v, v))
        @test d2.v === d2.w

        # A location in an array keeps its offset, in new memory
        ref = Core.memoryrefnew(Core.memoryrefnew([1.0, 2.0, 3.0].ref.mem), 2, false)
        dref = @inferred IRDiff.make_shadow(ref)
        @test Core.memoryrefoffset(dref) == 2
        @test dref.mem !== ref.mem && all(iszero, dref.mem) && ref.mem[2] == 2.0

        # A shadow used again starts from zero, also inside immutable values
        for (f, x) in (
            (b -> sum(abs2, b.v) + sum(b.v .* b.w),
                _AuditTwoBuffers([1.0, 2.0], [3.0, 4.0])),
            (b -> sum(abs2, b[].v) * b[].w[1],
                Ref(_AuditTwoBuffers([1.0, 2.0], [3.0, 4.0]))),
            (b -> b[][1] * b[][2], Ref((2.0, 3.0)))
        )
            p = IRDiff.prepare_gradient(f, x)
            g1, g2 = (repr(IRDiff.value_and_gradient(p, f, x)[2]) for _ in 1:2)
            @test g1 == g2
        end

        # Maps of the compiler: constants are never keys
        S, B, A = IRDiff.SSAValue, IRDiff.BlockArgument, IRDiff.Argument
        m = IRDiff.IRMap{Any}()
        m[S(1)] = :ssa
        m[B(1, Int)] = :barg
        m[A(1)] = :arg
        @test (m[S(1)], m[B(1, Int)], m[A(1)]) == (:ssa, :barg, :arg)
        @test get(m, 1, nothing) === nothing
        @test get(m, S(2), :none) === :none
        @test_throws MethodError m[1]=2
        c = copy(m)
        c[S(2)] = 0
        @test !haskey(m, S(2))
        @test @inferred(Union{Nothing,IRDiff.IRKey}, IRDiff._ir_key(S(1))) ==
              IRDiff._ssa_key(1)
    end
end

# A `return` inside an `if` that other code follows: the reverse pass must not reverse that code when the function has
# returned before it, and the forward mode must keep its derivatives (`Pkg.test` checks the bounds, which gives
# `to_tangent` this shape: see the matrix of tests)
@noinline _audit_next(x, i) = i > length(x) - 1 ? nothing : (x[i], i + 1)
@noinline function _audit_early(x, y)
    if x isa Tuple
        if y isa Tuple
            return y[1] * x[1]
        end
    end
    s = x === nothing ? 0.0 : x[1]^2
    return s
end
function _audit_early_caller(x)
    _audit_early(
        _audit_next(x, round(Int, x[3])), _audit_next(x, round(Int, x[4]))) + x[1]
end

@testset "Return from inside an if followed by other code" begin
    T = Union{Nothing,Tuple{Float64,Int}}
    _, sci, _ = IRDiff.capture_structured_ir_by_type(
        Tuple{typeof(_audit_early),T,T}, IRDiff.IRDiffConfig())
    @test IRDiff.IRStructurizer.validate_terminators(sci)
    @test !IRDiff._needs_return_lift(sci)
    # Both arguments may be `nothing`, and the result of `_audit_next` unused
    for (x3, x4, g) in ((1.0, 2.0, [2.2, 0.3, 0.0, 0.0]), (1.0, 9.0, [1.6, 0.0, 0.0, 0.0]),
        (9.0, 1.0, [1.0, 0.0, 0.0, 0.0]), (9.0, 9.0, [1.0, 0.0, 0.0, 0.0]))
        X = [0.3, 1.2, x3, x4]
        @test DI.gradient(_audit_early_caller, AutoIRDiff(), X) ≈ g
        @test DI.gradient(_audit_early_caller, AutoIRDiffForward(), X) ≈ g
    end
end

# A return at the end of nested `if`s, with nothing after it, is left as it is: its lifted form gave wrong hessians of
# `A \ b` for a matrix that is not square, in reverse over forward
@testset "Return that ends nested ifs" begin
    tt = Tuple{typeof(IRDiff.forward_rule),typeof(\),Tuple{Matrix{Float64},Vector{Float64}},
        Tuple{Matrix{Float64},Vector{Float64}}}
    _, sci, _ = IRDiff.capture_structured_ir_by_type(tt, IRDiff.IRDiffConfig())
    @test !IRDiff._needs_return_lift(sci)
    f(x) = (y = reshape(x, 4, 2) \ [1.0, 2, 3, 4]; sum(abs2, y) + sum(sin, y))
    x = vec(Float64[3 0.5; -0.2 3; 0.4 0.1; 0.3 -0.7])
    H = DI.hessian(f, DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()), x)
    @test DI.hessian(f, DI.SecondOrder(AutoIRDiff(), AutoIRDiffForward()), x)≈H rtol=1e-8
end

# `[a b; c d]` of numbers is written as a loop: the rule of ChainRules for `hvcat` catches exceptions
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
    @test_logs (:warn, r"@ignore_rules _audit_warn_sq\(::Float64\)") DI.gradient(
        f, AutoIRDiff(), x)
    @test_logs (:warn, r"`frule` of `_audit_warn_sq") DI.gradient(f, AutoIRDiffForward(), x)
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
    @test err isa ArgumentError && occursin("@ignore_rules _audit_pair(::Array)", err.msg)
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

# A change to a callee must invalidate the parent even when its own method
# and signature did not change.
_dependency_child(x::Real) = x * x
_dependency_parent(v) = _dependency_child(v[1]) + v[2]

@testset "Inference dependencies and generated adjoints" begin
    x = [2.0, 3.0]
    p = IRDiff.prepare_gradient(_dependency_parent, x)
    @test IRDiff.gradient(p, _dependency_parent, x) == [4.0, 1.0]
    @test IRDiff.is_plan_valid(p.plan)
    @eval _dependency_child(x::Float64) = x * x * x
    @test !Base.invokelatest(IRDiff.is_plan_valid, p.plan)
    @test Base.invokelatest(IRDiff.gradient, _dependency_parent, x) == [12.0, 1.0]

    for (T, k, expected) in ((Tuple{Float64,Float64}, 2, (0.0, 3.0)),
        (NamedTuple{(:a, :b),Tuple{Float64,Float64}}, :b, (a = 0.0, b = 3.0)))
        v = IRDiff.accum_field_tangent(nothing, Val(k), 3.0, T)
        @test v === expected
        @test IRDiff.accum_field_tangent(v, Val(k), 0.0, T) === expected
    end
    loss(v) = sum(sin.(v) .* v .+ v)
    @test IRDiff.gradient(loss, x) ≈ sin.(x) .+ x .* cos.(x) .+ 1
end

# The strict check of the generated code (`IRDIFF_STRICT`): nothing for a stable plan, the dynamic calls of an unstable
# one, and an error in `error` mode
_audit_stable(x) = sum(abs2, sin.(x) .* x)
_audit_unstable(x) = (r = Ref{Any}(x[1]); r[] * x[2])

@testset "Strict check of the generated code" begin
    x = [0.3, 1.2, 0.7]
    p = IRDiff.prepare_gradient(_audit_stable, x)
    @test isempty(IRDiff.strict_report(p.plan.fwds_mc.oc))
    @test isempty(IRDiff.strict_report(p.plan.rev_mc.oc))
    q = IRDiff.prepare_gradient(_audit_unstable, x)
    @test any(startswith("dynamic call"), IRDiff.strict_report(q.plan.rev_mc.oc))
    read_any = Base.Experimental.@opaque (x::Vector{Any}) -> x[1]
    @test any(startswith("Any value"), IRDiff.strict_report(read_any))
    mktempdir() do dir
        path = joinpath(dir, "strict.tsv")
        withenv("IRDIFF_STRICT" => "report", "IRDIFF_STRICT_REPORT" => path) do
            IRDiff.check_strict(read_any, "read", Tuple{Vector{Any}})
            @test occursin("read\tTuple{Vector{Any}}\tAny value", read(path, String))
        end
    end
    withenv("IRDIFF_STRICT" => "error") do
        @test_throws "is not static" IRDiff.check_strict(
            q.plan.rev_mc.oc, "reverse plan", Tuple{
                typeof(_audit_unstable),Vector{Float64}})
    end
    withenv("IRDIFF_STRICT" => nothing) do
        @test IRDiff.check_strict(q.plan.rev_mc.oc, "reverse plan", Any) === nothing
    end
    # Batched forward mode, with a value of type `Union{Float64, Int64}`: the tangents of its directions have the
    # same concrete type
    mixed(x) = (t = (x[1], 2, 3, x[2]);
    s = 0.0;
    for i in 1:4
        s += t[i] * i
    end;
    s)
    r = IRDiff.prepare_pushforward(mixed, [0.3, 0.7]; width = 2)
    @test isempty(filter(!startswith("Any value"), IRDiff.strict_report(r.plan.closure.oc)))
    @test DI.gradient(mixed, AutoIRDiffForward(chunksize = 2), [0.3, 0.7]) ≈ [1.0, 4.0]
    @test_throws "different types" IRDiff.TangentBatch((1.0, 2))
    # Second order: calls whose arguments have a small `Union` type use one plan for each concrete signature
    split(f, Ts...) = (F = IRDiff.TypeRef(typeof(f));
    ts = IRDiff.TypeList(Ts);
    IRDiff._is_split_call(F, ts, Base.get_world_counter()) ?
    Set(s.type for s in IRDiff._split_signatures(F, ts)) : nothing)
    @test split(*, Union{Int,Float64}, Float64) ==
          Set([Tuple{typeof(*),Int,Float64}, Tuple{typeof(*),Float64,Float64}])
    @test split(sin, Real) === nothing
    # A signature without method is an error only if it is met
    @test split(sin, Union{Nothing,Float64}) === nothing
    # The reverse pass for a Dict passes the union itself to _union_cotangent.
    U = Union{Nothing,Float64}
    sig = Val(Tuple{typeof(IRDiff._union_cotangent),Type{U},Float64})
    @test IRDiff._split_matches((IRDiff._union_cotangent, U, 1.0), sig)
    @test !IRDiff._split_matches((IRDiff._union_cotangent, Union{Nothing,Int}, 1.0), sig)

    # A second forward pass through the mixed tuple access used by hvcat.
    cfg = IRDiff._with_width(IRDiff.IRDiffConfig(AutoIRDiffForward()), 2)
    T = Tuple{Float64,Int,Int,Float64,Float64,Int}
    tt = Tuple{typeof(IRDiff.tangent_getfield_batch),Val{2},
        Float64,IRDiff.TangentBatch{2,T},Int,Bool}
    plan = IRDiff.get_or_compile_forward_plan(
        tt, (false, false, true, true, false, false), cfg)
    @test isempty(filter(!startswith("Any value"), IRDiff.strict_report(plan.closure.oc)))
    FF = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiffForward())
    in_union(x) = (v = Union{Float64,Int}[x[1], 2, x[2]]; sum(y * x[1] for y in v))
    @test DI.hessian(in_union, FF, [0.3, 0.7]) ≈ [2.0 1.0; 1.0 0.0]
end

# The numerator of a division by a constant is not recorded on the tape: the rule must not read it
@testset "Division by a constant in a loop" begin
    over(x, c) = (s = zero(eltype(x));
    for i in 2:length(x)
        s += (x[i - 1] + 2 * x[i]) / c
    end;
    s)
    under(x, c) = (s = zero(eltype(x));
    for i in 2:length(x)
        s += c \ (x[i - 1] + 2 * x[i])
    end;
    s)
    x = [0.3, 0.7, -0.2]
    for f in (over, under)
        @test DI.gradient(x -> f(x, 4), AutoIRDiff(), x) ≈ [0.25, 0.75, 0.5]
        z = complex.(x, 1.0)
        @test DI.gradient(z -> real(f(z, 4.0 + 0im)), AutoIRDiff(), z) ≈ [0.25, 0.75, 0.5]
        # ForwardDiff over the reverse mode of IRDiff
        H = DI.hessian(
            x -> f(x, 4)^2, DI.SecondOrder(DI.AutoForwardDiff(), AutoIRDiff()), x)
        g = [0.25, 0.75, 0.5]
        @test H ≈ 2 .* g .* g'
    end
end

# A literal first index or step is not recorded on the tape, and the reverse pass reads `x` again without checking the
# bounds that the forward pass has checked
@testset "Loops with literal and variable bounds" begin
    term(x, i, j) = 3 * (x[i] - x[j]^2)^2 + x[j]
    function up(x, lo, st)
        s = zero(eltype(x))
        for i in lo:st:(length(x) - 1)
            s += term(x, i + 1, i)
        end
        return s
    end
    function down(x)
        s = zero(eltype(x))
        for i in (length(x) - 1):-1:1
            s += term(x, i + 1, i)
        end
        return s
    end
    function nested(x)
        s = zero(eltype(x))
        for j in 1:2:(length(x) - 1), i in 2:j
            s += term(x, i, j) * sin(s)
        end
        return s
    end
    function carried(x)
        s = one(eltype(x))
        for i in 2:3:length(x)
            s = sin(s) * x[i] + x[i - 1]
        end
        return s
    end
    x = [0.3, -0.7, 0.2, 0.9, -0.4, 0.6, 0.1]
    fs = (x -> up(x, 1, 1), x -> up(x, 2, 2), x -> up(x, 9, 1),
        x -> up(x, length(x) - 5, length(x) - 4),
        down, nested, carried)
    for f in fs
        g = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, AutoIRDiff(), x) ≈ g
        @test DI.gradient(f, AutoIRDiff(checkpointing = Revolve(2)), x) ≈ g
        @test DI.hessian(f, AutoIRDiff(), x) ≈ ForwardDiff.hessian(f, x)
        @test DI.gradient(f, AutoIRDiff(), view([x; x], 1:7)) ≈ g
    end
    # The vector loses entries after the loop
    for shrink! in (x -> resize!(x, 1), empty!, pop!, popfirst!)
        @test DI.gradient(x -> (s = down(x); shrink!(x); s), AutoIRDiff(), copy(x)) ≈
              ForwardDiff.gradient(down, x)
    end
    @test_throws BoundsError DI.gradient(x -> up(x, 0, 1), AutoIRDiff(), x)
end

# `for v in x` over an array becomes a loop on the indices (`src/compiler/array_loops.jl`), unless the body may change the size
@testset "Loops over the entries of an array" begin
    simple(x) = (s = zero(eltype(x));
    for v in x
        s += v^3
    end;
    s)
    branch(x) = (s = zero(eltype(x));
    for v in x
        s += abs(v) < 0.5 ? v^2 : 3 * v
    end;
    s)
    stop(x) = (s = zero(eltype(x));
    for v in x
        v > 0.8 && break
        s += v^2
    end;
    s)
    skip(x) = (s = zero(eltype(x));
    for v in x
        v < 0 && continue
        s += v^2
    end;
    s)
    early(x) = (s = zero(eltype(x));
    for v in x
        v > 0.8 && return 2 * s
        s += v^2
    end;
    s)
    kept(x) = (l = x[1];
    s = zero(eltype(x));
    for v in x
        s += l * v
        l = v
    end;
    s * l)
    squares(x) = (s = zero(eltype(x));
    for v in x
        for w in x
            s += sin(v * w)
        end
        s *= v
    end;
    s)
    again(x) = (s = zero(eltype(x));
    for k in 1:3
        for v in x
            s = sin(s) + k * v
        end
    end;
    s)
    two(x) = (s = simple(x);
    for v in x
        s *= cos(v)
    end;
    s)
    ahead(x) = (y = copy(x);
    i = 1;
    s = zero(eltype(x));
    for v in y
        i < length(y) && (y[i + 1] *= v)
        i += 1
        s += v^2
    end;
    s)
    first_written(x) = (y = copy(x);
    s = zero(eltype(x));
    for v in y
        y[1] = v * s
        s += v^2
    end;
    s + y[1])
    grows(x) = (y = copy(x);
    s = zero(eltype(x));
    for v in y
        length(y) < 10 && push!(y, 2 * v)
        s += v^2
    end;
    s)
    shrinks(x) = (y = copy(x);
    s = zero(eltype(x));
    for v in y
        length(y) > 4 && pop!(y)
        s += v^2
    end;
    s)
    shrinks_in_call(x) = (y = copy(x);
    h = @noinline (y, n) -> (length(y) > n && pop!(y); nothing);
    s = zero(eltype(x));
    for v in y
        h(y, 4)
        s += v^2
    end;
    s)
    numbered(x) = (s = zero(eltype(x));
    for (i, v) in enumerate(x)
        s += i * v^2
    end;
    s)
    paired(x) = (s = zero(eltype(x));
    for (v, w) in zip(x, 2 .* x)
        s += v * w
    end;
    s)
    weights(x) = (s = zero(eltype(x));
    i = 0;
    for c in [1, 2, 3]
        i += 1
        s += c * x[i]^2
    end;
    s)
    nested_arrays(x) = (s = zero(eltype(x));
    for a in [x, 2 .* x]
        for v in a
            s += v^2
        end
    end;
    s)
    reduced(x) = foldl((a, b) -> a * 0.5 + b^2, x)
    x = [0.3, -0.7, 0.2, 0.9, -0.4, 0.6]
    for f in (simple, branch, stop, skip, early, kept, squares,
        again, two, ahead, first_written, grows, shrinks,
        shrinks_in_call, numbered, paired, weights, nested_arrays, reduced)
        g = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, AutoIRDiff(), x) ≈ g
        @test DI.gradient(f, AutoIRDiff(checkpointing = Revolve(2)), x) ≈ g
        @test DI.hessian(f, AutoIRDiff(), x) ≈ ForwardDiff.hessian(f, x)
    end
    for f in (simple, branch, kept, squares, two)
        g = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, AutoIRDiff(), reshape(x, 2, 3)) ≈ reshape(g, 2, 3)
        @test DI.gradient(f, AutoIRDiff(), reshape(x, 1, 2, 3)) ≈ reshape(g, 1, 2, 3)
        @test DI.gradient(f, AutoIRDiff(), view([x; x], 1:6)) ≈ g
        @test DI.gradient(f, AutoIRDiff(), Float32.(x))≈g rtol=1e-4
        @test DI.gradient(f, AutoIRDiff(), big.(x)) ≈ g
        @test DI.gradient(f, AutoIRDiff(), x[1:1]) ≈ ForwardDiff.gradient(f, x[1:1])
    end
    @test DI.gradient(simple, AutoIRDiff(), Float64[]) == Float64[]
    z = [1.0 + 2im, 0.5im]
    @test DI.gradient(z -> abs2(simple(z)), AutoIRDiff(), z) ≈
          2 .* simple(z) .* conj.(3 .* z .^ 2)
    # One record per iteration at most, as with the indices
    slots(f) = length(IRDiff.prepare_gradient(f, x).plan.tape_layout.slots)
    @test slots(simple) < slots(shrinks)
    by_index(x) = (s = zero(eltype(x));
    for i in eachindex(x)
        s += x[i]^3
    end;
    s)
    @test slots(simple) <= slots(by_index)
end

# Functions of complex numbers: on their own, broadcast, and with several directions
@testset "Functions of complex numbers" begin
    z = [1.0 + 2im, 0.2 + 0.5im, -0.3 + 0.1im]
    dz = [0.3 - 0.2im, 1.0 + 0.1im, -0.5 + 0.7im]
    dz2 = [1.0im, 0.4 + 0im, 0.2 - 0.3im]
    R, F = AutoIRDiff(), AutoIRDiffForward()
    inner(a, b) = sum(real.(conj.(a) .* b))
    function check(f, x, dx, dx2)
        loss(y) = real(y) + 2 * imag(y) + abs2(y)
        l1(x) = loss(sum(f.(x)))
        l2(x) = loss(sum(map(f, x)))
        l3(x) = loss(f(x[1]) + f(x[end]))
        for l in (l1, l2, l3)
            d, d2 = (_AUDIT_FDM(t -> l(x .+ t .* v), 0.0) for v in (dx, dx2))
            g = DI.gradient(l, R, x)
            @test eltype(g) == eltype(x)
            @test inner(g, dx)≈d rtol=1e-7 atol=1e-8
            @test DI.pushforward(l, F, x, (dx,))[1]≈d rtol=1e-7 atol=1e-8
            @test collect(DI.pushforward(l, F, x, (dx, dx2)))≈[d, d2] rtol=1e-7 atol=1e-8
        end
    end
    powers = (
        z -> z^3, z -> z^2, z -> z^1, z -> z^0, z -> z^-1, z -> z^-2, z -> z^Int32(3),
        z -> z^2.5, z -> z^2.0, z -> z^(1 // 2), z -> z^(1.5 + 0.5im), z -> z^z, z -> z^true)
    others = (exp, log, log2, log10, log1p, sqrt, inv, sin,
        tan, asin, acos, atan, asinh, acosh, atanh,
        sinpi, tanpi, sinc, cot, z -> 2.0^z, z -> (-2.0)^z,
        z -> (1.0 + 2im)^z, z -> ℯ^z, z -> z^real(z))
    for f in (powers..., others...)
        check(f, z, dz, dz2)
    end
    # Exponents that are real or integers: the derivative with respect to the exponent is kept
    for f in (z -> 2.0^z, z -> (1.0 + 2im)^z, z -> z^z), x in (3.0 + 0im, 2.5 + 0im)
        check(f, [x], [0.3 - 0.7im], [1.0 + 0im])
    end
    # A real number with a complex exponent
    for f in (x -> x^(1.5 + 0.5im), x -> x^complex(x, 1.0), x -> (1.0 + 2im)^x),
        x in (-2.0, 1.7)

        check(f, [x], [1.0], [-0.5])
    end
    for f in (z -> z^1, z -> z^2, z -> z^3, z -> z^2.0)
        check(f, [0.0im], [0.3 - 0.7im], [1.0 + 0im])
    end
    @test DI.gradient(z -> abs2(sum(z .^ 3)), R, ComplexF32.(z)) isa Vector{ComplexF32}

    @testset "Real Hessians with complex intermediates" begin
        x = [0.3, 0.7]
        function loop_cubes(x)
            s = 0.0im
            for i in eachindex(x)
                s += complex(x[i], 1.0)^3
            end
            return abs2(s)
        end
        for f in (x -> abs2(sum(complex.(x, 1.0) .^ 3)),
            x -> abs2(sum(exp.(im .* x))),
            x -> abs2(sum(map(t -> complex(t, 1.0)^3, x))), loop_cubes)
            H = ForwardDiff.hessian(f, x)
            for (outer, backend) in ((F, R), (F, F), (DI.AutoForwardDiff(), R),
                (AutoIRDiffForward(chunksize = 1), R))
                @test DI.hessian(f, DI.SecondOrder(outer, backend), x) ≈ H
            end
        end
    end
end
