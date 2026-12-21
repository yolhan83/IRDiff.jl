# Regression tests for the conservative redundant-branch elimination on the primal
# (`src/redundant_branches.jl`). All tests run with `chainrules_fallback=false`, in forward
# AND reverse mode: the pass rewrites the captured primal identically for both modes.
module RedundantBranchTests

using Test, IRDiff
import DifferentiationInterface as DI
using IRDiff: IRDiffConfig, capture_structured_ir
using IRStructurizer: IfOp, ControlFlowOp

# Verify the incremental use/def maps against a full rebuild after EVERY rewrite,
# on every capture of this suite.
IRDiff._RB_CHECK_MAPS[] = true

const FWD = AutoIRDiffForward(chainrules_fallback = false)
const REV = AutoIRDiff(chainrules_fallback = false)
const CONFIG = IRDiffConfig(forward = true, chainrules_fallback = false)

# Real FP-rounding-mode changes via `fesetround` (the Julia API `setrounding(Float64, …)`
# is unavailable on aarch64). Constants per arch family (Darwin and Linux agree):
# x86(_64) MXCSR: RDN=0x400, RU=0x800, RZ=0xc00; aarch64 FPCR.RMode (bits 23:22):
# RDN=0x00800000, RU=0x00400000, RZ=0x00C00000. `nothing` on unsupported arches → the
# mode tests skip there.
const _RB_MODE_RDN = Sys.ARCH === :x86_64 ? 0x400 :
                     Sys.ARCH === :aarch64 ? 0x00800000 : nothing
const _RB_MODE_RU = Sys.ARCH === :x86_64 ? 0x800 :
                    Sys.ARCH === :aarch64 ? 0x00400000 : nothing
const _RB_MODE_RZ = Sys.ARCH === :x86_64 ? 0xc00 :
                    Sys.ARCH === :aarch64 ? 0x00C00000 : nothing

"Run `f` with the FP rounding mode set to `mode` (RNE restored afterwards); runs `f`
unchanged where the mode is unsupported or not settable on this host."
function _rb_with_mode(f, mode)
    mode === nothing && return f()
    ccall(:fesetround, Cint, (Cint,), mode) == 0 || return f()
    try
        return f()
    finally
        ccall(:fesetround, Cint, (Cint,), 0)
    end
end

"Capture the structured IR of `f` on `Float64` (the pass runs inside the capture)."
sci_of(f) = capture_structured_ir(f, Tuple{Float64}, CONFIG)[2]
"Capture the structured IR of `f` on the given argument types."
sci_of_tt(f, tt) = capture_structured_ir(f, tt, CONFIG)[2]

# The MWE: everywhere equal to 2.0 * (x - 1.0), so the derivative is 2 everywhere.
f_plain(x) = x == 1.0 ? 0.0 : 2.0 * (x - 1.0)
# The same function written as an early return.
f_early(x) = (x == 1.0 && return 0.0; 2.0 * (x - 1.0))
# The same function through a value-yielding if (YieldOp + projection + code after).
f_yield(x) = (y = x == 1.0 ? 0.0 : 2.0 * (x - 1.0); y + 1.0)
# Inverted condition (lowers to not_int(eq_float(...))).
f_ne(x) = x != 1.0 ? 2.0 * (x - 1.0) : 0.0
# Multi-result if: both slots provably equal on the condition region.
function f_multi(x)
    p = x == 1.0 ? (0.0, 2.0 * (x - 1.0)) : (2.0 * (x - 1.0), 2.0 * (x - 1.0))
    p[1] + p[2]
end

# Counter-examples that must stay unchanged.
f_kink(x) = x <= 0.0 ? 0.0 : x                                   # non-differentiable kink
f_println_A(x) = x == 1.0 ? (println("A"); 0.0) : 2.0 * (x - 1.0) # effect in the dropped arm
f_println_B(x) = x == 1.0 ? 0.0 : (println("B"); 2.0 * (x - 1.0)) # effect in the kept arm
function f_println_C(x)                                            # effect in the condition
    c = (println("C"); x == 1.0)
    c ? 0.0 : 2.0 * (x - 1.0)
end
# An effectful predicate used as the condition itself: guard C must refuse the rewrite.
@noinline function effpred(x)
    println("P")
    return x == 1.0
end
f_cond_call(x) = effpred(x) ? 0.0 : 2.0 * (x - 1.0)
# Effect INSIDE the condition's value chain: the effectful call's result feeds the
# predicate. The rewrite may happen (the proof is conditional on the runtime region), but
# the effect statement sits before the if and must still execute.
@noinline function effidentity(x)
    println("E")
    return x
end
f_cond_chain_effect(x) = (y = effidentity(x); y == 1.0) ? 0.0 : 2.0 * (y - 1.0)
# Throw inside the condition's value chain: the throwing statement sits before the if and
# must still throw after the rewrite.
f_cond_chain_throw(x) = (s = sqrt(x); s == 1.0) ? 0.0 : 2.0 * (s - 1.0)
# Inexact fold at the branch point: (1+eps)*(1-eps) is not representable, so the fold is
# refused (rounding-mode soundness) and the branch stays.
f_inexact(x) = x == 1.0 ? 0.0 : (x + eps()) * (x - eps()) + (-1.0)
# R1 (review §10.3 + breaker RB-1): mode-dependent lowerings must NEVER be host-folded.
# NOTE: the intrinsic argument must be NON-literal — Julia's frontend constant-folds
# literal-arg intrinsic calls before this pass sees the IR. With `x` as the argument, the
# call survives in the captured IR and the pass's path constraint (x ≡ c on the true
# region) substitutes a constant, so the fold gate is what decides. On the frozen version
# (name heuristic) these ifs were REWRITTEN (the hole); the explicit whitelist refuses.
# The then-arm literal is the RNE host value of the intrinsic at the constraint point.
f_sqrtintr(x) = x == 2.0 ? 1.4142135623730951 : Core.Intrinsics.sqrt_llvm(x)   # sqrt(2)
f_rintintr(x) = x == 2.5 ? 2.0 : Core.Intrinsics.rint_llvm(x)                  # rint(2.5) RNE
f_ceillintr(x) = x == 2.5 ? 3.0 : Core.Intrinsics.ceil_llvm(x)
f_feeillintr(x) = x == 2.5 ? 2.0 : Core.Intrinsics.floor_llvm(x)
f_truncintr(x) = x == 2.5 ? 2.0 : Core.Intrinsics.trunc_llvm(x)
f_divfloat(x) = x == 2.0 ? 0.5 : Core.Intrinsics.div_float(1.0, x)             # div(1,2)
f_fmafloat(x) = x == 2.0 ? 5.0 : Core.Intrinsics.fma_float(x, 2.0, 1.0)       # fma(2,2,1)

# RB-2 / RNE contract (user arbitration): sign-stable zero forms fold under every
# rounding mode; cancellation zeros fold only under the explicit RNE contract.
# Sign-stable: add(+0,+0) (x+x form) and sub(+0,-0) (x-(-x) form) — MPFR-verified stable
# in all four rounding modes.
# Sign-stable zero forms, with X-DEPENDENT arguments (literal args would be folded by
# the Julia frontend before the pass ever sees them, making the integration test
# vacuous): under the then-path constraint x ≡ 1.0, `x - 1.0` folds to +0.0 (cancellation,
# RNE contract) and the add/sub zero forms below are then proven sign-stable.
f_addxx(x) = x == 1.0 ? 0.0 : (x - 1.0) + (x - 1.0)          # add(+0,+0): x+x form
f_subxx(x) = x == 1.0 ? 0.0 : (x - 1.0) - (-(x - 1.0))       # sub(+0,-0): x-(-x) form
# Cancellation (RNE-contract): add(x,-1) at x≡1 → add(1,-1) = +0 in RNE (=-0 in RDN).
f_addcancel(x) = x == 1.0 ? 0.0 : (x + (-1.0)) * 2.0
# Adversarial sign mismatch (B2): then-arm literal -0.0 vs else-arm (x-x), which is +0
# under RNE. The arms differ bit-wise at the branch point, so the if must NOT be merged
# (under a roundTowardNegative host the else-arm would fold to -0.0 and could wrongly
# prove equality — the bit check against the contract expectation refuses that fold).
f_negzero_mismatch(x) = x == 1.0 ? -0.0 : (x - x)
# v5 assumed generality loss (reviewer §17.5): the arms agree on a NONZERO constant at
# x≡2 (mul_float(2,2)=4), which the minimal pass refuses (no host float evaluation) →
# conservative miss: the branch stays, the derivative at x=2 remains the taken arm's.
f_nonzero_miss(x) = x == 2.0 ? 4.0 : x * 2.0
# Parent corpus: non-redundant branch (arms differ at x=1: 5.0 vs 0.0) — must stay
# unchanged (parity with Enzyme-on-g, which also keeps the select).
f_g(x) = x == 1.0 ? 5.0 : 2.0 * (x - 1.0)
# Breaker cross-arch blocker: integer division folds are host-dependent — sdiv_int(6,0)
# returns 0 on aarch64 but throws DivideError on x86_64 — so ALL native integer folds are
# disabled in v5 and these branches must stay on every architecture.
f_sdiv_zero(x::Int) = x == 0 ? 0 : Core.Intrinsics.sdiv_int(6, x)
f_sdiv_over(x::Int) = x == -1 ? 0 : Core.Intrinsics.sdiv_int(typemin(Int), x)
# Non-finite guard integration (reviewer §17.1): mul_float(+0.0, Inf) is NaN → the fold
# is refused (non-finite operand) and the branch stays.
f_inf_zero(x) = x == 0.0 ? 0.0 : (x - x) * Inf

# abs/min/max: dedicated AD rules (src/forward_rules.jl, src/primitives.jl,
# src/scalar_rules.jl) that are INDEPENDENT of the branch pass. Refusing min/max_float
# as constant folds inside the pass does not remove these rules.
f_maxvec(v) = max(v[1], v[2])
f_minvec(v) = min(v[1], v[2])
f_maxxx(x) = max(x, x)
f_absmax_composed(x) = abs(x - 1.0) + max(x, 0.0)
# ReLU two ways (user-requested): a hand-written if (path-wise semantics, branch kept by
# the pass — the arms are not bit-identical over their whole region) vs the native max
# rule (0.5 tie convention at x=0). Neither is a bug: the classical derivative does not
# exist at 0 and each form follows its own documented convention.
relu_if(x) = x > 0 ? x : zero(x)
relu_max(x) = max(x, zero(x))
# v6 (breaker Float32 regression, reviewer §20): the zero folds must be built in the
# exact operand type. On v5 they returned Float64 zeros, so `0.0 === 0.0f0` was false,
# the proof failed and the Float32/Float16 MWEs kept their branch (derivative 0.0 at
# the branch point, where main/v4 rewrote it and gave 2.0).
f_mwe32(x::Float32) = x == 1.0f0 ? 0.0f0 : 2.0f0 * (x - 1.0f0)
f_mwe16(x::Float16) = x == Float16(1) ? Float16(0) : Float16(2) * (x - Float16(1))

# Many sequential redundant ifs: with the rewrite cap removed, ALL of them must be
# rewritten (deep rewrite chains exercise the incremental maps under _RB_CHECK_MAPS).
function make_many_redundant(n)
    body = join(
        ["    a$k = x == $(Float64(k)) ? 0.0 : 2.0 * (x - $(Float64(k)))" for k in 1:n],
        "\n")
    ret = join(["a$k" for k in 1:n], " + ")
    fname = Symbol("f_many_red_", n)
    eval(Meta.parse("function $fname(x::Float64)\n$body\n    return $ret\nend"))
    # invokelatest: the binding is defined in a newer world than this function (Julia
    # 1.12+ world-age semantics for global bindings).
    return Base.invokelatest(getfield, @__MODULE__, fname)
end
f_many100 = make_many_redundant(100)
f_many20 = make_many_redundant(20)
f_zero(x) = x == 0.0 ? 0.0 : x                                     # signed zero, attack 1
f_negzero(x) = x == 1.0 ? 0.0 : (1.0 - x) * (-2.0)                # signed zero, attack 2
f_subzero(x) = x == 0.0 ? 0.0 : (x - 0.0)                         # signed zero, attack 3
f_nancond(x) = x != x ? 0.0 : 2.0 * (x - 1.0)                     # NaN condition
f_sqrt(x) = x == 1.0 ? 0.0 : sqrt(x - 1.0)                        # trapping speculation
f_ord(x) = x > 0.0 ? x : -x                                       # ordinary branch
function f_big(x)                                                  # too many statements
    if x == 1.0
        return 0.0
    end
    y = x - 1.0
    y = y * 2.0
    y = y + 1.0
    y = y * 3.0
    y = y - 1.0
    y = y * 2.0
    y = y + 1.0
    y = y * 2.0
    y = y - 3.0
    y = y * 2.0
    return y
end

# A nested capture: the callee is captured (and rewritten) as its own sub-plan.
@noinline f_inner(z) = z == 1.0 ? 0.0 : 2.0 * (z - 1.0)
f_outer(x) = f_inner(x) + x

"Count the IfOps of a captured sci (all subtrees)."
function count_ifs(sci)
    n = Ref(0)
    function rec(b)
        for (_, e) in b.body
            if e.stmt isa IfOp
                n[] += 1
                rec(e.stmt.then_region)
                rec(e.stmt.else_region)
            elseif e.stmt isa ControlFlowOp
                for cb in IRDiff._child_blocks(e.stmt)
                    rec(cb)
                end
            end
        end
    end
    rec(sci.entry)
    return n[]
end

"Derivative of `f` at `x` in both modes, plus the primal through the forward plan."
function both_derivatives(f, x)
    df = DI.derivative(f, FWD, x)
    dr = DI.derivative(f, REV, x)
    return df, dr
end

@testset "Redundant branch elimination on the primal" begin
    points = (prevfloat(1.0), 1.0, nextfloat(1.0), 0.0, -1.0, 2.0, Inf, -Inf, NaN)

    @testset "MWE ternary: derivative 2 everywhere, primal bit-exact" begin
        for x in points
            df, dr = both_derivatives(f_plain, x)
            @test df === 2.0
            @test dr === 2.0
            # The primal through the plan is bit-identical to the direct call.
            y, _ = DI.value_and_derivative(f_plain, FWD, x)
            @test y === f_plain(x)
        end
        @test count_ifs(sci_of(f_plain)) == 0
    end

    @testset "Early-return form" begin
        for x in (prevfloat(1.0), 1.0, nextfloat(1.0), 0.0, 2.0)
            df, dr = both_derivatives(f_early, x)
            @test df === 2.0
            @test dr === 2.0
            y, _ = DI.value_and_derivative(f_early, FWD, x)
            @test y === f_early(x)
        end
        @test count_ifs(sci_of(f_early)) == 0
    end

    @testset "YieldOp form with code after the if" begin
        for x in (prevfloat(1.0), 1.0, nextfloat(1.0))
            df, dr = both_derivatives(f_yield, x)
            @test df === 2.0
            @test dr === 2.0
            y, _ = DI.value_and_derivative(f_yield, FWD, x)
            @test y === f_yield(x)
        end
        @test count_ifs(sci_of(f_yield)) == 0
    end

    @testset "Inverted condition (not_int look-through)" begin
        for x in (prevfloat(1.0), 1.0, nextfloat(1.0))
            df, dr = both_derivatives(f_ne, x)
            @test df === 2.0
            @test dr === 2.0
        end
        @test count_ifs(sci_of(f_ne)) == 0
    end

    @testset "Multi-result if (tuple yields and projections)" begin
        for x in (prevfloat(1.0), 1.0, nextfloat(1.0))
            df, dr = both_derivatives(f_multi, x)
            @test df === 4.0
            @test dr === 4.0
            y, _ = DI.value_and_derivative(f_multi, FWD, x)
            @test y === f_multi(x)
        end
        @test count_ifs(sci_of(f_multi)) == 0
    end

    @testset "Nested capture (callee sub-plan)" begin
        for x in (prevfloat(1.0), 1.0, nextfloat(1.0))
            df, dr = both_derivatives(f_outer, x)
            @test df === 3.0   # f_inner' = 2, plus the identity
            @test dr === 3.0
            y, _ = DI.value_and_derivative(f_outer, FWD, x)
            @test y === f_outer(x)
        end
        @test count_ifs(sci_of(f_inner)) == 0
    end

    @testset "Kink: not rewritten, behavior unchanged" begin
        sci = sci_of(f_kink)
        @test count_ifs(sci) > 0
        for (x, expected) in ((-1.0, 0.0), (0.0, 0.0), (1.0, 1.0))
            df, dr = both_derivatives(f_kink, x)
            @test df == expected
            @test dr == expected
            @test f_kink(x) === (x <= 0.0 ? 0.0 : x)
        end
    end

    @testset "Side effects: no rewrite, effects preserved" begin
        for f in (f_println_A, f_println_B)
            @test count_ifs(sci_of(f)) > 0
            df, dr = both_derivatives(f, 1.0)
            @test df == 0.0   # the branch still selects the tangent at run time
            @test dr == 0.0
            df2, dr2 = both_derivatives(f, 2.0)
            @test df2 == 2.0
            @test dr2 == 2.0
        end
        # Effect in the condition, split by the optimizer into its own statement: the
        # condition VALUE is pure, so the redundant branch may be eliminated, but the
        # effect statement stays in place and still runs.
        sci = sci_of(f_println_C)
        @test any(e.stmt isa Expr && (e.stmt.head === :invoke || e.stmt.head === :call) &&
                  occursin("println", repr(e.stmt)) for (_, e) in sci.entry.body)
        mktemp() do _, io
            redirect_stdout(io) do
                @test DI.derivative(f_println_C, FWD, 1.0) == 2.0
            end
            flush(io)
            seekstart(io)
            @test occursin("C", read(io, String))
        end
        # Effect INSIDE the condition's own call (guard C): no rewrite at all.
        @test count_ifs(sci_of(f_cond_call)) > 0
        mktemp() do _, io
            redirect_stdout(io) do
                @test DI.derivative(f_cond_call, FWD, 1.0) == 0.0
                @test DI.derivative(f_cond_call, REV, 1.0) == 0.0
            end
            flush(io)
            seekstart(io)
            @test occursin("P", read(io, String))
        end
    end

    @testset "Signed zero: bit-exact proof refuses the rewrite" begin
        for f in (f_zero, f_negzero, f_subzero)
            @test count_ifs(sci_of(f)) > 0
        end
        # f_zero(-0.0) must keep returning +0.0 (the then arm), not -0.0.
        @test signbit(f_zero(-0.0)) == false
        @test f_zero(-0.0) === 0.0
        @test signbit(f_zero(0.0)) == false
        # f_negzero(1.0) must keep returning +0.0, not the -0.0 of the else arm.
        @test f_negzero(1.0) === 0.0
        @test signbit(f_negzero(1.0)) == false
        @test f_subzero(-0.0) === 0.0
        @test signbit(f_subzero(-0.0)) == false
        # Derivatives unchanged (branch still selects at run time).
        @test DI.derivative(f_zero, FWD, -0.0) == DI.derivative(f_zero, REV, -0.0)
        @test DI.derivative(f_negzero, FWD, 1.0) == 0.0
        @test DI.derivative(f_negzero, REV, 1.0) == 0.0
    end

    @testset "NaN condition: not rewritten" begin
        @test count_ifs(sci_of(f_nancond)) > 0
        @test f_nancond(NaN) === 0.0
        df, dr = both_derivatives(f_nancond, NaN)
        @test df == dr   # whatever the branch selects, both modes agree with main
    end

    @testset "Condition chain: effects and throws before the if are preserved" begin
        # Effect whose result feeds the predicate: the rewrite may happen (the proof is
        # conditional on the runtime region), but the effect statement sits before the if
        # and must still execute, and the primal stays bit-exact.
        sci = sci_of(f_cond_chain_effect)
        @test any(e.stmt isa Expr && (e.stmt.head === :invoke || e.stmt.head === :call) &&
                  occursin("effidentity", repr(e.stmt)) for (_, e) in sci.entry.body)
        mktemp() do _, io
            redirect_stdout(io) do
                y, _ = DI.value_and_derivative(f_cond_chain_effect, FWD, 1.0)
                @test y === f_cond_chain_effect(1.0)
            end
            flush(io)
            seekstart(io)
            @test occursin("E", read(io, String))
        end
        # Throw inside the condition's value chain (sqrt feeds the predicate): the
        # rewrite happens, the derivative at the branch point becomes the smooth one,
        # and the throw still fires.
        @test count_ifs(sci_of(f_cond_chain_throw)) == 0
        @test DI.derivative(f_cond_chain_throw, FWD, 1.0) == 1.0
        @test DI.derivative(f_cond_chain_throw, REV, 1.0) == 1.0
        @test DI.derivative(f_cond_chain_throw, FWD, 4.0) == 0.5
        @test DI.derivative(f_cond_chain_throw, REV, 4.0) == 0.5
        @test_throws DomainError f_cond_chain_throw(-1.0)
        @test_throws DomainError DI.derivative(f_cond_chain_throw, FWD, -1.0)
    end

    @testset "Inexact fold at the branch point: refused (rounding-mode soundness)" begin
        # (1+eps)*(1-eps) is not representable: the fold is refused, the branch stays and
        # the behavior is identical to no pass.
        @test count_ifs(sci_of(f_inexact)) > 0
        @test f_inexact(1.0) === 0.0
        df, dr = both_derivatives(f_inexact, 1.0)
        @test df == dr
        @test df == 0.0   # the branch still selects the tangent at run time (as on main)
    end

    @testset "R1: non-foldable intrinsics are never evaluated (deny by default)" begin
        # Unit level: the v5 fold policy (`_rb_fold`) refuses every non-foldable family
        # WITHOUT evaluating it (a refused intrinsic returns nothing, never a value).
        for f in (Core.Intrinsics.sqrt_llvm, Core.Intrinsics.rint_llvm,
            Core.Intrinsics.ceil_llvm, Core.Intrinsics.floor_llvm,
            Core.Intrinsics.trunc_llvm, Core.Intrinsics.div_float,
            Core.Intrinsics.fma_float, Core.Intrinsics.muladd_float,
            Core.Intrinsics.fptrunc, Core.Intrinsics.fpext,
            Core.Intrinsics.fptosi, Core.Intrinsics.sitofp,
            Core.Intrinsics.sqrt_llvm_fast, Core.Intrinsics.add_float_fast,
            Core.Intrinsics.llvmcall, Core.Intrinsics.pointerref,
            Core.Intrinsics.checked_sdiv_int,
            # v5 refusals (reviewer §17 + breaker): min/max (signed-zero audit pending),
            # fpiseq (NaN-payload semantics differ from ===), flipsign_int, and ALL
            # native integer folds (breaker cross-arch blocker: sdiv_int(6,0) returns 0
            # on aarch64 but throws DivideError on x86_64).
            Core.Intrinsics.min_float, Core.Intrinsics.max_float,
            Core.Intrinsics.fpiseq, Core.Intrinsics.flipsign_int,
            Core.Intrinsics.sdiv_int, Core.Intrinsics.udiv_int,
            Core.Intrinsics.srem_int, Core.Intrinsics.urem_int,
            Core.Intrinsics.add_int, Core.Intrinsics.sub_int, Core.Intrinsics.mul_int,
            Core.Intrinsics.and_int, Core.Intrinsics.ctlz_int, Core.Intrinsics.cttz_int,
            Core.Intrinsics.sext_int, Core.Intrinsics.trunc_int, Core.Intrinsics.bitcast,
            Core.Intrinsics.eq_int)
            @test IRDiff._rb_fold(f, Any[2.0]) === nothing
        end
        # Trap counter-examples must be refused by POLICY, not by a host-dependent
        # try/catch (breaker): no evaluation happens at all.
        @test IRDiff._rb_fold(Core.Intrinsics.sdiv_int, Any[6, 0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.sdiv_int, Any[typemin(Int), -1]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.srem_int, Any[6, 0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.udiv_int, Any[UInt(6), UInt(0)]) === nothing
        # Policy sanity (reviewer §18 Tier 1): the bit selections still fold (bit manipulation);
        # float COMPARISONS are refused initially like everything else.
        @test IRDiff._rb_fold(Core.Intrinsics.neg_float, Any[-0.0]) === 0.0
        @test IRDiff._rb_fold(Core.Intrinsics.abs_float, Any[-0.0]) === 0.0
        @test IRDiff._rb_fold(Core.Intrinsics.copysign_float, Any[2.0, -1.0]) === -2.0
        @test IRDiff._rb_fold(Core.Intrinsics.eq_float, Any[1.0, 1.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.eq_float, Any[0.0, -0.0]) === nothing
        # Float arithmetic: only exact-zero patterns fold; nonzero results are refused
        # (v5 assumed generality loss, reviewer §17.5).
        @test IRDiff._rb_fold(Core.Intrinsics.sub_float, Any[1.0, 1.0]) === 0.0
        @test IRDiff._rb_fold(Core.Intrinsics.add_float, Any[1.0, 2.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.mul_float, Any[2.0, 3.0]) === nothing
        # Integration level: each family's if SURVIVES the pass (capture-level; the
        # intrinsic call has a non-literal argument so it reaches the pass in the IR).
        for f in (f_sqrtintr, f_rintintr, f_ceillintr, f_feeillintr, f_truncintr,
            f_divfloat, f_fmafloat)
            @test count_ifs(sci_of(f)) > 0
        end
    end

    @testset "RB-2/RNE contract: per-case sign proof for zeros" begin
        # Sign-stable zero forms fold (proven for every rounding mode, MPFR-verified):
        # add(+0,+0) (x+x form) and sub(+0,-0) (x-(-x) form). Both functions are
        # x-dependent so the fold path of the pass itself is exercised (not the
        # frontend's constant folding). They equal 2*(x-1) everywhere: derivative 2.
        @test count_ifs(sci_of(f_addxx)) == 0
        @test count_ifs(sci_of(f_subxx)) == 0
        for f in (f_addxx, f_subxx), x in (prevfloat(1.0), 1.0, nextfloat(1.0), 3.5)
            df, dr = both_derivatives(f, x)
            @test df === 2.0
            @test dr === 2.0
            y, _ = DI.value_and_derivative(f, FWD, x)
            @test y === f(x)              # primal bit-exact through the rewritten plan
        end
        # Cancellation zeros fold only under the explicit RNE contract:
        # add(x,-1) at x≡1 → add(1,-1) = +0 in RNE (=-0 in RDN, out of contract).
        @test count_ifs(sci_of(f_addcancel)) == 0
        df, dr = both_derivatives(f_addcancel, 1.0)
        @test df === 2.0
        @test dr === 2.0
        # The MWE itself: sub_float(1,1) then mul_float(2,0) — cancellation zero under
        # the RNE contract, mul sign stable; preserved with primal bit-exactness.
        y, _ = DI.value_and_derivative(f_plain, FWD, 1.0)
        @test y === 0.0               # +0.0, bit-exact (sign included)
        @test !signbit(y)
        # Unit level (v5): the pattern matcher `_rb_float_zero_fold` — pure bit queries, NO host
        # evaluation of any kind (no native FPU, no MPFR/BigFloat).
        subf = Core.Intrinsics.sub_float
        addf = Core.Intrinsics.add_float
        mulf = Core.Intrinsics.mul_float
        z = IRDiff._rb_float_zero_fold
        # zero patterns fold to the IEEE-754-§6.3-specified sign (bitwise === on ±0.0)
        @test z(subf, Any[1.0, 1.0]) === 0.0        # sub(1,1) cancellation → +0 (RNE contract)
        @test z(addf, Any[1.0, -1.0]) === 0.0       # add(1,-1) cancellation → +0
        @test z(addf, Any[0.0, -0.0]) === 0.0       # add(+0,-0) cancellation → +0
        @test z(subf, Any[0.0, 0.0]) === 0.0        # sub(+0,+0) cancellation → +0
        @test z(subf, Any[0.0, -0.0]) === 0.0       # sub(+0,-0) x-(-x) form → +0 (all modes)
        @test z(subf, Any[-0.0, 0.0]) === -0.0      # sub(-0,+0) x-(-x) form → -0 (all modes)
        @test z(addf, Any[0.0, 0.0]) === 0.0        # add(+0,+0) x+x form → +0 (all modes)
        @test z(addf, Any[-0.0, -0.0]) === -0.0     # add(-0,-0) x+x form → -0 (all modes)
        @test z(mulf, Any[2.0, 0.0]) === 0.0        # mul(2,+0) → +0 (XOR, all modes)
        @test z(mulf, Any[-2.0, 0.0]) === -0.0      # mul(-2,+0) → -0
        @test z(mulf, Any[0.0, -3.0]) === -0.0      # mul(+0,-3) → -0
        @test z(mulf, Any[-0.0, -0.0]) === 0.0      # mul(-0,-0) → +0
        # nonzero results are REFUSED (v5 assumed generality loss, reviewer §17.5). These
        # are the v4 lines ~431/~440 the breaker cited (nonzero/infinite folds expected to
        # succeed): intentionally changed to refusals, documented in the header + docs.
        @test z(subf, Any[3.0, 1.0]) === nothing    # nonzero (v4 folded it to 2.0)
        @test z(addf, Any[0.1, 0.2]) === nothing    # inexact nonzero
        @test z(mulf, Any[2.0, 3.0]) === nothing
        @test z(addf, Any[1e308, 1e308]) === nothing  # overflow
        @test z(mulf, Any[1e-300, 1e-300]) === nothing  # underflow (no zero operand)
        @test z(mulf, Any[1e-300, -1e-300]) === nothing
        # reviewer §17.1 finiteness guards: non-finite operands refused, no computation
        @test z(subf, Any[Inf, Inf]) === nothing    # sub(Inf,Inf) = NaN
        @test z(addf, Any[Inf, -Inf]) === nothing   # add(Inf,-Inf) = NaN
        @test z(mulf, Any[Inf, 0.0]) === nothing    # mul(Inf,0) = NaN
        @test z(mulf, Any[NaN, 0.0]) === nothing    # mul(NaN,0) = NaN
        @test z(addf, Any[NaN, 1.0]) === nothing
        @test z(subf, Any[1.0, NaN]) === nothing
        # subnormal operands refused (flush-to-zero targets would compute different bits)
        @test z(mulf, Any[5e-324, 0.0]) === nothing
        @test z(addf, Any[5e-324, 5e-324]) === nothing
        # wrong arity / non-float constants refused
        @test z(subf, Any[1.0]) === nothing
        @test z(subf, Any[1, 1]) === nothing
        # bit selections (`_rb_bitselect_fold`): fixed-width unsigned bit ops on the
        # reinterpreted bits — specified and identical on every architecture
        @test IRDiff._rb_fold(Core.Intrinsics.neg_float, Any[-0.0]) === 0.0
        @test IRDiff._rb_fold(Core.Intrinsics.abs_float, Any[-0.0]) === 0.0
        @test IRDiff._rb_fold(Core.Intrinsics.copysign_float, Any[2.0, -1.0]) === -2.0
        @test IRDiff._rb_fold(Core.Intrinsics.copysign_float, Any[-2.0, 1.0]) === 2.0
        # float comparisons are REFUSED initially (reviewer §18 Tier 1), without evaluation
        @test IRDiff._rb_fold(Core.Intrinsics.eq_float, Any[0.0, -0.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.ne_float, Any[0.0, -0.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.lt_float, Any[-0.0, 0.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.le_float, Any[1.0, 2.0]) === nothing
        # non-finite / subnormal operands refused for the bit selections too (breaker:
        # native NaN payloads differ cross-arch, so no native NaN evaluation may serve as proof)
        nan1 = reinterpret(Float64, 0x7ff8000000000001)
        @test IRDiff._rb_fold(Core.Intrinsics.neg_float, Any[Inf]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.abs_float, Any[nan1]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.copysign_float, Any[nan1, -1.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.copysign_float, Any[2.0, Inf]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.neg_float, Any[5e-324]) === nothing
        # no rounding-mode state and no float-evaluation machinery anywhere in the pass
        # (purity w.r.t. the cache key: (sci, config, world); zero build-machine state)
        rb_src = read(joinpath(pkgdir(IRDiff), "src", "redundant_branches.jl"), String)
        @test !occursin("Base.rounding", rb_src)
        @test !occursin("host_rne", rb_src)
        @test !occursin("BigFloat(", rb_src)
        @test !occursin("setprecision(", rb_src)
        @test !isdefined(IRDiff, :_rb_host_rne)
        @test !isdefined(IRDiff, :_rb_float_exact)
        @test !isdefined(IRDiff, :_rb_zero_sign)
        @test !isdefined(IRDiff, :_rb_fold_allowed)
    end

    @testset "B2/v5: build-mode changes cannot change the pass output (real fesetround)" begin
        # v5 evaluates NO float arithmetic on the host, so the rewrite decision is
        # independent of the build machine's FPCR mode — verified here with REAL mode
        # changes (skipped where fesetround is unsupported). Execution under non-RNE
        # remains out of contract (header "Rounding-mode contract").
        @test count_ifs(sci_of(f_plain)) == 0
        for mode in (_RB_MODE_RDN, _RB_MODE_RU, _RB_MODE_RZ)
            _rb_with_mode(mode) do
                @test count_ifs(sci_of(f_plain)) == 0
                @test count_ifs(sci_of(f_addcancel)) == 0
                @test count_ifs(sci_of(f_addxx)) == 0
                @test count_ifs(sci_of(f_subxx)) == 0
            end
        end
        # Cache coherence (breaker blocker 1): a plan PREPARED under an RDN build mode and
        # EXECUTED under RNE must give the same result as an RNE-prepared plan (the plan
        # object is mode-independent in v5; in v4 the RDN-prepared plan gave 0.0 here).
        if _RB_MODE_RDN !== nothing
            prep_rdn = _rb_with_mode(_RB_MODE_RDN) do
                DI.prepare_gradient(f_plain, REV, 1.0)
            end
            y, g = DI.value_and_gradient(f_plain, prep_rdn, REV, 1.0)   # executed under RNE
            @test y === 0.0
            @test g === 2.0
            prep_rne = DI.prepare_gradient(f_plain, REV, 1.0)
            y2, g2 = DI.value_and_gradient(f_plain, prep_rne, REV, 1.0)
            @test y2 === y
            @test g2 === g
        end
        # The adversarial sign-mismatch case must NOT be merged under any build mode:
        # then-arm literal -0.0 vs else-arm (x-x) which is +0 under RNE.
        @test count_ifs(sci_of(f_negzero_mismatch)) > 0
        _rb_with_mode(_RB_MODE_RDN) do
            @test count_ifs(sci_of(f_negzero_mismatch)) > 0
        end
        # behavior of the adversarial function is unchanged (primal + derivatives)
        @test f_negzero_mismatch(1.0) === -0.0
        @test signbit(f_negzero_mismatch(1.0))
        for x in (prevfloat(1.0), 1.0, nextfloat(1.0))
            df, dr = both_derivatives(f_negzero_mismatch, x)
            @test df == dr
        end
    end

    @testset "v5 assumed generality loss: nonzero float folds refused (reviewer §17.5)" begin
        # f_nonzero_miss: arms agree on the NONZERO constant 4.0 at x≡2 (mul_float(2,2)).
        # The minimal pass refuses (no host float evaluation) → conservative miss: the
        # branch stays and the derivative at x=2 remains the taken arm's (0.0). This is an
        # ASSUMED DIFFERENCE with LLVM's pre-AD InstCombine (which folds mul(2,2) via its
        # software APFloat and would give 2.0) — documented, not a preserved parity.
        @test count_ifs(sci_of(f_nonzero_miss)) > 0
        @test f_nonzero_miss(2.0) === 4.0                    # primal unchanged
        df, dr = both_derivatives(f_nonzero_miss, 2.0)
        @test df === dr === 0.0                              # branchy derivative preserved
        for x in (1.0, 3.0)
            df, dr = both_derivatives(f_nonzero_miss, x)
            @test df === dr === 2.0                          # away from the branch: unchanged
            y, _ = DI.value_and_derivative(f_nonzero_miss, FWD, x)
            @test y === f_nonzero_miss(x)                    # primal bit-exact
        end
        # f_g (parent corpus): non-redundant branch — arms differ at x=1 (5.0 vs 0.0).
        # Must stay unchanged; parity with Enzyme-on-g (which also keeps the select).
        @test count_ifs(sci_of(f_g)) > 0
        @test f_g(1.0) === 5.0
        df, dr = both_derivatives(f_g, 1.0)
        @test df === dr === 0.0
        for x in (prevfloat(1.0), nextfloat(1.0), 3.0)
            df, dr = both_derivatives(f_g, x)
            @test df === dr === 2.0
            y, _ = DI.value_and_derivative(f_g, REV, x)
            @test y === f_g(x)                               # primal bit-exact (rev too)
        end
    end

    @testset "v5: all native integer folds disabled (breaker cross-arch blocker)" begin
        # f_sdiv_zero: sdiv_int(6,0) returns 0 on aarch64 but throws DivideError on
        # x86_64 — in v4 the try/catch and the rewrite decision depended on the host
        # (arm64 rewrote the branch away; x86 kept it). v5 disables ALL native integer
        # folds → the branch stays identically on every architecture.
        @test count_ifs(sci_of_tt(f_sdiv_zero, Tuple{Int})) > 0
        @test f_sdiv_zero(0) === 0
        @test f_sdiv_zero(3) === 2
        @test count_ifs(sci_of_tt(f_sdiv_over, Tuple{Int})) > 0
        @test f_sdiv_over(-1) === 0
        @test f_sdiv_over(2) === div(typemin(Int), 2)
        # unit level: refused by policy without any evaluation (no host-dependent trap)
        @test IRDiff._rb_fold(Core.Intrinsics.sdiv_int, Any[6, 0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.sdiv_int, Any[typemin(Int), -1]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.srem_int, Any[6, 0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.udiv_int, Any[UInt(6), UInt(0)]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.urem_int, Any[UInt(6), UInt(0)]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.add_int, Any[1, 2]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.trunc_int, Any[Int8, 300]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.bitcast, Any[Int64, -0.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.ctlz_int, Any[Int64(0)]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.flipsign_int, Any[1, -1]) === nothing
    end

    @testset "v5: non-finite operands refused (reviewer §17.1, integration)" begin
        # f_inf_zero: at x≡0 the else arm is (x-x)*Inf = +0.0 * Inf = NaN — the mul fold
        # is refused (non-finite operand) so the proof fails and the branch stays.
        @test count_ifs(sci_of(f_inf_zero)) > 0
        @test isnan(f_inf_zero(1.0))                          # primal unchanged (NaN)
        @test f_inf_zero(0.0) === 0.0
        df, dr = both_derivatives(f_inf_zero, 0.0)
        @test df == dr                                        # fwd/rev agree (branchy)
    end

    @testset "v5: abs/min/max AD rules unaffected by the fold refusal" begin
        # Distinction (user-requested): refusing `min/max_float` as CONSTANT FOLDS in the
        # redundant-branch pass says nothing about the dedicated AD rules for abs/min/max
        # (jvp/prim rev in src/forward_rules.jl, src/primitives.jl, split 0.5/0.5 on ties
        # in src/scalar_rules.jl). Baseline replayed from main 20f4370 and re-verified on
        # this v5 MD5, forward+reverse, chainrules_fallback=false.
        # abs: sign(x) away from 0, conventional 0 at the kink x=0.
        for (x, expected) in ((-2.0, -1.0), (0.0, 0.0), (2.0, 1.0))
            df, dr = both_derivatives(abs, x)
            @test df === expected
            @test dr === expected
        end
        # max/min on vectors: derivative of the selected arm away from a tie,
        # conventional 0.5/0.5 subgradient split at a tie.
        for (f, v, expected) in ((f_maxvec, [2.0, 1.0], [1.0, 0.0]),
            (f_maxvec, [1.0, 1.0], [0.5, 0.5]),
            (f_minvec, [1.0, 1.0], [0.5, 0.5]),
            (f_minvec, [2.0, 1.0], [0.0, 1.0]))
            @test DI.gradient(f, FWD, v) == expected
            @test DI.gradient(f, REV, v) == expected
        end
        # max(x, x): both arguments are the same variable, tie split sums back to 1.
        df, dr = both_derivatives(f_maxxx, 1.0)
        @test df === 1.0
        @test dr === 1.0
        # Composed function: path-wise away from kinks, conventional subgradient at ties
        # (g = abs(x-1) + max(x,0); at x=0 the max tie gives 0.5 and abs gives -1).
        for (x, expected) in ((-1.0, -1.0), (0.0, -0.5), (1.0, 1.0), (2.0, 2.0))
            df, dr = both_derivatives(f_absmax_composed, x)
            @test df === expected
            @test dr === expected
            y, _ = DI.value_and_derivative(f_absmax_composed, FWD, x)
            @test y === f_absmax_composed(x)                  # primal bit-exact
        end
        # The fold refusal itself is unchanged: min/max remain non-foldable constants
        # in the pass (unit-level, deny-by-default whitelist).
        @test IRDiff._rb_fold(Core.Intrinsics.max_float, Any[1.0, 2.0]) === nothing
        @test IRDiff._rb_fold(Core.Intrinsics.min_float, Any[1.0, 2.0]) === nothing
    end

    @testset "v5: ReLU — hand-written if vs native max rule" begin
        # User-requested example, baseline replayed from main and re-verified on this v5
        # MD5 (fwd+rev, chainrules_fallback=false). The classical derivative of ReLU does
        # not exist at 0; the two forms follow different documented conventions and
        # neither is a bug:
        #  - relu_if (manual if): path-wise — at x=0 the else branch is taken → 0.
        #    The pass MUST keep this branch: the arms (x vs zero(x)) are not bit-identical
        #    over the whole region where the condition holds.
        #  - relu_max (native max rule): 0.5/0.5 tie split at x=0 → 0.5.
        @test count_ifs(sci_of(relu_if)) > 0                  # branch preserved
        for (x, expected_if, expected_max) in ((-1.0, 0.0, 0.0),
            (0.0, 0.0, 0.5),
            (1.0, 1.0, 1.0))
            df, dr = both_derivatives(relu_if, x)
            @test df === expected_if
            @test dr === expected_if
            dfm, drm = both_derivatives(relu_max, x)
            @test dfm === expected_max
            @test drm === expected_max
            # primal bit-exact through the plans for both forms
            y1, _ = DI.value_and_derivative(relu_if, FWD, x)
            @test y1 === relu_if(x)
            y2, _ = DI.value_and_derivative(relu_max, FWD, x)
            @test y2 === relu_max(x)
        end
    end

    @testset "v6: zero folds built in the exact operand type (breaker F32, reviewer §20)" begin
        # Every new F16/F32 assertion below FAILS on v5 (which returned Float64 zeros).
        z = IRDiff._rb_float_zero_fold
        subf = Core.Intrinsics.sub_float
        addf = Core.Intrinsics.add_float
        mulf = Core.Intrinsics.mul_float
        for (T, one, two) in ((Float16, Float16(1), Float16(2)),
            (Float32, 1.0f0, 2.0f0),
            (Float64, 1.0, 2.0))
            pos0, neg0 = zero(T), -zero(T)
            # sub(a,a) → +0 (RNE contract), in type T with exact bits
            @test z(subf, Any[one, one]) === pos0
            # add(a,-a) → +0 (RNE contract)
            @test z(addf, Any[one, -one]) === pos0
            # add(a,a) with a=±0 → sign of a (§20.3: add(-0,-0) → -0)
            @test z(addf, Any[pos0, pos0]) === pos0
            @test z(addf, Any[neg0, neg0]) === neg0
            # sub(a,-a) with a=±0 → sign of a
            @test z(subf, Any[pos0, neg0]) === pos0
            @test z(subf, Any[neg0, pos0]) === neg0
            # mul(x,±0) → sign XOR (§20.3: mul(-2,0) → -0)
            @test z(mulf, Any[two, pos0]) === pos0
            @test z(mulf, Any[two, neg0]) === neg0
            @test z(mulf, Any[-two, pos0]) === neg0
            @test z(mulf, Any[-two, neg0]) === pos0
            # sign bits are exact, not just values
            @test signbit(z(mulf, Any[-two, pos0])) === true
            @test signbit(z(addf, Any[neg0, neg0])) === true
            # non-finite / subnormal refusals locked per type
            @test z(subf, Any[T(Inf), T(Inf)]) === nothing
            @test z(mulf, Any[T(Inf), pos0]) === nothing
            subnormal = T === Float16 ? reinterpret(Float16, UInt16(0x0001)) :
                        T === Float32 ? reinterpret(Float32, UInt32(0x00000001)) :
                        reinterpret(Float64, UInt64(0x0000000000000001))
            @test z(addf, Any[subnormal, one]) === nothing
        end
        # mixed-type operands refused (v6 guard, mul_float included)
        @test z(mulf, Any[0.0f0, 2.0]) === nothing
        @test z(mulf, Any[0.0, 2.0f0]) === nothing
        @test z(subf, Any[1.0f0, 1.0]) === nothing
        @test z(addf, Any[1.0f0, -1.0]) === nothing
        @test z(subf, Any[Float16(1), 1.0f0]) === nothing
        # bit-select locks (§20.2.5: unchanged by v6, type-preserving via reinterpret)
        bs = IRDiff._rb_bitselect_fold
        @test bs(Core.Intrinsics.neg_float, Any[2.0f0]) === -2.0f0
        @test bs(Core.Intrinsics.abs_float, Any[-2.0f0]) === 2.0f0
        @test bs(Core.Intrinsics.copysign_float, Any[2.0f0, -1.0f0]) === -2.0f0
        @test bs(Core.Intrinsics.neg_float, Any[Float16(2)]) === Float16(-2)
        @test bs(Core.Intrinsics.abs_float, Any[Float16(-2)]) === Float16(2)
        @test bs(Core.Intrinsics.copysign_float, Any[2.0, -1.0]) === -2.0
        @test bs(Core.Intrinsics.copysign_float, Any[2.0f0, -1.0]) === nothing  # mixed refused
        # end-to-end: f_mwe32 — on v5 ifs stayed 1 and fwd=rev=0.0 at x=1.0f0
        @test count_ifs(sci_of_tt(f_mwe32, Tuple{Float32})) == 0
        for x in (prevfloat(1.0f0), 1.0f0, nextfloat(1.0f0), 0.0f0, 2.0f0)
            @test DI.derivative(f_mwe32, FWD, x) === 2.0f0
            @test DI.derivative(f_mwe32, REV, x) === 2.0f0
            y, _ = DI.value_and_derivative(f_mwe32, FWD, x)
            @test y === f_mwe32(x)                      # primal bit-exact
            y, _ = DI.value_and_derivative(f_mwe32, REV, x)
            @test y === f_mwe32(x)
        end
        # end-to-end: f_mwe16 (§20.3: → 2.0 Float16)
        @test count_ifs(sci_of_tt(f_mwe16, Tuple{Float16})) == 0
        for x in (prevfloat(Float16(1)), Float16(1), nextfloat(Float16(1)))
            @test DI.derivative(f_mwe16, FWD, x) === Float16(2)
            @test DI.derivative(f_mwe16, REV, x) === Float16(2)
            y, _ = DI.value_and_derivative(f_mwe16, FWD, x)
            @test y === f_mwe16(x)
        end
        # Float64 lock (§19.1): the original MWE is unchanged
        @test count_ifs(sci_of(f_plain)) == 0
        @test DI.derivative(f_plain, FWD, 1.0) === 2.0
        @test DI.derivative(f_plain, REV, 1.0) === 2.0
    end

    @testset "Many sequential redundant ifs: all rewritten (cap removed)" begin
        # 100/100 rewritten: deep rewrite chains exercise the incremental use/def maps,
        # verified against a full rebuild after every rewrite (_RB_CHECK_MAPS).
        @test count_ifs(sci_of(f_many100)) == 0
        @test count_ifs(sci_of(f_many20)) == 0
        # Forward derivative: each term contributes 2.0, so 2n everywhere (the smooth
        # underlying derivative), including at the branching points.
        for x in (1.0, 37.5, 50.0, 100.0)
            @test DI.derivative(f_many100, FWD, x) === 200.0
        end
        for x in (1.0, 10.5, 20.0)
            df, dr = both_derivatives(f_many20, x)
            @test df === 40.0
            @test dr === 40.0
        end
        # Primal bit-exact through the plan.
        y, _ = DI.value_and_derivative(f_many100, FWD, 37.0)
        @test y === f_many100(37.0)
        # lower_to_ir round-trip on the heavily rewritten sci.
        @test IRDiff.lower_to_ir(sci_of(f_many100)) isa Core.Compiler.IRCode
    end

    @testset "Trapping speculation: not rewritten" begin
        @test count_ifs(sci_of(f_sqrt)) > 0
        @test f_sqrt(1.0) === 0.0
        @test DI.derivative(f_sqrt, FWD, 1.0) == 0.0
        @test DI.derivative(f_sqrt, REV, 1.0) == 0.0
        @test_throws DomainError f_sqrt(prevfloat(1.0))
    end

    @testset "Too many statements: not rewritten" begin
        @test count_ifs(sci_of(f_big)) > 0
        for x in (1.0, 2.0)
            df, dr = both_derivatives(f_big, x)
            @test df == dr
        end
    end

    @testset "Ordinary non-redundant branch: preserved" begin
        @test count_ifs(sci_of(f_ord)) > 0
        @test DI.derivative(f_ord, FWD, 1.0) == 1.0
        @test DI.derivative(f_ord, REV, 1.0) == 1.0
        @test DI.derivative(f_ord, FWD, -1.0) == -1.0
        @test DI.derivative(f_ord, REV, -1.0) == -1.0
    end

    @testset "Structured invariants after rewrite" begin
        for f in (f_plain, f_early, f_yield, f_ne, f_multi)
            sci = sci_of(f)
            # verify_ir already ran inside the capture (config.verify_ir defaults to true);
            # lower_to_ir must round-trip the rewritten sci.
            ir = IRDiff.lower_to_ir(sci)
            @test ir isa Core.Compiler.IRCode
        end
    end
end

end # module
