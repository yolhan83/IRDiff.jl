# Regression tests for the conservative redundant-branch elimination on the primal
# (`src/redundant_branches.jl`). All tests run with `chainrules_fallback=false`, in forward
# AND reverse mode: the pass rewrites the captured primal identically for both modes.
module RedundantBranchTests

using Test, IRDiff
import DifferentiationInterface as DI
using IRDiff: IRDiffConfig, capture_structured_ir
using IRStructurizer: IfOp, ControlFlowOp

const FWD = AutoIRDiffForward(chainrules_fallback = false)
const REV = AutoIRDiff(chainrules_fallback = false)
const CONFIG = IRDiffConfig(forward = true, chainrules_fallback = false)

"Capture the structured IR of `f` on `Float64` (the pass runs inside the capture)."
sci_of(f) = capture_structured_ir(f, Tuple{Float64}, CONFIG)[2]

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
