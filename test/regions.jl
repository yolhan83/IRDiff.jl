module RegionTests
using Test, IRDiff
import IRStructurizer as S
import DifferentiationInterface as DI
const D = IRDiff

@testset "Loop exits follow nested branches but stop at inner loops" begin
    outer, inner = S.Block(), S.Block()
    S.StructuredIRCode(Any[], Any[], outer, 0)
    push!(outer, S.LoopOp(inner, Any[]), Nothing)
    for body in (outer, inner)
        body.terminator = S.ContinueOp(Any[1])
        left, right = S.Block(), S.Block()
        push!(body, S.IfOp(true, left, right), Nothing)
        left.terminator = S.BreakOp(Any[2])
        right.terminator = S.YieldOp(Any[])
        a, b = S.Block(), S.Block()
        push!(right, S.IfOp(true, a, b), Nothing)
        a.terminator = S.ContinueOp(Any[3])
        b.terminator = S.BreakOp(Any[4])
        cs, bs = S.ContinueOp[], S.BreakOp[]
        D._collect_loop_terminators!(cs, bs, body)
        terms = S.reachable_terminators(body)
        @test cs == filter(t -> t isa S.ContinueOp, terms) ==
              [body.terminator, a.terminator]
        @test bs == filter(t -> t isa S.BreakOp, terms) == [left.terminator, b.terminator]
    end
end

@testset "Replace block arguments without touching the same SSA number" begin
    body, a, b = S.Block(), S.Block(), S.Block()
    S.StructuredIRCode(Any[], Any[], body, 0)
    arg = S.BlockArgument(1, Bool)
    old = D._barg_key(1)
    new = Core.SSAValue(2)
    push!(body, Expr(:call, identity, arg), Bool)
    push!(body, Core.PiNode(arg, Bool), Bool)
    push!(body, S.IfOp(arg, a, b), Nothing)
    a.terminator = S.YieldOp(Any[arg, Core.SSAValue(1)])
    b.terminator = Core.ReturnNode(arg)
    body.terminator = S.ConditionOp(arg, Any[arg])
    @test D._count_uses(body, old) == 7
    @test D._count_uses!(body, old, D.Operand(new), true) == 7
    @test D._count_uses(body, old) == 0
    @test D._count_uses(body, D._ssa_key(2)) == 7
    @test a.terminator.values == Any[new, Core.SSAValue(1)]
    @test b.terminator.val === new
end

@testset "Structured IR validation" begin
    root, a, b = S.Block(), S.Block(), S.Block()
    sci = S.StructuredIRCode(Any[], Any[], root, 0)
    push!(root, S.IfOp(true, a, b), Nothing)
    root.terminator = Core.ReturnNode(nothing)
    @test_throws "invalid terminators" D._verify_structured_ir(sci)
    a.terminator = S.YieldOp(Any[])
    b.terminator = S.YieldOp(Any[])
    @test isnothing(D._verify_structured_ir(sci))
    push!(a, Expr(:call, identity, 1), Int)
    b.terminator = Core.ReturnNode(Core.SSAValue(2))
    @test_throws "used but not defined" D.lower_to_ir(sci)
    @test D._rewrite_forward_calls!(sci, D.TypeList(), false) === sci
    @test_throws "used but not defined" D._rewrite_forward_calls!(sci, D.TypeList(), true)
    b.terminator = S.YieldOp(Any[])
    push!(b, 2, Expr(:call, identity, 2), Int, UInt32(0))
    @test_throws "defined in multiple blocks" D._verify_structured_ir(sci)
end

@testset "Differentiated loops separate results from carries" begin
    root, body = S.Block(), S.Block()
    sci = S.StructuredIRCode(Any[], Any[], root, 0)
    push!(body.args, S.BlockArgument(1, Int))
    push!(root, S.LoopOp(body, Any[0]), Tuple{Int,Int})
    root.terminator = Core.ReturnNode(Core.SSAValue(1))
    body.terminator = S.BreakOp(Any[1, 2])
    @test isnothing(D._verify_structured_ir(sci, true))
    body.terminator = S.BreakOp(Any[1])
    @test_throws "Invalid break" D._verify_structured_ir(sci, true)
    body.terminator = S.ContinueOp(Any[1, 2])
    @test_throws "Invalid continue" D._verify_structured_ir(sci, true)
end

function nested(x)
    s = 0.0
    for v in x
        v < 0 && continue
        v > 4 && break
        for w in x
            w < 0 && continue
            w > 3 && break
            s += v * w
        end
    end
    return s
end

@testset "Nested exits in both AD modes" begin
    x = [2.0, -1.0, 3.5, 5.0, 1.0]
    @test D.gradient(nested, x) == [7.5, 0.0, 2.0, 0.0, 0.0]
    prep = D.prepare_pushforward(nested, x)
    @test D.value_and_pushforward(prep, nested, x, ones(5)) == (11.0, 9.5)
end

@testset "Reverse over a forward loop with different exit and carry arities" begin
    function loss(x)
        s = 0.0
        for v in x
            s += abs(v) <= 0.5 ? v^2 / 2 : 0.5 * (abs(v) - 0.25)
        end
        return s
    end
    backend = DI.SecondOrder(AutoIRDiff(), AutoIRDiffForward())
    @test DI.hessian(loss, backend, [0.2, 0.3, 1.0]) ≈ [1.0 0 0; 0 1 0; 0 0 0]
end
end
