module RegionTests
using Test, IRDiff
import ForwardDiff
import IRStructurizer as S
import DifferentiationInterface as DI
const D = IRDiff

# The lower-only case goes through the continuation of the short-circuit
# condition and projects its result after the early-return flag and value.
@noinline function bounded_pair(a, b, y)
    lower = isfinite(a)
    upper = isfinite(b)
    if lower && upper
        y + a, y + b
    elseif lower
        y + a, y
    elseif upper
        b - y, y
    else
        y, zero(y)
    end
end

@testset "Tuple projections after nested returns" begin
    loss(x) = sum(bounded_pair(x[1], x[2], x[3]))
    x = [0.0, Inf, 0.2]
    dirs = ([1.0, 2.0, 3.0], [-2.0, 1.0, 0.5])
    p = D.prepare_gradient(loss, x)
    q = DI.prepare_pushforward(loss, AutoIRDiffForward(), x, dirs)
    for (a, b, g) in ((0.0, Inf, [1, 0, 2]), (0.0, 1.0, [1, 1, 2]),
        (-Inf, 1.0, [0, 1, 0]), (-Inf, Inf, [0, 0, 1]))
        x .= (a, b, 0.2)
        y, grad = D.value_and_gradient(p, loss, x)
        @test y == loss(x)
        @test grad == g
        @test D.gradient(p, loss, x) == g
        @test D.pushforward(loss, x, dirs[1]) == sum(g .* dirs[1])
        @test DI.pushforward(loss, q, AutoIRDiffForward(), x, dirs) ==
              map(d -> sum(g .* d), dirs)
    end
end

struct RepeatedValue{T} <: AbstractVector{T}
    value::T
    n::Int
end
Base.size(x::RepeatedValue) = (x.n,)
Base.getindex(x::RepeatedValue, i::Int) = x.value
Base.map(f::Function, x::RepeatedValue) = RepeatedValue(f(x.value), x.n)
Base.Broadcast.broadcasted(f, x::RepeatedValue) = map(f, x)

@noinline function read_bundle(bundle, data)
    bundle.params[1] * data[1] + bundle.params[2] * data[2]
end

@testset "Structured observations and specialized array maps" begin
    x = [2.0, 3.0]
    dirs = (x, reverse(x))
    lazy(z) = map(sin, RepeatedValue(z[1], 3))[2]
    @test D.pushforward(lazy, x, x) ≈ 2cos(x[1])
    @test collect(D.pushforward_batch(lazy, x, dirs)) ≈ [2cos(x[1]), 3cos(x[1])]
    mapped(z) = sum(i -> z[i]^2, 1:length(z))
    @test D.gradient(mapped, x) == 2 .* x
    obs = (data = [4.0, 5.0],)
    loss(z, o) = read_bundle((params = z, observations = o), o.data)
    @test DI.gradient(loss, AutoIRDiff(), x, DI.Constant(obs)) == obs.data
end

@testset "Loop exits follow nested branches but stop at inner loops" begin
    outer, inner = S.Block(), S.Block()
    S.StructuredIRCode(Any[], Any[], outer, 0)
    push!(outer, S.LoopOp(inner, Any[]), Nothing)
    for body in (inner, outer)
        body.terminator = S.ContinueOp(Any[1])
        left, right = S.Block(), S.Block()
        push!(body, S.IfOp(true, left, right), Nothing)
        left.terminator = S.BreakOp(Any[2])
        right.terminator = S.YieldOp(Any[])
        a, b = S.Block(), S.Block()
        push!(right, S.IfOp(true, a, b), Nothing)
        a.terminator = S.ContinueOp(Any[3])
        b.terminator = S.BreakOp(Any[4])
        terms = S.carries(S.LoopOp(body, Any[0])).terminators
        @test filter(t -> t isa S.ContinueOp, terms) == [body.terminator, a.terminator]
        @test filter(t -> t isa S.BreakOp, terms) == [left.terminator, b.terminator]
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

function roots(op)
    entry = S.Block()
    sci = S.StructuredIRCode(Any[], Any[], entry, 0)
    push!(entry, op,
        op isa S.LoopOp ? Tuple{Vector{Float64},Vector{Float64}} : Tuple{Vector{Float64}})
    ssas, args = Dict{Int,Vector{D.IRKey}}(), Dict{Int,Vector{D.IRKey}}()
    outs = Dict{Int,Vector{Vector{D.IRKey}}}()
    w = D._AnalysisWork(D._analysis_index(sci))
    D._solve!(D._build_root_map!, w, entry, Set{Int}(), ssas, args, outs,
        Set{Int}(), Set([1, 2]), Dict{Int,Vector{D.Operand}}())
    return args, outs[1]
end

@testset "One structural snapshot serves independent queries" begin
    entry, body = S.Block(), S.Block()
    tt = Tuple{typeof(identity),Float64}
    sci = S.StructuredIRCode(Any[typeof(identity), Float64], Any[], entry, 0)
    append!(body.args, [S.BlockArgument(i, Float64) for i in 1:2])
    op = S.ForOp(1, 3, 1, S.BlockArgument(3, Int), body, Any[0.0, 0.0])
    push!(entry, op, Tuple{Float64,Float64})
    body.terminator = S.ContinueOp(Any[body.args[2], Core.Argument(2)])
    push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), 1), Float64)
    entry.terminator = Core.ReturnNode(Core.SSAValue(2))

    index = D._analysis_index(sci)
    @test index.ivs == Set([3])
    @test index.owners == Dict(1 => 1, 2 => 1, 3 => 1)
    @test index.regions[entry].depth == 0
    @test index.regions[body].depth == 1
    @test index.regions[entry].projections[1] == [(2, 1)]
    @test isempty(index.regions[body].projections)
    @test index.loops[1].op === op
    @test only(index.loops[1].terminators) === body.terminator
    @test length(index.feedback[body]) == 2
    @test index.users[D._arg_key(2)] == [1]
    @test index.users[D._ssa_key(1)] == [2]
    users = deepcopy(index.users)
    transfers = copy(index.transfers)

    # Effect summaries may add consumers, but only to this solver.
    effects = Dict(2 => [D.Operand(Core.Argument(2))])
    work = D._with_effect_users(index, effects, Dict{Int,Vector{D.Operand}}())
    @test work.users[D._arg_key(2)] == [1, 2]
    @test index.users == users
    for act in (D.ACT_ACTIVE, D.ACT_CONST, D.ACT_ACTIVE)
        analysis = D.analyze_structured_ir(sci, [D.ACT_CONST, act]; index)
        @test analysis.ret_activity == act
        @test analysis.blockarg_activities[1] == act
    end
    mask = (false, true)
    p = D._compile_forward_plan(D._Key((tt, mask)), D.TypeRef(tt), mask, sci, nothing,
        D.TypeRef(Float64), D.IRDiffConfig(forward = true), D.get_world_counter(),
        D._InProgress(), nothing, index)
    @test p.closure(identity, 4.0, nothing, 2.0) == (4.0, 2.0)
    @test index.users == users
    @test index.transfers == transfers
    @test isempty(D._maybe_undef_values(index))
    @test_throws ArgumentError D.analyze_structured_ir(
        S.StructuredIRCode(Any[], Any[], S.Block(), 0), D.ActivityKind[]; index)
end

@testset "Region scope, distinct exits and rebuilt field transfers" begin
    entry, body, left, right = S.Block(), S.Block(), S.Block(), S.Block()
    sci = S.StructuredIRCode(Any[], Any[], entry, 0)
    arg = S.BlockArgument(1, Float64)
    push!(body.args, arg)
    push!(entry, S.LoopOp(body, Any[S.Undef(Float64)]), Tuple{Float64,Float64})
    push!(body, S.IfOp(true, left, right), Nothing)
    left.terminator = S.ContinueOp(Any[arg])
    right.terminator = S.BreakOp(Any[1.0, arg])
    for i in 1:2
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), i), Float64)
    end
    entry.terminator = Core.ReturnNode(Core.SSAValue(4))
    index = D._analysis_index(sci)
    @test isempty(index.yields[2])
    @test index.regions[left].depth == index.regions[right].depth == 1
    @test index.users[D._barg_key(1)] == [1]
    @test D._maybe_undef_values(index) == Set([D._barg_key(1), D._ssa_key(4)])
    @test D._maybe_undef_values(index) == D._maybe_undef_values(sci)
    right.terminator = S.BreakOp(Any[arg, 1.0])
    rebuilt = D._analysis_index(sci)
    @test D._maybe_undef_values(rebuilt) == Set([D._barg_key(1), D._ssa_key(3)])
    @test right.terminator in rebuilt.loops[1].terminators
end

@testset "Memory and control facts stay local to their region queries" begin
    entry, left, right = S.Block(), S.Block(), S.Block()
    sci = S.StructuredIRCode(Any[Vector{Float64}, Bool], Any[], entry, 0)
    push!(entry, Expr(:call, similar, Core.Argument(1)), Vector{Float64})
    push!(entry, S.IfOp(Core.Argument(2), left, right), Tuple{Float64})
    push!(left, Core.PiNode(Core.SSAValue(1), Vector{Float64}), Vector{Float64})
    push!(left, Expr(:call, setindex!, Core.SSAValue(3), 1.0, 1), Vector{Float64})
    left.terminator = S.YieldOp(Any[1.0])
    push!(right, Expr(:call, getindex, Core.Argument(1), 1), Float64)
    right.terminator = S.YieldOp(Any[Core.SSAValue(5)])
    push!(entry, Expr(:call, Core.getfield, Core.SSAValue(2), 1), Float64)
    entry.terminator = Core.ReturnNode(Core.SSAValue(6))
    index = D._analysis_index(sci)
    @test [i.ssa_idx for i in index.expressions[index.regions[left].expressions]] == [4]
    @test [i.ssa_idx for i in index.expressions[index.regions[right].expressions]] == [5]
    @test index.memory.parents[3] == [1]
    @test !(1 in D._read_only_allocations(index))
    @test !(1 in index.memory.unsafe)
    @test index.users[D._ssa_key(5)] == [2]
    @test index.users[D._arg_key(2)] == [2]
    @test length(index.yields[2]) == 2
    @test index.regions[entry].projections[2] == [(6, 1)]
end

@testset "Loop dependencies converge beyond 64 passes" begin
    n = 128
    for reverse_order in (false, true)
        entry, body = S.Block(), S.Block()
        sci = S.StructuredIRCode(Any[Float64], Any[], entry, 0)
        append!(body.args, [S.BlockArgument(i, Float64) for i in 1:n])
        init = Any[zeros(n)...]
        init[reverse_order ? 1 : n] = Core.Argument(1)
        body.terminator = S.ContinueOp(reverse_order ?
                                       Any[body.args[1], body.args[1:(end - 1)]...] :
                                       Any[body.args[2:end]..., body.args[end]])
        op = S.ForOp(1, n, 1, S.BlockArgument(n + 1, Int), body, init)
        push!(entry, op, NTuple{n,Float64})
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), reverse_order ? n : 1),
            Float64)
        entry.terminator = Core.ReturnNode(Core.SSAValue(2))
        a = D.analyze_structured_ir(sci, [D.ACT_ACTIVE])
        @test a.ret_activity == D.ACT_ACTIVE
        @test all(i -> a.blockarg_activities[i] == D.ACT_ACTIVE, 1:n)
        @test a.blockarg_activities[n + 1] == D.ACT_CONST
        body.terminator = S.ContinueOp(Any[body.args...])
        @test D.analyze_structured_ir(sci, [D.ACT_ACTIVE]).ret_activity == D.ACT_CONST
    end
    body = S.Block()
    append!(body.args, [S.BlockArgument(i, Vector{Float64}) for i in 1:n])
    body.terminator = S.ContinueOp(Any[body.args[2:end]..., body.args[end]])
    init = Any[fill(Core.Argument(1), n - 1)..., Core.Argument(2)]
    args, out = roots(S.ForOp(1, n, 1, S.BlockArgument(n + 1, Int), body, init))
    @test args[1] == out[1] == [D._arg_key(1), D._arg_key(2)]
end

@testset "A later write activates an earlier read through a memory alias" begin
    entry = S.Block()
    sci = S.StructuredIRCode(Any[Vector{Float64}, Float64], Any[], entry, 0)
    push!(entry, Expr(:call, similar, Core.Argument(1)), Vector{Float64})
    push!(entry, Core.PiNode(Core.SSAValue(1), Vector{Float64}), Vector{Float64})
    push!(entry, Expr(:call, getindex, Core.SSAValue(2), 1), Float64)
    push!(entry, Expr(:call, setindex!, Core.SSAValue(1), Core.Argument(2), 1),
        Vector{Float64})
    entry.terminator = Core.ReturnNode(Core.SSAValue(3))
    a = D.analyze_structured_ir(sci, [D.ACT_CONST, D.ACT_ACTIVE])
    @test a.ret_activity == D.ACT_ACTIVE
    @test a.ssa_activities[4] == D.ACT_DUPLICATED
    @test D._ssa_key(1) in a.written_roots
end

@testset "Whole region and field demands accumulate" begin
    for whole in (false, true)
        entry, left, right = S.Block(), S.Block(), S.Block()
        sci = S.StructuredIRCode(Any[Float64], Any[], entry, 0)
        push!(entry, Expr(:call, sin, Core.Argument(1)), Float64)
        push!(entry, Expr(:call, cos, Core.Argument(1)), Float64)
        push!(entry, S.IfOp(true, left, right), Tuple{Float64,Float64})
        left.terminator = S.YieldOp(Any[Core.SSAValue(1), Core.SSAValue(2)])
        right.terminator = S.YieldOp(Any[0.0, 0.0])
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(3), 1), Float64)
        if whole
            push!(entry, Expr(:call, Core.tuple, Core.SSAValue(3), Core.SSAValue(4)),
                Tuple{Tuple{Float64,Float64},Float64})
        end
        entry.terminator = Core.ReturnNode(Core.SSAValue(whole ? 5 : 4))
        a = D.analyze_structured_ir(sci, [D.ACT_ACTIVE])
        @test a.ssa_activities[1] == D.ACT_ACTIVE
        @test a.ssa_activities[2] == (whole ? D.ACT_ACTIVE : D.ACT_CONST)
    end
end

@testset "Loop roots distinguish carried values and exits" begin
    x, y = Core.Argument(1), Core.Argument(2)
    rx, ry = D._arg_key(1), D._arg_key(2)
    a, b = S.BlockArgument(1, Vector{Float64}), S.BlockArgument(2, Vector{Float64})
    for n in (0, 3)
        body = S.Block()
        push!(body.args, a)
        body.terminator = S.ContinueOp(Any[y])
        args, out = roots(S.ForOp(0, n, 1, S.BlockArgument(3, Int), body, Any[x]))
        @test args[1] == [rx, ry]
        @test out == [[rx, ry]]
    end
    before, after = S.Block(), S.Block()
    push!(before.args, a)
    push!(after.args, b)
    before.terminator = S.ConditionOp(false, Any[a])
    after.terminator = S.YieldOp(Any[y])
    args, out = roots(S.WhileOp(before, after, Any[x]))
    @test args[1] == args[2] == [rx, ry]
    @test out == [[rx, ry]]
    body = S.Block()
    push!(body.args, a)
    body.terminator = S.BreakOp(Any[y, a])
    args, out = roots(S.LoopOp(body, Any[x]))
    @test args[1] == [rx]
    @test out == [[ry], [rx]]
end

@testset "Primal throw regions remap loop arguments without a tape" begin
    parent, body, before, after = S.Block(), S.Block(), S.Block(), S.Block()
    iv, a, b = (S.BlockArgument(i, Int) for i in 1:3)
    push!(body.args, a)
    push!(before.args, a)
    push!(after.args, b)
    body.terminator = S.ContinueOp(Any[iv])
    before.terminator = S.ConditionOp(false, Any[a])
    after.terminator = S.YieldOp(Any[b])
    builder = D.SCIBuilder(D.TapeLayout(), 2, 0; next_barg = 10)
    am = D.AdjointMap()
    am.val_map[Core.SSAValue(1)] = D.Operand(Core.SSAValue(9))
    init = Any[Core.SSAValue(1)]
    f = D._throw_stmt!(builder, parent, am, S.ForOp(1, 2, 1, iv, body, init))
    @test f.body.terminator.values == [f.iv_arg]
    @test f.iv_arg.id > 10
    w = D._throw_stmt!(builder, parent, am, S.WhileOp(before, after, init))
    @test w.before.terminator.args == w.before.args
    @test w.after.terminator.values == w.after.args
    body.terminator = S.BreakOp(Any[a])
    l = D._throw_stmt!(builder, parent, am, S.LoopOp(body, init))
    @test l.body.terminator.values == l.body.args
    @test f.init_values == w.init_values == l.init_values == [Core.SSAValue(9)]
    @test init == [Core.SSAValue(1)]
end

@testset "Undef reaches a long cycle and only the matching exit field" begin
    entry, body, left, right = S.Block(), S.Block(), S.Block(), S.Block()
    sci = S.StructuredIRCode(Any[], Any[], entry, 0)
    n = 128
    append!(body.args, [S.BlockArgument(i, Float64) for i in 1:n])
    init = Any[zeros(n)...]
    init[end] = S.Undef(Float64)
    op = S.LoopOp(body, init)
    push!(entry, op, Tuple{Float64,Float64})
    push!(body, S.IfOp(true, left, right), Nothing)
    left.terminator = S.ContinueOp(Any[body.args[2:end]..., body.args[1]])
    right.terminator = S.BreakOp(Any[1.0, body.args[1]])
    for k in 1:2
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), k), Float64)
    end
    entry.terminator = Core.ReturnNode(Core.SSAValue(4))
    expected = Set(D._barg_key.(1:n))
    push!(expected, D._ssa_key(4))
    @test D._maybe_undef_values(sci) == expected
    right.terminator = S.BreakOp(Any[body.args[1], 1.0])
    delete!(expected, D._ssa_key(4))
    push!(expected, D._ssa_key(3))
    @test D._maybe_undef_values(sci) == expected
    op.init_values[end] = 0.0
    @test isempty(D._maybe_undef_values(sci))
end

function delayed(x)
    a, b, c, d, e, f, g, h = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for i in eachindex(x)
        a, b, c, d, e, f, g, h = b, c, d, e, f, g, h, x[i] + 0.5a
    end
    return a + 2b + 3c + 4d + 5 * e + 6 * f + 7g + 8h
end

function delayed_break(x)
    a, b, c, d = 0.0, 0.0, 0.0, 0.0
    for i in eachindex(x)
        x[i] < -2 && break
        a, b, c, d = b, c, d, x[i] + 0.5a
    end
    return a + 2b + 3c + 4d
end

function delayed_while(x)
    a, b, c, d = 0.0, 0.0, 0.0, 0.0
    i = 1
    while i <= length(x)
        a, b, c, d = b, c, d, x[i] + 0.5a
        i += 1
    end
    return a + 2b + 3c + 4d
end

# A rule outside the transfer table must still discover the active carry.
@noinline custom_square(x) = x * x
function D.jvp(::typeof(custom_square), xs::Tuple{Float64}, ds::Tuple)
    (custom_square(xs[1]), 2xs[1] * ds[1])
end
function delayed_rule(x)
    a, b, c = 0.0, 0.0, 0.0
    for i in eachindex(x)
        a, b, c = b, c, custom_square(x[i])
    end
    return a + b + c
end

@testset "Forward carry activity before emission" begin
    for f in (delayed, delayed_break, delayed_while, delayed_rule), width in (1, 2)
        counts = IdDict{S.Block,Int}()
        cfg = D.IRDiffConfig(forward = true, width = width)
        p = D.compile_forward_plan(
            Tuple{typeof(f),Vector{Float64}}, (false, true), cfg; emissions = counts)
        @test !isempty(counts)
        @test maximum(values(counts)) == (f === delayed_rule ? 2 : 1)
        for x in (Float64[], [1.0], sin.(1.0:19.0), [1.0, 2.0, 3.0, 4.0, -3.0, 5.0])
            dx, dy = cos.(eachindex(x)), ones(length(x))
            d = width == 1 ? dx : D.TangentBatch((dx, dy))
            y, j = p.closure(f, x, nothing, d)
            @test y ≈ f(x)
            ref(v) = ForwardDiff.derivative(t -> f(x .+ t .* v), 0.0)
            @test (width == 1 ? j : j[1]) ≈ ref(dx)
            width == 1 || @test j[2] ≈ ref(dy)
        end
    end
end

@testset "A counted loop transports a tangent across 80 carries in one emission" begin
    n = 80
    for width in (1, 2)
        entry, body = S.Block(), S.Block()
        tt = Tuple{typeof(identity),Float64}
        sci = S.StructuredIRCode(Any[typeof(identity), Float64], Any[], entry, 0)
        append!(body.args, [S.BlockArgument(i, Float64) for i in 1:n])
        op = S.ForOp(1, n + 1, 1, S.BlockArgument(n + 1, Int), body, Any[zeros(n)...])
        push!(entry, op, NTuple{n,Float64})
        body.terminator = S.ContinueOp(Any[body.args[2:end]..., Core.Argument(2)])
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), 1), Float64)
        entry.terminator = Core.ReturnNode(Core.SSAValue(2))
        counts = IdDict{S.Block,Int}()
        mask = (false, true)
        cfg = D.IRDiffConfig(forward = true, width = width)
        p = D._compile_forward_plan(D._Key((tt, mask)), D.TypeRef(tt), mask, sci, nothing,
            D.TypeRef(Float64), cfg, D.get_world_counter(), D._InProgress(), counts)
        @test counts[body] == 1
        dx = width == 1 ? 2.0 : D.TangentBatch((2.0, -3.0))
        y, d = p.closure(identity, 4.0, nothing, dx)
        @test y == 4.0
        @test d == dx
    end
end

function delayed_optional(x)
    local y
    a = 0.0
    for v in x
        if v > 0
            y = a
        end
        a = v
    end
    return @isdefined(y) ? y : a
end

@testset "Definedness and zero tangents on different paths" begin
    backend = AutoIRDiffForward()
    for (x, r) in (([-2.0, -3.0], 2.0), ([1.0, -3.0], 0.0), ([-2.0, 3.0], 1.0))
        dx = [1.0, 2.0]
        @test DI.pushforward(delayed_optional, backend, x, (dx,)) == (r,)
        @test DI.pushforward(delayed_optional, backend, x, (dx, -dx)) == (r, -r)
    end
end

@testset "Zero iterations preserve the initial tangent and adjoint" begin
    function recurrence(x)
        s = x[1]
        for i in 2:length(x)
            x[i] < 0 && break
            s = s * x[i] + x[1]
        end
        return s
    end
    for (x, g) in (([2.0], [1.0]), ([2.0, -1.0], [1.0, 0.0]),
        ([2.0, 3.0, -1.0], [4.0, 2.0, 0.0]))
        @test D.gradient(recurrence, x) == g
        prep = D.prepare_pushforward(recurrence, x)
        @test D.value_and_pushforward(prep, recurrence, x, ones(length(x))) ==
              (recurrence(x), sum(g))
    end
end

@testset "Only the taken break defines the result" begin
    function first_positive(x)
        local y
        for v in x
            if v > 0
                y = v^2
                break
            end
        end
        return @isdefined(y) ? y : x[1]
    end
    for (x, g) in (([-2.0, -3.0], [1.0, 0.0]), ([-2.0, 3.0], [0.0, 6.0]))
        @test D.gradient(first_positive, x) == g
        @test DI.gradient(first_positive, AutoIRDiffForward(), x) == g
    end
end

@testset "Prune unused loop fields and renumber live projections" begin
    for kind in (:for_loop, :while_loop, :loop)
        entry, body = S.Block(), S.Block()
        sci = S.StructuredIRCode(Any[], Any[], entry, 0)
        a, b = S.BlockArgument(1, Float64), S.BlockArgument(2, Float64)
        append!(body.args, [a, b])
        init = Any[1.0, 2.0]
        if kind === :for_loop
            op = S.ForOp(1, 3, 1, S.BlockArgument(3, Int), body, init)
            body.terminator = S.ContinueOp(Any[a, b])
        elseif kind === :while_loop
            after = S.Block()
            append!(after.args, [S.BlockArgument(3, Float64), S.BlockArgument(4, Float64)])
            op = S.WhileOp(body, after, init)
            body.terminator = S.ConditionOp(false, Any[a, b])
            after.terminator = S.YieldOp(Any[after.args...])
        else
            op = S.LoopOp(body, init)
        end
        n = kind === :loop ? 3 : 2
        push!(entry, op, NTuple{n,Float64})
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), 1), Float64)
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), n), Float64)
        entry.terminator = Core.ReturnNode(Core.SSAValue(3))
        if kind === :loop
            yes, no = S.Block(), S.Block()
            push!(body, S.IfOp(true, yes, no), Tuple{})
            yes.terminator = S.ContinueOp(Any[a, b])
            no.terminator = S.BreakOp(Any[a, 0.0, b])
            body.terminator = S.BreakOp(Any[a, 0.0, b])
        end
        for _ in 1:2
            D._prune_ad!(sci)
            @test isnothing(D._verify_structured_ir(sci, true))
            @test length(entry.body) == 2
            @test entry.body[1].type === Tuple{Float64}
            @test entry.body[3].stmt.args[3] == 1
            @test op.init_values == [2.0]
            @test body.args == [b]
            if kind === :loop
                @test yes.terminator.values == no.terminator.values ==
                      body.terminator.values == [b]
            elseif kind === :while_loop
                @test body.terminator.args == [b]
                @test after.terminator.values == after.args == [S.BlockArgument(4, Float64)]
            end
        end
    end
end

@testset "Preserve effects and exceptions even when their results are dead" begin
    entry, left, right = S.Block(), S.Block(), S.Block()
    sci = S.StructuredIRCode(Any[Vector{Float64}, Bool], Any[], entry, 0)
    push!(entry, S.IfOp(Core.Argument(2), left, right), NTuple{3,Float64})
    left.terminator = S.YieldOp(Any[1.0, 2.0, 3.0])
    right.terminator = S.YieldOp(Any[4.0, 5.0, 6.0])
    for k in 1:3
        push!(entry, Expr(:call, Core.getfield, Core.SSAValue(1), k), Float64)
    end
    push!(entry, Expr(:call, Core.tuple, Core.SSAValue(2)), Tuple{Float64})
    push!(entry, Expr(:call, setindex!, Core.Argument(1), Core.SSAValue(3), 1),
        Vector{Float64})
    push!(entry, Expr(:call, getindex, Core.Argument(1), 2), Float64)
    push!(entry, Expr(:call, identity, Core.SSAValue(4)), Float64)
    entry.terminator = Core.ReturnNode(nothing)
    D._prune_ad!(sci)
    @test isnothing(D._verify_structured_ir(sci, true))
    @test entry.body.ssa_idxes == [1, 3, 4, 6, 7, 8]
    @test left.terminator.values == [2.0, 3.0]
    @test right.terminator.values == [5.0, 6.0]
    @test entry.body[3].stmt.args[3] == 1
    @test entry.body[4].stmt.args[3] == 2
end

@testset "Reusable reverse tape and forward over reverse" begin
    x = [0.2, 0.3, 1.0, 0.4]
    function loss(v)
        z = copy(v)
        for i in eachindex(v)
            v[i] < 0 && break
            z[i] = v[i]^2
        end
        return sum(abs2, z)
    end
    prep = D.prepare_gradient(loss, x)
    backend = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff())
    for y in (x, -x, [0.2, -0.3, 0.1, 0.7], copy(x))
        value, grad = D.value_and_gradient(prep, loss, y)
        @test value ≈ loss(y)
        @test grad ≈ ForwardDiff.gradient(loss, y)
        @test all(s -> s.ptr == 0, prep.tape.stacks)
        @test DI.hessian(loss, backend, y) ≈ ForwardDiff.hessian(loss, y)
    end
end

@testset "Only proven pure terminating calls may disappear" begin
    entry = S.Block()
    sci = S.StructuredIRCode(Any[Float64], Any[], entry, 0)
    flags = D.CC.IR_FLAG_EFFECT_FREE | D.CC.IR_FLAG_TERMINATES
    push!(entry, 1, Expr(:call, Core.Intrinsics.add_float, Core.Argument(1), 1.0),
        Float64, flags | D.CC.IR_FLAG_NOTHROW)
    push!(entry, 2, Expr(:call, sqrt, Core.Argument(1)), Float64, flags)
    push!(entry, 3, Expr(:call, Core.tuple, Core.Argument(1)), Tuple{Float64}, UInt32(0))
    push!(entry, 4, Expr(:call, Core.getfield, Core.SSAValue(3), 2), Union{}, UInt32(0))
    entry.terminator = Core.ReturnNode()
    D._prune_ad!(sci)
    @test entry.body.ssa_idxes == [2, 3, 4]
    @test entry.body[2].flag == flags
end

@testset "Only unchanged outer bindings without loop results are captured" begin
    for (swap, output) in ((false, false), (true, false), (false, true))
        entry, outer, inner = S.Block(), S.Block(), S.Block()
        sci = S.StructuredIRCode(Any[Vector{Float64}, Vector{Float64}], Any[], entry, 0)
        T = Vector{Float64}
        a, b, c, d = (S.BlockArgument(i, T) for i in 1:4)
        append!(outer.args, [a, b])
        append!(inner.args, [c, d])
        push!(entry, S.LoopOp(outer, Any[Core.Argument(1), Core.Argument(2)]), Tuple{T,T})
        op = S.ForOp(1, 4, 1, S.BlockArgument(5, Int), inner, Any[a, b])
        push!(outer, op, output ? Tuple{T,T} : Tuple{})
        push!(inner, Expr(:call, getindex, c, 1), Float64)
        inner.terminator = S.ContinueOp(swap ? Any[d, c] : Any[c, d])
        outer.terminator = S.BreakOp(Any[a, b])
        entry.terminator = Core.ReturnNode(nothing)
        D._capture_invariant_args!(sci, true)
        kept = swap || output
        @test length(op.init_values) == length(inner.args) ==
              length(inner.terminator.values) == (kept ? 2 : 0)
        @test D._count_uses(inner, D._barg_key(a.id)) == (kept ? 0 : 1)
    end
end

@inline function step!(v, u)
    n = length(u)
    α = 0.1
    β = 0.01
    @inbounds for i in 1:n
        im = i == 1 ? n : i - 1
        ip = i == n ? 1 : i + 1
        z = u[i]
        lap = u[im] - 2 * z + u[ip]
        reaction = z > 0 ? z * (1 - z) : -z * z
        v[i] = z + α * lap + β * reaction
    end
    return nothing
end

function foo_swap(x, ::Val{NT}) where {NT}
    u = copy(x)
    v = similar(x)
    for k in 1:NT
        step!(v, u)
        u, v = v, u
    end
    return sum(abs2, u)
end

@testset "Alternating stencil buffers with a reused gradient plan" begin
    x = sin.(1.0:17.0)
    for nt in (Val(0), Val(1), Val(2), Val(3), Val(16), Val(101))
        f = y -> foo_swap(y, nt)
        for backend in (AutoIRDiff(), AutoIRDiffForward())
            prep = DI.prepare_gradient(f, backend, x)
            for y in (x, -x, copy(x))
                expected = ForwardDiff.gradient(f, y)
                value, grad = DI.value_and_gradient(f, prep, backend, y)
                @test value ≈ f(y)
                @test grad ≈ expected
            end
        end
    end
end

@testset "Only total scalar invariants leave a loop" begin
    flags = D.CC.IR_FLAG_EFFECT_FREE | D.CC.IR_FLAG_TERMINATES | D.CC.IR_FLAG_NOTHROW
    for rev in (true, false), kind in (:for, :while, :loop)
        entry, body = S.Block(), S.Block()
        sci = S.StructuredIRCode(Any[Float64, Vector{Float64}], Any[], entry, 10)
        x = Core.Argument(1)
        arg = S.BlockArgument(1, Float64)
        push!(body.args, arg)
        if kind === :for
            op = S.ForOp(1, 0, 1, S.BlockArgument(2, Int), body, Any[x])
            body.terminator = S.ContinueOp(Any[arg])
        elseif kind === :while
            after = S.Block()
            push!(after.args, S.BlockArgument(2, Float64))
            op = S.WhileOp(body, after, Any[x])
            body.terminator = S.ConditionOp(false, Any[arg])
            after.terminator = S.YieldOp(Any[after.args[1]])
        else
            op = S.LoopOp(body, Any[x])
            body.terminator = S.BreakOp(Any[arg])
        end
        push!(entry, 10, op, Tuple{Float64}, UInt32(0))
        entry.terminator = Core.ReturnNode(x)
        add = Core.Intrinsics.add_float
        push!(body, 1, Expr(:call, add, x, x), Float64, flags)
        push!(body, 2, Expr(:call, add, Core.SSAValue(1), x), Float64, flags)
        push!(body, 3, Expr(:call, add, arg, x), Float64, flags)
        push!(body, 4, Expr(:call, add, Core.SSAValue(3), x), Float64, flags)
        push!(body, 5, Expr(:call, getindex, Core.Argument(2), 1), Float64, flags)
        push!(body, 6, Expr(:call, add, x, x), Float64, UInt32(0))
        push!(body, 7, Expr(:call, Core.Intrinsics.mul_float, x, x), Float64, flags)
        push!(body, 8, Expr(:call, Core.Intrinsics.mul_float, x, 2.0), Float64, flags)
        push!(body, 9, Expr(:call, Core.Intrinsics.mul_float, x, Inf), Float64, flags)
        @test D._hoist_invariants!(sci, true, rev) == (rev ? 3 : 5)
        @test entry.body.ssa_idxes == (rev ? [1, 2, 8, 10] : [1, 2, 7, 8, 9, 10])
        @test entry.body[1].flag == flags
        @test D._hoist_invariants!(sci, true, rev) == 0
    end
end

function invariant_chain(x)
    a = x[1]
    s = 0.0
    for i in eachindex(x)
        b = a + a
        c = b + b
        d = c + c
        e = d + d
        s += (e + e) * x[i]
    end
    return s
end

@testset "The reverse pass records a long invariant once" begin
    x = sin.(1.0:256.0)
    p = D.prepare_gradient(invariant_chain, x)
    q = D.prepare_pushforward(invariant_chain, x)
    for y in (x, -x)
        val, g = D.value_and_gradient(p, invariant_chain, y)
        @test val ≈ invariant_chain(y)
        @test g ≈ ForwardDiff.gradient(invariant_chain, y)
        @test all(s -> s.ptr == 0 && length(s.data) < length(y), p.tape.stacks)
        @test last(D.value_and_pushforward(q, invariant_chain, y, y)) ≈ sum(g .* y)
    end
end
function aliased_read(x)
    a = copy(x)
    v = view(a, 1:1)
    s = 0.0
    for i in eachindex(x)
        s += v[1] * x[i]
        a[1] += x[i]
    end
    s
end
function checked_read(x)
    s = 0.0
    for i in eachindex(x)
        s += x[2] * x[i]
    end
    s
end
@testset "Loop guards preserve checked and aliased reads" begin
    x = Float64[]
    q = D.prepare_pushforward(checked_read, x)
    @test D.value_and_pushforward(q, checked_read, x, x) == (0.0, 0.0)
    @test isempty(D.gradient(checked_read, x))
    @test_throws BoundsError D.value_and_pushforward(q, checked_read, [1.0], [1.0])
    @test_throws BoundsError D.gradient(checked_read, [1.0])
    x = [1.0, 2.0, 3.0]
    g = ForwardDiff.gradient(aliased_read, x)
    @test D.gradient(aliased_read, x) == g
    q = D.prepare_pushforward(aliased_read, x)
    @test D.value_and_pushforward(q, aliased_read, x, x) == (aliased_read(x), sum(g .* x))
end

# A mapped reduction needs the original array, unlike plain sum.
function exclusive_read(x)
    a = copy(x)
    v = view(a, 1:2)
    if x[1] > 0
        y = sum(v .* v)
    else
        a[1] = x[2]
        y = sum(v)
    end
    return y
end

function alternating_read(x)
    a = copy(x)
    v = view(a, 1:2)
    s = 0.0
    for i in eachindex(x)
        if x[i] > 0
            s += sum(abs2, v)
        else
            a[1] = x[i]
            s += sum(v)
        end
    end
    return s
end

function constant_branch(x)
    a = ones(length(x))
    if x[1] > 0
        y = sum(x .* a)
    else
        a[1] = 3.0
        y = sum(x) + a[1]
    end
    return y
end

function outer_branch(x)
    a = copy(x)
    if x[1] > 0
        y = sum(a .* a)
    else
        if x[2] > 0
            y = sum(a .* a)
        else
            for i in eachindex(x)
                a[i] = x[1]
            end
            y = sum(a)
        end
    end
    return y
end

function read_before_branch(x)
    a = copy(x)
    y = sum(a .* a)
    if x[1] > 0
        y += sum(a .* a)
    else
        a[1] = x[2]
        y += sum(a)
    end
    return y
end

function caller_storage(x)
    if x[1] > 0
        y = sum(x .* x)
    else
        x[1] = x[2]
        y = sum(x)
    end
    return y
end

@testset "Exclusive memory paths and repeated branches" begin
    x = [2.0, -3.0, 4.0, -5.0, 6.0]
    for (f, saves) in ((exclusive_read, 0), (constant_branch, 0), (outer_branch, 0),
        (alternating_read, 1), (read_before_branch, 1), (caller_storage, 1))
        p = D.prepare_gradient(f, x)
        @test count(s -> s.kind === :overwrite, p.plan.tape_layout.slots) == saves
        for z in (x, -x, -abs.(x), reverse(x))
            input = copy(z)
            val, g = D.value_and_gradient(p, f, input)
            @test input == z
            @test val ≈ f(copy(z))
            @test g ≈ ForwardDiff.gradient(f, copy(z))
            @test all(s -> s.ptr == 0, p.tape.stacks)
        end
    end
end

function shared_recurrence(x)
    s = 0.0
    for i in eachindex(x)
        a = x[i]
        b = a * a + 0.125
        c = b * b + b
        s = 0.25s + c * c
    end
    return s
end

function repeated_loads(x)
    s = 0.0
    for i in 1:(length(x) - 1)
        s += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
    end
    return s
end

function branch_loads(x)
    if x[1] > 0
        y = x[2] * x[2]
    else
        y = x[2] * x[2] * x[2]
    end
    return y
end

function changed_load(x)
    v = view(x, 1:1)
    y = x[1] * x[1]
    v[1] = x[2]
    return y + x[1] * x[1]
end

function replay_loads(p)
    sci = D.closure_source(p.plan.rev_mc.oc)
    return count(i -> D._extract_call(D._statement(i)).fn.f === D._getindex_inbounds,
        (i for b in S.eachblock(sci.entry) for i in S.instructions(b)))
end

@testset "Rematerialization shares work within a reverse region" begin
    @test D._remat_budget(0, 1) < D._remat_budget(1, 1) < D._remat_budget(2, 1)
    @test D._remat_budget(2, 1) == D._remat_budget(10, 1)
    @test D._remat_budget(1, 3) < D._remat_budget(1, 1)
    @test D._remat_weight(D.FuncRef(Base.mul_float)) >
          D._remat_weight(D.FuncRef(Base.add_float))
    x = sin.(1.0:64.0)
    for (f, n) in (
        (shared_recurrence, 1), (repeated_loads, 2), (branch_loads, 2), (changed_load, 0))
        p = D.prepare_gradient(f, x)
        @test replay_loads(p) == n
        for z in (x, -x, copy(x))
            y, g = D.value_and_gradient(p, f, copy(z))
            @test y ≈ f(copy(z))
            @test g ≈ ForwardDiff.gradient(f, copy(z))
            @test all(s -> s.ptr == 0, p.tape.stacks)
        end
        if f === shared_recurrence
            @test all(s -> length(s.data) < length(x), p.tape.stacks)
        end
    end
end

struct ObservedVector <: AbstractVector{Float64}
    data::Vector{Float64}
end
const observed_data = [3.0, 4.0]
const observed_reads = Ref(0)
Base.size(x::ObservedVector) = size(x.data)
function Base.getindex(x::ObservedVector, i::Int)
    x.data === observed_data && (observed_reads[] += 1)
    return x.data[i]
end
Base.setindex!(x::ObservedVector, v, i::Int) = setindex!(x.data, v, i)

@testset "Reverse does not repeat effectful indexing" begin
    square(x) = x[1] * x[1]
    x = ObservedVector(observed_data)
    p = D.prepare_gradient(square, x)
    @test replay_loads(p) == 0
    observed_reads[] = 0
    y, g = D.value_and_gradient(p, square, x)
    @test y == 9.0
    @test observed_reads[] == 2
    @test g == [6.0, 0.0]
end

@noinline function stencil_buffer(x)
    y = similar(x)
    y[1] = x[1]
    y[end] = x[end]
    for i in 2:(length(x) - 1)
        y[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) / 4
    end
    return y
end
stencil_norm(x) = sum(abs2, stencil_buffer(x))
stencil_sum(x) = sum(stencil_buffer(x))
stencil_max(x) = maximum(stencil_buffer(x))
stencil_min(x) = minimum(stencil_buffer(x))
@noinline function nonlinear_buffer(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = sin(x[i]) * x[i]
    end
    return y
end
nonlinear_norm(x) = sum(abs2, nonlinear_buffer(x))
function overwrite_norm(x)
    y = copy(x)
    s = sum(abs2, y)
    y[1] = x[2]
    return s * sum(abs2, y)
end
function stencil_allocations(H, p, b, x)
    DI.hessian!(stencil_norm, H, p, b, x)
    return @allocated DI.hessian!(stencil_norm, H, p, b, x)
end
@testset "Prepared squared norm derivatives" begin
    b = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff())
    for T in (Float32, Float64), n in (8, 32)
        x = T.(1:n) ./ n
        H = similar(x, n, n)
        p = DI.prepare_hessian(stencil_norm, b, x)
        J = ForwardDiff.jacobian(stencil_buffer, x)
        @test stencil_allocations(H, p, b, x) == 0
        for z in (x, reverse(x))
            @test DI.hessian!(stencil_norm, H, p, b, z) ≈ 2J' * J
            @test DI.gradient(stencil_norm, AutoIRDiff(), z) ≈ 2J' * (J * z)
        end
    end
    x = [0.2, 0.3, 0.7]
    for f in (stencil_sum, stencil_max, stencil_min, nonlinear_norm)
        @test DI.gradient(f, AutoIRDiff(), x) ≈ ForwardDiff.gradient(f, x)
    end
    p = DI.prepare_hessian(nonlinear_norm, b, x)
    H = similar(x, length(x), length(x))
    for z in (x, -2x, reverse(x))
        @test DI.hessian!(nonlinear_norm, H, p, b, z) ≈
              ForwardDiff.hessian(nonlinear_norm, z)
    end
    # The same callee used as a public map must return independent arrays.
    seeds = (ones(3),)
    pb = DI.prepare_pullback(stencil_buffer, AutoIRDiff(), x, seeds)
    y, _ = DI.value_and_pullback(stencil_buffer, pb, AutoIRDiff(), x, seeds)
    z, _ = DI.value_and_pullback(stencil_buffer, pb, AutoIRDiff(), 2x, seeds)
    @test y !== z
    @test y == stencil_buffer(x)
    @test z == stencil_buffer(2x)
    for f in (overwrite_norm, z -> sin(sum(abs2, z)))
        @test DI.hessian(f, b, x) ≈ ForwardDiff.hessian(f, x)
        @test DI.hvp(f, b, x, (x,))[1] ≈ ForwardDiff.hessian(f, x) * x
    end
end

function cell_energy(x, nx, ny)
    u = reshape(x, 2, 2, nx, ny)
    s = zero(eltype(x))
    for j in 1:ny, i in 1:nx, b in 1:2, a in 1:2
        il = i == 1 ? nx : i - 1
        jl = j == 1 ? ny : j - 1
        dx = (u[2, b, i, j] - u[1, b, i, j]) / 2
        dy = (u[a, 2, i, j] - u[a, 1, i, j]) / 2
        rx = a == 1 ? u[1, b, i, j] - u[2, b, il, j] : zero(dx)
        ry = b == 1 ? u[a, 1, i, j] - u[a, 2, i, jl] : zero(dy)
        s += abs2(-2nx * (dx + 0.7dy + rx + 0.7ry))
    end
    return s
end

@testset "Static inner loops and periodic indices" begin
    backend = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff())
    for (nx, ny) in ((1, 1), (2, 3), (4, 2))
        x = sin.(1.0:(4 * nx * ny))
        f = z -> cell_energy(z, nx, ny)
        p = D.prepare_gradient(f, x)
        for z in (x, reverse(x))
            y, g = D.value_and_gradient(p, f, z)
            @test y ≈ f(z)
            @test g ≈ ForwardDiff.gradient(f, z)
            @test all(s -> s.ptr == 0, p.tape.stacks)
            H = ForwardDiff.hessian(f, z)
            for dirs in ((x,), (x, reverse(x)))
                hv = DI.hvp(f, backend, z, dirs)
                @test all(h ≈ H * d for (h, d) in zip(hv, dirs))
            end
        end
    end
    p = D.prepare_gradient(cell_energy, zeros(256), 8, 8)
    D.value_and_gradient(p, cell_energy, zeros(256), 8, 8)
    @test all(s -> s.ptr == 0, p.tape.stacks)
    @test all(s -> !(eltype(s.data) <: Integer) || length(s.data) < 256, p.tape.stacks)
end

@noinline function reduced_energy(x, n)
    s = zero(eltype(x))
    for i in 1:n
        s += x[i]^3
    end
    return s
end

@testset "Derivative-only entry points share a preparation" begin
    for T in (Float32, Float64)
        x = T[1, 2, -3, 4]
        n = length(x)
        f = z -> reduced_energy(z, n)
        g = 3 .* x .^ 2
        v = reverse(x)
        p = D.prepare_gradient(f, x)
        q = D.prepare_pushforward(f, x)
        @test p.plan.gradient_mc.oc !== p.plan.fwds_mc.oc
        @test q.plan.tangent_closure.oc !== q.plan.closure.oc
        for (r, t) in ((p, q), (D.static_prep(p), D.static_prep(q)))
            @test D.gradient(r, f, x) ≈ g
            @test D.value_and_gradient(r, f, x)[1] == f(x)
            @test D.gradient!(r, similar(x), f, -x) ≈ g
            @test D.pushforward(t, f, x, v) ≈ sum(g .* v)
            @test D.value_and_pushforward(t, f, x, v) == (f(x), sum(g .* v))
        end
        b = AutoIRDiffForward()
        dirs = (x, v)
        pf = DI.prepare_pushforward(f, b, x, dirs)
        expected = map(d -> sum(g .* d), dirs)
        @test DI.pushforward(f, pf, b, x, dirs) == expected
        @test DI.value_and_pushforward(f, pf, b, x, dirs) == (f(x), expected)
        @test D.pushforward_batch(f, x, dirs) == expected
        @test DI.gradient(f, b, x) ≈ g
        @test DI.value_and_gradient(f, b, x)[1] == f(x)
        nested = z -> sin(reduced_energy(z, n))
        @test D.gradient(nested, x) ≈ cos(f(x)) .* g
        @test D.pushforward(nested, x, v) ≈ cos(f(x)) * sum(g .* v)
        array = z -> z .* z
        a = DI.prepare_pushforward(array, b, x, dirs)
        ty = (similar(x), similar(x))
        @test DI.pushforward!(array, ty, a, b, x, dirs) == map(d -> 2 .* x .* d, dirs)
        @test DI.value_and_pushforward(array, a, b, x, dirs) == (x .* x, ty)
        constant = z -> zeros(T, length(z))
        @test D.pushforward(constant, x, v) == zeros(T, n)
    end
end
end
