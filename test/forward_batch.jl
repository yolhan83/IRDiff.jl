# Multi-direction (batched) forward mode tests (`AutoIRDiffForward` batching).
# Standalone runnable: `julia --project=test test/forward_batch.jl`

module ForwardBatchTests

using Test, LinearAlgebra, Random, SparseArrays
using IRDiff
import DifferentiationInterface as DI
import DifferentiationInterfaceTest as DIT
using DifferentiationInterface: AutoSparse, SecondOrder
using FiniteDifferences: central_fdm
using ForwardDiff: ForwardDiff
using GPUArrays, JLArrays
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
using StaticArrays: SVector

const FDM = central_fdm(5, 1)
fd(f, x, dx) = FDM(t -> f(x .+ t .* dx), 0.0)
fd_scalar(f, x::Real, dx::Real) = FDM(t -> f(x + t * dx), 0.0)

function make_tangents(rng::AbstractRNG, x::AbstractArray, B::Int)
    return ntuple(_ -> randn(rng, eltype(x), size(x)), B)
end
function make_tangents(rng::AbstractRNG, ::T, B::Int) where {T<:AbstractFloat}
    return ntuple(_ -> randn(rng, T), B)
end

# --- Test structs and programs ----------------------------------------------

struct Pair2{T}
    a::T
    b::T
end

mutable struct Accum
    total::Float64
    count::Int
end

const A4 = [5.0 1.0 -0.3 0.2
            0.4 6.0 0.1 -1.0
            -0.2 0.7 4.0 0.5
            0.3 -0.6 0.8 7.0]

# Scalar programs
scalar_math(x) = sin(x) * exp(x) + x^2
scalar_branch(x) = x > 0 ? sin(x) * x : cos(x) + x * x

function scalar_while(x)
    s = 1.0
    n = 0
    while s < 40.0
        s = s * (1.2 + 0.1 * x^2) + 0.5 * x
        n += 1
        n > 50 && break
    end
    return s + n
end

function scalar_for(x)
    s = 0.0
    for i in 1:6
        s += sin(i * x) + x^i / i
    end
    return s
end

function scalar_struct_tuple(x)
    p = Pair2(x, 2.0 * x + 1.0)
    t = (p.a * p.b, p.a + p.b)
    return t[1] * sin(t[2])
end

function scalar_dict(x)
    d = Dict(1 => x, 2 => 2.0 * x + 0.5)
    return d[1] * d[2] + d[1]^2
end

# Vector 1-arg programs
function vec_loop(x)
    s = zero(eltype(x))
    for i in eachindex(x)
        s += x[i] * x[i] + sin(x[i])
    end
    return s
end

function vec_while(x)
    s = abs(x[1]) + 1.0
    i = 1
    while s < 25.0 && i <= 20
        s = s * 1.4 + x[mod1(i, length(x))]^2
        i += 1
    end
    return s * x[end]
end

function vec_branch(x)
    if x[1] > 0
        return exp(x[1] * x[2]) + sum(abs2, x)
    else
        return cos(x[1]) * x[2] + sum(x)
    end
end

vec_broadcast(x) = sin.(x) .* exp.(x) .+ x .^ 2
vec_matvec(x) = A4 * x

function vec_mul_inplace(x)
    y = similar(x)
    mul!(y, A4, x)
    return y
end

function vec_reductions(x)
    return sum(x) + prod(x) + maximum(x) + minimum(x) + dot(x, x) + norm(x)
end

function vec_setindex(x)
    y = zeros(eltype(x), length(x))
    for i in eachindex(x)
        y[i] = x[i]^2 + x[1] * i
    end
    return sum(y) + y[end]
end

function vec_copyto(x)
    y = similar(x)
    copyto!(y, x)
    y[1] += x[end]^2
    return sum(y .^ 2)
end

function vec_push(x)
    v = eltype(x)[]
    for a in x
        push!(v, a * a + sin(a))
    end
    return sum(v)
end

function vec_structs_tuples(x)
    acc = Accum(0.0, 0)
    for i in eachindex(x)
        p = Pair2(x[i], x[1])
        t = (p.a * p.b, p.a + p.b)
        acc.total += t[1] + 0.5 * t[2]
        acc.count += 1
    end
    return acc.total / acc.count
end

function vec_dict(x)
    d = Dict(1 => x[1], 2 => x[2])
    d[3] = x[3] * x[4]
    return d[1] * d[2] + d[3]^2
end

vec_det(x) = det(A4 .+ x .* x')
vec_lu(x) = (F = lu(A4 .+ x .* x'); sum(abs2, F \ x))
function vec_cholesky(x)
    F = cholesky(Hermitian(A4' * A4 + x * x' + I))
    return sum(abs2, F \ x) + logdet(F)
end
vec_solve(x) = (A4 .+ x .* x') \ x

# 2-arg in-place functions
function f_inplace!(y, x)
    for i in eachindex(y, x)
        y[i] = sin(x[i]) * x[1] + x[i]^2
    end
    return nothing
end

@testset "Independent array tangents" begin
    x = [2.0, 3.0]
    for (op, side) in ((+, 1), (+, 2), (-, 1), (-, 2))
        d = ones(2)
        args(v) = side == 1 ? (v, nothing) : (nothing, v)
        _, dy = IRDiff.forward_rule(op, (x, x), args(d))
        expected = op === (-) && side == 2 ? -d : d
        @test dy == expected
        dy[1] = 9
        @test d == ones(2)
        batch = IRDiff.TangentBatch((d, 2d))
        _, ds = IRDiff.forward_rule(Val(2), op, (x, x), args(batch))
        @test ds.vals == (expected, 2expected)
        ds.vals[1][1] = 8
        ds.vals[2][1] = 7
        @test batch.vals == (ones(2), fill(2.0, 2))
    end
end

@testset "Reject overlapping pushforward destinations before writes" begin
    x, y, d = ones(4), fill(2.0, 4), fill(3.0, 4)
    p = IRDiff.prepare_pushforward_inplace(f_inplace!, y, x)
    for dest in (x, y, d)
        @test_throws ArgumentError IRDiff.value_and_pushforward!(
            p, dest, f_inplace!, y, x, d)
    end
    b = IRDiff.prepare_pushforward_inplace(f_inplace!, y, x; width = 2)
    tx = (d, 2d)
    buf = fill(4.0, 5)
    views = (view(buf, 1:4), view(buf, 2:5))
    dest = copy(d)
    for ty in ((dest, dest), views, (tx[2], copy(d)), (copy(d), y))
        @test_throws ArgumentError IRDiff.value_and_pushforward_batch!(
            b, ty, f_inplace!, y, x, tx)
    end
    q = IRDiff.prepare_pushforward(identity, x; width = 2)
    @test_throws ArgumentError IRDiff.value_and_pushforward_batch!(
        q, views, identity, x, tx)
    @test (x, y, d, tx[2], buf) ==
          (ones(4), fill(2.0, 4), fill(3.0, 4), fill(6.0, 4), fill(4.0, 5))
end

function f_inplace_matvec!(y, x)
    mul!(y, A4, x)
    y .+= x .^ 2
    return nothing
end

function f_inplace_const!(y, x, c)
    for i in eachindex(y, x)
        y[i] = c[i] * sin(x[i]) + x[i] * x[end]
    end
    return nothing
end

# Context functions
f_const(x, a) = sin.(x) .* a .+ a .* (x .^ 2)
f_cache(x, buf) = (buf .= x .^ 2 .+ sin.(x); sum(buf) + buf[1])
f_returns_cache(x, buf) = (buf .= x .^ 2; buf)

# Jacobian nonlinear coupling (works for any N)
function f_jacobian(x)
    n = length(x)
    y = similar(x)
    s = sum(x)
    for i in 1:n
        y[i] = sin(x[i]) + 0.1 * x[i] * s + x[mod1(i + 1, n)]^2
    end
    return y
end

function f_jacobian_cache(x, buf)
    buf .= sin.(x) .+ x .^ 2
    return buf .* sum(x)
end

# Second-order loss functions (work for any N >= 1)
function rosenbrock(x)
    n = length(x)
    if n == 1
        return (1.0 - x[1])^2 + x[1]^4
    end
    s = zero(eltype(x))
    for i in 1:(n - 1)
        s += 100.0 * (x[i + 1] - x[i]^2)^2 + (1.0 - x[i])^2
    end
    return s
end

bcast_loss(x) = sum(sin.(x) .* exp.(x) .+ x .^ 2)

function mut_loss(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]^2 * x[end] + sin(x[i])
    end
    return sum(y)
end

function make_logistic_loss(rng::AbstractRNG, N::Int)
    M = max(4, N ÷ 2 + 2)
    Xmat = randn(rng, M, N) ./ sqrt(N)
    return function (x)
        z = Xmat * x
        return sum(log.(1.0 .+ exp.(z))) + 0.1 * sum(abs2, x)
    end
end

function revolve_loss(x)
    s = sum(x)
    for i in 1:10
        s = 0.7 * sin(s) + 0.5 * s + 0.1 * x[mod1(i, length(x))]^2
    end
    return s
end

# Sparse test functions (tridiagonal: 3 colors < chunksize 4)
function differences!(y, x)
    n = length(x)
    for i in 1:n
        l = i == 1 ? zero(eltype(x)) : x[i - 1]
        r = i == n ? zero(eltype(x)) : x[i + 1]
        y[i] = l - 2 * x[i] + r + x[i]^3
    end
    return nothing
end
differences(x) = (y = similar(x); differences!(y, x); y)

function energy(x)
    s = zero(eltype(x))
    for i in 2:length(x)
        s += (x[i] - x[i - 1])^2 * x[i] + sin(x[i])
    end
    return s
end

function sparse_backend(b)
    return AutoSparse(
        b;
        sparsity_detector = TracerSparsityDetector(),
        coloring_algorithm = GreedyColoringAlgorithm()
    )
end

# GPU test functions (no scalar indexing)
gpu_broadcast(x) = sin.(x) .* exp.(x) .+ x .^ 2
gpu_matvec(x) = reshape(x, 2, 2) * x[1:2]
gpu_reduction(x) = sum(sin.(x) .* x) + dot(x, x)
gpu_inplace!(y, x) = (y .= sin.(x) .* sum(x) .+ x .^ 2; nothing)

#=============================================================================
 Test Suites
=============================================================================#

@testset "Batched Forward Mode" begin
    rng = MersenneTwister(42)
    x4 = [0.3, 1.2, -0.7, 0.9]
    x4_alt = [-0.4, 0.8, 1.5, -1.1]
    single_backend = AutoIRDiffForward(; chunksize = 1)
    auto_backend = AutoIRDiffForward()
    chunk4_backend = AutoIRDiffForward(; chunksize = 4)

    # -------------------------------------------------------------------------
    # 0. DI batchsize helpers (pick_batchsize & threshold_batchsize)
    # -------------------------------------------------------------------------
    @testset "DI batchsize utilities" begin
        BSS = DI.BatchSizeSettings

        @test DI.pick_batchsize(auto_backend, 0) === BSS{1,false,true}(0, 0, 0)
        @test DI.pick_batchsize(auto_backend, 1) === BSS{1,true,true}(1, 1, 0)
        @test DI.pick_batchsize(auto_backend, 5) === BSS{5,true,true}(5, 1, 0)
        @test DI.pick_batchsize(auto_backend, 12) === BSS{12,true,true}(12, 1, 0)
        @test DI.pick_batchsize(auto_backend, 24) === BSS{12,false,true}(24, 2, 0)
        @test DI.pick_batchsize(auto_backend, 25) isa BSS{9,false,false}
        @test DI.pick_batchsize(auto_backend, zeros(5)) === BSS{5,true,true}(5, 1, 0)

        @test DI.pick_batchsize(chunk4_backend, 0) === BSS{1,false,true}(0, 0, 0)
        @test DI.pick_batchsize(chunk4_backend, 3) === BSS{3,true,true}(3, 1, 0)
        @test DI.pick_batchsize(chunk4_backend, 4) === BSS{4,true,true}(4, 1, 0)
        @test DI.pick_batchsize(chunk4_backend, 10) === BSS{4,false,false}(10, 3, 2)
        @test DI.pick_batchsize(chunk4_backend, 16) === BSS{4,false,true}(16, 4, 0)

        @test DI.threshold_batchsize(auto_backend, 3) === auto_backend
        @test DI.threshold_batchsize(chunk4_backend, 2).chunksize == 2
        @test DI.threshold_batchsize(chunk4_backend, 10).chunksize == 4
        @test DI.threshold_batchsize(chunk4_backend, 0).chunksize == 1
        @test DI.threshold_batchsize(
            AutoIRDiffForward(; chainrules_fallback = Val(false), chunksize = 6), 3) ==
              AutoIRDiffForward(Val(false), 3)
    end

    @testset "Broadcast of a struct constructor" begin
        function scalar_pair(x)
            p = Pair2.(x[1], sqrt(x[2]))
            return p.a * p.b
        end
        function array_pair(x)
            ps = Pair2.(x[1], sqrt.(x))
            return ps[1].a * ps[2].b + ps[2].a * ps[1].b
        end
        function mapped_pair(x)
            ps = Pair2.(x[1], sqrt.(x))
            return sum(map(p -> p.a * p.b, ps))
        end
        function check_pair(f, b, x)
            p = DI.prepare_gradient(f, b, x)
            g = similar(x)
            DI.gradient!(f, g, p, b, x)
            @test g ≈ ForwardDiff.gradient(f, x)
            @test (@allocated DI.gradient!(f, g, p, b, x)) <= 2048
        end
        for f in (scalar_pair, array_pair, mapped_pair), k in (1, 2, 4)
            check_pair(f, AutoIRDiffForward(chunksize = k), [1.0, 4.0, 9.0, 16.0])
        end
    end

    @testset "Mapped folds and numeric views" begin
        function folded(x)
            v = map(t -> log(cosh(t)), view(x, 1:length(x)))
            return sum(Iterators.drop(enumerate(1:length(x)), 1)) do (i, j)
                (x[1] - i) * v[j]
            end
        end
        x = collect(range(0.1, 0.9; length = 10))
        for b in (single_backend, auto_backend)
            p = DI.prepare_gradient(folded, b, x)
            @test DI.gradient(folded, p, b, x) ≈ ForwardDiff.gradient(folded, x)
        end
    end

    @testset "Dense forward gradients" begin
        loss(x, a) = a * sum(abs2, x)
        function check_gradient(p, b, x, c)
            g = similar(x)
            y, result = @inferred DI.value_and_gradient!(loss, g, p, b, x, c)
            @test result === g
            @test y ≈ loss(x, DI.unwrap(c))
            @test g ≈ (2 * DI.unwrap(c)) .* x
            @test (@inferred DI.gradient(loss, p, b, -x, c)) ≈ -g
            @test DI.value_and_gradient(loss, p, b, x, c) == (y, g)
            @test DI.gradient!(loss, g, p, b, x, c) === g
            @test (@allocated DI.gradient!(loss, g, p, b, x, c)) == 0
            z = copy(x)
            @test DI.gradient!(loss, z, p, b, z, c) ≈ g
        end
        for (x, b) in ((randn(10), chunk4_backend), (randn(Float32, 3, 5), auto_backend),
            (randn(3), single_backend), (Float64[], auto_backend))
            c = DI.Constant(eltype(x)(1.5))
            p = DI.prepare_gradient(loss, b, x, c)
            check_gradient(p, b, x, c)
            # Another size, then again that of the preparation
            z = fill!(similar(x, size(x) .+ 1), 2)
            @test DI.gradient(loss, p, b, z, c) ≈ (2 * DI.unwrap(c)) .* z
            check_gradient(p, b, x, c)
        end
        # A call that throws leaves no seed set for the next one
        thrower(x) = (x[1] > 100 && error("boom"); sum(abs2, x))
        p = DI.prepare_gradient(thrower, chunk4_backend, [1.0, 2.0, 3.0])
        @test_throws ErrorException DI.gradient(
            thrower, p, chunk4_backend, [101.0, 2.0, 3.0])
        @test DI.gradient(thrower, p, chunk4_backend, [1.0, 2.0, 3.0]) == [2.0, 4.0, 6.0]
        # Also when it has another size
        for z in ([101.0], [101.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            @test_throws ErrorException DI.gradient(thrower, p, chunk4_backend, z)
            @test DI.gradient(thrower, p, chunk4_backend, [1.0, 2.0, 3.0]) ==
                  [2.0, 4.0, 6.0]
        end
        # Second order with this gradient inside: forward over forward goes through it
        h(x) = sum(abs2, sin.(x) .* x) + x[1] * x[2]^2
        xh = [0.3, -1.2, 0.8, 1.5, -0.4]
        for so in (SecondOrder(auto_backend, auto_backend),
            SecondOrder(AutoIRDiff(), auto_backend))
            @test DI.hessian(h, so, xh) ≈ ForwardDiff.hessian(h, xh)
        end
    end

    # -------------------------------------------------------------------------
    # 1. 1st-order batched pushforward (B = 1, 2, 4, 8)
    # -------------------------------------------------------------------------
    @testset "1st-order batched pushforward" begin
        scalar_fns = [
            "math" => scalar_math,
            "branch (+)" => scalar_branch,
            "while" => scalar_while,
            "for" => scalar_for,
            "struct/tuple" => scalar_struct_tuple,
            "dict" => scalar_dict
        ]

        vec_fns = [
            "loop (ForOp)" => vec_loop,
            "while (WhileOp)" => vec_while,
            "branch (IfOp)" => vec_branch,
            "broadcast" => vec_broadcast,
            "matvec (A*x)" => vec_matvec,
            "mul!" => vec_mul_inplace,
            "reductions" => vec_reductions,
            "setindex!" => vec_setindex,
            "copyto!" => vec_copyto,
            "push!" => vec_push,
            "structs/tuples" => vec_structs_tuples,
            "dict" => vec_dict,
            "det" => vec_det,
            "lu" => vec_lu,
            "cholesky" => vec_cholesky,
            "solve (A\\x)" => vec_solve
        ]

        @testset "width B = $B" for B in (1, 2, 4, 8)
            tx_s = make_tangents(rng, 1.3, B)
            tx_v = make_tangents(rng, x4, B)

            @testset "scalar: $name" for (name, f) in scalar_fns
                p = IRDiff.prepare_pushforward(f, 1.3; width = B)
                y, ty = IRDiff.value_and_pushforward_batch(p, f, 1.3, tx_s)
                y_di, ty_di = DI.value_and_pushforward(f, auto_backend, 1.3, tx_s)
                @test y ≈ f(1.3)
                @test y_di ≈ y
                @test length(ty) == B && length(ty_di) == B
                for b in 1:B
                    ref_single = DI.pushforward(f, single_backend, 1.3, (tx_s[b],))[1]
                    ref_fd = fd_scalar(f, 1.3, tx_s[b])
                    @test ty[b] ≈ ref_single
                    @test ty_di[b] ≈ ref_single
                    @test ty[b]≈ref_fd rtol=1e-6 atol=1e-7
                end
            end

            # Negative branch check
            p_neg = IRDiff.prepare_pushforward(scalar_branch, -1.3; width = B)
            y_neg, ty_neg = IRDiff.value_and_pushforward_batch(
                p_neg, scalar_branch, -1.3, tx_s)
            @test y_neg ≈ scalar_branch(-1.3)
            for b in 1:B
                @test ty_neg[b]≈fd_scalar(scalar_branch, -1.3, tx_s[b]) rtol=1e-6 atol=1e-7
            end

            @testset "vector 1-arg: $name" for (name, f) in vec_fns
                p = IRDiff.prepare_pushforward(f, x4; width = B)
                y, ty = IRDiff.value_and_pushforward_batch(p, f, x4, tx_v)
                y_di, ty_di = DI.value_and_pushforward(f, auto_backend, x4, tx_v)
                @test y ≈ f(x4)
                @test y_di ≈ y
                @test length(ty) == B && length(ty_di) == B
                for b in 1:B
                    ref_single = DI.pushforward(f, single_backend, x4, (tx_v[b],))[1]
                    ref_fd = fd(f, x4, tx_v[b])
                    @test ty[b] ≈ ref_single
                    @test ty_di[b] ≈ ref_single
                    @test ty[b]≈ref_fd rtol=1e-5 atol=1e-6
                end
            end

            @testset "vector 1-arg in-place ty!" begin
                for f in (vec_broadcast, vec_matvec, vec_mul_inplace)
                    p = IRDiff.prepare_pushforward(f, x4; width = B)
                    ty_buf = ntuple(_ -> zeros(4), B)
                    y_ip, ty_ip = IRDiff.value_and_pushforward_batch!(
                        p, ty_buf, f, x4, tx_v)
                    @test y_ip ≈ f(x4)
                    @test ty_ip === ty_buf

                    ty_di = ntuple(_ -> zeros(4), B)
                    p_di = DI.prepare_pushforward(f, auto_backend, x4, tx_v)
                    y_di, ty_di_out = DI.value_and_pushforward!(
                        f, ty_di, p_di, auto_backend, x4, tx_v)
                    @test y_di ≈ f(x4)
                    @test ty_di_out === ty_di
                    for b in 1:B
                        ref = fd(f, x4, tx_v[b])
                        @test ty_buf[b]≈ref rtol=1e-6 atol=1e-7
                        @test ty_di[b]≈ref rtol=1e-6 atol=1e-7
                    end
                end
            end

            @testset "2-arg in-place f!(y, x)" begin
                for f! in (f_inplace!, f_inplace_matvec!)
                    y_ref = zeros(4)
                    f!(y_ref, x4)
                    out_fn = z -> (w = zeros(4); f!(w, z); w)

                    # Direct IRDiff out-of-place & in-place batch
                    p = IRDiff.prepare_pushforward_inplace(f!, zeros(4), x4; width = B)
                    y1 = zeros(4)
                    y1_ret, ty1 = IRDiff.value_and_pushforward_batch(p, f!, y1, x4, tx_v)
                    @test y1_ret === y1 && y1 ≈ y_ref

                    y2 = zeros(4)
                    ty2 = ntuple(_ -> zeros(4), B)
                    y2_ret, ty2_ret = IRDiff.value_and_pushforward_batch!(
                        p, ty2, f!, y2, x4, tx_v)
                    @test y2_ret === y2 && ty2_ret === ty2 && y2 ≈ y_ref

                    # Via DI out-of-place & in-place
                    y3 = zeros(4)
                    y3_ret, ty3 = DI.value_and_pushforward(f!, y3, auto_backend, x4, tx_v)
                    @test y3_ret === y3 && y3 ≈ y_ref

                    y4 = zeros(4)
                    ty4 = ntuple(_ -> zeros(4), B)
                    p_di = DI.prepare_pushforward(f!, zeros(4), auto_backend, x4, tx_v)
                    y4_ret, ty4_ret = DI.value_and_pushforward!(
                        f!, y4, ty4, p_di, auto_backend, x4, tx_v)
                    @test y4_ret === y4 && ty4_ret === ty4 && y4 ≈ y_ref

                    for b in 1:B
                        ref = fd(out_fn, x4, tx_v[b])
                        @test ty1[b]≈ref rtol=1e-6 atol=1e-7
                        @test ty2[b]≈ref rtol=1e-6 atol=1e-7
                        @test ty3[b]≈ref rtol=1e-6 atol=1e-7
                        @test ty4[b]≈ref rtol=1e-6 atol=1e-7
                    end
                end
            end
        end

        @testset "buffer reset across repeated calls at two different points" begin
            tx1 = make_tangents(rng, x4, 4)
            tx2 = make_tangents(rng, x4_alt, 4)

            # 1-arg direct & DI
            for f in (vec_loop, vec_broadcast, vec_setindex, vec_push, vec_dict, vec_det)
                p = IRDiff.prepare_pushforward(f, x4; width = 4)
                y1, ty1 = IRDiff.value_and_pushforward_batch(p, f, x4, tx1)
                y2, ty2 = IRDiff.value_and_pushforward_batch(p, f, x4_alt, tx2)
                @test y1 ≈ f(x4) && y2 ≈ f(x4_alt)
                for b in 1:4
                    @test ty1[b]≈fd(f, x4, tx1[b]) rtol=1e-5 atol=1e-6
                    @test ty2[b]≈fd(f, x4_alt, tx2[b]) rtol=1e-5 atol=1e-6
                end

                p_di = DI.prepare_pushforward(f, auto_backend, x4, tx1)
                yd1, tyd1 = DI.value_and_pushforward(f, p_di, auto_backend, x4, tx1)
                yd2, tyd2 = DI.value_and_pushforward(f, p_di, auto_backend, x4_alt, tx2)
                @test yd1 ≈ f(x4) && yd2 ≈ f(x4_alt)
                for b in 1:4
                    @test tyd1[b]≈fd(f, x4, tx1[b]) rtol=1e-5 atol=1e-6
                    @test tyd2[b]≈fd(f, x4_alt, tx2[b]) rtol=1e-5 atol=1e-6
                end
            end

            # 2-arg in-place reuse
            p_ip = IRDiff.prepare_pushforward_inplace(f_inplace!, zeros(4), x4; width = 4)
            y_buf = zeros(4)
            ty_buf = ntuple(_ -> zeros(4), 4)
            out_ip = z -> (w = zeros(4); f_inplace!(w, z); w)

            IRDiff.value_and_pushforward_batch!(p_ip, ty_buf, f_inplace!, y_buf, x4, tx1)
            @test y_buf ≈ out_ip(x4)
            for b in 1:4
                @test ty_buf[b]≈fd(out_ip, x4, tx1[b]) rtol=1e-6 atol=1e-7
            end
            IRDiff.value_and_pushforward_batch!(
                p_ip, ty_buf, f_inplace!, y_buf, x4_alt, tx2)
            @test y_buf ≈ out_ip(x4_alt)
            for b in 1:4
                @test ty_buf[b]≈fd(out_ip, x4_alt, tx2[b]) rtol=1e-6 atol=1e-7
            end

            # Returned cache detachment: first call's ty must survive a second evaluation
            p_cache = DI.prepare_pushforward(
                f_returns_cache, auto_backend, x4, tx1, DI.Cache(zeros(4)))
            _, ty_c1 = DI.value_and_pushforward(
                f_returns_cache, p_cache, auto_backend, x4, tx1, DI.Cache(zeros(4)))
            ty_c1_snap = map(copy, ty_c1)
            _, ty_c2 = DI.value_and_pushforward(
                f_returns_cache, p_cache, auto_backend, x4_alt, tx2, DI.Cache(zeros(4)))
            for b in 1:4
                @test ty_c1[b] == ty_c1_snap[b]
                @test ty_c1[b] ≈ 2 .* x4 .* tx1[b]
                @test ty_c2[b] ≈ 2 .* x4_alt .* tx2[b]
            end
        end

        @testset "empty tx & strict=Val(false) width mismatch" begin
            # Empty tuple tx = ()
            p0 = DI.prepare_pushforward(vec_broadcast, auto_backend, x4, ())
            @test DI.value_and_pushforward(vec_broadcast, p0, auto_backend, x4, ()) ==
                  (vec_broadcast(x4), ())
            y0 = zeros(4)
            p0_ip = DI.prepare_pushforward(f_inplace!, y0, auto_backend, x4, ())
            y0_out, ty0_out = DI.value_and_pushforward(
                f_inplace!, y0, p0_ip, auto_backend, x4, ())
            @test ty0_out == () && y0_out ≈ (w = zeros(4); f_inplace!(w, x4); w)

            # strict = Val(false): prepared with W = 1, called with B = 3
            tx3 = make_tangents(rng, x4, 3)
            p_w1 = DI.prepare_pushforward(
                vec_broadcast, auto_backend, x4, (tx3[1],); strict = Val(false))
            y_m1, ty_m1 = DI.value_and_pushforward(
                vec_broadcast, p_w1, auto_backend, x4, tx3)
            @test y_m1 ≈ vec_broadcast(x4) && length(ty_m1) == 3
            for b in 1:3
                @test ty_m1[b]≈fd(vec_broadcast, x4, tx3[b]) rtol=1e-6 atol=1e-7
            end

            # strict = Val(false): prepared with W = 4, called with B = 2 and B = 1
            tx4 = make_tangents(rng, x4, 4)
            p_w4 = DI.prepare_pushforward(
                vec_broadcast, auto_backend, x4, tx4; strict = Val(false))
            y_m2, ty_m2 = DI.value_and_pushforward(
                vec_broadcast, p_w4, auto_backend, x4, (tx4[1], tx4[2]))
            @test y_m2 ≈ vec_broadcast(x4) && length(ty_m2) == 2
            @test ty_m2[1]≈fd(vec_broadcast, x4, tx4[1]) rtol=1e-6 atol=1e-7
            @test ty_m2[2]≈fd(vec_broadcast, x4, tx4[2]) rtol=1e-6 atol=1e-7
            y_m1b, ty_m1b = DI.value_and_pushforward(
                vec_broadcast, p_w4, auto_backend, x4, (tx4[3],))
            @test y_m1b ≈ vec_broadcast(x4) && length(ty_m1b) == 1
            @test ty_m1b[1]≈fd(vec_broadcast, x4, tx4[3]) rtol=1e-6 atol=1e-7

            # In-place strict = Val(false) with mismatched width
            ty_m2_buf = (zeros(4), zeros(4))
            y_m2i, _ = DI.value_and_pushforward!(
                vec_broadcast, ty_m2_buf, p_w4, auto_backend, x4, (tx4[1], tx4[2]))
            @test y_m2i ≈ vec_broadcast(x4)
            @test ty_m2_buf[1] ≈ ty_m2[1] && ty_m2_buf[2] ≈ ty_m2[2]
        end

        @testset "inference and zero allocations (B = 4)" begin
            tx_s = (0.3, -0.7, 1.1, 0.5)
            tx_v = make_tangents(rng, x4, 4)

            function alloc_direct(p, f::F, z, tz) where {F}
                IRDiff.value_and_pushforward_batch(p, f, z, tz)
                return @allocated IRDiff.value_and_pushforward_batch(p, f, z, tz)
            end
            function alloc_di(f::F, p, b, z, tz) where {F}
                DI.value_and_pushforward(f, p, b, z, tz)
                return @allocated DI.value_and_pushforward(f, p, b, z, tz)
            end

            for f in (scalar_math, scalar_branch, scalar_while, scalar_for)
                p = IRDiff.prepare_pushforward(f, 1.3; width = 4)
                @inferred IRDiff.value_and_pushforward_batch(p, f, 1.3, tx_s)
                @test alloc_direct(p, f, 1.3, tx_s) == 0

                p_di = DI.prepare_pushforward(f, auto_backend, 1.3, tx_s)
                @inferred DI.value_and_pushforward(f, p_di, auto_backend, 1.3, tx_s)
                @test alloc_di(f, p_di, auto_backend, 1.3, tx_s) == 0
            end

            p_loop = IRDiff.prepare_pushforward(vec_loop, x4; width = 4)
            @inferred IRDiff.value_and_pushforward_batch(p_loop, vec_loop, x4, tx_v)
            @test alloc_direct(p_loop, vec_loop, x4, tx_v) == 0

            p_loop_di = DI.prepare_pushforward(vec_loop, auto_backend, x4, tx_v)
            @inferred DI.value_and_pushforward(vec_loop, p_loop_di, auto_backend, x4, tx_v)
            @test alloc_di(vec_loop, p_loop_di, auto_backend, x4, tx_v) == 0

            function alloc_direct_ip(p, ty, f!::F, y, z, tz) where {F}
                IRDiff.value_and_pushforward_batch!(p, ty, f!, y, z, tz)
                return @allocated IRDiff.value_and_pushforward_batch!(p, ty, f!, y, z, tz)
            end
            function alloc_di_ip(f!::F, y, ty, p, b, z, tz) where {F}
                DI.value_and_pushforward!(f!, y, ty, p, b, z, tz)
                return @allocated DI.value_and_pushforward!(f!, y, ty, p, b, z, tz)
            end

            y_buf = zeros(4)
            ty_buf = ntuple(_ -> zeros(4), 4)
            p_ip = IRDiff.prepare_pushforward_inplace(f_inplace!, y_buf, x4; width = 4)
            @inferred IRDiff.value_and_pushforward_batch!(
                p_ip, ty_buf, f_inplace!, y_buf, x4, tx_v)
            @test alloc_direct_ip(p_ip, ty_buf, f_inplace!, y_buf, x4, tx_v) == 0

            p_ip_di = DI.prepare_pushforward(f_inplace!, y_buf, auto_backend, x4, tx_v)
            @inferred DI.value_and_pushforward!(
                f_inplace!, y_buf, ty_buf, p_ip_di, auto_backend, x4, tx_v)
            @test alloc_di_ip(f_inplace!, y_buf, ty_buf, p_ip_di, auto_backend, x4, tx_v) ==
                  0
        end
    end

    # -------------------------------------------------------------------------
    # 2. Jacobians via DI (DI.jacobian, DI.jacobian!, contexts)
    # -------------------------------------------------------------------------
    @testset "Jacobians via DI" begin
        for N in (3, 17, 32)
            x = randn(rng, N) .* 0.5
            x_alt = randn(rng, N) .* 0.5
            c = randn(rng, N)

            J_ref_1arg = ForwardDiff.jacobian(f_jacobian, x)
            J_ref_1arg_alt = ForwardDiff.jacobian(f_jacobian, x_alt)
            J_ref_ip = ForwardDiff.jacobian(z -> (w = similar(z); f_inplace!(w, z); w), x)
            J_ref_const = ForwardDiff.jacobian(z -> f_const(z, c), x)
            J_ref_cache = ForwardDiff.jacobian(z -> f_jacobian_cache(z, similar(z)), x)
            J_ref_ip_const = ForwardDiff.jacobian(
                z -> (w = similar(z); f_inplace_const!(w, z, c); w), x)

            @testset "N = $N, chunksize = $(b.chunksize)" for b in (
                auto_backend, chunk4_backend)
                # 1-arg out-of-place & in-place + reuse
                @test DI.jacobian(f_jacobian, b, x) ≈ J_ref_1arg
                prep = DI.prepare_jacobian(f_jacobian, b, zero(x))
                J_buf = zeros(N, N)
                y, J_out = DI.value_and_jacobian!(f_jacobian, J_buf, prep, b, x)
                @test J_out === J_buf && y ≈ f_jacobian(x) && J_buf ≈ J_ref_1arg
                DI.jacobian!(f_jacobian, J_buf, prep, b, x_alt)
                @test J_buf ≈ J_ref_1arg_alt

                # 2-arg in-place f!(y, x)
                y_ip = zeros(N)
                @test DI.jacobian(f_inplace!, y_ip, b, x) ≈ J_ref_ip
                prep_ip = DI.prepare_jacobian(f_inplace!, zeros(N), b, zero(x))
                J_ip_buf = zeros(N, N)
                DI.jacobian!(f_inplace!, y_ip, J_ip_buf, prep_ip, b, x)
                @test J_ip_buf ≈ J_ref_ip

                # With DI.Constant context (1-arg and 2-arg)
                @test DI.jacobian(f_const, b, x, DI.Constant(c)) ≈ J_ref_const
                @test DI.jacobian(f_inplace_const!, zeros(N), b, x, DI.Constant(c)) ≈
                      J_ref_ip_const

                # With DI.Cache context
                @test DI.jacobian(f_jacobian_cache, b, x, DI.Cache(zeros(N))) ≈ J_ref_cache
            end
        end
    end

    # -------------------------------------------------------------------------
    # 3. Second-order Hessians & HVPs
    # -------------------------------------------------------------------------
    @testset "Second-order Hessians & HVPs" begin
        backends_2nd = [
            "AutoIRDiff()" => AutoIRDiff(),
            "SecondOrder(auto, rev)" => SecondOrder(auto_backend, AutoIRDiff()),
            "SecondOrder(chunk4, rev)" => SecondOrder(chunk4_backend, AutoIRDiff())
        ]

        @testset "Non-aligned sizes N = $N" for N in (1, 5, 13, 20)
            x = randn(rng, N) .* 0.4
            x_alt = randn(rng, N) .* 0.4
            logistic = make_logistic_loss(rng, N)
            vs4 = make_tangents(rng, x, 4)

            losses = [
                "rosenbrock" => rosenbrock,
                "broadcast" => bcast_loss,
                "mutation" => mut_loss,
                "logistic (BLAS)" => logistic
            ]

            for (lname, f) in losses
                H_ref = ForwardDiff.hessian(f, x)
                g_ref = ForwardDiff.gradient(f, x)
                H_ref_alt = ForwardDiff.hessian(f, x_alt)

                @testset "$lname ($bname)" for (bname, b) in backends_2nd
                    @test DI.hessian(f, b, x) ≈ H_ref

                    # Prepared hessian! & value_gradient_and_hessian! + reuse
                    prep_h = DI.prepare_hessian(f, b, zero(x))
                    g_buf = zeros(N)
                    H_buf = zeros(N, N)
                    y_h, g_h, H_h = DI.value_gradient_and_hessian!(
                        f, g_buf, H_buf, prep_h, b, x)
                    @test y_h ≈ f(x) && g_h ≈ g_ref && H_h ≈ H_ref
                    DI.hessian!(f, H_buf, prep_h, b, x_alt)
                    @test H_buf ≈ H_ref_alt

                    # Multi-direction HVP (B = 4) out-of-place & in-place + reuse
                    hvps = DI.hvp(f, b, x, vs4)
                    @test length(hvps) == 4
                    for k in 1:4
                        @test hvps[k] ≈ H_ref * vs4[k]
                    end

                    prep_hvp = DI.prepare_hvp(f, b, zero(x), vs4)
                    tg_buf = ntuple(_ -> zeros(N), 4)
                    DI.hvp!(f, tg_buf, prep_hvp, b, x, vs4)
                    for k in 1:4
                        @test tg_buf[k] ≈ H_ref * vs4[k]
                    end
                    DI.hvp!(f, tg_buf, prep_hvp, b, x_alt, vs4)
                    for k in 1:4
                        @test tg_buf[k] ≈ H_ref_alt * vs4[k]
                    end
                end
            end
        end

        @testset "det & Revolve Hessians" begin
            H_det = ForwardDiff.hessian(vec_det, x4)
            for b in (AutoIRDiff(), SecondOrder(chunk4_backend, AutoIRDiff()))
                @test DI.hessian(vec_det, b, x4) ≈ H_det
            end

            x9 = randn(rng, 9) .* 0.3
            H_rev = ForwardDiff.hessian(revolve_loss, x9)
            for b in (
                AutoIRDiff(; checkpointing = Revolve(3)),
                SecondOrder(chunk4_backend, AutoIRDiff(; checkpointing = Revolve(3)))
            )
                @test DI.hessian(revolve_loss, b, x9) ≈ H_rev
            end
        end
    end

    # -------------------------------------------------------------------------
    # 4. Sparse Jacobian & Sparse Hessian (AutoSparse)
    # -------------------------------------------------------------------------
    @testset "Sparse Jacobian & Sparse Hessian (AutoSparse)" begin
        xs = [0.1 * i + sin(i) for i in 1:12]
        J_ref = ForwardDiff.jacobian(differences, xs)
        J_ref_2x = ForwardDiff.jacobian(differences, 2xs)
        H_ref = ForwardDiff.hessian(energy, xs)
        H_ref_2x = ForwardDiff.hessian(energy, 2xs)

        # Tridiagonal has 3 colors < chunksize 4, exercising batchsize thresholding/clamping
        @testset "Sparse Jacobian ($(b.chunksize))" for b in (auto_backend, chunk4_backend)
            sb = sparse_backend(b)
            J = DI.jacobian(differences, sb, xs)
            @test J isa SparseMatrixCSC && J ≈ J_ref

            prep = DI.prepare_jacobian(differences, sb, zero(xs))
            out = similar(sparse(J_ref))
            @test DI.jacobian!(differences, out, prep, sb, xs) ≈ J_ref
            @test DI.jacobian!(differences, out, prep, sb, 2xs) ≈ J_ref_2x

            y_sp = similar(xs)
            J_ip = DI.jacobian(differences!, y_sp, sb, xs)
            @test J_ip isa SparseMatrixCSC && J_ip ≈ J_ref && y_sp ≈ differences(xs)
        end

        @testset "Sparse Hessian ($name)" for (name, b) in (
            "AutoIRDiff()" => AutoIRDiff(),
            "SecondOrder(chunk4, rev)" => SecondOrder(chunk4_backend, AutoIRDiff())
        )
            sb = sparse_backend(b)
            H = DI.hessian(energy, sb, xs)
            @test H isa SparseMatrixCSC && H ≈ H_ref

            prep = DI.prepare_hessian(energy, sb, zero(xs))
            out = similar(sparse(H_ref))
            @test DI.hessian!(energy, out, prep, sb, xs) ≈ H_ref
            @test DI.hessian!(energy, out, prep, sb, 2xs) ≈ H_ref_2x
        end
    end

    # -------------------------------------------------------------------------
    # 5. GPU (JLArrays, GPUArrays.allowscalar(false))
    # -------------------------------------------------------------------------
    @testset "GPU (JLArrays, allowscalar=false)" begin
        GPUArrays.allowscalar(false)

        x32 = Float32[0.3, 1.2, -0.7, 0.9]
        tx32 = ntuple(_ -> randn(rng, Float32, 4), 4)
        gx = jl(x32)
        gtx = map(jl, tx32)

        for f in (gpu_broadcast, gpu_matvec, gpu_reduction)
            ref_y, ref_ty = DI.value_and_pushforward(f, auto_backend, x32, tx32)
            gy, gty = DI.value_and_pushforward(f, auto_backend, gx, gtx)
            @test Array(collect(gy))≈collect(ref_y) rtol=1.0f-4 atol=1.0f-5
            @test length(gty) == 4
            for b in 1:4
                @test Array(collect(gty[b]))≈collect(ref_ty[b]) rtol=1.0f-4 atol=1.0f-5
            end
        end

        # 2-arg in-place on GPU
        gy_ip = jl(zeros(Float32, 4))
        gty_ip = ntuple(_ -> jl(zeros(Float32, 4)), 4)
        p_gip = DI.prepare_pushforward(gpu_inplace!, gy_ip, auto_backend, gx, gtx)
        DI.value_and_pushforward!(gpu_inplace!, gy_ip, gty_ip, p_gip, auto_backend, gx, gtx)
        ref_yip, ref_tyip = DI.value_and_pushforward(
            gpu_inplace!, zeros(Float32, 4), auto_backend, x32, tx32)
        @test Array(gy_ip)≈ref_yip rtol=1.0f-4 atol=1.0f-5
        for b in 1:4
            @test Array(gty_ip[b])≈ref_tyip[b] rtol=1.0f-4 atol=1.0f-5
        end

        # Batched Jacobian on GPU
        for f in (gpu_broadcast, gpu_matvec)
            J_cpu = DI.jacobian(f, auto_backend, x32)
            J_gpu = DI.jacobian(f, auto_backend, gx)
            @test Array(J_gpu)≈J_cpu rtol=1.0f-4 atol=1.0f-5
        end
    end

    # -------------------------------------------------------------------------
    # 6. static_prep compatibility
    # -------------------------------------------------------------------------
    @testset "static_prep compatibility" begin
        tx1 = make_tangents(rng, x4, 4)
        tx2 = make_tangents(rng, x4_alt, 4)

        for f in (vec_loop, vec_broadcast, vec_matvec, vec_setindex, vec_det)
            p = IRDiff.prepare_pushforward(f, x4; width = 4)
            sp = static_prep(p)
            @test sp.plan isa StaticForwardADPlan
            @test static_prep(sp) === sp

            for (z, tz) in ((x4, tx1), (x4_alt, tx2))
                y_ref, ty_ref = IRDiff.value_and_pushforward_batch(p, f, z, tz)
                y_sp, ty_sp = @inferred IRDiff.value_and_pushforward_batch(sp, f, z, tz)
                @test y_sp ≈ y_ref
                for b in 1:4
                    @test ty_sp[b] ≈ ty_ref[b]
                end
            end
        end

        # 2-arg in-place static_prep
        p_ip = IRDiff.prepare_pushforward_inplace(f_inplace!, zeros(4), x4; width = 4)
        sp_ip = static_prep(p_ip)
        @test sp_ip.plan isa StaticForwardADPlan
        y_ref, ty_ref = IRDiff.value_and_pushforward_batch(
            p_ip, f_inplace!, zeros(4), x4, tx1)
        y_sp = zeros(4)
        ty_sp = ntuple(_ -> zeros(4), 4)
        @inferred IRDiff.value_and_pushforward_batch!(
            sp_ip, ty_sp, f_inplace!, y_sp, x4, tx1)
        @test y_sp ≈ y_ref
        for b in 1:4
            @test ty_sp[b] ≈ ty_ref[b]
        end
    end

    # -------------------------------------------------------------------------
    # 7. Official DifferentiationInterfaceTest scenarios
    # -------------------------------------------------------------------------
    @testset "DifferentiationInterfaceTest (chunksize = 4)" begin
        DIT.test_differentiation(
            chunk4_backend,
            DIT.default_scenarios();
            excluded = DIT.SECOND_ORDER,
            logging = false
        )
    end
end

# Julia does not infer the elements of a broadcast with more than 32 arguments, which a fused kernel reaches with 17
# active arrays: the number of allocations then grew with the size of the arrays
function many_arrays(x)
    x .* x .+ x .* x .- x .* x .+ x .* x .+ x .* x .- sin.(x) .* x .+ x .* x .+
    x .* x .- x .* x .+ x .* x .+ x .* x .- x .* x
end
many_arrays_deriv(x) = 10 .* x .- cos.(x) .* x .- sin.(x)
function many_arrays!(y, x)
    y .= y .* x .+ x .* x .- x .* x .+ x .* x .+ x .* x .- x .* x .+ x .* x .+ x .* x .-
         x .* x
    return y
end
in_place_many_arrays(x) = many_arrays!(copy(x), x)
# Each element is added twice: the second addition must read the result of the first one
function repeated_view(x)
    y = zero(x)
    v = view(y, vcat(1:length(x), 1:length(x)))
    z = vcat(x, x)
    v .+= z .* z .+ z .* z .- z .* z .+ z .* z .+ z .* z .- z .* z .+ z .* z .+ z .* z .-
          z .* z
    return y
end
function many_arrays_allocations(f::F, n, ::Val{B}) where {F,B}
    x = collect(range(0.1, 1.3; length = n))
    dirs = ntuple(b -> x .+ b, Val(B))
    prep = DI.prepare_pushforward(f, AutoIRDiffForward(), x, dirs)
    DI.pushforward(f, prep, AutoIRDiffForward(), x, dirs)
    return @allocations DI.pushforward(f, prep, AutoIRDiffForward(), x, dirs)
end
@testset "Broadcast of more than 16 arrays" begin
    x = collect(range(0.1, 1.3; length = 40))
    for (f, df) in ((many_arrays, many_arrays_deriv), (in_place_many_arrays, x -> 6 .* x),
            (repeated_view, x -> 12 .* x)), B in (Val(1), Val(3))
        dirs = ntuple(b -> x .+ b, B)
        y, dys = DI.value_and_pushforward(f, AutoIRDiffForward(), x, dirs)
        @test y == f(x)
        @test all(b -> dys[b] ≈ df(x) .* dirs[b], 1:length(dirs))
    end
    for f in (many_arrays, in_place_many_arrays), B in (Val(1), Val(3))
        @test many_arrays_allocations(f, 400, B) == many_arrays_allocations(f, 1600, B)
    end
end

# `jacobian!` writes the columns without the buffers of the preparation when it can: it must agree with `jacobian`
@testset "jacobian! writes the columns directly" begin
    fs = (x -> x, x -> x .* sum(x), x -> x * x', x -> view(x .* x, 2:3),
        x -> transpose(x .* x), x -> x[1:2:end],
        x -> ones(3), x -> [1, 2, 3], x -> Float32.(x), x -> big.(x))
    for f in fs, n in (3, 13), chunksize in (nothing, 1, 5)
        backend = AutoIRDiffForward(; chunksize)
        x = collect(range(0.1, 1.3; length = n))
        prep = DI.prepare_jacobian(f, backend, x)
        J = reduce(hcat,
            [vec(collect(Float64,
                 only(DI.pushforward!(f, (fill!(similar(f(x)), 0),),
                     AutoIRDiffForward(), x, (Float64.(1:n .== j),))))) for j in 1:n])
        for out in (
            fill(NaN, size(J)), fill(NaN32, size(J)), view(fill(NaN, size(J)), :, :))
            @test DI.jacobian!(f, out, prep, backend, x) === out
            @test out ≈ J
        end
    end
    f!(y, x) = (y .= x .* sum(x); nothing)
    for n in (3, 13)
        x = collect(range(0.1, 1.3; length = n))
        y, J = zeros(n), fill(NaN, n, n)
        prep = DI.prepare_jacobian(f!, y, AutoIRDiffForward(), x)
        DI.value_and_jacobian!(f!, y, J, prep, AutoIRDiffForward(), x)
        @test y ≈ x .* sum(x)
        @test J ≈ sum(x) * [i == j for i in 1:n, j in 1:n] .+ x
    end
    # A size of the output that changed: the last rows kept old values, without an error
    positive(x) = x[x .> 0]
    x = ones(4)
    prep = DI.prepare_jacobian(positive, AutoIRDiffForward(), x)
    @test_throws DimensionMismatch DI.jacobian!(
        positive, zeros(4, 4), prep, AutoIRDiffForward(), [-1.0, 1.0, 1.0, 1.0])
    @test_throws DimensionMismatch DI.pushforward!(
        positive, (zeros(4),), AutoIRDiffForward(), [-1.0, 1.0, 1.0, 1.0], (x,))
end

struct Tagged
    a::Float64
    n::Int
end

# A function with a state gives another result when it is called again, for the value or for another direction
@testset "One call of the function per element" begin
    calls = Ref(0)
    @noinline counted(v) = (calls[] += 1; v^2)
    programs = [
        "map" => x -> sum(map(i -> counted(x[i]), 1:3)),
        "map!" => x -> sum(map!(i -> counted(x[i]), similar(x), 1:3)),
        "map to structs" => x -> sum(t -> t.a, map(v -> Tagged(counted(v), 1), x)),
        "map to arrays" => x -> sum(sum, map(v -> [counted(v), v], x)),
        "broadcast" => x -> sum((i -> counted(x[i])).(1:3)),
        "broadcast in place" => x -> (y = similar(x); y .= (i -> counted(x[i])).(1:3); sum(y)),
        "broadcast over a tuple" => x -> sum((v -> counted(v) * x[1]).((x[1], x[2], x[3]))),
        "sum" => x -> (a = x[1]; sum(v -> counted(v) * a, x)),
        "maximum" => x -> (a = x[1]; maximum(v -> counted(v) * a, x)),
        "filter" => x -> sum(filter(v -> counted(v) > 0.02, x))]
    x = [0.1, 0.2, 0.3]
    @testset "$name" for (name, f) in programs
        calls[] = 0
        f(x)
        expected = calls[]
        for B in (1, 3)
            calls[] = 0
            DI.pushforward(f, AutoIRDiffForward(), x, ntuple(_ -> ones(3), B))
            @test calls[] == expected
        end
    end
    stateful = [
        "map" => x -> (n = Ref(0); sum(map(i -> (n[] += 1; n[] * x[i]), 1:3))),
        "map!" => x -> (n = Ref(0);
        y = similar(x);
        map!(
            i -> (n[] += 1; n[] * x[i]^2), y, 1:3);
        sum(y)),
        "map!, sum kept in a Ref" => x -> (s = Ref(0.0);
        y = similar(x);
        map!(i -> (s[] += x[i]; s[]^2), y, 1:3);
        sum(y)),
        "map! reads its destination" => x -> (y = copy(x);
        map!(i -> i > 1 ? y[i - 1] * x[i] : x[1], y, 1:3);
        sum(y)),
        "broadcast over a SVector" => x -> (n = Ref(0);
        sum((v -> (n[] += 1; n[] * v^2)).(SVector(x[1], x[2], x[3])))),
        "sum" => x -> (n = Ref(0); a = x[1]; sum(v -> (n[] += 1; n[] * v * a), x)),
        "maximum" => x -> (n = Ref(0); a = x[1]; maximum(v -> (n[] += 1; n[] * v * a), x)),
        "extrema" => x -> (n = Ref(0);
        a = x[1];
        e = extrema(
            v -> (n[] += 1; n[] * v * a), x);
        e[2] - e[1]),
        "filter" => x -> (n = Ref(0); sum(filter(v -> (n[] += 1; n[] != 2), x))),
        "broadcast over a tuple" => x -> (n = Ref(0);
        sum((v -> (n[] += 1; n[] * v^2)).((
            x[1], x[2], x[3]))))]
    x = [0.4, 0.9, 1.3]
    @testset "$name" for (name, f) in stateful
        expected = [fd(f, x, Float64.(1:3 .== i)) for i in 1:3]
        y, g = DI.value_and_gradient(f, AutoIRDiffForward(), x)
        @test y == f(x)
        @test g≈expected atol=1e-7
        for i in 1:3
            @test DI.pushforward(
                f, AutoIRDiffForward(), x, (Float64.(1:3 .== i),))[1]≈expected[i] atol=1e-7
        end
    end
end

@testset "Types of the elements of a map" begin
    x = [0.4, 0.9, 1.3]
    for f in (x -> map(v -> v > 1 ? v^2 : 1, x)[3],
        x -> something(map(v -> v > 1 ? nothing : v^2, x)[3], x[1]),
        x -> sum(skipmissing(map(v -> v > 1 ? missing : v^2, x))),
        x -> length(map(v -> (v^2, 1), x[1:0])) + x[1]^2,
        x -> map(v -> (z -> z * v), x)[2](x[3]),
        x -> (r = ((a, b) -> a * b * x[1]).((x[1], 2, x[3]), (1, x[2], 2.0)); sum(r)))
        expected = [fd(f, x, Float64.(1:3 .== i)) for i in 1:3]
        @test DI.gradient(f, AutoIRDiffForward(), x)≈expected atol=1e-7
    end
end

end # module ForwardBatchTests
