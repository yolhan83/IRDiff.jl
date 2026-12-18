# Benchmarks of pull requests against `main`, run by AirspeedVelocity (`.github/workflows/Benchmark.yml`).
# The full cross-backend comparison is in `compare.jl`.
#
#     julia --project=benchmark -e 'include("benchmark/suite.jl"); run(SUITE; verbose = true)'
using BenchmarkTools
using IRDiff
using LinearAlgebra
import DifferentiationInterface as DI

# AirspeedVelocity may copy the script to a temporary directory. Both revisions
# must use the workload definitions from the PR checkout.
include(joinpath(
    get(ENV, "GITHUB_WORKSPACE", dirname(@__DIR__)), "benchmark", "workloads.jl"))
const W = Workloads
BLAS.set_num_threads(1)
const SUITE = BenchmarkGroup()

const REVERSE = AutoIRDiff()
const FORWARD = AutoIRDiffForward()
const FOR_REV = DI.SecondOrder(FORWARD, REVERSE)

function loop(x)
    s = 0.0
    for i in eachindex(x)
        s += x[i] * x[i] + sin(x[i])
    end
    return s
end
broadcast_sum(x) = sum(sin.(x) .* x .+ exp.(-x))
matmul(x) = (A = reshape(x, 128, 128); sum(abs2, A * A'))
function inplace!(y, x)
    for i in eachindex(x)
        y[i] = sin(x[i]) * x[i]
    end
    return nothing
end
function time_steps(x)
    u = x[1]
    for _ in 1:500
        u = u + 0.01 * (sin(u) - u^3 / 10)
    end
    return u
end
const A_JACOBIAN = [cos(i + 2j) for i in 1:32, j in 1:32]
jacobian_map(x) = A_JACOBIAN * sin.(x) .+ x .^ 2
const A_SOLVE = [sin(i * j) + 10.0 * (i == j) for i in 1:100, j in 1:100]
solve(b) = sum(abs2, A_SOLVE \ b)

# Each benchmark is prepared once: they measure the derivative, not its compilation
function gradient!(group, name, f, backend, x)
    prep = DI.prepare_gradient(f, backend, x)
    g = similar(x)
    group[name] = @benchmarkable DI.gradient!($f, $g, $prep, $backend, $x)
    return nothing
end

let g = SUITE["reverse"] = BenchmarkGroup()
    gradient!(g, "loop, N=1000", loop, REVERSE, W.input(1000))
    gradient!(g, "broadcast, N=10000", broadcast_sum, REVERSE, W.input(10_000))
    gradient!(g, "matmul 128x128", matmul, REVERSE, W.input(128 * 128))
    gradient!(g, "500 time steps", time_steps, REVERSE, [0.5])
    gradient!(g, "solve, n=100", solve, REVERSE, W.input(100))
    x, y, dy = W.input(1000), zeros(1000), W.direction(1000)
    prep = DI.prepare_pullback(inplace!, y, REVERSE, x, (dy,))
    tx = (similar(x),)
    g["in-place pullback, N=1000"] = @benchmarkable DI.pullback!(
        $inplace!, $y, $tx, $prep, $REVERSE, $x, $((dy,)))
end

let g = SUITE["forward"] = BenchmarkGroup()
    x, dx = W.input(1000), W.direction(1000)
    prep = DI.prepare_pushforward(loop, FORWARD, x, (dx,))
    g["pushforward loop, N=1000"] = @benchmarkable DI.pushforward(
        $loop, $prep, $FORWARD, $x, $((dx,)))
    x = W.input(32)
    prep = DI.prepare_jacobian(jacobian_map, FORWARD, x)
    g["jacobian 32x32"] = @benchmarkable DI.jacobian($jacobian_map, $prep, $FORWARD, $x)
end

let g = SUITE["second order"] = BenchmarkGroup()
    for (name, f, n) in (("loop", loop, 1000), ("broadcast", broadcast_sum, 1000))
        x, dx = W.input(n), W.direction(n)
        prep = DI.prepare_hvp(f, FOR_REV, x, (dx,))
        g["hvp $name, N=$n"] = @benchmarkable DI.hvp($f, $prep, $FOR_REV, $x, $((dx,)))
    end
    x = W.input(50)
    prep = DI.prepare_hessian(loop, FOR_REV, x)
    g["hessian loop, N=50"] = @benchmarkable DI.hessian($loop, $prep, $FOR_REV, $x)
end

# A small slice of the comparison matrix. Check references before collecting PR timings.
let g = SUITE["reverse"]
    for (name, f, grad, sizes) in W.LOSSES
        n = length(sizes) == 1 ? only(sizes) : sizes[2]
        x = W.input(n)
        @assert DI.gradient(f, REVERSE, x) ≈ grad(x)
        gradient!(g, "$name, N=$n", f, REVERSE, x)
    end
    for n in (8, 65536)
        gradient!(g, "loop, N=$n", W.loop, REVERSE, W.input(n))
    end
    gradient!(g, "Float32 loop, N=1024", W.loop, REVERSE, W.input(1024, Float32))
end

let g = SUITE["forward"]
    for (name, f, grad) in (("loop", W.loop, W.loop_grad), ("fused", W.fused, W.fused_grad)),
        k in (1, 4, 16)

        x = W.input(1024)
        v = ntuple(i -> W.direction(1024, i), k)
        p = DI.prepare_pushforward(f, FORWARD, x, v)
        @assert all(isapprox.(
            DI.pushforward(f, p, FORWARD, x, v), map(d -> dot(grad(x), d), v)))
        g["$name JVP, K=$k"] = @benchmarkable DI.pushforward($f, $p, $FORWARD, $x, $v)
    end
    for (name, f, jac) in (("diffusion", W.diffusion, W.diffusion_jac),
        ("softmax", W.softmax, W.softmax_jac))
        x = W.input(32)
        p = DI.prepare_jacobian(f, FORWARD, x)
        J = zeros(32, 32)
        @assert DI.jacobian!(f, J, p, FORWARD, x) ≈ jac(x)
        g["$name jacobian 32x32"] = @benchmarkable DI.jacobian!($f, $J, $p, $FORWARD, $x)
    end
end

let g = SUITE["second order"]
    for (name, f, n) in (("Rosenbrock", W.rosenbrock, 1024),
        ("diffusion", W.energy, 1024), ("logistic", W.logistic, 64))
        x, v = W.input(n), (W.direction(n),)
        p = DI.prepare_hvp(f, FOR_REV, x, v)
        tg = (similar(x),)
        g["$name HVP, N=$n"] = @benchmarkable DI.hvp!($f, $tg, $p, $FOR_REV, $x, $v)
    end
    for (name, f) in (("Rosenbrock", W.rosenbrock), ("scratch", W.scratch))
        x = W.input(32)
        p = DI.prepare_hessian(f, FOR_REV, x)
        H = zeros(32, 32)
        g["$name Hessian, N=32"] = @benchmarkable DI.hessian!($f, $H, $p, $FOR_REV, $x)
    end
end
