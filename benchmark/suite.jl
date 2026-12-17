# Benchmarks of pull requests against `main`, run by AirspeedVelocity (`.github/workflows/Benchmark.yml`).
# The comparisons with Enzyme and Mooncake are in `benchmarks.jl`, `forward.jl` and `second_order.jl`.
#
#     julia --project=benchmark -e 'include("benchmark/suite.jl"); run(SUITE; verbose = true)'
using BenchmarkTools
using IRDiff
using LinearAlgebra
import DifferentiationInterface as DI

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
    gradient!(g, "loop, N=1000", loop, REVERSE, rand(1000))
    gradient!(g, "broadcast, N=10000", broadcast_sum, REVERSE, rand(10_000))
    gradient!(g, "matmul 128x128", matmul, REVERSE, rand(128 * 128))
    gradient!(g, "500 time steps", time_steps, REVERSE, [0.5])
    gradient!(g, "solve, n=100", solve, REVERSE, rand(100))
    x, y, dy = rand(1000), zeros(1000), rand(1000)
    prep = DI.prepare_pullback(inplace!, y, REVERSE, x, (dy,))
    tx = (similar(x),)
    g["in-place pullback, N=1000"] = @benchmarkable DI.pullback!(
        $inplace!, $y, $tx, $prep, $REVERSE, $x, $((dy,)))
end

let g = SUITE["forward"] = BenchmarkGroup()
    x, dx = rand(1000), rand(1000)
    prep = DI.prepare_pushforward(loop, FORWARD, x, (dx,))
    g["pushforward loop, N=1000"] = @benchmarkable DI.pushforward(
        $loop, $prep, $FORWARD, $x, $((dx,)))
    x = rand(32)
    prep = DI.prepare_jacobian(jacobian_map, FORWARD, x)
    g["jacobian 32x32"] = @benchmarkable DI.jacobian($jacobian_map, $prep, $FORWARD, $x)
end

let g = SUITE["second order"] = BenchmarkGroup()
    for (name, f, n) in (("loop", loop, 1000), ("broadcast", broadcast_sum, 1000))
        x, dx = rand(n), rand(n)
        prep = DI.prepare_hvp(f, FOR_REV, x, (dx,))
        g["hvp $name, N=$n"] = @benchmarkable DI.hvp($f, $prep, $FOR_REV, $x, $((dx,)))
    end
    x = rand(50)
    prep = DI.prepare_hessian(loop, FOR_REV, x)
    g["hessian loop, N=50"] = @benchmarkable DI.hessian($loop, $prep, $FOR_REV, $x)
end
