module Workloads

using LinearAlgebra
using Random

function loop(x)
    s = zero(eltype(x))
    for v in x
        s += v^2 + sin(v)
    end
    return s
end
loop_grad(x) = 2 .* x .+ cos.(x)

function huber(x)
    s = zero(eltype(x))
    for v in x
        s += abs(v) <= 0.5 ? v^2 / 2 : 0.5 * (abs(v) - 0.25)
    end
    return s
end
huber_grad(x) = clamp.(x, -0.5, 0.5)

function rosenbrock(x)
    s = zero(eltype(x))
    for i in 1:(length(x) - 1)
        s += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
    end
    return s
end
function rosenbrock_grad(x)
    g = zero(x)
    for i in 1:(length(x) - 1)
        r = x[i + 1] - x[i]^2
        g[i] += -400 * r * x[i] + 2 * (x[i] - 1)
        g[i + 1] += 200 * r
    end
    return g
end

fused(x) = sum(sin.(x) .* exp.(x) .+ x .^ 2)
fused_grad(x) = (cos.(x) .+ sin.(x)) .* exp.(x) .+ 2 .* x

function scratch(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]^2
    end
    for i in eachindex(x)
        y[i] *= sin(x[i])
    end
    return sum(y)
end
scratch_grad(x) = 2 .* x .* sin.(x) .+ x .^ 2 .* cos.(x)

function recurrence(x)
    u = zero(eltype(x))
    for v in x
        u = 0.995 * u + 0.05 * sin(v)
    end
    return u^2
end
function recurrence_grad(x)
    weights = 0.995 .^ ((length(x) - 1):-1:0)
    return 0.005 .* dot(weights, sin.(x)) .* weights .* cos.(x)
end

function diffusion(x)
    y = similar(x)
    y[1] = x[1]
    y[end] = x[end]
    for i in 2:(length(x) - 1)
        y[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) / 4
    end
    return y
end
function diffusion_jac(x)
    n = length(x)
    J = Matrix(SymTridiagonal(fill(0.5, n), fill(0.25, n - 1)))
    J[1, 1] = J[n, n] = 1
    J[1, 2] = J[n, n - 1] = 0
    return J
end
function diffusion_grad(x)
    y = diffusion(x)
    g = zero(x)
    g[1], g[end] = 2y[1], 2y[end]
    for i in 2:(length(x) - 1)
        g[i - 1] += y[i] / 2
        g[i] += y[i]
        g[i + 1] += y[i] / 2
    end
    return g
end
function diffusion_vjp(x, v)
    g = zero(x)
    g[1], g[end] = v[1], v[end]
    for i in 2:(length(x) - 1)
        g[i - 1] += v[i] / 4
        g[i] += v[i] / 2
        g[i + 1] += v[i] / 4
    end
    return g
end
energy(x) = sum(abs2, diffusion(x))

softmax(x) = exp.(x) ./ sum(exp.(x))
softmax_jac(x) = (p = softmax(x); Diagonal(p) - p * p')
softmax_vjp(x, v) = (p = softmax(x); p .* (v .- dot(p, v)))
function inplace!(y, x)
    for i in eachindex(x)
        y[i] = sin(x[i]) * x[i]
    end
    return nothing
end

const DESIGN = randn(Xoshiro(42), 256, 64) ./ 8
const LABELS = Float64.(rand(Xoshiro(43), Bool, 256))
function logistic(x)
    z = DESIGN * x
    return sum(log.(1 .+ exp.(z)) .- LABELS .* z) + dot(x, x) / 2
end
logistic_grad(x) = DESIGN' * (1 ./ (1 .+ exp.(-(DESIGN * x))) .- LABELS) .+ x
const SYSTEM = randn(Xoshiro(44), 64, 64) + 32I
solve(x) = sum(abs2, SYSTEM \ x)
solve_grad(x) = 2 .* (SYSTEM' \ (SYSTEM \ x))

elementary(x) = sin(x) * x + exp(x)
elementary_grad(x) = cos(x) * x + sin(x) + exp(x)
function newton(x)
    y = one(x)
    while abs(y^2 - x) > 1e-12
        y = (y + x / y) / 2
    end
    return y
end
newton_grad(x) = inv(2sqrt(x))

function gram(x)
    A = reshape(x, 64, 64)
    return sum(abs2, A * A')
end
function gram_grad(x)
    A = reshape(x, 64, 64)
    return vec(4 .* ((A * A') * A))
end
strided(x) = sum(abs2, view(x, 1:2:length(x)))
function strided_grad(x)
    g = zero(x)
    g[1:2:end] .= 2 .* x[1:2:end]
    return g
end
const HIDDEN = randn(Xoshiro(45), 128, 64) ./ 8
const READOUT = randn(Xoshiro(46), 16, 128) ./ 12
layer(x) = tanh.(HIDDEN * x)
layer_vjp(x, v) = HIDDEN' * ((1 .- layer(x) .^ 2) .* v)
network(x) = sum(abs2, READOUT * tanh.(HIDDEN * x))
function network_grad(x)
    h = tanh.(HIDDEN * x)
    return 2 .* (HIDDEN' * ((1 .- h .^ 2) .* (READOUT' * (READOUT * h))))
end

# The sizes are part of the workload. Keep them independent of backend order.
input(n, T = Float64) = T.(rand(Xoshiro(1000 + n), n) .* 2 .- 1)
direction(n, i = 1, T = Float64) = T.(randn(Xoshiro(2000 + i), n))
const LOSSES = [
    ("Loop", loop, loop_grad, (8, 128, 1024, 16384, 65536)),
    ("Fused broadcast", fused, fused_grad, (128, 1024, 16384, 65536)),
    ("Huber branches", huber, huber_grad, (128, 1024, 16384)),
    ("Rosenbrock", rosenbrock, rosenbrock_grad, (32, 1024, 16384)),
    ("Scratch buffer", scratch, scratch_grad, (128, 1024, 16384)),
    ("Recurrence", recurrence, recurrence_grad, (32, 512, 4096)),
    ("Diffusion energy", energy, diffusion_grad, (128, 1024, 16384)),
    ("Logistic regression", logistic, logistic_grad, (64,)),
    ("Dense solve", solve, solve_grad, (64,)),
    ("Gram matrix", gram, gram_grad, (4096,)),
    ("Strided view", strided, strided_grad, (128, 1024, 16384)),
    ("Tanh network", network, network_grad, (64,))
]
# Maps from a vector to a vector, with their vector-Jacobian product
const MAPS = [
    ("Diffusion", diffusion, diffusion_vjp, (128, 1024, 16384)),
    ("Softmax", softmax, softmax_vjp, (128, 1024, 16384)),
    ("Tanh layer", layer, layer_vjp, (64,))
]
end
