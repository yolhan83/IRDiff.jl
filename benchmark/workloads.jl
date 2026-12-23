module Workloads

using LinearAlgebra
using Random
using Base.Threads: @threads, nthreads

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

# Loops of `Threads.@threads`, with a different use of the captured arrays in each
function threads_map(x)
    y = similar(x)
    @threads for i in eachindex(x)
        y[i] = sin(x[i]) * exp(x[i])
    end
    return sum(y)
end
threads_map_grad(x) = (cos.(x) .+ sin.(x)) .* exp.(x)

function threads_inplace(x)
    y = copy(x)
    @threads for i in eachindex(x)
        y[i] = y[i] * x[i]
    end
    @threads for i in eachindex(x)
        y[i] = y[i] * sin(x[i])
    end
    return sum(y)
end
threads_inplace_grad(x) = 2 .* x .* sin.(x) .+ x .^ 2 .* cos.(x)

# All the tasks read `x[1]`
function threads_shared(x)
    y = similar(x)
    @threads for i in eachindex(x)
        y[i] = sin(x[i]) * x[1]
    end
    return sum(y)
end
function threads_shared_grad(x)
    g = cos.(x) .* x[1]
    g[1] += sum(sin, x)
    return g
end

# Neighboring tasks read the same elements
function threads_step!(y, x)
    y[1], y[end] = x[1], x[end]
    @threads for i in 2:(length(x) - 1)
        y[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) / 4
    end
    return nothing
end
function threads_diffusion(x)
    y = similar(x)
    threads_step!(y, x)
    return sum(abs2, y)
end
function threads_time_steps(x)
    u, v = copy(x), similar(x)
    for _ in 1:10
        threads_step!(v, u)
        threads_step!(u, v)
    end
    return sum(abs2, u)
end
function threads_time_steps_grad(x)
    u = x
    for _ in 1:20
        u = diffusion(u)
    end
    g = 2 .* u
    for _ in 1:20
        g = diffusion_vjp(u, g)
    end
    return g
end

# One element per group of iterations
groups(x) = collect(Iterators.partition(1:length(x), cld(length(x), nthreads())))
function threads_reduction(x)
    parts = groups(x)
    r = zeros(eltype(x), length(parts))
    @threads for k in eachindex(parts)
        s = zero(eltype(x))
        for i in parts[k]
            s += sin(x[i]) * exp(x[i])
        end
        r[k] = s
    end
    return sum(r)
end
function threads_views(x)
    parts = groups(x)
    r = zeros(eltype(x), length(parts))
    @threads for k in eachindex(parts)
        r[k] = sum(abs2, view(x, parts[k]))
    end
    return sum(r)
end

const TALL = randn(Xoshiro(47), 512, 512) ./ 16
function threads_matvec(x)
    y = zeros(eltype(x), size(TALL, 2))
    @threads for i in eachindex(y)
        s = zero(eltype(x))
        for j in eachindex(x)
            s += TALL[j, i] * x[j]
        end
        y[i] = tanh(s)
    end
    return sum(abs2, y)
end
function threads_matvec_grad(x)
    y = tanh.(TALL' * x)
    return TALL * (2 .* y .* (1 .- y .^ 2))
end

function threads_pairs(x)
    e = similar(x)
    @threads for i in eachindex(x)
        s = zero(eltype(x))
        for j in eachindex(x)
            s += exp(-(x[i] - x[j])^2)
        end
        e[i] = s
    end
    return sum(e)
end
threads_pairs_grad(x) = [sum(b -> -4 * (a - b) * exp(-(a - b)^2), x) for a in x]

function threads_newton(x)
    y = similar(x)
    @threads for i in eachindex(x)
        a = 2 + x[i]
        z = one(a)
        while abs(z^2 - a) > 1e-12
            z = (z + a / z) / 2
        end
        y[i] = z
    end
    return sum(y)
end
threads_newton_grad(x) = inv.(2 .* sqrt.(2 .+ x))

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
const THREADS = [
    ("Threads map", threads_map, threads_map_grad, (16384, 262144)),
    ("Threads in place", threads_inplace, threads_inplace_grad, (16384, 262144)),
    ("Threads shared read", threads_shared, threads_shared_grad, (16384, 262144)),
    ("Threads diffusion", threads_diffusion, diffusion_grad, (16384, 262144)),
    ("Threads time steps", threads_time_steps, threads_time_steps_grad, (16384, 262144)),
    ("Threads reduction", threads_reduction, threads_map_grad, (16384, 262144)),
    ("Threads views", threads_views, x -> 2 .* x, (16384, 262144)),
    ("Threads dense layer", threads_matvec, threads_matvec_grad, (512,)),
    ("Threads pairs", threads_pairs, threads_pairs_grad, (512,)),
    ("Threads Newton sqrt", threads_newton, threads_newton_grad, (16384, 262144))
]
# Maps from a vector to a vector, with their vector-Jacobian product
const MAPS = [
    ("Diffusion", diffusion, diffusion_vjp, (128, 1024, 16384)),
    ("Softmax", softmax, softmax_vjp, (128, 1024, 16384)),
    ("Tanh layer", layer, layer_vjp, (64,))
]
end
