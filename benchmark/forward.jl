# Forward mode: IRDiffForward vs Enzyme.Forward vs MooncakeForward
#     julia --project=benchmark benchmark/forward.jl
#
# Every backend goes through DifferentiationInterface with a prepared object, and its result is checked against
# an analytic reference before it is timed.

using BenchmarkTools
using Printf
using Random
using LinearAlgebra
using IRDiff: AutoIRDiffForward
import DifferentiationInterface as DI
import Enzyme
import Mooncake
using GPUArrays
using JLArrays

GPUArrays.allowscalar(false)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0
Random.seed!(42)

const BACKENDS = (
    "IRDiffForward" => AutoIRDiffForward(),
    "Enzyme.Forward" => DI.AutoEnzyme(; mode = Enzyme.Forward),
    "MooncakeForward" => DI.AutoMooncakeForward(; config = nothing)
)

function fmt_time(ns)
    ns < 1e3 ? @sprintf("%.1f ns", ns) :
    ns < 1e6 ? @sprintf("%.2f μs", ns/1e3) :
    ns < 1e9 ? @sprintf("%.2f ms", ns/1e6) : @sprintf("%.2f s", ns/1e9)
end
fmt_mem(m) = m == 0 ? "0B" : m < 1024 ? "$(m)B" : @sprintf("%.0fKB", m/1024)
fmt_cell(::Nothing, t_primal) = "error"
function fmt_cell(r, t_primal)
    @sprintf("%s (%.2fx, %s)", fmt_time(r.time), r.time/t_primal, fmt_mem(r.memory))
end

"""
Run `setup(backend) -> (prep, call, result)` for each backend, check `result` against `ref` and time `call()`.
"""
function compare(name, primal, ref, setup)
    t_primal = median(@benchmark $primal()).time
    cells = map(BACKENDS) do (bname, backend)
        try
            # `invokelatest` keeps the compilation inside the timed region
            t_first = @elapsed (call = Base.invokelatest(setup, backend); res = Base.invokelatest(call))
            isapprox(res, ref; rtol = 1e-6) || error("wrong derivative")
            b = @benchmark $call()
            (; time = median(b).time, memory = minimum(b).memory, first = t_first)
        catch e
            @warn "$bname failed on \"$name\"" exception=first(sprint(showerror, e), 400)
            nothing
        end
    end
    @printf("%-30s | %10s | %27s | %27s | %27s\n", name, fmt_time(t_primal),
        (fmt_cell(c, t_primal) for c in cells)...)
    return cells
end

# Callables instead of closures over captured variables, so that the calls are type stable
struct Derivative{F,P,B}
    f::F
    prep::P
    backend::B
    x::Base.RefValue{Float64}
end
(c::Derivative)() = DI.value_and_derivative(c.f, c.prep, c.backend, c.x[])[2]
scalar_setup(f, x) = b -> Derivative(f, DI.prepare_derivative(f, b, x), b, Ref(x))

struct Pushforward{F,P,B,X,C}
    f::F
    prep::P
    backend::B
    x::X
    dx::X
    contexts::C
end
function (c::Pushforward)()
    DI.value_and_pushforward(c.f, c.prep, c.backend, c.x, (c.dx,), c.contexts...)[2][1]
end
function pushforward_setup(f, x, dx, ctx...)
    b -> Pushforward(
        f, DI.prepare_pushforward(f, b, x, (dx,), ctx...), b, x, dx, ctx)
end

struct PushforwardInPlace{F,P,B,Y,X}
    f!::F
    y::Y
    dy::Y
    prep::P
    backend::B
    x::X
    dx::X
end
function (c::PushforwardInPlace)()
    DI.value_and_pushforward!(c.f!, c.y, (c.dy,), c.prep, c.backend, c.x, (c.dx,))
    return c.dy
end
function inplace_setup(f!, y, x, dx)
    b -> PushforwardInPlace(
        f!, copy(y), copy(y), DI.prepare_pushforward(f!, y, b, x, (dx,)), b, x, dx)
end

struct Jacobian{F,P,B,J,X}
    f::F
    jac::J
    prep::P
    backend::B
    x::X
end
(c::Jacobian)() = DI.value_and_jacobian!(c.f, c.jac, c.prep, c.backend, c.x)[2]
function jacobian_setup(f, x)
    b -> Jacobian(
        f, zeros(length(f(x)), length(x)), DI.prepare_jacobian(f, b, x), b, x)
end

struct Primal{F,A}
    f::F
    args::A
end
(p::Primal)() = p.f(p.args...)
struct ScalarPrimal{F}
    f::F
    x::Base.RefValue{Float64}
end
(p::ScalarPrimal)() = p.f(p.x[])

f_scalar(x) = sin(x) * x + exp(x)
function f_loop(x)
    s = 0.0
    for i in 1:length(x)
        s += x[i] * x[i] + sin(x[i])
    end
    return s
end
function f_inplace!(y, x)
    for i in 1:length(x)
        y[i] = sin(x[i]) + 2.0 * x[i]
    end
    return nothing
end
f_broadcast(x) = sum(sin.(x) .+ 2 .* x .* x)
f_linalg(x, M) = dot(M * x, x) + norm(x)
function f_time(x)
    s = x
    for i in 1:500
        s = 0.7 * sin(s) + 0.5 * s
    end
    return s
end
function df_time(x)
    s, ds = x, 1.0
    for i in 1:500
        s, ds = 0.7 * sin(s) + 0.5 * s, (0.7 * cos(s) + 0.5) * ds
    end
    return ds
end
function f_while(x)
    y = x
    while abs(y * y - x) > 1e-12
        y = 0.5 * (y + x / y)
    end
    return y
end
f_vector(x) = sin.(x) .* sum(x)

function run_forward_benchmarks()
    println("Forward mode — Julia $(VERSION) ($(Sys.ARCH)); time (ratio to primal, allocated memory)")
    println("-"^136)
    @printf("%-30s | %10s | %27s | %27s | %27s\n", "Benchmark", "Primal",
        map(first, BACKENDS)...)
    println("-"^136)
    compare("Scalar: sin(x)*x + exp(x)", ScalarPrimal(f_scalar, Ref(1.5)),
        cos(1.5) * 1.5 + sin(1.5) + exp(1.5), scalar_setup(f_scalar, 1.5))
    preps = nothing
    for N in (1_000, 10_000)
        x, dx = randn(N), randn(N)
        cells = compare("Loop (N=$N)", Primal(f_loop, (x,)), dot(2 .* x .+ cos.(x), dx),
            pushforward_setup(f_loop, x, dx))
        preps === nothing && (preps = cells)
    end
    let x = randn(1_000), dx = randn(1_000), y = zeros(1_000)
        compare(
            "In-place f!(y,x) (N=1000)", Primal(f_inplace!, (y, x)), (cos.(x) .+ 2) .* dx,
            inplace_setup(f_inplace!, y, x, dx))
    end
    let x = randn(10_000), dx = randn(10_000)
        compare("CPU fused broadcast (N=10000)",
            Primal(f_broadcast, (x,)), dot(cos.(x) .+ 4 .* x, dx),
            pushforward_setup(f_broadcast, x, dx))
    end
    let A = randn(128, 128), x = randn(128), dx = randn(128)
        compare("LinearAlgebra 128x128", Primal(f_linalg, (x, A)),
            dot((A + A') * x .+ x ./ norm(x), dx),
            pushforward_setup(f_linalg, x, dx, DI.Constant(A)))
    end
    compare("500-step time loop", ScalarPrimal(f_time, Ref(0.7)),
        df_time(0.7), scalar_setup(f_time, 0.7))
    compare("While loop (Newton sqrt)", ScalarPrimal(f_while, Ref(7.0)), 0.5 / sqrt(7.0),
        scalar_setup(f_while, 7.0))
    let x = randn(32)
        compare("Jacobian 32x32", Primal(f_vector, (x,)),
            Diagonal(cos.(x) .* sum(x)) .+ sin.(x),
            jacobian_setup(f_vector, x))
    end
    let x = jl(randn(Float32, 4_096)), dx = jl(randn(Float32, 4_096))
        ref = dot(cos.(Array(x)) .+ 4 .* Array(x), Array(dx))
        compare("GPU JLArray bcast (4096, F32)", Primal(f_broadcast, (x,)), ref,
            pushforward_setup(f_broadcast, x, dx))
    end
    println("-"^136)
    println("First derivative of \"Loop (N=1000)\", compilation included: ",
        join(
            (string(first(b), " = ", c === nothing ? "error" : @sprintf("%.2f s", c.first))
            for (b, c) in zip(BACKENDS, preps)),
            " | "))
end

run_forward_benchmarks()
