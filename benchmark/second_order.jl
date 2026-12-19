# Second order: Hessian-vector products and Hessians, IRDiff vs Enzyme, Mooncake and ForwardDiff
#     julia --project=benchmark benchmark/second_order.jl
#
# Every backend goes through DifferentiationInterface with a prepared object, and its result is checked against
# finite differences of an analytic gradient (in BigFloat) before it is timed.

using BenchmarkTools
using Printf
using Random
using LinearAlgebra
using IRDiff: AutoIRDiff, AutoIRDiffForward
import DifferentiationInterface as DI
import Enzyme, ForwardDiff, Mooncake

BLAS.set_num_threads(1)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0
Random.seed!(42)

const ENZ_F = DI.AutoEnzyme(; mode = Enzyme.Forward)
const ENZ_R = DI.AutoEnzyme(; mode = Enzyme.Reverse)
const MOON_F = DI.AutoMooncakeForward(; config = nothing)
const MOON_R = DI.AutoMooncake(; config = nothing)
const BACKENDS = (
    "IRDiff F/R" => DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()),
    "Enzyme F/R" => DI.SecondOrder(ENZ_F, ENZ_R),
    "Mooncake F/R" => DI.SecondOrder(MOON_F, MOON_R),
    "FwdDiff/IRDiff" => DI.SecondOrder(DI.AutoForwardDiff(), AutoIRDiff()),
    "FwdDiff/Mooncake" => DI.SecondOrder(DI.AutoForwardDiff(), MOON_R),
    "FwdDiff/FwdDiff" => DI.SecondOrder(DI.AutoForwardDiff(), DI.AutoForwardDiff())
)

function fmt_time(ns)
    ns < 1e3 ? @sprintf("%.0f ns", ns) :
    ns < 1e6 ? @sprintf("%.2f μs", ns/1e3) :
    @sprintf("%.2f ms", ns/1e6)
end
fmt_mem(m) = m < 1024 ? "$(m)B" : @sprintf("%.0fKB", m/1024)

# f and its gradient, written by hand
rosen_loop(x) = (s = zero(eltype(x));
for i in 1:(length(x) - 1)
    @inbounds s += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
end;
s)
function rosen_grad(x)
    g = zero(x)
    for i in 1:(length(x) - 1)
        r = x[i + 1] - x[i]^2
        g[i] += -400 * r * x[i] - 2 * (1 - x[i])
        g[i + 1] += 200 * r
    end
    return g
end
bc(x) = sum(sin.(x) .* exp.(x) .+ x .^ 2)
bc_grad(x) = (cos.(x) .+ sin.(x)) .* exp.(x) .+ 2 .* x
function mutating(x)
    y = similar(x)
    for i in eachindex(x)
        @inbounds y[i] = x[i]^2
    end
    for i in eachindex(x)
        @inbounds y[i] *= sin(x[i])
    end
    return sum(y)
end
mutating_grad(x) = 2 .* x .* sin.(x) .+ x .^ 2 .* cos.(x)
const A200 = randn(50, 200)
const B200 = Float64.(rand(Bool, 50))
logistic(x) = (z = A200 * x; sum(log.(1 .+ exp.(z)) .- B200 .* z) + dot(x, x) / 2)
logistic_grad(x) = A200' * (1 ./ (1 .+ exp.(-(A200 * x))) .- B200) .+ x

function compare(name, setup, ref)
    @printf("%-26s", name)
    for (bname, backend) in BACKENDS
        cell = try
            t_first = @elapsed (call = Base.invokelatest(setup, backend);
            res = Base.invokelatest(call))
            if res isa Tuple ? all(map((a, b) -> isapprox(a, b; rtol = 1e-6), res, ref)) :
               isapprox(res, ref; rtol = 1e-6)
                b = @benchmark $call()
                @sprintf("%s, %s, %.0fs", fmt_time(median(b).time),
                    fmt_mem(minimum(b).memory), t_first)
            else
                "WRONG"
            end
        catch e
            @warn "$bname failed on \"$name\"" exception=first(sprint(showerror, e), 300)
            "error"
        end
        @printf(" | %25s", cell)
    end
    println()
end

@printf("%-26s", "median, memory, first call")
foreach(b -> @printf(" | %25s", first(b)), BACKENDS)
println()
for (name, f, g, n) in (("loop", rosen_loop, rosen_grad, 1000),
    ("broadcast", bc, bc_grad, 1000),
    ("mutation", mutating, mutating_grad, 1000),
    ("logistic, BLAS", logistic, logistic_grad, 200))
    x, v = rand(n), randn(n)
    h = big"1e-25"
    ref = Float64.((g(big.(x) .+ h .* v) .- g(big.(x) .- h .* v)) ./ 2h)
    compare("$name, hvp, N=$n",
        backend -> begin
            prep = DI.prepare_hvp(f, backend, x, (v,))
            tg = (similar(x),)
            () -> DI.hvp!(f, tg, prep, backend, x, (v,))[1]
        end, ref)
end
for (name, f, g, n) in (("loop", rosen_loop, rosen_grad, 50),
    ("broadcast", bc, bc_grad, 50), ("logistic, BLAS", logistic, logistic_grad, 200))
    x = rand(n)
    h = big"1e-25"
    ref = stack(i -> (e = zeros(BigFloat, n);
        e[i] = h;
        Float64.((g(big.(x) .+ e) .- g(big.(x) .- e)) ./ 2h)), 1:n)
    compare("$name, Hessian, N=$n",
        backend -> begin
            prep = DI.prepare_hessian(f, backend, x)
            H = similar(x, n, n)
            () -> DI.hessian!(f, H, prep, backend, x)
        end, ref)
end

include("loop_losses.jl")
for (name, f, n) in (("stencil", stencil_loss, 1024), ("early exit", early_exit_loss, 128))
    x = randn(Xoshiro(42), n)
    for width in (1, 2, 4)
        dirs = ntuple(i -> cos.(i .* eachindex(x)), width)
        # Compare all lanes to directional differences of the reverse gradient.
        h = 1e-5
        grad(y) = DI.gradient(f, AutoIRDiff(), y)
        ref = stack(v -> (grad(x + h * v) - grad(x - h * v)) / (2h), dirs)
        compare("$name, HVP ×$width, N=$n",
            backend -> begin
                p = DI.prepare_hvp(f, backend, x, dirs)
                out = map(similar, dirs)
                () -> DI.hvp!(f, out, p, backend, x, dirs)
            end, Tuple(eachcol(ref)))
    end
end
