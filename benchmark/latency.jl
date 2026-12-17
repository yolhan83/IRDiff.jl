# Run each measurement in a fresh process, with packages already precompiled.
# julia --project=benchmark benchmark/latency.jl irdiff reverse
# julia --project=benchmark benchmark/latency.jl irdiff forward mooncake enzyme irdiff
# julia --project=benchmark benchmark/latency.jl irdiff reverse irdiff mooncake enzyme
# Arguments after the mode specify the full import order, including the target.
using Random
import DifferentiationInterface as DI

function load_backend(name)
    if name == "irdiff"
        @eval import IRDiff
    elseif name == "mooncake"
        @eval import Mooncake
    elseif name == "enzyme"
        @eval import Enzyme
    else
        error("Unknown backend $name (expected irdiff, mooncake or enzyme)")
    end
end

target, mode, order... = ARGS
mode in ("reverse", "forward") || error("Expected reverse or forward")
isempty(order) && push!(order, target)
target in order || error("Include $target in the import order")
for name in order
    load_backend(name)
end
rev = mode == "reverse"
backend = if target == "irdiff"
    rev ? IRDiff.AutoIRDiff() : IRDiff.AutoIRDiffForward()
elseif target == "mooncake"
    rev ? DI.AutoMooncake() : DI.AutoMooncakeForward()
else
    DI.AutoEnzyme(mode = rev ? Enzyme.Reverse : Enzyme.Forward)
end

Random.seed!(0)
const W1 = randn(20, 100) ./ 10
const W2 = randn(5, 20) ./ 5
broadcast_loss(x) = sum(abs2, sin.(x) .* x)
function loop_loss(x)
    s = zero(eltype(x))
    for i in 2:length(x)
        s += x[i] * x[i - 1] + cos(x[i])
    end
    return s
end
network_loss(x) = sum(abs2, W2 * tanh.(W1 * x))

x = randn(100)
println("Julia $VERSION, $target $mode, import order $order")
for f in (broadcast_loss, loop_loss, network_loss)
    # The first function measures cold latency. The others use a warm backend.
    t = @timed DI.prepare_gradient(f, backend, x)
    prep = t.value
    g = @timed DI.gradient(f, prep, backend, x)
    @assert all(isfinite, g.value)
    println(f, " prepare_ms=", 1000 * t.time, " first_gradient_ms=", 1000 * g.time,
        " recompile_ms=", 1000 * (t.recompile_time + g.recompile_time))
end
