# julia --threads=1 --project=benchmark benchmark/compare.jl results.csv [operation ...]
# julia --threads=4 --project=benchmark benchmark/compare.jl threads.csv Threads
using BenchmarkTools, LinearAlgebra, IRDiff
import DifferentiationInterface as DI
import Enzyme, ForwardDiff, Mooncake
include("workloads.jl")
const W = Workloads
const IRF, IRR = AutoIRDiffForward(), AutoIRDiff()
const EF, ER = DI.AutoEnzyme(mode = Enzyme.Forward), DI.AutoEnzyme(mode = Enzyme.Reverse)
const MF, MR = DI.AutoMooncakeForward(config = nothing), DI.AutoMooncake(config = nothing)
const FD = DI.AutoForwardDiff()
const REVERSE = ("IRDiff" => IRR, "Enzyme" => ER, "Mooncake" => MR)
const FORWARD = ("IRDiff" => IRF, "Enzyme" => EF, "Mooncake" => MF, "ForwardDiff" => FD)
const SECOND = ("IRDiff" => DI.SecondOrder(IRF, IRR), "Enzyme" => DI.SecondOrder(EF, ER),
    "Mooncake" => DI.SecondOrder(MF, MR), "FD over IRDiff" => DI.SecondOrder(FD, IRR),
    "ForwardDiff" => DI.SecondOrder(FD, FD))
const OPERATIONS = ("Gradient", "VJP", "Batched VJP", "In-place VJP", "JVP",
    "Batched JVP", "In-place JVP", "Jacobian", "HVP", "Hessian", "Derivative")
const SECONDS = parse(Float64, get(ENV, "BENCH_SECONDS", "0.35"))

function prepare(op, f, b, x, v)
    if op == "Derivative"
        pd = DI.prepare_derivative(f, b, x[])
        return () -> DI.derivative(f, pd, b, x[])
    elseif op == "Gradient"
        p = DI.prepare_gradient(f, b, x)
        g = similar(x)
        return () -> DI.gradient!(f, g, p, b, x)
    elseif op in ("VJP", "Batched VJP")
        pr = DI.prepare_pullback(f, b, x, v)
        tx = map(_ -> similar(x), v)
        return () -> DI.pullback!(f, tx, pr, b, x, v)
    elseif op in ("JVP", "Batched JVP")
        pf = DI.prepare_pushforward(f, b, x, v)
        return () -> DI.pushforward(f, pf, b, x, v)
    elseif op == "Jacobian"
        pj = DI.prepare_jacobian(f, b, x)
        J = similar(x, length(x), length(x))
        return () -> DI.jacobian!(f, J, pj, b, x)
    elseif op == "HVP"
        pv = DI.prepare_hvp(f, b, x, v)
        tg = (similar(x),)
        return () -> DI.hvp!(f, tg, pv, b, x, v)[1]
    elseif op == "Hessian"
        ph = DI.prepare_hessian(f, b, x)
        H = similar(x, length(x), length(x))
        return () -> DI.hessian!(f, H, ph, b, x)
    else
        y, t = similar(x), (similar(x),)
        if op == "In-place VJP"
            pb = DI.prepare_pullback(f, y, b, x, v)
            return () -> DI.pullback!(f, y, t, pb, b, x, v)[1]
        end
        pi = DI.prepare_pushforward(f, y, b, x, v)
        return () -> DI.pushforward!(f, y, t, pi, b, x, v)[1]
    end
end

function measure(call)
    trial = @benchmark $call() seconds=SECONDS
    m = median(trial)
    return (
        m.time, minimum(trial).time, m.memory, m.allocs, length(trial), trial.params.evals)
end

matches(a, r, tol) = isapprox(a, r; rtol = tol, atol = tol)
function matches(a::Tuple, r::Tuple, tol)
    length(a) == length(r) &&
        all(matches(x, y, tol) for (x, y) in zip(a, r))
end

function compare(io, op, name, f, x, ref; width = 1)
    backends = op in ("Gradient", "VJP", "Batched VJP", "In-place VJP") ? REVERSE :
               op in ("HVP", "Hessian") ? SECOND : FORWARD
    y = similar(x)
    primal = op == "Derivative" ? () -> f(x[]) :
             op in ("In-place VJP", "In-place JVP") ? () -> f(y, x) : () -> f(x)
    baseline = first(measure(primal))
    m = op in ("VJP", "Batched VJP") ? length(f(x)) : length(x)
    v = ntuple(i -> W.direction(m, i, eltype(x)), width)
    tol = eltype(x) == Float32 ? 3e-4 : 1e-6
    for (backend, b) in backends
        println(stderr, op, " / ", name, " / ", length(x), " / ", backend)
        row = (op, name, length(x), eltype(x), width, backend, baseline)
        status = "ok"
        stats = ("", "", "", "", "", "")
        try
            call = Base.invokelatest(prepare, op, f, b, copy(x), deepcopy(v))
            if all(matches(Base.invokelatest(call), ref, tol) for _ in 1:2)
                stats = measure(call)
            else
                status = "mismatch"
            end
        catch err
            err isa InterruptException && rethrow()
            status = string(nameof(typeof(err)))
            @warn "Benchmark failed" op name backend reason=first(
                sprint(showerror, err), 300)
        end
        println(io, join((row..., stats..., status), ','))
        flush(io)
    end
end

# The loops of `Threads.@threads`: gradients and JVPs, with several Julia threads
function run_threads(io)
    Threads.nthreads() > 1 || error("Start Julia with several threads")
    for op in ("Gradient", "JVP"), (name, f, g, sizes) in W.THREADS, n in sizes
        x = W.input(n)
        compare(io, op, name, f, x, op == "Gradient" ? g(x) : (dot(g(x), W.direction(n)),))
    end
end
function run_group(io, op)
    op == "Threads" && return run_threads(io)
    if op == "Derivative"
        for (name, f, g) in (("Elementary", W.elementary, W.elementary_grad),
            ("Newton sqrt", W.newton, W.newton_grad))
            compare(io, op, name, f, [1.5], g(1.5))
        end
    elseif op in ("Gradient", "JVP", "Batched JVP")
        for (name, f, g, sizes) in W.LOSSES
            for n in sizes, T in (Float64, Float32)
                T == Float32 && !(n == 1024 && f in (W.loop, W.fused, W.scratch)) &&
                    continue
                op == "Batched JVP" &&
                    !(n == 1024 && T == Float64 && f in (W.loop, W.fused)) && continue
                x = W.input(n, T)
                for k in (op == "Batched JVP" ? (2, 4, 8, 16) : (1,))
                    ref = op == "Gradient" ? g(x) :
                          ntuple(i -> dot(g(x), W.direction(n, i, T)), k)
                    compare(io, op, name, f, x, ref; width = k)
                end
            end
        end
    elseif op in ("VJP", "Batched VJP")
        for (name, f, vjp, sizes) in W.MAPS, n in sizes, T in (Float64, Float32)
            f === W.layer && (op == "Batched VJP" || T == Float32) && continue
            T == Float32 && n != 1024 && continue
            op == "Batched VJP" && !(n == 1024 && T == Float64) && continue
            x = W.input(n, T)
            m = length(f(x))
            for k in (op == "Batched VJP" ? (2, 4, 8, 16) : (1,))
                compare(io, op, name, f, x,
                    ntuple(i -> vjp(x, W.direction(m, i, T)), k); width = k)
            end
        end
    elseif op in ("In-place VJP", "In-place JVP")
        for n in (32, 1024, 16384)
            x = W.input(n)
            compare(io, op, "In-place map", W.inplace!, x,
                (cos.(x) .* x .+ sin.(x)) .* W.direction(n))
        end
    elseif op == "Jacobian"
        for (name, f, j) in (("Diffusion", W.diffusion, W.diffusion_jac),
                ("Softmax", W.softmax, W.softmax_jac)), n in (8, 32, 128)
            x = W.input(n)
            compare(io, op, name, f, x, j(x))
        end
    else
        for (name, f, g, _) in W.LOSSES
            f in (W.solve, W.huber, W.gram, W.strided) && continue
            sizes = f in (W.logistic, W.network) ? (64,) :
                    op == "HVP" ? (128, 1024) : (8, 32)
            for n in sizes
                x = W.input(n)
                # Centered differences of the analytic gradient, evaluated outside timing.
                hv(v) = (g(x .+ 1e-5 .* v) .- g(x .- 1e-5 .* v)) ./ 2e-5
                ref = op == "HVP" ? hv(W.direction(n)) :
                      stack(hv, eachcol(Matrix{Float64}(I, n, n)))
                compare(io, op, name, f, x, ref)
            end
        end
    end
end

function main(args)
    BLAS.set_num_threads(1)
    isempty(args) && error("Pass an output CSV path and optionally operation names")
    groups = isempty(args[2:end]) ? OPERATIONS : args[2:end]
    all(in((OPERATIONS..., "Threads")), groups) ||
        error("Expected one of $OPERATIONS, or Threads")
    @show VERSION Sys.ARCH Sys.CPU_NAME Threads.nthreads() BLAS.get_config() SECONDS
    for m in (IRDiff, DI, Enzyme, Mooncake, ForwardDiff, BenchmarkTools)
        println(m, " ", pkgversion(m))
    end
    open(first(args), "w") do io
        println(io,
            "operation,workload,n,precision,directions,backend,primal_ns,median_ns,min_ns,bytes,allocations,samples,evals,status")
        for op in groups
            run_group(io, op)
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
