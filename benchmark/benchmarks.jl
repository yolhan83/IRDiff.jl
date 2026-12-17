using BenchmarkTools
using Printf
using Random
using LinearAlgebra
using IRDiff
import DifferentiationInterface as DI
import Enzyme
import Mooncake
using FiniteDifferences
using GPUArrays
using JLArrays

GPUArrays.allowscalar(false)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0
Random.seed!(42)

function fmt_time(ns::Float64)
    if ns < 1e3
        return @sprintf("%.1f ns", ns)
    elseif ns < 1e6
        return @sprintf("%.2f μs", ns/1e3)
    elseif ns < 1e9
        return @sprintf("%.2f ms", ns/1e6)
    else
        return @sprintf("%.2f s", ns/1e9)
    end
end

function fmt_cell(t_ns::Union{Nothing,Float64}, t_primal::Float64, mem::Int)
    t_ns === nothing && return @sprintf("%22s", "N/A / err")
    return @sprintf("%9s (%5.2fx, %s)", fmt_time(t_ns),
        t_ns/t_primal,
        mem == 0 ? "0B" : mem < 1024 ? "$(mem)B" : @sprintf("%.0fKB", mem/1024))
end

function _bench_di_grad_vec(f, backend, x, g_ref, contexts...)
    try
        g = similar(x)
        t_prep = @elapsed prep = DI.prepare_gradient(f, backend, x, contexts...)
        DI.value_and_gradient!(f, g, prep, backend, x, contexts...)
        @assert g≈g_ref "Gradient mismatch for $(typeof(backend))"
        b = @benchmark DI.value_and_gradient!($f, $g, $prep, $backend, $x, $(contexts)...)
        return (median(b).time, minimum(b).memory, t_prep)
    catch e
        @warn "Benchmark failed for $(typeof(backend))" exception=e
        return (nothing, 0, NaN)
    end
end

function _bench_di_grad_scalar(f, backend, x_ref, g_ref)
    try
        t_prep = @elapsed prep = DI.prepare_gradient(f, backend, x_ref[])
        _, g = DI.value_and_gradient(f, prep, backend, x_ref[])
        @assert g≈g_ref "Scalar gradient mismatch for $(typeof(backend))"
        b = @benchmark DI.value_and_gradient($f, $prep, $backend, $x_ref[])
        return (median(b).time, minimum(b).memory, t_prep)
    catch e
        @warn "Scalar benchmark failed for $(typeof(backend))" exception=e
        return (nothing, 0, NaN)
    end
end

function _bench_di_pb2!(f!, y, backend, x, dy, dx_ref)
    try
        dx = similar(x)
        t_prep = @elapsed prep = DI.prepare_pullback(f!, y, backend, x, (dy,))
        DI.value_and_pullback!(f!, y, (dx,), prep, backend, x, (dy,))
        @assert dx≈dx_ref "Pullback mismatch for $(typeof(backend))"
        b = @benchmark DI.value_and_pullback!($f!, $y, ($dx,), $prep, $backend, $x, ($dy,))
        return (median(b).time, minimum(b).memory, t_prep)
    catch e
        @warn "2-arg pullback benchmark failed for $(typeof(backend))" exception=e
        return (nothing, 0, NaN)
    end
end

function run_benchmarks()
    b_ir = AutoIRDiff()
    b_enz = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    b_mc = DI.AutoMooncake(; config = nothing)

    println("="^122)
    println("IRDiff.jl vs Enzyme.jl vs Mooncake.jl — Julia $(VERSION) ($(Sys.ARCH))")
    println("All backends benchmarked via DifferentiationInterface.jl with prepared objects & preallocated buffers")
    println("="^122)
    println()
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "Benchmark", "Primal", "IRDiff.jl", "Enzyme.jl (Rev)", "Mooncake.jl")
    println("-"^122)

    # 1. Scalar transcendental expression (Ref prevents LLVM constant-folding)
    f_scalar(x::Float64) = sin(x) * x + exp(x)
    x_s_ref = Ref(1.5)
    g_s_ref = cos(1.5) * 1.5 + sin(1.5) + exp(1.5)
    t_sp = median(@benchmark $f_scalar($x_s_ref[])).time
    ir_s = _bench_di_grad_scalar(f_scalar, b_ir, x_s_ref, g_s_ref)
    ez_s = _bench_di_grad_scalar(f_scalar, b_enz, x_s_ref, g_s_ref)
    mc_s = _bench_di_grad_scalar(f_scalar, b_mc, x_s_ref, g_s_ref)
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "Scalar: sin(x)*x + exp(x)", fmt_time(t_sp),
        fmt_cell(ir_s[1], t_sp, ir_s[2]),
        fmt_cell(ez_s[1], t_sp, ez_s[2]),
        fmt_cell(mc_s[1], t_sp, mc_s[2]))

    # 2. ForOp vector loops (N = 1_000 and N = 10_000)
    function f_for(x::Vector{Float64})
        s = 0.0
        for i in 1:length(x)
            s += x[i] * x[i] + sin(x[i])
        end
        return s
    end
    prep_times = Dict{String,Float64}()
    for N in (1_000, 10_000)
        x = randn(N)
        g_ref = 2.0 .* x .+ cos.(x)
        t_p = median(@benchmark $f_for($x)).time
        ir_r = _bench_di_grad_vec(f_for, b_ir, x, g_ref)
        ez_r = _bench_di_grad_vec(f_for, b_enz, x, g_ref)
        mc_r = _bench_di_grad_vec(f_for, b_mc, x, g_ref)
        if N == 1_000
            prep_times["IRDiff"] = ir_r[3]
            prep_times["Enzyme"] = ez_r[3]
            prep_times["Mooncake"] = mc_r[3]
        end
        @printf("%-30s | %10s | %25s | %25s | %25s\n",
            "ForOp loop (N=$N)", fmt_time(t_p),
            fmt_cell(ir_r[1], t_p, ir_r[2]),
            fmt_cell(ez_r[1], t_p, ez_r[2]),
            fmt_cell(mc_r[1], t_p, mc_r[2]))
    end

    # 3. In-place 2-arg f!(y, x) pullback! (N = 1_000)
    function f_ip!(y::Vector{Float64}, x::Vector{Float64})
        for i in 1:length(x)
            y[i] = sin(x[i]) + 2.0 * x[i]
        end
        return nothing
    end
    x_ip = randn(1_000)
    y_ip = similar(x_ip)
    dy_ip = randn(1_000)
    dx_ip_ref = dy_ip .* (cos.(x_ip) .+ 2.0)
    t_ipp = median(@benchmark $f_ip!($y_ip, $x_ip)).time
    ir_ip = _bench_di_pb2!(f_ip!, similar(x_ip), b_ir, x_ip, dy_ip, dx_ip_ref)
    ez_ip = _bench_di_pb2!(f_ip!, similar(x_ip), b_enz, x_ip, dy_ip, dx_ip_ref)
    mc_ip = _bench_di_pb2!(f_ip!, similar(x_ip), b_mc, x_ip, dy_ip, dx_ip_ref)
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "In-place f!(y,x) pb! (N=1000)", fmt_time(t_ipp),
        fmt_cell(ir_ip[1], t_ipp, ir_ip[2]),
        fmt_cell(ez_ip[1], t_ipp, ez_ip[2]),
        fmt_cell(mc_ip[1], t_ipp, mc_ip[2]))

    # 4. CPU Fused Broadcast (N = 10_000)
    f_bcast(x::Vector{Float64}) = sum(sin.(x) .+ 2.0 .* x .* x)
    xb = randn(10_000)
    gb_ref = cos.(xb) .+ 4.0 .* xb
    t_bp = median(@benchmark $f_bcast($xb)).time
    ir_b = _bench_di_grad_vec(f_bcast, b_ir, xb, gb_ref)
    ez_b = _bench_di_grad_vec(f_bcast, b_enz, xb, gb_ref)
    mc_b = _bench_di_grad_vec(f_bcast, b_mc, xb, gb_ref)
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "CPU fused broadcast (N=10000)", fmt_time(t_bp),
        fmt_cell(ir_b[1], t_bp, ir_b[2]),
        fmt_cell(ez_b[1], t_bp, ez_b[2]),
        fmt_cell(mc_b[1], t_bp, mc_b[2]))

    # 5. LinearAlgebra 128x128: dot(A * x, x) + norm(x) (pass A as DI.Constant so all backends handle it cleanly)
    A = randn(128, 128)
    v = randn(128)
    f_la(x::Vector{Float64}, M::Matrix{Float64}) = dot(M * x, x) + norm(x)
    gla_ref = (A + A') * v .+ v ./ norm(v)
    t_lap = median(@benchmark $f_la($v, $A)).time
    ir_la = _bench_di_grad_vec(f_la, b_ir, v, gla_ref, DI.Constant(A))
    ez_la = _bench_di_grad_vec(f_la, b_enz, v, gla_ref, DI.Constant(A))
    mc_la = _bench_di_grad_vec(f_la, b_mc, v, gla_ref, DI.Constant(A))
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "LinearAlgebra 128x128", fmt_time(t_lap),
        fmt_cell(ir_la[1], t_lap, ir_la[2]),
        fmt_cell(ez_la[1], t_lap, ez_la[2]),
        fmt_cell(mc_la[1], t_lap, mc_la[2]))

    # 6. ForOp 500-step time loop
    function f_time(x::Float64)
        s = x
        for i in 1:500
            s = 0.7 * sin(s) + 0.5 * s
        end
        return s
    end
    t0_ref = Ref(0.7)
    g_time_ref = value_and_gradient(f_time, 0.7)[2]
    t_tmp = median(@benchmark $f_time($t0_ref[])).time
    ir_tm = _bench_di_grad_scalar(f_time, b_ir, t0_ref, g_time_ref)
    ez_tm = _bench_di_grad_scalar(f_time, b_enz, t0_ref, g_time_ref)
    mc_tm = _bench_di_grad_scalar(f_time, b_mc, t0_ref, g_time_ref)
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "ForOp 500-step loop", fmt_time(t_tmp),
        fmt_cell(ir_tm[1], t_tmp, ir_tm[2]),
        fmt_cell(ez_tm[1], t_tmp, ez_tm[2]),
        fmt_cell(mc_tm[1], t_tmp, mc_tm[2]))

    # 7. GPU JLArray Fused Broadcast (N = 4096, Float32, allowscalar=false)
    f_gpu(x) = sum(sin.(x) .+ 2.0f0 .* x .* x)
    xg = jl(randn(Float32, 4_096))
    gg_ref = jl(cos.(Array(xg)) .+ 4.0f0 .* Array(xg))
    t_gp = median(@benchmark $f_gpu($xg)).time
    ir_g = _bench_di_grad_vec(f_gpu, b_ir, xg, gg_ref)
    ez_g = _bench_di_grad_vec(f_gpu, b_enz, xg, gg_ref)
    mc_g = _bench_di_grad_vec(f_gpu, b_mc, xg, gg_ref)
    @printf("%-30s | %10s | %25s | %25s | %25s\n",
        "GPU JLArray bcast (4096, F32)", fmt_time(t_gp),
        fmt_cell(ir_g[1], t_gp, ir_g[2]),
        fmt_cell(ez_g[1], t_gp, ez_g[2]),
        fmt_cell(mc_g[1], t_gp, mc_g[2]))

    # 8. Revolve Checkpointing vs Store-All tape memory (500-step ForOp)
    p_std = prepare_gradient(f_time, 0.7; backend = AutoIRDiff())
    p_rev = prepare_gradient(f_time, 0.7; backend = AutoIRDiff(checkpointing = Revolve(16)))
    value_and_gradient(p_std, f_time, 0.7)
    value_and_gradient(p_rev, f_time, 0.7)
    b_tm_rev = @benchmark value_and_gradient($p_rev, $f_time, $t0_ref[])
    std_tape_bytes = sum(s -> sizeof(s.data), p_std.tape.stacks)
    rev_tape_bytes = sum(s -> sizeof(s.data), p_rev.tape.stacks)

    # 9. Reference vs FiniteDifferences on ForOp N=100
    x100 = randn(100)
    g100 = similar(x100)
    p100 = prepare_gradient(f_for, x100)
    value_and_gradient!(p100, g100, f_for, x100)
    fdm = central_fdm(5, 1)
    t_100_ad = median(@benchmark value_and_gradient!($p100, $g100, $f_for, $x100)).time
    t_100_fd = median(@benchmark grad($fdm, $f_for, $x100)).time

    println("-"^122)
    @printf("ForOp 500 steps (Revolve(16)): %s (%.2fx primal) | Tape: store-all = %d B vs Revolve(16) = %d B (%.1fx smaller)\n",
        fmt_time(median(b_tm_rev).time), median(b_tm_rev).time/t_tmp,
        std_tape_bytes, rev_tape_bytes, std_tape_bytes/max(1, rev_tape_bytes))
    @printf("First-call prepare_gradient (ForOp N=1000): IRDiff = %.2fs | Enzyme = %.2fs | Mooncake = %.2fs\n",
        prep_times["IRDiff"], prep_times["Enzyme"], prep_times["Mooncake"])
    @printf("Speedup vs FiniteDifferences (N=100 ForOp): IRDiff = %s vs FD = %s (%.1fx faster)\n",
        fmt_time(t_100_ad), fmt_time(t_100_fd), t_100_fd/t_100_ad)
    println("="^122)
end

run_benchmarks()
