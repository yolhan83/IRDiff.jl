# Unit tests for `static_prep` (trim-compatible preparations without invoking `juliac`).
# For building and running real `juliac --trim=safe` executables, see `test/juliac.jl`.
module StaticPrepTests

using Test
using LinearAlgebra
using IRDiff
using FiniteDifferences
import DifferentiationInterface as DI
import ForwardDiff

@noinline _sp_helper(a::Float64, b::Float64) = a * exp(b) + b

const _SP_PROGRAMS = [
    ("scalar", x -> sin(x[1]) * x[2]),
    ("matvec", x -> (A = [1.0 2.0; 3.0 4.0]; sum(abs2, A * x))),
    ("while", function (x)
        s = x[1]
        while s < 10.0
            s = s * x[2] + 1.0
        end
        return s
    end),
    ("alloc", function (x)
        y = similar(x)
        for i in eachindex(x)
            y[i] = x[i]^2
        end
        return sum(y)
    end),
    ("call", x -> _sp_helper(x[1], x[2]) * _sp_helper(x[2], x[1])),
    ("broadcast", x -> sum(sin.(x) .* x .+ 1.0)),
    ("det", x -> det([x[1] 1.0; 2.0 x[2]])),
    ("dict", x -> (d = Dict(1 => x[1]); d[2] = x[2]^2; d[1] * d[2]))
]

function _sp_inplace!(y::Vector{Float64}, x::Vector{Float64})
    for i in eachindex(y, x)
        y[i] = sin(x[i]) + 2.0 * x[i]
    end
    return nothing
end

function _sp_revolve(x::Float64)
    s = x
    for _ in 1:12
        s = 0.8 * sin(s) + 0.6 * s
    end
    return s
end

_sp_rec(x::Float64, n::Int) = n <= 0 ? x : sin(_sp_rec(x, n - 1))

const _SP_DYN_REF = Ref{Any}(sin)
_sp_dyn(x::Float64) = _SP_DYN_REF[](x)

_sp_call_oc(x::Float64, g) = g(x)

@testset "static_prep (reverse & forward)" begin
    x1 = [1.0, 2.0]
    x2 = [0.7, -1.3]
    dx1 = [1.0, 0.0]
    dx2 = [0.0, 1.0]

    @testset "Reverse & forward parity + reuse ($name)" for (name, f) in _SP_PROGRAMS
        p_rev = prepare_gradient(f, x1)
        sp_rev = static_prep(p_rev)
        @test sp_rev.plan isa StaticADPlan
        @test static_prep(sp_rev) === sp_rev

        # Run at two different points to check tape & shadow reset
        for x in (x1, x2)
            y_ref, g_ref = value_and_gradient(p_rev, f, x)
            y_sp, g_sp = @inferred value_and_gradient(sp_rev, f, x)
            g_fd = grad(central_fdm(5, 1), f, x)[1]
            @test y_sp ≈ y_ref
            @test g_sp ≈ g_ref
            @test g_sp≈g_fd rtol=1e-6

            g_buf = similar(x)
            y_ip, g_ip = @inferred value_and_gradient!(sp_rev, g_buf, f, x)
            @test y_ip ≈ y_ref
            @test g_ip === g_buf
            @test g_ip ≈ g_ref
        end

        p_fwd = prepare_pushforward(f, x1)
        sp_fwd = static_prep(p_fwd)
        @test sp_fwd.plan isa StaticForwardADPlan
        @test static_prep(sp_fwd) === sp_fwd

        for (x, dx) in ((x1, dx1), (x2, dx2))
            y_ref, dy_ref = value_and_pushforward(p_fwd, f, x, dx)
            y_sp, dy_sp = @inferred value_and_pushforward(sp_fwd, f, x, dx)
            g_fd = grad(central_fdm(5, 1), f, x)[1]
            @test y_sp ≈ y_ref
            @test dy_sp ≈ dy_ref
            @test dy_sp≈dot(g_fd, dx) rtol=1e-6
        end
    end

    @testset "In-place pullback & pushforward + contexts + Revolve" begin
        y = zeros(3)
        x = [0.5, 1.2, -0.8]
        dy = [1.0, -2.0, 0.5]
        dx = [0.3, -0.7, 1.1]

        sp_pb = static_prep(IRDiff.prepare_pullback_inplace(_sp_inplace!, y, x))
        @inferred value_and_pullback(sp_pb, _sp_inplace!, copy(y), x, ones(length(y)))
        @test sp_pb.plan isa StaticADPlan
        @inferred IRDiff.execute_inplace_ad!(sp_pb, dy, _sp_inplace!, copy(y), x)
        y_out, g_out = value_and_pullback(sp_pb, _sp_inplace!, copy(y), x, dy)
        @test y_out ≈ sin.(x) .+ 2.0 .* x
        @test g_out ≈ dy .* (cos.(x) .+ 2.0)

        sp_pf = static_prep(prepare_pushforward_inplace(_sp_inplace!, y, x))
        @test sp_pf.plan isa StaticForwardADPlan
        dy_out = similar(y)
        y_f, dy_f = @inferred value_and_pushforward!(
            sp_pf, dy_out, _sp_inplace!, copy(y), x, dx)
        @test y_f ≈ sin.(x) .+ 2.0 .* x
        @test dy_f ≈ dx .* (cos.(x) .+ 2.0)

        # Constant context
        f_ctx(v, c) = sum(abs2, v) + c * sum(v)
        sp_ctx_r = static_prep(prepare_gradient(f_ctx, x, Const(3.0)))
        yr, gr = @inferred value_and_gradient(sp_ctx_r, f_ctx, x, 3.0)
        @test yr ≈ f_ctx(x, 3.0) && gr ≈ 2.0 .* x .+ 3.0

        sp_ctx_f = static_prep(prepare_pushforward(f_ctx, x, Const(3.0)))
        yf, df = @inferred value_and_pushforward(sp_ctx_f, f_ctx, x, dx, 3.0)
        @test yf ≈ f_ctx(x, 3.0) && df ≈ dot(2.0 .* x .+ 3.0, dx)

        # Revolve checkpointing
        sp_ck = static_prep(prepare_gradient(
            _sp_revolve, 0.7; backend = AutoIRDiff(; checkpointing = Revolve(3))))
        y_ck, g_ck = @inferred value_and_gradient(sp_ck, _sp_revolve, 0.7)
        y_ref, g_ref = value_and_gradient(_sp_revolve, 0.7)
        @test y_ck ≈ y_ref
        @test g_ck≈g_ref rtol=1e-12
    end

    @testset "Zero allocations on static hot paths" begin
        f_s(x::Float64) = sin(x) * x + exp(x)
        sp_r = static_prep(prepare_gradient(f_s, 1.5))
        sp_f = static_prep(prepare_pushforward(f_s, 1.5))
        _alloc_r(p, f::F, x::Float64) where {F} = (
        value_and_gradient(p, f, x); @allocated value_and_gradient(p, f, x))
        _alloc_f(p, f::F, x::Float64, dx::Float64) where {F} = (
        value_and_pushforward(p, f, x, dx); @allocated value_and_pushforward(p, f, x, dx))
        @test _alloc_r(sp_r, f_s, 1.5) == 0
        @test _alloc_f(sp_f, f_s, 1.5, 1.0) == 0
    end

    @testset "Build-time rejection of dynamic & recursive closures" begin
        # Recursive forward-mode closure (`_RecursiveClosure`)
        p_rec = prepare_pushforward(_sp_rec, 0.5, Const(3))
        err_rec = try
            static_prep(p_rec)
            nothing
        catch e
            e
        end
        @test err_rec isa ArgumentError
        @test occursin("_RecursiveClosure", sprint(showerror, err_rec))

        # Dynamic dispatch (`forward_call`)
        p_dyn = prepare_pushforward(_sp_dyn, 0.5)
        err_dyn = try
            static_prep(p_dyn)
            nothing
        catch e
            e
        end
        @test err_dyn isa ArgumentError
        @test occursin("forward_call", sprint(showerror, err_dyn))

        # Opaque closure (`_call_opaque`)
        oc = Base.Experimental.@opaque (t::Float64) -> sin(t) * t
        p_oc = prepare_pushforward(_sp_call_oc, 0.5, Const(oc))
        err_oc = try
            static_prep(p_oc)
            nothing
        catch e
            e
        end
        @test err_oc isa ArgumentError
        @test occursin("_call_opaque", sprint(showerror, err_oc))
    end

    @testset "Second order ($name)" for (name, f) in _SP_PROGRAMS
        grad(x, P) = value_and_gradient(P, f, x)[2]
        x = [0.7, 1.3]
        P = static_prep(prepare_gradient(f, x))
        H = jacobian(central_fdm(5, 1), x -> grad(x, P), x)[1]
        if name == "dict"
            # The derivative of the code of `Dict` goes through calls chosen at run time
            @test_throws ArgumentError static_prep(prepare_pushforward(grad, x, P))
            continue
        end
        Q = static_prep(prepare_pushforward(grad, x, P))
        @test Q.plan isa StaticForwardADPlan
        @test (@inferred value_and_pushforward(Q, grad, x, [1.0, -0.5], P))[2]≈
        H * [1.0, -0.5] rtol=1e-6
        Q2 = static_prep(prepare_pushforward(grad, x, P; width = 2))
        @test hcat((@inferred value_and_pushforward_batch(
            Q2, grad, x, ([1.0, 0.0], [0.0, 1.0]), P))[2]...)≈H rtol=1e-6
        # The inner preparation must be static first
        @test_throws "_call_opaque" static_prep(prepare_pushforward(
            grad, x, prepare_gradient(f, x)))
        # A preparation captured by the function is constant memory
        h = x -> value_and_gradient(P, f, x)[2]
        @test_throws "declared constant" value_and_pushforward(
            prepare_pushforward(h, x), h, x, [1.0, 0.0])
    end

    @testset "DifferentiationInterface" begin
        f(x) = sum(sin.(x) .* x) + x[1] * x[2]
        g(x) = [x[1]^2 * x[2], sin(x[2])]
        x, dx = [0.5, 2.0], [1.0, -1.0]
        for b in (AutoIRDiff(), AutoIRDiffForward())
            @test DI.gradient(f, static_prep(DI.prepare_gradient(f, b, x)), b, x) ≈
                  ForwardDiff.gradient(f, x)
            @test DI.jacobian(g, static_prep(DI.prepare_jacobian(g, b, x)), b, x) ≈
                  ForwardDiff.jacobian(g, x)
        end
        b = AutoIRDiff()
        H = ForwardDiff.hessian(f, x)
        @test DI.hvp(f, static_prep(DI.prepare_hvp, f, b, x, (dx,)), b, x, (dx,))[1] ≈
              H * dx
        @test DI.hessian(f, static_prep(DI.prepare_hessian, f, b, x), b, x) ≈ H
        @test_throws "_call_opaque" static_prep(DI.prepare_hvp(f, b, x, (dx,)))
        @test_throws "forward_call" static_prep(
            DI.prepare_second_derivative, x -> sin(x)^2, b, 0.3)
    end
end

end # module StaticPrepTests
