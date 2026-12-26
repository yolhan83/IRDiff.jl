# Nested preparations with active contexts, DI.Cache, and multi-seed pullbacks.
module SecondOrderNestedContextsTests
include("helpers/second_order.jl")

@testset "Nested preparations with active contexts, caches, and batched Hessians" begin
    # 1) Captured ForwardADPrep with DI.Cache in both outer R and outer F
    x_pf = [1.0, 2.0, 3.0]
    v_pf = [1.0, 0.0, 0.0]
    a_pf = [2.0, 3.0]
    ref_pf = [2 * cos(5.0) - 4 * sin(5.0), -4 * sin(5.0)]
    function f_cache_bc(x, buf, α)
        buf .= α[1] .* x .^ 2 .+ α[2]
        return sum(sin.(buf))
    end
    function f_cache_loop(x, buf, α)
        for i in eachindex(x)
            buf[i] = α[1] * x[i]^2 + α[2]
        end
        s = 0.0
        for i in eachindex(buf)
            s += sin(buf[i])
        end
        return s
    end
    for fn in (f_cache_bc, f_cache_loop)
        p_pf = DI.prepare_pushforward(
            fn, F, x_pf, (v_pf,), DI.Cache(zeros(3)), DI.Constant(a_pf))
        loss_pf = α -> only(DI.pushforward(
            fn, p_pf, F, x_pf, (v_pf,), DI.Cache(zeros(3)), DI.Constant(α)))
        for b in (R, AutoIRDiffForward(; chunksize = 1), F)
            @test DI.gradient(loss_pf, b, a_pf)≈ref_pf rtol=1e-12
        end
    end

    # 2) Two-arg batched pushforward with DI.Cache in outer R and F
    function f_ip_cache!(y, x, buf, α)
        buf .= α[1] .* x .^ 2 .+ α[2]
        y .= sin.(buf)
        return nothing
    end
    x4 = [0.1, 0.2, 0.3, 0.4]
    v4 = [1.0, -1.0, 0.5, 0.2]
    a2 = [0.5, -0.3]
    p_pf2 = DI.prepare_pushforward(
        f_ip_cache!, zeros(4), F, x4, (v4, 2 .* v4), DI.Cache(zeros(4)), DI.Constant(a2))
    loss_pf2 = α -> begin
        t1, t2 = DI.pushforward(
            f_ip_cache!, zeros(4), p_pf2, F, x4, (v4, 2 .* v4),
            DI.Cache(zeros(4)), DI.Constant(α))
        sum(t1) + sum(t2)
    end
    ref_pf2 = DI.gradient(
        α -> 3.0 * sum(cos.(α[1] .* x4 .^ 2 .+ α[2]) .* (2.0 .* α[1] .* x4 .* v4)), R, a2)
    for b in (R, F)
        @test DI.gradient(loss_pf2, b, a2)≈ref_pf2 rtol=1e-10
    end

    # 3) Reverse workspaces tied to closure `f`, multi-seed pullback, and 2-arg pullback with overwrite
    u_clos(α) = x -> sum(tanh.(α[1] .* x .+ α[2]))
    p_cl = DI.prepare_gradient(u_clos(a2), R, x4)
    loss_cl = α -> sum(abs2, DI.gradient(u_clos(α), p_cl, R, x4))
    ref_cl = DI.gradient(
        α -> sum(abs2, α[1] .* (1.0 .- tanh.(α[1] .* x4 .+ α[2]) .^ 2)), R, a2)
    for b in (R, F)
        @test DI.gradient(loss_cl, b, a2)≈ref_cl rtol=1e-10
    end

    f_vec(x, α) = tanh.(α[1] .* x .+ α[2])
    dy1, dy2 = [1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.5, -0.5]
    p_mpb = DI.prepare_pullback(f_vec, R, x4, (dy1, dy2), DI.Constant(a2))
    loss_mpb = α -> begin
        t1, t2 = DI.pullback(f_vec, p_mpb, R, x4, (dy1, dy2), DI.Constant(α))
        sum(abs2, t1) + sum(abs2, t2)
    end
    ref_mpb = DI.gradient(
        α -> begin
            d = α[1] .* (1.0 .- tanh.(α[1] .* x4 .+ α[2]) .^ 2)
            sum(abs2, dy1 .* d) + sum(abs2, dy2 .* d)
        end, R, a2)
    for b in (R, F)
        @test DI.gradient(loss_mpb, b, a2)≈ref_mpb rtol=1e-10
    end

    function f_ip_ow!(y, x, α)
        y .= sin.(α[1] .* x .+ α[2])
        y .*= y
        return nothing
    end
    x3 = [0.2, 0.5, -0.3]
    a_ip = [1.3, -0.4]
    dy3 = [1.0, -0.5, 0.8]
    p_pb2 = DI.prepare_pullback(f_ip_ow!, zeros(3), R, x3, (dy3,), DI.Constant(a_ip))
    loss_pb2 = α -> sum(only(DI.pullback(
        f_ip_ow!, zeros(3), p_pb2, R, x3, (dy3,), DI.Constant(α))))
    ref_pb2 = DI.gradient(
        α -> sum(dy3 .* (α[1] .* sin.(2.0 .* (α[1] .* x3 .+ α[2])))), R, a_ip)
    for b in (R, F)
        @test DI.gradient(loss_pb2, b, a_ip)≈ref_pb2 rtol=1e-10
    end
end
end # module
