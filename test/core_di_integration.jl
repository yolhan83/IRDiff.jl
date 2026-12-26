# DifferentiationInterface extension, official DIT first-order scenarios, and hot-path @inferred / 0-alloc checks.
@testset "Module 8: DifferentiationInterface Extension & Official DIT" begin
    backend = AutoIRDiff()
    @test ADTypes.mode(backend) == ADTypes.ReverseMode()
    @test DI.check_available(backend)
    @test DI.inplace_support(backend) == DI.InPlaceSupported()
    @test DI.pullback_performance(backend) == DI.PullbackFast()

    # Constant & Cache contexts
    x = [1.0, 2.0, 3.0]
    f_ctx_const(v, c) = sum(v .* v) + c * sum(v)
    p_c = DI.prepare_gradient(f_ctx_const, backend, x, DI.Constant(4.0))
    yc, gc = @inferred DI.value_and_gradient(
        f_ctx_const, p_c, backend, x, DI.Constant(4.0))
    @test yc ≈ 38.0 && gc ≈ [6.0, 8.0, 10.0]

    function f_ctx_cache(v, buf)
        for i in eachindex(v)
            buf[i] = sin(v[i]) + v[i] * v[i]
        end
        return sum(buf)
    end
    buf = similar(x)
    p_ca = DI.prepare_gradient(f_ctx_cache, backend, x, DI.Cache(buf))
    yca, gca = @inferred DI.value_and_gradient(
        f_ctx_cache, p_ca, backend, x, DI.Cache(buf))
    @test gca ≈ cos.(x) .+ 2.0 .* x

    # Multi-tangent pullback (1-arg & 2-arg) + derived DI.jacobian & DI.derivative
    f_vec(v) = sin.(v) .+ 2.0 .* v
    ty = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    ym, tx = DI.value_and_pullback(f_vec, backend, x, ty)
    @test ym ≈ f_vec(x)
    @test tx[1] ≈ [cos(1.0) + 2.0, 0.0, 0.0]
    @test tx[2] ≈ [0.0, cos(2.0) + 2.0, 0.0]
    @test tx[3] ≈ [0.0, 0.0, cos(3.0) + 2.0]

    J = DI.jacobian(f_vec, backend, x)
    @test J ≈ Diagonal(cos.(x) .+ 2.0)

    f_d(t) = sin(t) * exp(0.5 * t)
    @test DI.derivative(f_d, backend, 1.1) ≈
          cos(1.1) * exp(0.55) + 0.5 * sin(1.1) * exp(0.55)

    # Two-arg f!(y, x) multi-tangent pullback!
    function f_twoarg!(y, v)
        for i in eachindex(v)
            y[i] = cos(v[i]) + 3.0 * v[i]
        end
        return nothing
    end
    y2 = similar(x)
    tx2 = (similar(x), similar(x))
    ty2 = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    p2 = DI.prepare_pullback(f_twoarg!, y2, backend, x, ty2)
    DI.value_and_pullback!(f_twoarg!, y2, tx2, p2, backend, x, ty2)
    @test y2 ≈ cos.(x) .+ 3.0 .* x
    @test tx2[1] ≈ [-sin(1.0) + 3.0, 0.0, 0.0]
    @test tx2[2] ≈ [0.0, -sin(2.0) + 3.0, 0.0]

    # Second order is tested in `second_order.jl`
    DIT.test_differentiation(
        backend, DIT.default_scenarios(); excluded = DIT.SECOND_ORDER, logging = false)
    # `getindex.(Ref(x), 1:n)` over a GPU array has no derivative in reverse mode: it throws
    reads_by_index(s) = s.f in (DIT.mat_to_vec!, DIT.mat_to_mat!)
    gpu = DIT.gpu_scenarios()
    # Julia 1.14: `stack`, with which DifferentiationInterface builds a Jacobian, reads a `JLArray` by index
    gpu_excluded = VERSION >= v"1.14-" ? [DIT.SECOND_ORDER; :jacobian] :
                   DIT.SECOND_ORDER
    DIT.test_differentiation(backend, filter(!reads_by_index, gpu);
        excluded = gpu_excluded, logging = false)
    by_index(x) = sum(sin.(getindex.(Ref(x), 1:length(x))))
    @test_throws "calar indexing" DI.gradient(by_index, backend, jl([1.0, 2.0]))
end

@testset "Strict Type Stability (@inferred) & Zero Hot-Path Allocations (@allocated == 0)" begin
    # 1. Scalar hot path
    f_s(x::Float64) = sin(x) * x + exp(x)
    ps = prepare_gradient(f_s, 1.5)
    function _alloc_scalar(p, f::F, x::Float64) where {F}
        value_and_gradient(p, f, x)
        return @allocated value_and_gradient(p, f, x)
    end
    @inferred value_and_gradient(ps, f_s, 1.5)
    @test _alloc_scalar(ps, f_s, 1.5) == 0

    # 2. IfOp hot path
    f_if(x::Float64) = x > 0.0 ? sin(x) * x : cos(x) + x * x
    pif = prepare_gradient(f_if, 1.5)
    @inferred value_and_gradient(pif, f_if, 1.5)
    @test _alloc_scalar(pif, f_if, 1.5) == 0
    @test _alloc_scalar(pif, f_if, -1.5) == 0

    # 3. ForOp vector loop hot path (IRDiff + DI)
    function f_v(x::Vector{Float64})
        s = 0.0
        for i in 1:length(x)
            s += x[i] * x[i] + sin(x[i])
        end
        return s
    end
    xv = randn(128)
    gv = similar(xv)
    pv = prepare_gradient(f_v, xv)
    function _alloc_vec(p, g, f::F, x) where {F}
        value_and_gradient!(p, g, f, x)
        return @allocated value_and_gradient!(p, g, f, x)
    end
    @inferred value_and_gradient!(pv, gv, f_v, xv)
    @test _alloc_vec(pv, gv, f_v, xv) == 0

    backend = AutoIRDiff()
    di_p = DI.prepare_gradient(f_v, backend, xv)
    function _alloc_di(f::F, g, p, b, x) where {F}
        DI.value_and_gradient!(f, g, p, b, x)
        return @allocated DI.value_and_gradient!(f, g, p, b, x)
    end
    @inferred DI.value_and_gradient!(f_v, gv, di_p, backend, xv)
    @test _alloc_di(f_v, gv, di_p, backend, xv) == 0

    # 4. In-place f!(y, x) pullback! hot path (0 alloc!)
    function f_ip!(y::Vector{Float64}, x::Vector{Float64})
        for i in 1:length(x)
            y[i] = sin(x[i]) + 2.0 * x[i]
        end
        return nothing
    end
    yv = similar(xv)
    dyv = randn(128)
    dxv = similar(xv)
    di_p2 = DI.prepare_pullback(f_ip!, yv, backend, xv, (dyv,))
    function _alloc_di_pb2(f!::F, y, tx, p, b, x, ty) where {F}
        DI.value_and_pullback!(f!, y, tx, p, b, x, ty)
        return @allocated DI.value_and_pullback!(f!, y, tx, p, b, x, ty)
    end
    @inferred DI.value_and_pullback!(f_ip!, yv, (dxv,), di_p2, backend, xv, (dyv,))
    @test _alloc_di_pb2(f_ip!, yv, (dxv,), di_p2, backend, xv, (dyv,)) == 0
end
