# Core second-order derivatives (HVP, Hessians, elementary functions, and F/R closures).
module SecondOrderCoreTests
include("helpers/second_order.jl")

@testset "Second order" begin
    @testset "$name" for (name, backend) in BACKENDS
        # With ForwardDiff, only the way the two packages work together is tested
        functions = occursin("ForwardDiff", name) ? FUNCTIONS[1:2] : FUNCTIONS
        @testset "$fname" for (fname, f) in functions
            H = ForwardDiff.hessian(f, X)
            @test DI.hessian(f, backend, X) ≈ H
            @test DI.hvp(f, backend, X, (V,))[1] ≈ H * V
        end
        for g in (x -> sin(x) * x^2, iterated)
            @test DI.second_derivative(g, backend, 0.7) ≈
                  ForwardDiff.derivative(t -> ForwardDiff.derivative(g, t), 0.7)
        end
    end

    @testset "Prepared, in place" begin
        f = last(FUNCTIONS[1])
        H = ForwardDiff.hessian(f, X)
        prep = DI.prepare_hessian(f, R, X)
        y, g, h = DI.value_gradient_and_hessian!(f, zeros(4), zeros(4, 4), prep, R, X)
        @test y ≈ f(X) && g ≈ ForwardDiff.gradient(f, X) && h ≈ H
        prep = DI.prepare_hvp(f, R, zero(X), (zero(V),))
        out = (zeros(4),)
        DI.hvp!(f, out, prep, R, X, (V,))
        @test out[1] ≈ H * V
        DI.hvp!(f, out, prep, R, 2X, (V,))
        @test out[1] ≈ ForwardDiff.hessian(f, 2X) * V
    end

    @testset "Accumulation across adjacent indices" begin
        function loss(x)
            y = similar(x, length(x) - 1)
            for i in eachindex(y)
                y[i] = x[i] * x[i + 1] + x[i]^2
            end
            return sum(y)^2
        end
        b = SecondOrder(F, R)
        directions = (V, reverse(V))
        p = DI.prepare_hvp(loss, b, X, directions)
        for x in (X, 2X)
            H = ForwardDiff.hessian(loss, x)
            @test DI.hvp(loss, b, x, (V,))[1] ≈ H * V
            hv = DI.hvp(loss, p, b, x, directions)
            @test hv[1] ≈ H * V
            @test hv[2] ≈ H * reverse(V)
            @test DI.hessian(loss, b, x) ≈ H
        end
    end

    @testset "Reusing intermediate arrays" begin
        function varying(x)
            n = x[1] > 0 ? length(x) : length(x) - 1
            y = similar(x)
            for i in eachindex(x)
                y[i] = x[i]^2
            end
            z = y[1:n]
            return sum(sin.(z) .* cos.(z) .+ z)
        end
        b = SecondOrder(F, R)
        p = DI.prepare_hessian(varying, b, X)
        for x in (X, -X, 2X)
            H = ForwardDiff.hessian(varying, x)
            @test DI.hessian(varying, p, b, x) ≈ H
            y, g, h = DI.value_gradient_and_hessian(varying, p, b, x)
            @test y ≈ varying(x)
            @test g ≈ ForwardDiff.gradient(varying, x)
            @test h ≈ H
        end

        # A broadcast returned to the caller must keep its own storage.
        output(x) = sin.(x) .* x
        pp = DI.prepare_pullback(output, R, X, (V,))
        first_y, _ = DI.value_and_pullback(output, pp, R, X, (V,))
        next_y, _ = DI.value_and_pullback(output, pp, R, 2X, (V,))
        @test first_y ≈ output(X)
        @test next_y ≈ output(2X)
        @test !Base.mightalias(first_y, next_y)

        # A captured preparation is constant memory in single and batched forward mode.
        for f_cap in (varying, x -> sum(sin.(x) .* x .+ 1.0))
            P = IRDiff.prepare_gradient(f_cap, X)
            h_cap = x -> IRDiff.value_and_gradient(P, f_cap, x)[2]
            @test_throws "declared constant" IRDiff.value_and_pushforward(
                IRDiff.prepare_pushforward(h_cap, X), h_cap, X, V)
            @test_throws "declared constant" IRDiff.value_and_pushforward_batch(
                IRDiff.prepare_pushforward(h_cap, X; width = 2), h_cap, X, (V, reverse(V)))
        end
    end

    @testset "Derivative inside a loss" begin
        ref = ForwardDiff.gradient(w -> residual(w, ForwardDiff.derivative), X)
        for (outer, inner) in ((R, F), (F, R), (F, F))
            @test DI.gradient(
                w -> residual(w, (u, t) -> DI.derivative(u, inner, t)), outer, X) ≈ ref
        end
    end
end

include(joinpath(@__DIR__, "..", "benchmark", "loop_losses.jl"))

@testset "Reused HVP tapes with nested loops" begin
    backend = SecondOrder(F, R)
    x = [-1.4, -0.6, 0.1, 0.63, 1.2]
    for f in (stencil_loss, early_exit_loss), width in (1, 2, 4)
        dirs = ntuple(i -> cos.(i .* eachindex(x)), width)
        p = DI.prepare_hvp(f, backend, x, dirs)
        out = map(similar, dirs)
        for y in (x, -x, x)
            before = copy(y)
            H = ForwardDiff.hessian(f, y)
            DI.hvp!(f, out, p, backend, y, dirs)
            @test y == before
            for i in eachindex(dirs)
                @test out[i] ≈ H * dirs[i]
            end
        end
    end
end

@testset "Captured DI gradient workspace" begin
    function swap_loss(x)
        a, b = copy(x), similar(x)
        for _ in 1:3
            for i in eachindex(a)
                j = i == length(a) ? 1 : i + 1
                b[i] = sin(a[i]) + 0.2a[j]^2
            end
            a, b = b, a
        end
        return sum(abs2, a)
    end
    x = [0.5, -0.7, 0.9, 1.1]
    u, v = [1.0, 2.0, -1.0, 0.3], [2.0, 3.0, 0.4, -0.8]
    g(y) = swap_loss(y)
    prep = DI.prepare_gradient(g, R, copy(x))
    pg(y) = DI.gradient(g, prep, R, y)
    for tx in ((u,), (u, v))
        p = DI.prepare_pushforward(pg, F, x, tx)
        for y in (x, -x, x)
            grad, hv = DI.value_and_pushforward(pg, p, F, y, tx)
            @test grad ≈ ForwardDiff.gradient(g, y)
            H = ForwardDiff.hessian(g, y)
            for i in eachindex(tx)
                @test hv[i] ≈ H * tx[i]
            end
        end
    end
end

@testset "Forward over forward over reverse" begin
    f(x) = x[1]^3 + sin(x[1] * x[2]) + x[2]^4
    x, u, v = [0.5, 1.0], [1.0, 2.0], [2.0, 3.0]
    g(y) = DI.gradient(f, R, y)
    h(y) = DI.pushforward(g, F, y, (v,))[1]
    H = ForwardDiff.hessian(f, x)
    third(a, b) = ForwardDiff.gradient(y -> dot(a, ForwardDiff.hessian(f, y) * b), x)
    @test only(DI.pushforward(h, F, x, (u,))) ≈ third(u, v)
    for inner in ((v,), (v, u)), outer in ((u,), (u, v))
        hv, dhv = DI.value_and_pushforward(y -> DI.pushforward(g, F, y, inner), F, x, outer)
        for j in eachindex(inner)
            @test hv[j] ≈ H * inner[j]
            for i in eachindex(outer)
                @test dhv[i][j] ≈ third(outer[i], inner[j])
            end
        end
    end
end

energy(x) = x[1]^3 + sin(x[1] * x[2]) + x[2]^4 + exp(x[3] * x[4])
flat(y::Number) = [y]
flat(y::AbstractArray) = vec(y)
flat(y::Tuple) = vcat(map(flat, y)...)
scalarize(y::Number) = y
scalarize(y::AbstractArray) = sum(i * y[i] for i in eachindex(y))
forward_layer(f, dirs) = x -> flat(DI.pushforward(f, F, x, dirs))
function reverse_layer(f)
    g(x) = scalarize(f(x))
    return x -> DI.gradient(g, R, x)
end

@testset "Flattened forward layers over a wrapped gradient" begin
    x = [0.5, -0.7, 0.9, 1.1]
    u, v, w = [1.0, 2.0, -1.0, 0.3], [2.0, 3.0, 0.4, -0.8], [-0.4, 0.6, 1.2, 0.7]
    g = reverse_layer(energy)
    third(z, a, b) = ForwardDiff.gradient(
        y -> dot(a, ForwardDiff.hessian(energy, y) * b), z)
    for inner in ((v,), (v, w)), outer in ((u,), (u, v))
        k = forward_layer(forward_layer(g, inner), outer)
        for z in (x, -x)
            expected = reduce(vcat, [third(z, a, b) for a in outer for b in inner])
            @test k(z) ≈ expected
        end
    end
end

@testset "Second derivatives of the elementary functions" begin
    fs = collect(IRDiff._SCALAR_UNARY_FUNCS)
    n = length(fs)
    g = sum_of_terms((f, i) -> :($f(x[$i]) * x[end]), fs)
    for T in (Float32, Float64)
        x = [f === acosh ? T(1.3) : T(0.3) for f in fs]
        # ForwardDiff has no rule for `tanpi`
        d2 = map(fs, x) do f, z
            same = f === tanpi ? t -> sinpi(t) / cospi(t) : f
            ForwardDiff.derivative(t -> ForwardDiff.derivative(same, t), z)
        end
        for b in (SecondOrder(F, R), SecondOrder(F, F))
            H = DI.hessian(g, b, [x; T(2)])
            @test eltype(H) == T
            for i in 1:n
                @test H[i, i] ≈ 2d2[i]
            end
        end
    end
end

# The same code for every order: nothing in IRDiff may only serve the second one. `inner` computes the first derivative.
nth_derivative(::Val{1}, inner, outer, f, x) = DI.derivative(f, inner, x)
function nth_derivative(::Val{N}, inner, outer, f, x) where {N}
    return DI.derivative(y -> nth_derivative(Val(N - 1), inner, outer, f, y), outer, x)
end
@noinline checked_log(x) = x > 0 ? log(x) : error("negative")
function with_try(x)
    y = try
        checked_log(x)
    catch
        zero(x)
    end
    return y * x^2
end
function with_array(x)
    v = [x, 2x, x^2]
    s = zero(x)
    for i in eachindex(v)
        s += v[i]^3
    end
    return s + sum(sin.(v))
end
# Beyond 32 arguments, Julia does not infer `f(xs...)`
weighted(xs...) = sum(i -> xs[i]^2 * i, eachindex(xs))
many_arguments(x) = weighted(ntuple(i -> x * i, Val(40))...)
@testset "Every order: $f" for (f, exact) in (
    (x -> sin(x) * x^3, x -> sin(x) * x^3), (with_array, with_array),
    (with_try, x -> log(x) * x^2))
    for inner in (F, R), N in 1:4
        @test nth_derivative(Val(N), inner, F, f, 1.3) ≈
              nth_derivative(Val(N), D, D, exact, 1.3)
    end
end
@testset "A function of 40 arguments" for inner in (F, R)
    @test nth_derivative(Val(2), inner, F, many_arguments, 1.3) ≈ 2 * sum(i -> i^3, 1:40)
end

@testset "Second-order F/R through closures capturing constant arrays (_shadow_like)" begin
    # Regression: `shadow_of_new` calls `_shadow_like(x, nothing)` for constant array captures;
    # routing through `_zero_immutable_shadow` lets outer forward/batch AD stop at its rule
    # instead of differentiating into `IdDict` (`jl_eqtable_get`).
    f_min_const(C, P) = minimum(j -> sum(abs2, view(C, j, :) .- view(P, 1, :)), axes(C, 1))
    function f_kmeans_const(C, P)
        return sum(axes(P, 1)) do i
            Pi = view(P, i, :)
            minimum(axes(C, 1)) do j
                Cj = view(C, j, :)
                mapreduce(abs2 ∘ -, +, Cj, Pi)
            end
        end
    end

    C = [0.2 -0.5 0.8;
         -1.1 0.7 -0.3;
         0.9 1.2 0.1]
    P = [0.1 -0.4 0.9;
         -1.0 0.6 -0.2;
         0.8 1.1 0.2;
         0.3 -0.6 0.7]
    dC = ones(size(C))
    ref_bk = SecondOrder(AutoForwardDiff(), AutoForwardDiff())

    for fn in (f_min_const, f_kmeans_const)
        ref_g, ref_hv = DI.gradient_and_hvp(fn, ref_bk, C, (dC,), DI.Constant(P))
        ref_H = DI.hessian(fn, ref_bk, C, DI.Constant(P))
        for cs in (1, 4)
            bk = SecondOrder(AutoIRDiffForward(; chunksize = cs), R)
            p_hvp = DI.prepare_hvp(fn, bk, C, (dC,), DI.Constant(P))
            g, hv = DI.gradient_and_hvp(fn, p_hvp, bk, C, (dC,), DI.Constant(P))
            @test g ≈ ref_g
            @test only(hv) ≈ only(ref_hv)
            @test only(DI.hvp(fn, p_hvp, bk, C, (dC,), DI.Constant(P))) ≈ only(ref_hv)

            p_hess = DI.prepare_hessian(fn, bk, C, DI.Constant(P))
            @test DI.hessian(fn, p_hess, bk, C, DI.Constant(P)) ≈ ref_H
        end
    end
end

end # module
