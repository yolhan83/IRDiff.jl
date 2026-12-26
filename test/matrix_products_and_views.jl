# Self-adjoint matrix products (`A * A'`), broadcasts into repeated-index views, and squared norms of views.
module MatrixProductsAndViewsTests
include("helpers/shapes.jl")

# One product gives both terms of the derivative of `A * A'`: same matrix, same shadow, and nothing else
@testset "Matrix products with own adjoint or transpose" begin
    adjoints = [adjoint, transpose]
    products = [
        (A, t) -> A * t(A), (A, t) -> t(A) * A,
        (A, t) -> mul!(zeros(eltype(A), size(A, 1), size(A, 1)), A, t(A)),
        (A, t) -> A * t(copy(A)), (A, t) -> A * t(2A), (A, t) -> (B = copy(A); B * t(B)),
        (A, t) -> view(A, 1:2, :) * t(view(A, 1:2, :))]
    for n in ((3, 2), (2, 3), (33, 2)), t in adjoints, p in products
        W = reshape(sin.(1.0:((n[1] + n[2])^2)), sum(n), :)
        loss = x -> (C = p(reshape(x, n), t); sum(view(W, axes(C)...) .* C .^ 2))
        x = cos.(1.0:prod(n))
        v = sin.(3.0 .* (1:prod(n)))
        d(g) = (g(x + 1e-5v) - g(x - 1e-5v)) / 2e-5
        for (_, b) in FIRST
            @test dot(DI.gradient(loss, b, x), v)≈d(loss) rtol=1e-6
        end
        @test DI.pushforward(loss, F, x, (v,))[1]≈d(loss) rtol=1e-6
        @test DI.hvp(loss, SecondOrder(F, R), x, (v,))[1]≈d(z -> DI.gradient(loss, R, z)) rtol=1e-6
        n[1] < 9 && @test DI.hessian(loss, SecondOrder(F, R), x) *
              v≈d(z -> DI.gradient(loss, R, z)) rtol=1e-6
    end
    # Complex: the adjoint and the transpose differ
    for t in adjoints
        loss = x -> (A = complex.(reshape(x[1:6], 3, 2), reshape(x[7:12], 3, 2));
        C = A * t(A);
        sum(abs2, C) + real(C[2, 1]) + imag(C[3, 1]))
        x, v = cos.(1.0:12), sin.(3.0 .* (1:12))
        d = (loss(x + 1e-5v) - loss(x - 1e-5v)) / 2e-5
        for (_, b) in FIRST
            @test dot(DI.gradient(loss, b, x), v)≈d rtol=1e-6
        end
    end
end

@testset "Broadcast into a view with repeated indices" begin
    function f(x)
        y = x .^ 2
        v = view(y, [1, 1, 2])
        v .+= x
        return sum(abs2, y)
    end
    x = [0.5, 2.0, 3.0]
    # y = [x1^2 + x1 + x2, x2^2 + x3, x3^2]
    y1, y2, y3 = x[1]^2 + x[1] + x[2], x[2]^2 + x[3], x[3]^2
    g = 2 .* [y1 * (2x[1] + 1), y1 + y2 * 2x[2], y2 + y3 * 2x[3]]
    for (_, b) in FIRST
        @test DI.gradient(f, b, x) ≈ g
    end
end

@testset "Squared norm of array views" begin
    x = cos.(1.0:12)
    views = [
        x -> view(x, 1:2:12), x -> view(x, 12:-3:1), x -> view(reshape(x, 3, 4), 2:3, :),
        x -> view(reshape(x, 3, 4), 2, :), x -> view(x, [1, 1, 5]), x -> view(x, 1:0)]
    for s in views, T in (Float32, Float64)
        f = x -> sum(abs2, s(x)) * x[2]
        g = zeros(T, 12)
        y = T.(x)
        for i in 1:12
            e = [T(i == j) for j in 1:12]
            g[i] = 2sum(s(y) .* s(e)) * y[2] + sum(abs2, s(y)) * e[2]
        end
        for (_, b) in FIRST
            r = DI.gradient(f, b, y)
            @test r≈g atol=sqrt(eps(T))
            @test eltype(r) == T
        end
        @test DI.gradient(x -> sum(abs2, s(x)), R, y) ≈
              DI.gradient(x -> sum(abs2, s(x)), F, y)
        @test DI.hessian(f, SecondOrder(F, R), y) ≈ DI.hessian(f, SecondOrder(F, F), y)
    end
end
end # module
