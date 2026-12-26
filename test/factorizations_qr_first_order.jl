# QR factorization first-order derivatives, blocked LAPACK matrices, and explicit errors.
module FactorizationsQRFirstOrderTests
include("helpers/structured.jl")

@testset "Factorizations: QR first order" begin
    R, FWD = AutoIRDiff(), AutoIRDiffForward()
    @testset "$name" for (name, (f, A)) in QR_CALLS
        g = vec(fd_matrix(f, A, 1e-6))
        for b in (R, FWD)
            @test vec(DI.gradient(f, b, A))≈g rtol=1e-6
        end
    end
    # LAPACK factorizes large matrices by blocks
    B = [sin(i * j) + (i == j) for i in 1:90, j in 1:50]
    f = A -> (F = qr(A); sum(F.R .^ 2 .* (1:50)) + sum(Matrix(F.Q) .^ 3))
    D = [cos(i + 2j) for i in 1:90, j in 1:50]
    d = (f(B + 1e-6 * D) - f(B - 1e-6 * D)) / 2e-6
    @test dot(DI.gradient(f, R, B), D)≈d rtol=1e-6
    @test DI.pushforward(f, FWD, B, (D,))[1]≈d rtol=1e-6
    for b in (R, FWD)
        @test_throws "at least as many rows" DI.gradient(
            A -> sum(qr(A).R), b, permutedims(T))
        @test_throws "Use `Matrix(F.Q)`" DI.gradient(A -> sum(qr(A).Q' * ones(4)), b, T)
        @test_throws "fields `Q` and `R`" DI.gradient(A -> qr(A).factors[3, 1], b, T)
    end
end
end # module
