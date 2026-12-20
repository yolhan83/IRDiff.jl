# Matrices that store a part of their entries: the gradient with respect to the stored ones
module StructuredTests

using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI

const A = [3.5 0.2 0.3; 0.5 4.0 0.4; 0.7 0.1 5.0]
const M = [1.0 2 3; 4 5 6; 7 8 9]
const V = [0.3, 1.2, 0.7]

const WRAPPERS = [
    "Symmetric, upper" => A -> Symmetric(A), "Symmetric, lower" => A -> Symmetric(A, :L),
    "Hermitian" => A -> Hermitian(A), "UpperTriangular" => UpperTriangular,
    "LowerTriangular" => LowerTriangular, "UnitUpperTriangular" => UnitUpperTriangular,
    "UnitLowerTriangular" => UnitLowerTriangular, "Diagonal" => A -> Diagonal(A[:, 1]),
    "Tridiagonal" => Tridiagonal, "Bidiagonal" => A -> Bidiagonal(A, :U),
    "SymTridiagonal" => A -> SymTridiagonal(diag(A), diag(A, 1))]
const OPERATIONS = [
    "getindex" => S -> S[1, 2] * S[2, 1] + S[2, 2], "sum" => sum, "sum of squares" => S -> sum(
        abs2, S),
    "matrix times vector" => S -> sum(abs2, S * V), "quadratic form" => S -> V' * S * V,
    "dot" => S -> dot(V, S, V), "product" => S -> sum(abs2, S * S), "trace" => S -> tr(S *
                                                                                       M),
    "broadcast" => S -> sum(S .* S[1, 1]), "broadcast of sin" => S -> sum(sin.(S)),
    "addition" => S -> sum(abs2, S + M), "scaling" => S -> sum(abs2, 2 * S), "det" => det,
    "logdet" => logdet, "inv" => S -> sum(abs2, inv(S)), "solve" => S -> sum(S \ V),
    "parent" => S -> sum(abs2, parent(S)), "Matrix" => S -> sum(abs2, Matrix(S)),
    "adjoint" => S -> sum(abs2, S' * V), "norm" => norm, "copy" => S -> copy(S)[1, 1]^2,
    "loop" => S -> sum(S[i, j]^2 * i for i in 1:3, j in 1:3)]
const SYMMETRIC = ["cholesky" => S -> logdet(cholesky(S)) + sum(cholesky(S).U),
    # The other triangle is not initialized
    "factors" => S -> (C = cholesky(S); C.factors[C.uplo == 'U' ? 4 : 2]^2),
    "eigvals" => S -> sum(abs2, eigvals(S)),
    "eigen" => S -> (E = eigen(S); sum(E.vectors[:, 1] .^ 4) + sum(E.values .^ 3))]

function fd(f, A)
    map(eachindex(A)) do i
        h = zero(A)
        h[i] = 1e-5
        (f(A + h) - f(A - h)) / 2e-5
    end
end

@testset "Structured matrices" begin
    @testset "$name" for (name, W) in WRAPPERS
        ops = name in ("Symmetric, upper", "Symmetric, lower", "Hermitian") ?
              [OPERATIONS; SYMMETRIC] : OPERATIONS
        for (op, g) in ops
            f = A -> g(W(A))
            ref = fd(f, A)
            for b in (AutoIRDiff(), AutoIRDiffForward())
                @testset "$op, $(nameof(typeof(b)))" begin
                    @test DI.gradient(f, b, A)≈reshape(ref, 3, 3) rtol=1e-5 atol=1e-7
                end
            end
        end
    end
end

# `qr`: only `R` and the first columns of `Q` have a derivative
const T = [A; 1.0 2.0 0.5]
const QR_CALLS = ["R" => (A -> sum(qr(A).R * M) + sum(abs2, M * qr(A).R), T),
    "Q" => (A -> sum(Matrix(qr(A).Q) .^ 3), T),
    "destructured" => (
        A -> ((Q, U) = qr(A); sum(Matrix(Q) * M .* (1:4)) + U[1, 2] * U[3, 3]), T),
    "solve" => (A -> sum(qr(A) \ [1.0, 2, -1, 0.5]), T),
    "solve, matrix" => (A -> (F = qr(A); sum(abs2, F \ (A .^ 2))), T),
    "several uses" => (
        A -> (F = qr(A); sum((Matrix(F.Q) * F.R) .^ 2 .* A) + sum((F.Q * V) .^ 3)), T),
    "argument modified afterwards" => (
        A -> (B = A .* 2; F = qr(B); B .= 0; sum(F.R .^ 3)), T),
    "square" => (
        A -> (F = qr(A);
        sum(UpperTriangular(F.R) \ (F.Q' * V)) + sum((F.Q * M) .^ 3) +
        sum((M * F.Q') .^ 3) +
        sum((M * F.Q) .^ 3)),
        A),
    "loop" => (A -> (s = 0.0;
        B = A;
        for _ in 1:3
            U = qr(B).R
            B = U * U'
            s += B[1, 2]
        end;
        s), T),
    "BigFloat" => (A -> sum((qr(A) \ A[:, 1] .^ 2) .^ 2), big.(T))]
fd_matrix(g, A, h) = reduce(hcat,
    map(eachindex(A)) do i
        H = zero(A)
        H[i] = h
        (g(A + H) - g(A - H)) / 2h
    end)

@testset "qr" begin
    R, FWD = AutoIRDiff(), AutoIRDiffForward()
    @testset "$name" for (name, (f, A)) in QR_CALLS
        g = vec(fd_matrix(f, A, 1e-6))
        H = fd_matrix(B -> vec(DI.gradient(f, R, B)), A, 1e-6)
        for b in (R, FWD)
            @test vec(DI.gradient(f, b, A))≈g rtol=1e-6
        end
        for b in (DI.SecondOrder(FWD, R), DI.SecondOrder(R, FWD), DI.SecondOrder(FWD, FWD))
            @test DI.hessian(f, b, A)≈H rtol=1e-5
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

# The shadow of `(A')'` is the one of `A`
@testset "Transposed twice" begin
    M, W = [1.0 2.0 -1.0; 0.3 0.4 0.7], [1.0 2.0 3.0; 4.0 5.0 6.0]
    for f in (A -> sum(sin.((A')') .* W), A -> sum(sin.(transpose(A')) .* W),
        A -> sum(sin.((view(A, :, 1:2)')') .* W[:, 1:2]),
        A -> sum(sin.((reshape(A, 3, 2)')') .* W'),
        A -> (C = copy(A); D = (C')'; D[1, 2] = 3 * A[2, 1]; sum(sin.(C) .* W)))
        g = DI.gradient(f, AutoIRDiffForward(), M)
        @test DI.gradient(f, AutoIRDiff(), M) ≈ g
        h = [(f(M .+ d) - f(M .- d)) / 2e-6
             for d in (1e-6 .* (LinearIndices(M) .== i) for i in eachindex(M))]
        @test vec(g)≈h rtol=1e-7
    end
end

# Spectral losses are invariant under sign changes of the singular/eigenvectors.
_symmetric(A) = Symmetric(A' * A)
_svd_loss(A) = (F = svd(A); sum(F.U .^ 4) + sum(F.Vt .^ 4) + sum(F.S))
_spectral_cases = [
    "eigen" => A -> (E = eigen(_symmetric(A));
    sum(E.vectors[:, 1] .^ 4) +
    sum(abs2, E.values)),
    "eigvals" => A -> sum(abs2, eigvals(_symmetric(A))),
    "eigvals range" => A -> sum(eigvals(_symmetric(A), 1:2)),
    "eigvals Hermitian subset" => A -> sum(log, eigvals(Hermitian(A' * A), 2:2)),
    "svd tall" => _svd_loss,
    "svd wide" => A -> _svd_loss(permutedims(A)),
    "svdvals" => A -> sum(svdvals(A)),
    "opnorm" => A -> opnorm(A),
    "exp" => A -> sum(exp(A[1:2, :] ./ 5)),
    "sqrt" => A -> sum(sqrt(_symmetric(A)))]

@testset "Native spectral derivatives" begin
    for T in (Float32, Float64), scale in (0.01, 1, 25)
        B = T[0.1 0.3; -0.5 0.2] .* T(scale)
        @test IRDiff._static_matrix_exp(B) ≈ exp(B)
        fexp(A) = sum(exp(A))
        r = static_prep(prepare_gradient(fexp, B))
        y, g = value_and_gradient(r, fexp, B)
        @test y ≈ fexp(B)
        @test g ≈ IRDiff.gradient(fexp, B)
    end
    deficient = [1.0 0.0; 0.0 0.0; 0.0 0.0]
    for b in (AutoIRDiff(chainrules_fallback = false), AutoIRDiffForward(chunksize = 1),
        AutoIRDiffForward(chunksize = 2))
        @test DI.gradient(A -> opnorm(A), b, deficient) ≈ deficient
    end
    x = [3.5 0.2; 0.5 4.0; 0.7 0.1]
    own = AutoIRDiff(chainrules_fallback = false)
    @testset "$name" for (name, f) in _spectral_cases
        g = vec(fd_matrix(f, x, 1e-5))
        for b in (own, AutoIRDiffForward(chunksize = 1), AutoIRDiffForward(chunksize = 2))
            @test vec(DI.gradient(f, b, x))≈g rtol=1e-6
        end
        p = IRDiff.prepare_gradient(f, x)
        @test isempty(IRDiff.strict_report(p.plan.fwds_mc.oc))
        @test isempty(IRDiff.strict_report(p.plan.rev_mc.oc))
        H = fd_matrix(y -> vec(fd_matrix(f, y, 1e-4)), x, 1e-4)
        @test DI.hessian(f, DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()), x)≈H rtol=1e-5 atol=1e-6
    end
end

end # module
