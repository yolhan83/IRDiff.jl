# Shared setup for structured matrix wrappers and QR / spectral factorization tests.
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
