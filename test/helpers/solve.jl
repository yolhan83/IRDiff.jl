# Shared setup for linear solve and dense factorization tests.
using IRDiff, LinearAlgebra, Random, Test
import DifferentiationInterface as DI

const F, R = AutoIRDiffForward(), AutoIRDiff()
const FR, RF = DI.SecondOrder(F, R), DI.SecondOrder(R, F)

# Reference: the normal equations in `BigFloat`, with finite differences
function exact(A, b)
    m, n = size(A)
    return m == n ? lu(A) \ b : m > n ? (A'A) \ (A'b) : A' * ((A * A') \ b)
end
unit(x, i, h) = (e = zero(x); e[i] = h; e)
function fd_gradient(f, x)
    h = big"1e-25"
    return [(f(x + unit(x, i, h)) - f(x - unit(x, i, h))) / 2h for i in eachindex(x)]
end
function fd_hessian(f, x)
    h = big"1e-18"
    e(i) = unit(x, i, h)
    return [(f(x + e(i) + e(j)) - f(x + e(i) - e(j)) - f(x - e(i) + e(j)) +
             f(x - e(i) - e(j))) / 4h^2 for i in eachindex(x), j in eachindex(x)]
end

struct Loss{S,U,TA,TB}
    solve::S
    unpack::U
    A::TA
    b::TB
end
(l::Loss)(x) = (y = l.solve(l.unpack(x, l.A, l.b)...); sum(abs2, y) + sum(sin, y))
matrix(x, A, b) = (reshape(x, size(A)), b)
rhs(x, A, b) = (A, reshape(x, size(b)))
function both(x, A, b)
    n = length(A)
    return (reshape(x[1:n], size(A)), reshape(x[(n + 1):end], size(b)))
end
start(::typeof(matrix), A, b) = vec(copy(A))
start(::typeof(rhs), A, b) = vec(copy(b))
start(::typeof(both), A, b) = [vec(A); vec(b)]

solve(A, b) = A \ b
solve_adjoint(A, b) = permutedims(A)' \ b
solve_transpose(A, b) = transpose(permutedims(A)) \ b
solve_view(A, b) = view(A, :, :) \ view(b, axes(b)...)
function solve_overwritten(A, b)
    C, c = copy(A), copy(b)
    y = C \ c
    C .= 0
    c .= 0
    z = copy(y)
    y .= 0
    return z
end

function example(T, m, n, columns)
    rng = Xoshiro(10m + n)
    b = randn(rng, m, max(columns, 1))
    return T.(randn(rng, m, n) + 3 * Matrix(I, m, n)), T.(columns == 0 ? vec(b) : b)
end

const SIZES = ((3, 3), (5, 5), (4, 2), (2, 4), (1, 1))

# All the combinations for a vector, and the main ones for a matrix
const COMBINATIONS = [(T, s, unpack, columns, m, n)
                      for (T, solves) in (
    Float64 => (solve, solve_adjoint, solve_transpose,
        solve_view, solve_overwritten),
    Float32 => (solve,), BigFloat => (solve,))
                      for s in solves, unpack in (matrix, rhs, both), columns in (0, 2),
                      (m, n) in SIZES if columns == 0 || s === solve && m != 5]
