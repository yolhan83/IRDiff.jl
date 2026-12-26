# Functions that do not compute the same thing for all types of numbers. The derivative must be that of the method that Julia
# calls for the numbers of the user, and not of the one that it would call for numbers carrying a derivative.
module NumberTypes
using Test
using IRDiff
using LinearAlgebra
import DifferentiationInterface as DI
const R = AutoIRDiff()
const F = AutoIRDiffForward()
const X = [2.0, 3.0]
const Y = [1.5, 0.5]
const M = [1.0 2.0; 3.0 4.0]

@testset "Representable derivatives near saturation and overflow" begin
    for T in (Float32, Float64)
        large = 2sqrt(floatmax(T))
        for (f, x, slope) in ((tanh, T(20), t -> inv(cosh(t))^2),
            (tanh, T === Float32 ? T(-46) : T(-360), t -> inv(cosh(t))^2),
            (atan, large, t -> inv(1 + t^2)),
            (asinh, -large, t -> inv(sqrt(1 + t^2))),
            (log10, floatmax(T), t -> inv(t * log(big(10)))))
            expected = T(slope(BigFloat(x)))
            @test expected > 0
            for b in (F, R)
                y, d = DI.value_and_derivative(f, b, x)
                @test y === f(x)
                @test d isa T
                @test d≈expected rtol=8eps(T) atol=nextfloat(zero(T))
            end
            pos, neg = DI.pushforward(f, F, x, (one(T), -one(T)))
            @test pos≈expected rtol=8eps(T) atol=nextfloat(zero(T))
            @test neg == -pos
        end
    end
end

@testset "expm1 forward slope within primal rounding error" begin
    for T in (Float32, Float64), x in (T(-50), T(-6), T(0.5))
        y, d = DI.value_and_derivative(expm1, F, x)
        @test y === expm1(x)
        @test isapprox(d, exp(x); atol = eps(T), rtol = eps(T))
        @test DI.pushforward(expm1, F, x, (one(T), -one(T))) == (d, -d)
        @test DI.derivative(expm1, R, x) ≈ exp(x)
    end
end

g(x::Real) = x^3
g(x::Float64) = x^2
only64(x::Float64) = x^2
typed(x) = x isa Float64 ? x^2 : x^3
param(x::T) where {T<:Real} = x * (T === Float64 ? 3 : 7)
inside(x) = g(x) + 1
w(x, y) = x * y
w(x::Float64, y::Float64) = x * y^2
c(z::Complex) = 5z
twice(x) = (x, 2x)
powers(x) = (s = zero(x);
for i in 1:3
    s += x^i
end;
s)
recursive(x, n) = n == 0 ? x : recursive(x * x, n - 1)
guarded(x) =
    try
        x > 100 ? error("too large") : x^2
    catch
        zero(x)
    end
root(x) = sqrt(x)
c(z::ComplexF64) = 3z

grad(f, x = X) = DI.gradient(f, R, x)
push(f, x, dx) = DI.value_and_pushforward(f, F, x, (dx,))
batch(f, x) = DI.jacobian(f, F, x)
hvp(f, x, dx) = DI.hvp(f, R, x, (dx,))[1]

# With the function `f` in place of `g`, for which `f(x) = x^2` on `Float64`
@testset "$f" for f in (g, only64, typed)
    square = abs2.(X)
    @testset "reverse" begin
        @test grad(x -> sum(f.(x))) == 2X
        @test grad(x -> sum(f.(x) .+ 2 .* x)) == 2X .+ 2
        @test grad(x -> sum(sin.(f.(x)))) ≈ 2X .* cos.(square)
        @test grad(x -> sum(f, x)) == 2X
        @test grad(x -> sum(map(f, x))) == 2X
        @test grad(x -> sum(f.(x .* Y'))) ≈ 2 .* X .* sum(abs2, Y)
        @test grad(x -> (a = similar(x); a .= f.(x); sum(a))) == 2X
        @test grad(x -> (a = copy(x); a .+= f.(x); sum(a))) == 2X .+ 1
        @test grad(x -> (a = copy(x); a .= f.(a); sum(a))) == 2X
        @test grad(x -> sum(f.((x[1], x[2])))) == 2X
        @test grad(x -> maximum(f.(x))) == [0, 6]
        @test grad(x -> mapreduce(f, +, x)) == 2X
        @test grad(x -> sum(f.(Diagonal(x)))) == 2X
        @test grad(x -> sum(f.(x[1]) .* Y)) == [2X[1] * sum(Y), 0]
        @test grad(x -> sum(f.(view(x, 2:2)))) == [0, 6]
        @test grad(x -> sum(f.(x')), M) == 2M
    end
    @testset "forward" begin
        for h in (x -> f.(x), x -> map(f, x), x -> (a = similar(x); a .= f.(x); a),
            x -> (a = similar(x); map!(f, a, x); a))
            y, (dy,) = push(h, X, [1.0, 1.0])
            @test y == square
            @test dy == 2X
            @test batch(h, X) == Diagonal(2X)
        end
        for h in (x -> sum(f, x), x -> mapreduce(f, +, x), x -> sum(f.(x)),
            x -> sum(f.((x[1], x[2]))), x -> sum(f.(Diagonal(x))),
            x -> sum(sum(f, x; dims = 1)))
            y, (dy,) = push(h, X, [1.0, 1.0])
            @test y == sum(square)
            @test dy == 2sum(X)
            @test DI.gradient(h, F, X) == 2X
        end
        for h in (x -> maximum(f, x), x -> maximum(f.(x)), x -> last(extrema(f, x)))
            y, (dy,) = push(h, X, [1.0, 1.0])
            @test y == 9
            @test dy == 6
        end
    end
    @testset "second derivatives" begin
        @test hvp(x -> sum(f.(x)), X, [1.0, 1.0]) == [2, 2]
        @test hvp(x -> sum(f, x), X, [1.0, 1.0]) == [2, 2]
        @test hvp(x -> (a = similar(x); a .= f.(x); sum(a)), X, [1.0, 1.0]) == [2, 2]
        @test DI.hessian(x -> sum(f.(x) .* x), R, X) == Diagonal(6X)
    end
end

@testset "other functions" begin
    @test grad(x -> sum(param.(x))) == [3, 3]
    @test push(x -> param.(x), X, [1.0, 1.0]) == (3X, ([3.0, 3.0],))
    @test grad(x -> sum(inside.(x))) == 2X
    @test push(x -> inside.(x), X, [1.0, 1.0]) == (abs2.(X) .+ 1, (2X,))
    @test grad(x -> sum(w.(x, Y))) == abs2.(Y)
    @test grad(y -> sum(w.(X, y)), Y) == 2 .* X .* Y
    @test grad(x -> sum(w.(x, 2.0))) == [4, 4]
    @test grad(x -> sum((g ∘ sin).(x))) ≈ 2 .* sin.(X) .* cos.(X)
    @test grad(x -> sum(Base.Fix2(w, 2.0).(x))) == [4, 4]
    @test grad(x -> sum((v -> g(v) * v).(x))) == 3 .* abs2.(X)
    @test grad(x -> sum(abs2, c.(complex.(x, 1.0)))) ≈ 18X
    @test grad(x -> sum(g.(x)), Float32[2, 3]) == Float32[12, 27]
end
# The rules for broadcasts only pass numbers from one function to the next
@testset "elements that are not numbers" begin
    for h in (x -> sum(last.(twice.(x))), x -> sum(last.(twice.((x[1], x[2])))),
        x -> sum(last.(twice.(Diagonal(x)))))
        @test grad(h) == [2, 2]
        @test DI.gradient(h, F, X) == [2, 2]
    end
    @test grad(x -> sum(first.(minmax.(x, 2.5)) .* x)) == [4, 2.5]
end

@testset "code of the function" begin
    @test grad(x -> sum(powers.(x))) == 1 .+ 2X .+ 3abs2.(X)
    @test hvp(x -> sum(powers.(x)), X, [1.0, 1.0]) == 2 .+ 6X
    @test batch(x -> powers.(x), X) == Diagonal(1 .+ 2X .+ 3abs2.(X))
    @test grad(x -> sum(recursive.(x, 2))) == 4 .* X .^ 3
    @test batch(x -> recursive.(x, 2), X) == Diagonal(4 .* X .^ 3)
    # A `try` in which no error happens, in a broadcast as elsewhere
    @test grad(x -> sum(guarded.(x))) == 2X
    # An infinite derivative in the directions where the element does not move
    @test batch(x -> root.(x), [0.0, 4.0]) == [Inf 0; 0 0.25]
end
# The derivative with respect to an element does not depend on what the other elements, or a constant, would give for a zero tangent
@testset "infinite elements" begin
    y = [2.0, 3.0]
    times(a, b) = a * b
    for (h, x, g) in ((x -> sum(x .* y), [Inf, 1.0], [2, 3]),
            (x -> sum(times.(x, y)), [Inf, 1.0], [2, 3]),
            (x -> sum(x ./ y), [Inf, 1.0], [1 / 2, 1 / 3]), (
                x -> sum(x .+ y .* x), [Inf, 1.0], [3, 4]),
            (x -> sum(x .* y), [NaN, 1.0], [2, 3])),
        b in (R, F)

        @test DI.gradient(h, b, x) == g
    end
    @test grad(x -> sum(x .* x), [Inf, 1.0]) == [Inf, 2]
    # The guard against `Inf * 0` is kept where a derivative is infinite
    @test batch(x -> sqrt.(x), [0.0, 4.0]) == [Inf 0; 0 0.25]
    @test batch(x -> x .^ -1, [0.0, 2.0]) == [-Inf 0; 0 -0.25]
end
end
