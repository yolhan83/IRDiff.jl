# `BigFloat` differentiation, `setprecision`, and broadcast conversions.
module BigFloatTests

using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder

const R, F = AutoIRDiff(), AutoIRDiffForward()

const NUMBERS = [
    "elementary" => x -> sinpi(x) * cot(x) + exp(x) / x^3 + atan(x, 2) * hypot(x, 1) +
                         log(x)^2,
    "rounding" => x -> mod(3x^2, 2) * floor(x) + rem(x^2, oftype(x, 2), RoundNearest) +
                       copysign(x^2, -1),
    "digits" => x -> frexp(x^2)[1] * exponent(4x) + modf(x^2)[1] * significand(5x) +
                     nextfloat(x^2) + ldexp(x^2, 3),
    "precision" => x -> BigFloat(x^2; precision = 200) * x,
    "sum, evalpoly" => x -> sum(x^i for i in 1:3) + evalpoly(x, (1, 2, 3)) + tanpi(x),
    "arrays" => x -> norm([x, 2x^2]) + sum(abs2, [x 1; 2 x]),
    "constant" => x -> zero(x) + 3,
    "cospi, cosc" => x -> cospi(x) * cosc(x)
]

@testset "BigFloat" begin
    for x in (big"1.3", 1.3), (name, f) in NUMBERS
        y = big(x)
        h = big"1e-20"
        d1 = (f(y + h) - f(y - h)) / 2h
        d2 = (f(y + h) - 2f(y) + f(y - h)) / h^2
        tol = x isa BigFloat ? 1e-25 : 1e-10
        @testset "$name, $(typeof(x))" begin
            for b in (R, F)
                d = DI.derivative(f, b, x)
                @test isapprox(d, d1; rtol = tol, atol = tol)
            end
            for b in (SecondOrder(F, R), SecondOrder(R, F))
                @test isapprox(
                    DI.second_derivative(f, b, x), d2; rtol = max(tol, 1e-15), atol = 1e-15)
            end
        end
    end
    # All the digits are kept
    @test DI.derivative(exp, R, big"1.0") isa BigFloat
    @test abs(DI.derivative(exp, R, big"1.0") - exp(big"1.0")) < 1e-70
end

@testset "BigFloat setprecision" begin
    x = big.([0.3, 1.2, 0.7])
    for f in (x -> setprecision(() -> x[1]^2 * sin(x[2]), BigFloat, 400) * x[3],
        x -> sum(setprecision(() -> x .^ 2, 350)) * x[1],
        x -> (y = copy(x);
        setprecision(() -> (y[1] = x[2]^2; nothing), BigFloat, 300);
        sum(abs2, y)))
        H = DI.hessian(f, SecondOrder(F, F), x)
        h = big"1e-20"
        g = map(i -> (e = zero(x); e[i] = h; (f(x + e) - f(x - e)) / 2h), eachindex(x))
        for b in (R, F)
            @test DI.gradient(f, b, x)≈g rtol=1e-30
        end
        for b in (SecondOrder(F, R), SecondOrder(R, F))
            @test DI.hessian(f, b, x)≈H rtol=1e-30
        end
    end
    # Both passes use the precision of the call, which an exception leaves as it was
    third = [BigFloat(1; precision = 600) / 3]
    g = DI.gradient(x -> setprecision(() -> exp(x[1]), BigFloat, 600), R, third)[1]
    @test precision(g) == 600
    @test_throws ErrorException DI.gradient(
        x -> setprecision(() -> x[1] > 0 ? error("") : x[1], BigFloat, 600), R, third)
    @test precision(BigFloat) == 256
end

# `big.(x)` in a broadcast: the dual number of the reverse pass is converted too
@testset "BigFloat broadcast conversion" begin
    x = [1.0, 2.0]
    g = [cos(1.0) + sin(1.0), 2cos(2.0) + sin(2.0)]
    for f in (
        x -> Float64(sum(sin.(big.(x)) .* x)), x -> Float64(sum(sin.(BigFloat.(x)) .* x)))
        @test DI.gradient(f, AutoIRDiff(), x) ≈ g
        @test DI.gradient(f, AutoIRDiffForward(), x) ≈ g
    end
    h = x -> sum(sin.(big.(x)) .* x)
    @test DI.gradient(h, AutoIRDiff(), big.(x)) ≈
          [cos(big(1.0)) + sin(big(1.0)), 2cos(big(2.0)) + sin(big(2.0))]
end

end # module
