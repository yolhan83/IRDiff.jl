# Program shapes across first-order modes and number types (`Float64`, `Float32`, `BigFloat`), plus scalar Base math and undefined variables.
module ShapesFirstOrderTests
include("helpers/shapes.jl")

@testset "Program shapes: first order (Float64, Float32, BigFloat)" begin
    @testset "$name" for (name, f) in SHAPES
        @testset "$mode" for (mode, backend) in FIRST
            @test check_gradient(f, backend, X, 1e-9)
            @test check_gradient(f, backend, Float32.(X), 1.0f-3)
            @test check_gradient(f, backend, big.(X), 1e-30)
        end
    end
end

#=============================================================================
 Functions of one number of Base
=============================================================================#

const SMOOTH = [
    sin, cos, tan, cot, sec, csc, sind, cosd, tand, cotd, secd, cscd, sinpi, cospi, tanpi,
    sinc, cosc, sinh, cosh, tanh, coth, sech, csch, asinh, atan, acot, atand, acotd, acsch,
    exp, exp2, exp10, expm1, log, log2, log10, log1p, sqrt, cbrt, inv, abs, abs2, float,
    identity, deg2rad, rad2deg, significand, mod2pi, real, conj, +, -]
# Defined on one side of 1
const ABOVE_ONE = [acosh, acoth, acsc, asec, acscd, asecd]
const BELOW_ONE = [asin, acos, asind, acosd, atanh, asech]
const CONSTANT = [
    floor, ceil, round, trunc, sign, signbit, exponent, imag, zero, one, oneunit,
    isinteger, isnan, maxintfloat, precision, floatmax, floatmin, issubnormal]

@testset "Base unary scalar derivatives, $(typeof(x))" for x in (1.3, big"1.3")
    tol = x isa BigFloat ? big"1e-30" : 1e-9
    for (fs, z) in ((SMOOTH, x), (ABOVE_ONE, x), (BELOW_ONE, x - 1)),
        f in fs,
        (_, backend) in FIRST

        hasmethod(f, Tuple{typeof(z)}) || continue
        h = big"1e-20"
        y = big(z)
        @test DI.derivative(f, backend, z)≈(f(y + h) - f(y - h)) / 2h rtol=tol
    end
    for f in CONSTANT, (_, backend) in FIRST
        hasmethod(f, Tuple{typeof(x)}) || continue
        @test iszero(DI.derivative(y -> f(y) * one(y), backend, x))
    end
end

# The function runs once for one cotangent
@testset "Multi-pullback evaluation count" begin
    f(x) = [sum(squares(x)), x[1] * x[2]]
    prep = IRDiff.prepare_pullback(f, X)
    @test !IRDiff._can_reverse_again(prep.plan)
    y, ((_, (_, dx)),) = IRDiff.execute_multi_pullback!(prep, ([1.0, 0.0],), f, X)
    @test y ≈ f(X) && dx ≈ 2X
    y, results = IRDiff.execute_multi_pullback!(prep, (), f, X)
    @test y ≈ f(X) && results === ()
    y, results = IRDiff.execute_multi_pullback!(prep, ([1.0, 0.0], [0.0, 1.0]), f, X)
    @test results[1][2][2] ≈ 2X && results[2][2][2] ≈ [X[2], X[1], 0]
end

@testset "Tuple of values that may be `nothing`" begin
    f = x -> ((a, b) = maybe_twice(x);
    s = 0.0;
    for _ in 1:2
        (a === nothing || b === nothing) && break
        s += a[1] * b[1]
        (a, b) = maybe_twice(x .* 2)
    end;
    s)
    for b in (R, F)
        @test DI.gradient(f, b, [0.3, 1.2]) ≈ [14.688, 3.672]
    end
end
end # module
