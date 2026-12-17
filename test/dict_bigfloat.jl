# `Dict`s of differentiated values and `BigFloat`, against finite differences. Each program covers several
# operations: what costs time here is compilation.
module DictBigFloatTests

using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder

const R, F = AutoIRDiff(), AutoIRDiffForward()

struct Model
    params::Dict{Symbol,Float64}
    n::Int
end

const DICTS = [
    "read, write, get, haskey" => x -> begin
        d = Dict(:a => x[1], :b => x[2])
        haskey(d, :c) || (d[:c] = x[3] * d[:a])
        d[:a] = get(d, :b, 0.0) * get(() -> x[2]^2, d, :z)
        d[:a] += d[:c]
        d[:a] * d[:c]
    end,
    "tables rebuilt while filled" => x -> begin
        d = Dict{Int,Float64}()
        s = 0.0
        for k in 1:100
            d[7k] = x[1 + k % 3] * k
            s += d[7 * (1 + k ÷ 2)] * x[2]
        end
        s / 1e3 + sum(abs2, values(d)) / 1e5
    end,
    "delete!, pop!, get!, empty!" => x -> begin
        d = Dict(1 => x[1], 2 => x[2]^2, 3 => x[3])
        s = d[2] * pop!(d, 3)
        delete!(d, 2)
        d[2] = get!(d, 4, x[3] * x[1]) * pop!(d, 5, x[2])
        s += d[2] * d[1]
        empty!(d)
        d[1] = s
        d[1] * x[1]
    end,
    "merge, copy, iteration" => x -> begin
        d = merge(Dict(:a => x[1], :b => x[2]), Dict(:b => x[3]^2))
        e = copy(d)
        merge!(e, Dict(:c => x[1]))
        s = 0.0
        for (k, v) in e
            s += k === :b ? v^2 : v
        end
        s * d[:a]
    end,
    "constructors, struct" => x -> begin
        m = Model(Dict(zip((:a, :b, :c), x)), 2)
        d = Dict(i => x[i]^2 for i in 1:3)
        m.params[:d] = d[1] * d[3]
        sum(v^m.n for v in values(m.params))
    end,
    "arrays" => x -> begin
        d = Dict(1 => x .* 2, 2 => zeros(3))
        d[2][1] = x[2]^2
        d[1][3] *= x[1]
        s = sum(d[1])
        d[1] = x .^ 2
        delete!(d, 3)
        s * d[2][1] + sum(abs2, d[1])
    end,
    "tuples, nested" => x -> begin
        d = Dict(:p => Dict(:a => (x[1], x[2])))
        d[:p][:b] = (x[3], x[1]^2)
        d[:p][:a][2] * d[:p][:b][2] * d[:p][:b][1]
    end,
    "IdDict: read, write, get, pop!, empty!" => x -> begin
        d = IdDict(:a => x[1], :b => x[2]^2)
        haskey(d, :c) || (d[:c] = x[3] * d[:a])
        d[:a] = get(d, :b, 0.0) * get(() -> x[2]^2, d, :z) + d[:c]
        d[:e] = get!(d, :f, x[3] * x[1]) * pop!(d, :g, x[2])
        s = d[:e] * pop!(d, :a)
        delete!(d, :b)
        empty!(d)
        d[:a] = s
        d[:a] * x[1]
    end,
    "IdDict: filled, iteration, merge" => x -> begin
        d = IdDict{Int,Float64}()
        s = 0.0
        for k in 1:40
            d[7k] = x[1 + k % 3] * k
            s += d[7 * (1 + k ÷ 2)] * x[2]
        end
        e = mergewith!(*, merge!(copy(d), IdDict(7 => x[1])), IdDict(14 => x[3]^2))
        for (k, v) in e
            s += k == 7 ? v^2 : v
        end
        s / 1e3 + sum(abs2, values(d)) / 1e5
    end,
    "IdDict: arrays as keys and values" => x -> begin
        d = IdDict{Any,Vector{Float64}}()
        d[x] = x .^ 2
        d[:a] = x .* 2
        d[:a][1] *= x[3]
        sum(d[x] .* d[:a]) + sum(deepcopy(IdDict(:a => x .^ 3))[:a])
    end,
    "assigned in one branch only" => x -> begin
        local d
        b = x[1] > 0
        b && (d = Dict(1 => x[2]))
        y = x[1]^2
        b ? y + d[1]^2 : y
    end
]

function fd_gradient(f, x, h)
    [(f(x + h * e) - f(x - h * e)) / 2h for e in eachcol(Matrix(I, 3, 3))]
end
function fd_hessian(f, x, h)
    stack(
        (fd_gradient(f, x + h * e, h) - fd_gradient(f, x - h * e, h)) / 2h
    for e in eachcol(Matrix(I, 3, 3)))
end

@testset "Dict" begin
    x = [0.3, 1.2, 0.7]
    @testset "$name" for (name, f) in DICTS
        g = fd_gradient(f, x, 1e-6)
        @test DI.gradient(f, F, x)≈g rtol=1e-6
        # The same buffers are used twice
        p = DI.prepare_gradient(f, R, x)
        @test DI.gradient(f, p, R, x)≈g rtol=1e-6
        @test DI.gradient(f, p, R, x .+ 0.1)≈fd_gradient(f, x .+ 0.1, 1e-6) rtol=1e-6
        @test DI.hessian(f, SecondOrder(F, R), x)≈fd_hessian(f, x, 1e-4) rtol=1e-4
    end
end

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

@testset "setprecision" begin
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
@testset "Conversion to BigFloat in a broadcast" begin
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
