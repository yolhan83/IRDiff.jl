# Base array, range, reduction, splat, and scalar helper rules (`src/rules/base_functions.jl`).
module BaseArraysAndRangesTests

using IRDiff, LinearAlgebra, StaticArrays, Statistics, Test
import DifferentiationInterface as DI

const REV = AutoIRDiff(chainrules_warn = false, boxes_warn = false)
const FWD = AutoIRDiffForward(chainrules_warn = false, boxes_warn = false)
const X = [0.6, 1.5, 2.0, -0.7]
const w = [1.0, 2.0, 3.0, 4.0]
const W = reshape(collect(1.0:16), 4, 4)

@testset "map uses the common prefix and preserves Base shapes" begin
    loss(x, y) = sum(map(*, x, y))
    for (x, y) in ((X, w[1:2]), (X[1:2], w), (X, Float64[]),
        (reshape(X, 2, 2), w[1:3]), (X, reshape(w, 2, 2)),
        (reshape(X, 2, 2), reshape(w, 2, 2)))
        n = min(length(x), length(y))
        expected = zeros(size(x))
        expected[1:n] .= y[1:n]
        @test IRDiff._map_loop(*, x, y) == map(*, x, y)
        @test DI.value_and_gradient(loss, REV, x, DI.Constant(y)) == (loss(x, y), expected)
    end
    @test_throws DimensionMismatch DI.gradient(loss, REV, reshape(X, 2, 2),
        DI.Constant(reshape(w, 1, 4)))
end

@testset "Dimension validation in rewritten reductions" begin
    for op in (sum, prod, maximum, minimum)
        loss = (x, d) -> sum(op(abs2, x; dims = d))
        for d in (0, -1, false, (1, 0), 1.0)
            @test_throws ArgumentError DI.gradient(loss, REV, X, DI.Constant(d))
        end
        for d in ((), 2, (2, 3))
            @test DI.value_and_gradient(loss, REV, X, DI.Constant(d)) ==
                  (loss(X, d), 2X)
        end
        function counted(x, count)
            return sum(op(t -> (count[] += 1; t * t), x; dims = 0))
        end
        count, ref = Ref(0), Ref(0)
        @test_throws ArgumentError counted(X, ref)
        @test_throws ArgumentError DI.gradient(counted, REV, X, DI.Constant(count))
        @test count[] == ref[]
    end
end

function finite_differences(f, x)
    return map(eachindex(x)) do i
        h = zero(x)
        h[i] = 1e-3
        (8 * (f(x + h) - f(x - h)) - (f(x + 2h) - f(x - 2h))) / 12e-3
    end
end
# The value, the gradient, and an argument that is not modified
function check(f, x = X)
    y, g = f(copy(x)), finite_differences(f, x)
    return all((REV, FWD)) do b
        z = copy(x)
        v, d = DI.value_and_gradient(f, b, z)
        isapprox(v, y; rtol = 1e-13) && isapprox(d, g; rtol = 1e-6, atol = 1e-7) && z == x
    end
end
function check_hessian(f, x = X)
    H = map(eachindex(x)) do i
        h = 1e-5 .* (eachindex(x) .== i)
        (DI.gradient(f, FWD, x + h) - DI.gradient(f, FWD, x - h)) / 2e-5
    end
    return all((REV, FWD)) do b
        isapprox(DI.hessian(f, DI.SecondOrder(FWD, b), x), reduce(hcat, H); rtol = 1e-5)
    end
end

abstract type Shape end
struct Disk <: Shape
    r::Float64
end
struct Box <: Shape
    a::Float64
    b::Float64
end
area(s::Disk) = 3s.r^2
area(s::Box) = s.a * s.b
struct Labelled
    a::Float64
    b::Float64
    n::Int
end

@testset "Fold init before the first block" begin
    f(x) = mapreduce(identity, +, x; init = 1e16)^2
    for n in (63, 64, 65, 129), b in (FWD, REV)
        x = [-1e16; ones(n - 1)]
        y, g = DI.value_and_gradient(f, b, x)
        @test y == f(x) == (n - 1)^2
        @test g == fill(2.0 * (n - 1), n)
    end
end

@testset "Base: cumsum and cumprod" begin
    for g in (cumsum, cumprod)
        @test check(x -> sum(w .* g(x) .^ 2))
        @test check(x -> sum(abs2, g(view(x, 2:4))))
        for d in 1:3
            @test check(x -> sum(W .* g(x * x'; dims = d) .^ 2))
        end
        @test check_hessian(x -> sum(w .* g(x) .^ 2))
    end
    @test check(x -> sum(w .* cumprod(x .* [1.0, 0, 1, 1]) .^ 2))
    @test check(x -> sum(abs2, cumsum(repeat(x, 75))))
    @test check(x -> (y = x .^ 2; z = similar(y); cumsum!(z, y); z .*= y; sum(z .^ 2)))
    @test check(x -> (y = x .^ 2; cumprod!(y, y); sum(w .* y)))
    @test_throws DimensionMismatch DI.gradient(
        x -> (z = zeros(3); cumsum!(z, x); sum(z)), REV, X)
end

@testset "Base: reductions and missing values" begin
    tall(x) = repeat(x, 20) * x'
    for f in (x -> sum(std(x * x'; dims = 1)), x -> sum(var(tall(x); dims = 1)),
        x -> sum(abs2, sum(tall(x); dims = 1, init = 0.0)),
        x -> sum(abs2, sum(x * x'; dims = 1, init = x[1])),
        x -> sum(abs2, maximum(tall(x); dims = 1, init = -9.0)),
        x -> (r = zeros(1, 4); sum!(r, tall(x)); sum(abs2, r)),
        x -> sum(abs2, skipmissing(x)),
        x -> sum(abs2, skipmissing([x[1], missing, x[3]^2, x[4]])),
        x -> mean(skipmissing([x[1], missing, x[3]^2])),
        x -> x[argmax(x)]^2, x -> (A = x * x'; A[argmin(A)]^2),
        x -> (A = x * x'; sum(abs2, A[argmax(A; dims = 1)])),
        x -> sum(area, Shape[Disk(x[1]), Box(x[2], x[3])]),
        x -> sum(w .* unique([x; x[1:2]]) .^ 2))
        @test check(f)
    end
end

@testset "Base: splatted calls" begin
    for f in (x -> max(x...)^2, x -> min(x...)^2, x -> max(0.5, x...)^2, x -> (+(x...))^2,
        x -> (*(x...))^2, x -> hypot(x...)^3, x -> sum(abs2, vcat(x...)),
        x -> sum(abs2, vcat(map(t -> [t, t^2], x)...)))
        @test check(f)
    end
    @test check_hessian(x -> hypot(x...)^3)
    @test_throws MethodError DI.gradient(x -> max(x[x .> 9]...), REV, X)
end

# Without arrays they give an `Any[]`: Julia does not know the type of the result
@testset "Base: splatted array concatenation" begin
    V = reshape(collect(1.0:8), 2, 4)
    pairs(x) = map(t -> [t, t^2], x)
    for f in (x -> sum(abs2, hcat(pairs(x)...) * w), x -> sum(hcat(pairs(x)...) .* V),
        x -> sum(hcat(pairs(x)...) .^ 2), x -> sum(vcat(pairs(x)...) .* vec(V)),
        x -> sum(w .* vcat(x...) .^ 2), x -> sum(hcat(x...) .^ 2 * w),
        x -> (y = vcat(pairs(x)...);
        s = 0.0;
        for i in eachindex(y)
            s += y[i]^2 * i
        end;
        s))
        @test check(f)
    end
    @test_throws ArgumentError DI.gradient(
        x -> sum(hcat(pairs(x[x .> 9])...) .^ 2), REV, X)
end

@testset "Base: ranges" begin
    line(x) = range(x[1], x[2]; length = 5)
    for f in (x -> sum(abs2, line(x)), x -> line(x)[2]^2, x -> sum(sin.(line(x)) .* (1:5)),
        x -> sum(abs2, collect(line(x))),
        x -> (s = 0.0;
        for t in line(x)
            s += t^2 * x[3]
        end;
        s),
        x -> sum(abs2, range(x[1]; step = x[2], length = 5)),
        x -> sum(abs2, x[1]:(x[2] / 3.1):x[3]), x -> sum(map(t -> t^3, line(x))),
        x -> dot(line(x)[1:4], x), x -> sum(abs2, 2 .* line(x)),
        x -> sum(abs2, x[3] * line(x) .+ x[1]), x -> sum(abs2, line(x) / x[3]),
        x -> sum(abs2, x[3] .- line(x)), x -> first(line(x)) * last(line(x))^2,
        x -> step(line(x))^2, x -> sum(abs2, range(x[1], x[1]; length = 1)),
        x -> sum(abs2, LinRange(x[1], x[2], 5)),
        # A constant range
        x -> (s = sum(x[2] .* (0.1:0.1:0.5));
        for t in 0.0:0.25:1.0
            s += x[1] * t
        end;
        s))
        @test check(f)
    end
    for f in (x -> sum(abs2, line(x)), x -> sum(abs2, x[3] * line(x) .+ x[1]),
        x -> sum(abs2, line(x) / x[3]), x -> step(line(x))^2)
        @test check_hessian(f)
    end
end

@testset "Base: scalar math helpers" begin
    for f in (x -> fma(x[1], x[2], x[3])^2, x -> sum(fma.(x, x, x) .^ 2),
        x -> flipsign(x[1]^2, x[4]) + flipsign(x[2], x[3]),
        x -> sum(flipsign.(x .^ 2, x) .* w), x -> sum(copysign.(x .^ 2, x) .* w),
        x -> sum(mod2pi.(5x) .* w), x -> sum(rem2pi.(5x, RoundNearest) .* w),
        x -> sum(ldexp.(x, 2) .^ 2), x -> sum(round.(Int, x .* 1.1) .* x),
        x -> sum(floor.(Int, x .* 1.1) .* x .^ 2), x -> sum(div.(x .* 3.1, 1.0) .* x))
        @test check(f)
    end
    @test check_hessian(x -> sum(mod2pi.(5x) .^ 2))
end

@testset "Base: cat and sortslices" begin
    for f in (x -> sum(abs2, cat(x * x', 2x * x'; dims = 3)[:, 1, :]),
        x -> sum(w .* cat(x[1:2], ones(1), x[3]; dims = 1) .^ 2),
        x -> sum(abs2, cat(x * x', x; dims = 2)),
        x -> sum(W .* sortslices(x * x'; dims = 1)),
        x -> sum(W .* sortslices(x * x' .+ x; dims = 2, rev = true)))
        @test check(f)
    end
    @test check_hessian(x -> sum(x[1] .* cat(x * x', 2x * x'; dims = 3) .^ 2))
end

@testset "Base: constant memory and static arrays" begin
    for f in (
        x -> (b = [1.0, 2, 4];
        s = 0.0;
        for t in 1:3
            lmul!(1.0 + t, b)
            s += dot(view(x, 1:3), b)
        end;
        s),
        x -> (b = [1.0, 2, 4];
        s = 0.0;
        for t in 1:3
            axpy!(1.0 + t, ones(3), b)
            s += x[1] * b[2] * x[t]
        end;
        s),
        x -> sum([1.0, 2, 3] .* SVector(x[1], x[2], x[3] * x[4])),
        x -> sum(abs2, x[1:3] .* SVector(x[1], x[2], x[4])),
        x -> (k = x[1]; sum((t -> k * t^2).(SVector(x[1], x[2])))))
        @test check(f)
    end
    journal = Float64[]
    f(x, l) = (s = sum(abs2, x); push!(l, s); s)
    @test DI.gradient(f, REV, X, DI.Constant(journal)) ≈ 2X
end

# As in reverse mode, a part without derivative is `nothing`, and a struct that has one becomes a `NamedTuple`
@testset "Base: gradient with respect to an object" begin
    for (f, x, g) in ((t -> t[1]^2 * t[2], (1.0, 2.0), (4.0, 1.0)),
        (t -> t.a^2 * t.b, (a = 1.0, b = 2.0), (a = 4.0, b = 1.0)),
        (area, Box(1.0, 2.0), Box(2.0, 1.0)),
        (t -> t.a^2 * t.b * t.n, Labelled(1.0, 2.0, 3), (a = 12.0, b = 3.0, n = nothing)),
        (t -> t[1][1]^2 * t[2][2], [[1.0], [2.0, 3.0]], [[6.0], [0.0, 1.0]]),
        (t -> sum(abs2, t[1]) * t[2] * t[3], ([1.0, 2.0], 3.0, 1),
            ([6.0, 12.0], 5.0, nothing)))
        for b in (REV, FWD)
            @test DI.value_and_gradient(f, b, x) == (f(x), g)
        end
    end
end

end # module
