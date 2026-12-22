# Every shape of program, in every mode, for every type of number. The reference is a finite difference computed with
# `BigFloat`, so it has far more digits than what is tested.
module MatrixTests

using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder

const R, F = AutoIRDiff(), AutoIRDiffForward()
const FIRST = ["reverse" => R, "forward" => F]
const SECOND = ["forward over reverse" => SecondOrder(F, R),
    "reverse over forward" => SecondOrder(R, F),
    "forward over forward" => SecondOrder(F, F)]
const X = [0.3, 1.2, 0.7]

@noinline squares(x) = x .^ 2
@noinline fill_squares!(y, x) = (for i in eachindex(y)
    y[i] = x[i]^2
end;
y)
@noinline itself(x) = x
@noinline constant(x) = 3
@noinline next_value(x, i = 1) = i > length(x) ? nothing : (x[i], i + 1)
@noinline maybe_twice(x) = (
    x[1] > 5 ? nothing : (x[1]^2, 2), x[2] > 5 ? nothing : (x[2]^2, 3))
@noinline variadic(a, bs...) = a * bs[1] + length(bs)
struct Point{T}
    a::T
    v::Vector{T}
end

mutable struct Shared{T}
    a::T
    v::Vector{T}
    w::Vector{T}
end

const SHAPES = [
    "vector of a number and a constant" => x -> (v = [x[1], 1]; v[1] * v[2] * x[2]^2),
    "tuple of a number and a constant" => x -> (t = (x[1], 1); (t[1]^2 + t[2]) * x[3]),
    "matrix with constants" => x -> sum(abs2, [x[1] 1; 2 x[2]]) * x[3],
    "ifelse" => x -> ifelse(x[1] > 0, x[2]^2 * x[1], x[3]) +
                     ifelse(x[1] > 1, x[1], 2) * x[3],
    "call whose result is ignored" => x -> (y = similar(x);
    fill_squares!(y, x);
    y[1] * y[2] + y[3]),
    "call that returns its argument" => x -> (y = itself(x); y[1] * x[2] * y[3]),
    "call that returns a constant" => x -> constant(x) * x[1]^2 * x[2],
    "variable number of arguments" => x -> variadic(x[1], x[2]^2, x[3], 1),
    "broadcast of tuples with integers" => x -> sum((x[1], 1) .* (x[2]^2, 2)) * x[3],
    "broadcast" => x -> sum(tanh.(x .* x[1]) .* x .+ 1),
    "broadcast in place" => x -> (y = copy(x); y .*= x[1]; y .+= x .^ 2; sum(abs2, y)),
    "loop with a carried array" => x -> (y = x;
    for i in 1:2
        y = y .* x[i]
    end;
    sum(y)),
    "while" => x -> (y = x[1];
    while y < 10
        y = 2y + x[2]^2
    end;
    y * x[3]),
    "break" => x -> (s = zero(x[1]);
    for v in x
        v > 1 && break
        s += v^3
    end;
    s * x[2]),
    "views of views" => x -> (w = [x; squares(x)];
    v = view(view(w, 2:6), 2:4);
    v .*= x[1];
    v[1] * w[4] + sum(w)),
    "growing vector" => x -> (v = [x[1]];
    for i in 1:5
        push!(v, v[i] * x[2])
    end;
    pop!(v) * v[2]),
    "nested arrays" => x -> (v = [x .* 2]; push!(v, v[1] .* x[1]); sum(sum, v)),
    "function that returns `nothing` or a tuple" => x -> (s = zero(x[1]);
    n = next_value(x);
    while n !== nothing
        s += n[1]^2 * x[1]
        n = next_value(x, n[2])
    end;
    s),
    "Dict" => x -> (d = Dict(1 => x[1], 2 => x[2]);
    d[3] = d[1] * x[3];
    d[1] = d[3]^2;
    sum(values(d)) * d[2]),
    "Dict of arrays" => x -> (d = Dict(:a => x .* 2);
    d[:b] = d[:a] .* x[1];
    sum(sum, values(d))),
    "mergewith" => x -> (d = mergewith(*, Dict(1 => x[1], 2 => x[2]), Dict(1 => x[3]^2));
    mergewith!(+, d, Dict(2 => x[1]^2));
    d[1] * d[2]),
    "struct" => x -> (p = Point(x[1]^2, x .* x[2]); p.a * p.v[3] + p.v[1]),
    "closure" => x -> (a = x[1]; sum(map(t -> t^2 * a, x))),
    "assigned in one branch" => x -> (b = x[1] > 0;
    b && (w = (x[1] * x[2], 1));
    b ? w[1]^2 : x[3]),
    "deepcopy" => x -> (y = deepcopy(x .* x[1]); y[1] *= 2; sum(abs2, y)),
    "deepcopy of shared arrays" => x -> (v = x .^ 2;
    w = deepcopy([v, v]);
    w[1][1] *= x[2];
    sum(w[2]) * w[1][1] + v[1]),
    "deepcopy of a mutable struct" => x -> (v = x .^ 2;
    c = deepcopy(Shared(x[1], v, v));
    c.v[1] *= 3;
    c.a *= 2;
    c.a * c.w[1] + sum(c.v) + v[1]),
    "concatenation of numbers and arrays" => x -> sum(abs2, vcat(x, 2, x[1])) +
                                                  sum(hcat(x[2], [x[3] 1]) .^ 3),
    "broadcast of several functions" => x -> sum(sin.(x) .* exp.(x) .+ x .^ 2),
    "indices computed from the loop" => x -> (s = zero(x[1]);
    for i in 1:(length(x) - 1)
        @inbounds s += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
    end;
    s),
    "loop with a step, nested" => x -> (y = copy(x);
    for i in 3:-2:1, j in 1:2
        y[i] = sin(y[i]) * x[j]
    end;
    sum(abs2, y)),
    "cholesky" => x -> (C = cholesky(Symmetric(x * x' + I));
    logdet(C) + sum(C \ x) + sum(abs2, C.L \ x)),
    "lu" => x -> (L = lu(x * x' + I + [0 1 0; 0 0 1; 0 0 0]);
    det(L) * sum(L \ x) + sum(L' \ x)),
    "mod and rem" => x -> mod(3x[1]^2, 2) * x[2] + rem(7x[3]^2, x[2])
]

function fd_gradient(f, x, h)
    map(eachindex(x)) do i
        e = zero(x)
        e[i] = h
        (f(x + e) - f(x - e)) / 2h
    end
end
function fd_hessian(f, x, h)
    stack(map(eachindex(x)) do i
        e = zero(x)
        e[i] = h
        (fd_gradient(f, x + e, h) - fd_gradient(f, x - e, h)) / 2h
    end)
end

# The same buffers are used twice, at two points
function check_gradient(f, backend, x, tol)
    prep = DI.prepare_gradient(f, backend, x)
    for y in (x, x .+ 1 // 16)
        g = DI.gradient(f, prep, backend, y)
        eltype(g) === eltype(x) || return false
        isapprox(g, fd_gradient(f, big.(y), big"1e-20"); rtol = tol) || return false
    end
    return true
end

@testset "Shapes, modes and numbers" begin
    @testset "$name" for (name, f) in SHAPES
        @testset "$mode" for (mode, backend) in FIRST
            @test check_gradient(f, backend, X, 1e-9)
            @test check_gradient(f, backend, Float32.(X), 1.0f-3)
            @test check_gradient(f, backend, big.(X), 1e-30)
        end
        H = fd_hessian(f, big.(X), big"1e-15")
        @testset "$mode" for (mode, backend) in SECOND
            @test DI.hessian(f, backend, X)≈H rtol=1e-8
        end
    end
end

#=============================================================================
 Objects that are not assigned when a loop or a branch starts
=============================================================================#

# The type of `w` is only known by a union: its static parameters are computed when the program runs
function undefined_union(x)
    local w
    for i in 1:3
        if i == 2
            w = x[1] > 0 ? [x[2]] : [1]
        elseif i == 3
            w = vcat(w, x[1])
        end
    end
    return sum(w) * x[1]
end
function undefined_array(x)
    local w
    for i in 1:3
        i == 1 && (w = x .* 2)
        i > 1 && (w = w .* x[i])
    end
    return sum(w)
end
function undefined_nested(x)
    vs = Vector{Vector{eltype(x)}}(undef, 2)
    for i in 1:2
        vs[i] = x .* i
    end
    push!(vs, vs[1] .* x[2])
    return sum(sum, vs)
end

@testset "Values without a definition" begin
    @testset "$f" for f in (undefined_union, undefined_array, undefined_nested)
        for (_, backend) in FIRST
            @test check_gradient(f, backend, X, 1e-9)
        end
        for (_, backend) in SECOND
            @test DI.hessian(f, backend, X)≈fd_hessian(f, big.(X), big"1e-15") rtol=1e-8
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

@testset "Functions of one number, $(typeof(x))" for x in (1.3, big"1.3")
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
@testset "Evaluations of the function" begin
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

# The variables of these loops get a derivative one after the other, in any order
@testset "Order of the variables of a loop" begin
    loops = (
        x -> (d = x[1];
        c = b = a = 0.0;
        while abs(a) < 5
            a += b
            b += c * x[2]
            c += d
        end;
        a + 10b + 100c + 1000d),
        x -> (a = b = c = 0.0;
        d = x[1];
        while abs(a) < 5
            a += b
            b += c * x[2]
            c += d
        end;
        a + 10b + 100c + 1000d),
        x -> (a = b = c = 0.0;
        d = x[1];
        for _ in 1:9
            a += b
            b += c * x[2]
            c += d
            c > 3 && break
        end;
        a + 10b + 100c + 1000d))
    x = [0.7, 1.3]
    for f in loops
        g = fd_gradient(f, x, 1e-6)
        H = reduce(hcat,
            [(DI.gradient(f, R, x + h) - DI.gradient(f, R, x - h)) / 2e-6
             for h in ([1e-6, 0], [0, 1e-6])])
        for (_, b) in FIRST
            @test DI.gradient(f, b, x)≈g rtol=1e-6
        end
        for (_, b) in SECOND
            @test DI.hessian(f, b, x)≈H rtol=1e-5
        end
    end
end

# One product gives both terms of the derivative of `A * A'`: same matrix, same shadow, and nothing else
@testset "Product of a matrix and its own adjoint" begin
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

@testset "Broadcast into a view that repeats an index" begin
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

@testset "Squared norm of a view" begin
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
