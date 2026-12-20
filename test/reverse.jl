# Reverse-mode gradients compared with ForwardDiff, on programs that combine arrays, control flow, closures
# and structs. Most of them once returned a wrong gradient.
module ReverseTests

using IRDiff, ForwardDiff, LinearAlgebra, StaticArrays, Test
import DifferentiationInterface as DI, ChainRulesCore

struct Affine{T}
    a::T
    b::T
end
(m::Affine)(t) = m.a * t + m.b
struct Layer{V}
    w::V
end
(m::Layer)(t) = sum(m.w .* t)
mutable struct State{T}
    a::T
    v::Vector{T}
end

const A = [1.0 2 3; 4 5 7; 7 8 10]
const x0 = [0.3, 1.2, 0.7]

@noinline call_twice(f, x) = f(x) + f(2x)
@noinline both(x) = (x[1]^2, x .* x[2])
@noinline squares(x) = x .^ 2
@noinline named(x) = (; a = x .+ 1, b = x[1])
@noinline double!(y) = (y .*= 2; y)
factorial_power(n, x) = n == 0 ? one(x) : x * factorial_power(n - 1, x)

const LOOPS = [
    "array carry" => x -> (y = copy(x);
    for i in 1:3
        y = y .* 2.0
    end;
    sum(y)),
    "array carry and captured array" => x -> (y = copy(x);
    for i in 1:3
        y = y .* x
    end;
    sum(y)),
    "array carry and element" => x -> (y = copy(x);
    for i in 1:3
        y = y .* x[i]
    end;
    sum(y)),
    "last value" => x -> (s = 0.0;
    y = copy(x);
    for i in 1:3
        y = y .* 2.0
        s = sum(y)
    end;
    s),
    "sum of values" => x -> (s = 0.0;
    y = copy(x);
    for i in 1:3
        y = y .* 2.0
        s += sum(y)
    end;
    s),
    "fed back" => x -> (s = 0.0;
    for i in 1:3
        y = x .+ s
        s = sum(y)
    end;
    s),
    "array in the body" => x -> (s = 0.0;
    for i in 1:3
        y = x .* 2.0
        s += sum(y)
    end;
    s),
    "array first assigned in the loop" => x -> (y = x;
    for i in 1:2
        y = x .* 2
    end;
    sum(y)),
    "array from a branch" => x -> (y = x;
    if x[1] > 0
        y = x .* 2
    end;
    sum(y)),
    "swap" => x -> (y = x;
    z = x .* 3;
    for i in 1:3
        t = y
        y = z
        z = t
    end;
    sum(y .* [1, 2, 3])),
    "break" => x -> (s = 0.0;
    for i in 1:length(x)
        x[i] > 1 && break
        s += x[i]^2
    end;
    s),
    "tuple in the body" => x -> (s = 0.0;
    for i in 1:3
        t = (x[i], s)
        s = sum(t .* t)
    end;
    s)
]

const BROADCASTS = [
    "scalars" => x -> x[1] .* x[2],
    "scalar immutable struct" => x -> (m = Affine.(x[1], x[2]); m.a^2 + 3m.b),
    "nested scalars" => x -> (x[1] .+ 1.0) .* x[2],
    "active scalar" => x -> sum(x .* x[1]),
    "active scalars" => x -> sum(tanh.(x .* x[1]) .* x[2] .+ x[3]),
    "scalars with a constant array" => x -> sum((x[1] .+ x[2]) .* [1.0, 2.0]),
    "one element" => x -> only(x[1] .* [2.0] .+ x[2]),
    "Ref" => x -> sum(Ref(x[1]) .* x),
    "outer product" => x -> sum((x .* x') .* x[1]),
    "tuple" => x -> sum((x[1], x[2]) .* x[3]),
    "tuples" => x -> sum(sin.((x[1], x[2])) .* (2.0, x[3])),
    "tuple with an integer" => x -> sum((x[1], 2) .* x[3]),
    "tuple and vector" => x -> sum(x .* (1.0, x[1], 2.0)),
    "tuple and matrix" => x -> sum((x * x') .* (x[1], x[2], 1.0)),
    # `Union{Matrix{Any}, Matrix{Float64}}` for the compiler
    "matrix and tuple with an integer" => x -> sum((x * x') .* (x[1], x[2], 1)),
    "map over a tuple" => x -> (t = (x[1]^2, x[2]); u = map(sin, t); u[1] * u[2])
]

const CLOSURES = [
    "broadcast" => x -> (a = x[1]; sum((t -> t * a + a^2).(x))),
    "nested broadcast" => x -> (a = x[1]; sum((t -> t * a).(x .* 2) .+ x[3])),
    "in-place broadcast" => x -> (y = copy(x); a = x[2]; y .= (t -> t * a).(y); sum(y)),
    "captured array" => x -> (a = x .* 2; sum((i -> a[i] * 2).(1:3))),
    "map" => x -> (a = x[1]; sum(map(t -> t * a, x))),
    "map of a function" => x -> sum(map(sin, x)),
    "map of two arrays" => x -> sum(map(*, x, x)),
    "sum" => x -> (a = x[1]; sum(t -> t * a, x)),
    "mapreduce" => x -> mapreduce(t -> t^2, +, x),
    "mapreduce max" => x -> mapreduce(abs2, max, x),
    "comprehension" => x -> sum([x[i] * x[1] for i in 1:3]),
    "generator" => x -> sum(t * x[1] for t in x),
    "not inlined" => x -> (a = x[1]; call_twice(t -> a * sin(t) * x[2], x[3])),
    "callable struct" => x -> (m = Affine(x[1], x[2]); m(x[3])),
    "broadcast of a callable struct" => x -> (m = Affine(x[1], x[2]); sum(m.(x))),
    "callable struct with an array" => x -> (m = Layer(x .^ 2); m(x[1]) + m(2.0))
]

const CALLS = [
    "mutable struct" => x -> (m = State(x[1], copy(x));
    m.a *= x[2];
    m.v[1] = m.a;
    sum(m.v) *
    m.a),
    "returns an array" => x -> sum(squares(x) .* x),
    "returns a tuple" => x -> (t = both(x); t[1] * sum(t[2])),
    "returns a tuple, array used" => x -> sum(both(x)[2]),
    "returns a tuple, number used" => x -> both(x)[1],
    "returns a named tuple" => x -> (n = named(x); sum(n.a) * n.b),
    "returns its argument" => x -> (y = x .* x; z = double!(y); sum(z .* y))
]

const ARRAYS = [
    "quadratic form" => x -> x' * A * x,
    "dot" => x -> dot(x, A, x),
    "row times matrix" => x -> sum((x' * A) .^ 2),
    "adjoint times vector" => x -> sum((A .* x)' * x),
    "scaled" => x -> sum(x[1] * x),
    "Diagonal" => x -> sum(Diagonal(x) * x),
    "Symmetric" => x -> sum(Symmetric(A .* x) * x),
    "UpperTriangular" => x -> sum(UpperTriangular(A .* x) * x),
    "solve" => x -> sum((A .+ Diagonal(x)) \ x),
    "det" => x -> det(A .+ x),
    "inv" => x -> sum(inv(A .+ x .* x')),
    "sum dims" => x -> sum(sum(A .* x; dims = 1) .^ 2),
    "maximum dims" => x -> sum(maximum(A .* x; dims = 2) .* x),
    "prod dims" => x -> sum(prod(A .* x; dims = 1)),
    "sum init" => x -> sum(x; init = 1.0)^2,
    "hcat" => x -> sum(hcat(x, x .^ 2) * [1.0, 2.0]),
    "vcat" => x -> sum(vcat(x, x[1]) .^ 2),
    "view and reshape" => x -> sum(view(x, 1:2) .* x[3]) + sum(reshape(x, 1, 3) .* x[1])
]

@noinline add_squares!(w, v) = (for i in eachindex(v)
    w[i] += v[i]^2
end;
nothing)
@noinline weighted!(t, v) = (for i in 1:3
    t[1][i] = v[i] * t[2][i]
end;
nothing)
const MUTATING_CALLS = [
    "two calls" => x -> (w = zero(x); add_squares!(w, x); add_squares!(w, 2x); w[1] * w[2]),
    "same array twice" => x -> (w = zero(x); add_squares!(w, x); add_squares!(w, w); sum(w)),
    "views of one array" => x -> (w = zeros(eltype(x), 6);
    add_squares!(view(w, 1:3), x);
    add_squares!(view(w, 4:6), view(w, 1:3));
    sum(w)),
    "array in a closure" => x -> (w = zero(x);
    g = @noinline(v->(for i in 1:3
        w[i] += v[i]^2
    end;
    nothing));
    @noinline(g(x));
    sum(w)),
    "array in a tuple" => x -> (w = zero(x); weighted!((w, x), x); sum(w)),
    "same array in a tuple" => x -> (w = copy(x); weighted!((w, w), w); sum(w)),
    "constant array in a tuple" => x -> (w = zero(x); weighted!((w, A), x); sum(w)),
    "view of a view" => x -> (w = [x; x .^ 2];
    v = view(view(w, 2:6), 2:4);
    v .*= x[1];
    v[1] * w[4] + sum(w)),
    "vector moved by push!" => x -> (w = [x[1], x[2]];
    for i in 1:10
        push!(w, w[i] * x[2] + w[end])
    end;
    w[1] * w[end] * pop!(w)),
    "assigned in one branch" => x -> (b = x[1] > 0;
    if b
        w = [(x[2], 1)]
    end;
    b ? w[1][1]^2 : x[1])
]

const NESTED_ARRAYS = [
    "tuples" => x -> sum(p -> p[1] * p[2], tuple.(x, x .^ 2)),
    "tuples with integers" => x -> (v = [(x[i], i) for i in 1:3];
    s = 0.0;
    for (a, k) in v
        s += a^2 * k
    end;
    s),
    "named tuples" => x -> (v = [(a = x[1], b = x[2])]; v[1].a * v[1].b),
    "comprehension" => x -> (vs = [x .* i for i in 1:3]; dot(vs[1], vs[2]) + sum(vs[3])),
    "sum of sums" => x -> sum(sum, [x .* i for i in 1:3]),
    "iteration" => x -> (s = 0.0;
    for v in [x[1:2] .* 2, x[2:3]]
        s += v[1] * v[2]
    end;
    s),
    "mutated element" => x -> (vs = [zeros(eltype(x), 2) for _ in 1:2];
    vs[1][1] = x[1] * x[2];
    vs[2] .= x[2:3] .* vs[1][1];
    sum(vs[1]) + sum(vs[2])),
    "replaced element" => x -> (vs = [x, x .^ 2];
    w = vs[1];
    vs[1] = vs[2] .* w;
    sum(vs[1]) *
    w[1]),
    "replaced elements in a loop" => x -> (vs = [x, x .^ 2];
    for i in 1:3
        vs[1] = vs[1] .* vs[2]
        vs[2] = vs[1] .+ x
    end;
    sum(vs[1]) + sum(vs[2])),
    "push! of numbers" => x -> (v = eltype(x)[];
    for a in x
        push!(v, a^2)
    end;
    sum(v) * v[2]),
    "push! and pop!" => x -> (v = eltype(x)[];
    for a in x
        push!(v, a^2)
    end;
    s = pop!(v);
    s * v[1]),
    "push! of arrays" => x -> (vs = Vector{eltype(x)}[];
    for i in 1:3
        push!(vs, x .* i)
    end;
    s = 0.0;
    for v in vs
        s += sum(v)
    end;
    s)
]

@noinline trailing(a, bs...) = a * bs[1] * length(bs) + bs[end]^2
const NUMBERS = [
    "integer start" => x -> (s = 0;
    for v in x
        s += v^2
    end;
    s),
    "integer replaced by an element" => x -> (s = 0;
    for i in 1:3
        s = i == 2 ? x[i] : s
    end;
    s * x[1]),
    "integer maximum" => x -> (m = 0;
    for v in x
        m = max(m, v)
    end;
    m * x[1]),
    "integer exponent" => x -> (n = 3; x[1]^n),
    "sincos" => x -> sincos(x[1])[2] * x[2],
    "variable number of arguments" => x -> trailing(x[1], x[2], x[3], x[1])
]

const STATIC_ARRAYS = [
    "broadcast" => x -> (v = SVector(x[1], x[2]); sum(v .^ 2) * x[3]),
    "product" => x -> (v = SVector{3}(x); sum((SMatrix{3,3}(A) * v) .* v)),
    "loop" => x -> (v = zero(SVector{2,eltype(x)});
    for i in 1:2
        v = v + SVector(x[i], x[i + 1] * x[1])
    end;
    norm(v)),
    "array of vectors" => x -> (vs = [SVector(x[1], x[2]), SVector(x[2], x[3])];
    w = sum(vs);
    w[1] *
    w[2])
]

const SVEC = SVector(0.3, 1.2)

@testset "Reverse mode against ForwardDiff" begin
    @testset "$group" for (group, cases) in (
        "Loops" => LOOPS, "Broadcasts" => BROADCASTS, "Closures" => CLOSURES,
        "Calls" => CALLS, "Arrays" => ARRAYS,
        "Calls that modify their arguments" => MUTATING_CALLS, "Nested arrays" => NESTED_ARRAYS,
        "Numbers" => NUMBERS, "Static arrays" => STATIC_ARRAYS)
        @testset "$name" for (name, f) in cases
            @test DI.gradient(f, AutoIRDiff(), x0) ≈ ForwardDiff.gradient(f, x0)
        end
    end
    @testset "Functions with a rule, called directly" begin
        for f in (sin, exp, log, tanh, sqrt, abs, abs2, inv, cbrt, identity)
            @test DI.derivative(f, AutoIRDiff(), 0.7) ≈ ForwardDiff.derivative(f, 0.7)
        end
        for f in (sum, prod, norm, maximum, first)
            @test DI.gradient(f, AutoIRDiff(), x0) ≈ ForwardDiff.gradient(f, x0)
        end
        @test DI.gradient(det, AutoIRDiff(), A) ≈ ForwardDiff.gradient(det, A)
        for f in (copy, cumsum, reverse, sort)
            @test DI.jacobian(f, AutoIRDiff(), x0) ≈ ForwardDiff.jacobian(f, x0)
        end
    end
    @testset "Arguments" begin
        @test DI.gradient(xs -> sum(abs2, xs[1]) + xs[2][1] * xs[1][2],
            AutoIRDiff(), [[1.0, 2.0], [3.0]]) ==
              [[2.0, 7.0], [2.0]]
        f = (x, ys...) -> sum(x) * ys[1] + ys[2][1] * x[2]
        @test DI.gradient(f, AutoIRDiff(), x0, DI.Constant(2.0), DI.Constant([3.0, 4.0])) ≈
              [2, 5, 2]
        g = DI.gradient(v -> sum(v .^ 2) * v[1], AutoIRDiff(), SVEC)
        @test g isa SVector{2,Float64} &&
              g ≈ ForwardDiff.gradient(v -> sum(v .^ 2) * v[1], SVEC)
    end
    @testset "rrule_via_ad" begin
        y, pullback = ChainRulesCore.rrule_via_ad(
            IRDiff.IRDiffRuleConfig(), (x, a) -> a * sum(abs2, x), x0, 2.0)
        @test y ≈ 2sum(abs2, x0)
        _, dx, da = pullback(1.0)
        @test dx ≈ 4x0 && da ≈ sum(abs2, x0)
    end
    @testset "Several cotangents, calls of other functions" begin
        f(x) = [sum(squares(x)), sum(squares(2x) .* x), first(both(x))]
        @test DI.jacobian(f, AutoIRDiff(), x0) ≈ ForwardDiff.jacobian(f, x0)
        tx = DI.pullback(f, AutoIRDiff(), x0, ([1.0, 0, 0], [1.0, 0, 0]))
        @test tx[1] ≈ tx[2] ≈ ForwardDiff.jacobian(f, x0)[1, :]
    end
    # Never a silent zero nor an endless compilation
    @test_throws ArgumentError DI.gradient(x -> factorial_power(3, x[1]), AutoIRDiff(), x0)
end

# Static arrays and the wrappers of static arrays, which are values: no shadow. Each one was a silent zero or an error.
const S3 = @SMatrix [2.0 0.3 0.1; 0.2 3.0 0.4; 0.1 0.5 4.0]
const STATIC_VALUES = [
    "Diagonal getindex" => x -> (D = Diagonal(SVector{3}(x)); D[1, 1] * D[2, 2] + D[3, 3]),
    "SMatrix + Diagonal" => x -> sum(S3 + Diagonal(SVector{3}(x))),
    "inverse" => x -> sum(inv(S3 + Diagonal(SVector{3}(x)))),
    "adjoint" => x -> (a = SVector{3}(x)'; a[1, 2] * a[3] + parent(a)[1]),
    "transpose" => x -> transpose(SVector{3}(x))[1, 3] * x[2],
    "Symmetric" => x -> Symmetric(SMatrix{2,2}(x[1], x[2], x[2], x[3]))[1, 2] * x[1],
    "broadcast with a number" => x -> sum(S3 .* x[1]) + sum(SVector{3}(x) .* x[2]),
    "broadcast with an adjoint" => x -> sum(S3 .* SVector{3}(x)') + det(S3 .* x'),
    "product" => x -> (M = S3 .* x[1]; sum(M * M') + x[2])
]

@testset "Static arrays in every mode" begin
    FR = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff())
    @testset "$name" for (name, f) in STATIC_VALUES
        g = ForwardDiff.gradient(f, x0)
        @test DI.gradient(f, AutoIRDiff(), x0) ≈ g
        @test DI.gradient(f, AutoIRDiffForward(), x0) ≈ g
        @test DI.hessian(f, FR, x0) ≈ ForwardDiff.hessian(f, x0)
    end
end

end # module
