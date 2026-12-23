# Reverse-mode gradients compared with ForwardDiff, on programs that combine arrays, control flow, closures
# and structs. Most of them once returned a wrong gradient.
module ReverseTests

using IRDiff, ForwardDiff, LinearAlgebra, StaticArrays, Test
import DifferentiationInterface as DI, ChainRulesCore
import JLArrays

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

# The inner loop does not run as many times as the outer one: the number of its iterations is recorded
function while_in_for(x)
    s = zero(eltype(x))
    for i in eachindex(x)
        z = x[i]
        while z < 3
            z = z * z + 1
        end
        s += z
    end
    return s
end
function newton_in_for(x)
    y = similar(x)
    for i in eachindex(x)
        a = 2 + x[i]
        z = one(a)
        while abs(z^2 - a) > 1e-12
            z = (z + a / z) / 2
        end
        y[i] = z
    end
    return sum(y)
end
function while_in_while(x)
    s = zero(eltype(x))
    i = 1
    while i <= length(x)
        z, j = x[i], 0
        while z < 3
            z = z * z + 1
            j += 1
        end
        i += 1 + j % 2
        s += z * j
    end
    return s
end
function while_with_mutation(x)
    y = copy(x)
    for i in eachindex(x)
        k = i
        while k < 3 * length(x)
            y[mod1(k, length(x))] *= x[i]
            k += 2
        end
    end
    return sum(y)
end
function while_in_two_loops(x)
    s = zero(eltype(x))
    for i in eachindex(x), j in 1:2
        z = x[i] * j
        while z < 3
            z = z + 1 / z
        end
        s += z * x[j]
    end
    return s
end
const NESTED_WHILE = [
    "in a counted loop" => while_in_for, "Newton iteration" => newton_in_for,
    "in another `while`" => while_in_while, "with a mutation" => while_with_mutation,
    "in two counted loops" => while_in_two_loops
]

@testset "Reverse mode against ForwardDiff" begin
    @testset "$group" for (group, cases) in (
        "Loops" => LOOPS, "Broadcasts" => BROADCASTS, "Closures" => CLOSURES,
        "Calls" => CALLS, "Arrays" => ARRAYS,
        "Calls that modify their arguments" => MUTATING_CALLS, "Nested arrays" => NESTED_ARRAYS,
        "Numbers" => NUMBERS, "Static arrays" => STATIC_ARRAYS,
        "Nested `while`" => NESTED_WHILE)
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

#=============================================================================
 Chantiers B1 / B2 / B3 (agent fix B) — tests de régression préfixés
=============================================================================#

const B_REV = AutoIRDiff(chainrules_fallback = false)
const B_FWD = AutoIRDiffForward(chainrules_fallback = false)

# --- Helpers B1 (formes de sortie) ---
B_f_int(x::Int) = x == 1 ? 0 : 2 * (x - 1)
B_f_lit(x) = x == 1 ? 0 : 2 * (x - 1)
B_f_mix(x) = x == 1.0 ? 0 : 2.0 * (x - 1.0)
B_f_crash(x::Int) = x == 0 ? 0 : (x,)
B_f_crash_nb(x::Int) = (x,)
B_f_itup(x::Float64) = (1, 2)
B_f_itup_float(x::Float64) = (1.0, 2.0)
B_f_intup_float(x::Float64) = (a = 1.0, b = 2.0)
B_f_tup(x::Float64) = (x, 2.0 * x)
B_f_vec(x::Float64) = [x, 2.0 * x]
B_f_nt(x::Float64) = (a = x, b = 2.0 * x)
B_f_u(x::Float64) = x == 0.0 ? 0.0 : (x,)

# --- Helpers B2 (signed zero / compteur) ---
B_f_inv(x) = 1.0 / x
B_f_inv_br(x) = x >= 0.0 ? 1.0 / x : 0.0
B_f_sub(x) = 1.0 / x - 1.0 / x
B_f_add(x) = 1.0 / x + 1.0 / x
const B_COUNTER = Ref(0)
B_bump!() = (B_COUNTER[] += 1; nothing)
B_g_nb(x) = (B_bump!(); 1.0 / x)
B_g_br(x) = x >= 0.0 ? (B_bump!(); 1.0 / x) : (B_bump!(); 0.0)
B_h_nb(x) = (B_bump!(); 1.0 / x[1])
B_h_br(x) = x[1] >= 0.0 ? (B_bump!(); 1.0 / x[1]) : (B_bump!(); 0.0)

# --- Helpers B3 (MAIN-14 / récursion / ccall) ---
function B_make_many(n; redundant = true)
    arm = redundant ? "0.0" : "1.0"
    body = join(
        ["    a$k = x == $(Float64(k)) ? $arm : 2.0 * (x - $(Float64(k)))"
         for k in 1:n],
        "\n")
    ret = join(["a$k" for k in 1:n], " + ")
    fname = Symbol("B_f_many_", n, redundant ? "_r" : "_n")
    eval(Meta.parse("function $fname(x::Float64)\n$body\n    return $ret\nend"))
    return Base.invokelatest(getfield, @__MODULE__, fname)
end
function B_f_recur(x, n)
    n <= 0 && return x == 1.0 ? 0.0 : 2.0 * (x - 1.0)
    return B_f_recur(x, n - 1) + 1.0
end
B_f_r(x) = B_f_recur(x, 3)
B_f_mr(x) = mapreduce(i -> x^i, +, 1:5)
B_f_fib(n) = n <= 1 ? Float64(n) : B_f_fib(n - 1) + B_f_fib(n - 2)
B_f_fibx(x) = B_f_fib(6) * x
function B_f_recur_rule(x, n)
    n <= 0 && return x == 1.0 ? 0.0 : 2.0 * (x - 1.0)
    return B_f_recur_rule(x, n - 1) + 1.0
end
function ChainRulesCore.rrule(::typeof(B_f_recur_rule), x, n)
    y = B_f_recur_rule(x, n)
    pullback(dy) = (dy, x == 1.0 ? zero(dy) : 2.0 * dy, 0.0)
    return y, pullback
end
B_f_rr(x) = B_f_recur_rule(x, 3)
B_f_ccall(x) = x == 1.0 ? 0.0 : ccall(:sqrt, Float64, (Float64,), x)
B_f_cint(x) = x == 1 ? 0 : ccall(:abs, Int, (Int,), x)

# --- Helpers B3 foreigncall (défaut Enzyme + handlers sémantiques) ---
# Sondes miroir de /tmp/enzyme_iddict_probe_modes.jl (mesures Enzyme 0.13.224 du parent).
B_f_iddict_get(x) = begin
    d = IdDict{Any,Float64}()
    d[:a] = x
    d[:a]
end
B_f_iddict_values(x) = begin
    d = IdDict{Any,Float64}()
    d[:a] = x
    sum(values(d))
end
B_f_dict_values(x) = begin
    d = Dict{Any,Float64}()
    d[:a] = x
    sum(values(d))
end
# Miroir de test/dict_bigfloat.jl « IdDict: arrays as keys and values » : le hessian
# SecondOrder(F, R) compile la machinerie d'ombre IdDict avec le forward externe, où
# `jl_eqtable_nextind` siège dans des chemins jamais exécutés (handler `:lazy` requis
# pour que ça compile ; sans lui, ArgumentError compile-time — vérifié par sonde DBG).
B_f_iddict_arrays(x) = begin
    d = IdDict{Any,Vector{Float64}}()
    d[x] = x .^ 2
    d[:a] = x .* 2
    d[:a][1] *= x[3]
    sum(d[x] .* d[:a]) + sum(deepcopy(IdDict(:a => x .^ 3))[:a])
end
# Différences finies centrées (même schéma que test/dict_bigfloat.jl).
function B_fd_gradient(f, x, h)
    [(f(x + h * e) - f(x - h * e)) / 2h for e in eachcol(Matrix(I, length(x), length(x)))]
end
function B_fd_hessian(f, x, h)
    stack((B_fd_gradient(f, x + h * e, h) - B_fd_gradient(f, x - h * e, h)) / 2h
    for e in eachcol(Matrix(I, length(x), length(x))))
end

# --- Helpers B3 MAIN-15 (override ciblé de Base.mapreduce_impl) ---
# Valeurs sensibles à l'arrondi (sin) pour que l'ordre de summation compte.
const B_MR_A100 = [sin(i * 0.7) + i * 1e-3 for i in 1:100]
struct B_MRPoint
    a::Float64
    b::Float64
end
const B_MR_PTS = [B_MRPoint(sin(i * 0.7) + i * 1e-3, i * 0.01) for i in 1:50]

B_mr_mwe(x) = mapreduce(i -> x^i, +, 1:5)  # MWE du chantier (primal 62.0, dérivée 129.0 à x=2)
B_mr_r16(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * x, +, 1:16)
B_mr_r64(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * x, +, 1:64)
B_mr_r65(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * x, +, 1:65)
B_mr_r100(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * x, +, 1:100)
B_mr_r1024(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * x, +, 1:1024)
B_mr_r1025(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * x, +, 1:1025)
B_mr_p16(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3) * x, *, 1:16)
B_mr_p64(x) = mapreduce(i -> (sin(i * 0.7) + i * 1e-3) * x, *, 1:64)
B_mr_view(x) = mapreduce(t -> t^2 + 0.1 * x, +, view(B_MR_A100, 11:90))
B_mr_struct(x) = mapreduce(p -> p.a * x + p.b, +, view(B_MR_PTS, 1:40))
B_mr_reshaped(x) = mapreduce(t -> t^2 + 0.1 * x, +, reshape(B_MR_A100, 10, 10))
B_mr_dense(x) = mapreduce(t -> t^2, +, x)  # vecteur dense : chemin 3-arg préexistant

# Tableau à getindex compté, pour vérifier nombre/ordre des appels (contrat parent).
struct B_MRCounted{T} <: AbstractVector{T}
    data::Vector{T}
    gi::Base.RefValue{Int}
end
Base.size(c::B_MRCounted) = size(c.data)
Base.IndexStyle(::Type{<:B_MRCounted}) = IndexLinear()
function Base.getindex(c::B_MRCounted, i::Int)
    c.gi[] += 1
    return c.data[i]
end
const B_MR_GI = Ref(0)
const B_MR_FC = Ref(0)
const B_MR_OPC = Ref(0)
function B_mr_counted(x)
    mapreduce(t -> (B_MR_FC[] += 1; t^2 + 0.1 * x),
        (a, b) -> (B_MR_OPC[] += 1; a + b), B_MRCounted(B_MR_A100[1:20], B_MR_GI))
end

# --- Helpers B3 MAIN-15 refonte (boucles IRS génériques, arbitrage parent « reset ») ---
B_mr_vec(x) = mapreduce(v -> v * x, +, [1.0, 2.0, 3.0])
B_mr_mat(x) = mapreduce(v -> v * x, +, [1.0 2.0; 3.0 4.0])
B_mr_gen(x) = mapreduce(i -> x^i, +, (i for i in 1:5))
B_mr_tuple(x) = mapreduce(v -> v * x, +, (1.0, 2.0, 3.0))
B_mr_nt(x) = mapreduce(v -> v * x, +, (a = 1.0, b = 2.0))
struct B_MRIter
    n::Int
end
Base.iterate(it::B_MRIter, s::Int = 1) = s > it.n ? nothing : (Float64(s), s + 1)
Base.IteratorEltype(::Type{B_MRIter}) = Base.HasEltype()
Base.eltype(::Type{B_MRIter}) = Float64
B_mr_custom(x) = mapreduce(v -> v * x, +, B_MRIter(3))
B_mr_product(x) = mapreduce(X -> X[1] * X[2], +, Iterators.product(x, x))  # x::Vector
B_mr_empty(x) = mapreduce(v -> v * x, +, Float64[])
B_mr_empty_init(x) = mapreduce(v -> v * x, +, Float64[]; init = 1.5)
B_mr_singleton(x) = mapreduce(v -> v * x, +, [2.0])
B_mr_init(x) = mapreduce(v -> v * x, +, [1.0, 2.0]; init = 10.0)
B_mr_init_gen(x) = mapreduce(i -> x^i, +, (i for i in 1:3); init = 100.0)
B_mr_vec1025(x) = mapreduce(v -> v * x, +, collect(1.0:1025.0))
B_mr_vec2000(x) = mapreduce(v -> sin(v * x), +, collect(1.0:2000.0))
B_mr_sum_gen(x) = sum(i -> x^i, (i for i in 1:5))   # transitif : mapreduce dans le corps de sum
B_mr_reduce_range(x) = reduce(+, [x, 2x, 3x])         # transitif : mapreduce dans le corps de reduce
B_mr_num(x) = mapreduce(v -> v * x, +, 3.0)           # scalaire : méthode Base dédiée (garde exclut)
B_mr_fd(f, x, h = 1e-5) = (f(x + h) - f(x - h)) / 2h    # différences finies centrées
function B_mr_ulp(a, b)
    abs(reinterpret(Int64, reinterpret(UInt64, a)) -
        reinterpret(Int64, reinterpret(UInt64, b)))
end

@testset "B1: robustesse reverse — MAIN-4/8/9, tuples, formes de sortie" begin
    # MAIN-4 : entrée Int, point de branche → 0 (plus de MethodError interne).
    @test DI.derivative(B_f_int, B_REV, 1) == 0
    # MAIN-8 : littéraux entiers → 0.0 (plus de TypeError interne).
    @test DI.derivative(B_f_lit, B_REV, 1.0) === 0.0
    # MAIN-9 : retour mixte Int/Float64 → 0.0.
    @test DI.derivative(B_f_mix, B_REV, 1.0) === 0.0

    # CRASH-1 reverse : MethodError `iterate(::Nothing)` sur main → désormais explicite.
    @test DI.derivative(B_f_crash, B_REV, 0) == 0
    @test_throws ArgumentError DI.derivative(B_f_crash, B_REV, 1)
    @test_throws ArgumentError DI.derivative(B_f_crash_nb, B_REV, 0)

    # Sortie tuple inactive : ArgumentError explicite (pas de `nothing`/0.0 silencieux).
    @test_throws ArgumentError DI.derivative(B_f_itup, B_REV, 1.0)
    # Tuple constant à éléments flottants : son TYPE est actif même si sa valeur ne dépend
    # pas de x. Il doit suivre le même refus non scalaire, y compris après préparation.
    @test_throws ArgumentError DI.derivative(B_f_itup_float, B_REV, 1.0)
    @test_throws ArgumentError DI.derivative(B_f_intup_float, B_REV, 1.0)
    @test_throws ArgumentError DI.value_and_derivative(B_f_itup_float, B_REV, 1.0)
    prep_itup_float = DI.prepare_derivative(B_f_itup_float, B_REV, 1.0)
    @test_throws ArgumentError DI.derivative(B_f_itup_float, prep_itup_float, B_REV, 1.0)
    # Sorties tuple/NamedTuple actives sur le chemin à seed par défaut : ArgumentError
    # explicite et documenté (plus de 0.0 silencieux ni de TypeError interne ; sur main
    # c'était un MethodError/TypeError interne). Les sorties ARRAY sont déléguées au
    # fallback DI (comportement préexistant, scénarios DIT derivative) : elles marchent.
    @test_throws ArgumentError DI.derivative(B_f_tup, B_REV, 1.0)
    @test DI.derivative(B_f_vec, B_REV, 1.0) == DI.derivative(B_f_vec, B_FWD, 1.0)
    @test DI.derivative(B_f_vec, B_REV, 1.0) == [1.0, 2.0]
    @test_throws ArgumentError DI.derivative(B_f_nt, B_REV, 1.0)
    # Retour Union scalaire/tuple : explicite aux deux bras.
    @test DI.derivative(B_f_u, B_REV, 0.0) === 0.0
    @test_throws ArgumentError DI.derivative(B_f_u, B_REV, 1.0)
end

@testset "B2: MAIN-1 — signed zero scalaire préservé en reverse" begin
    bits(x) = reinterpret(UInt64, x)
    NEGZERO = 0x8000000000000000

    # derivative, avec et sans branche, aux deux infinis.
    @test bits(DI.derivative(B_f_inv, B_REV, Inf)) == NEGZERO
    @test bits(DI.derivative(B_f_inv, B_REV, -Inf)) == NEGZERO
    @test bits(DI.derivative(B_f_inv_br, B_REV, Inf)) == NEGZERO
    @test bits(DI.derivative(B_f_inv_br, B_REV, -Inf)) == 0x0000000000000000  # bras constant
    # Contrôles forward identiques.
    @test bits(DI.derivative(B_f_inv, B_FWD, Inf)) == NEGZERO
    @test bits(DI.derivative(B_f_inv_br, B_FWD, Inf)) == NEGZERO
    # value_and_derivative.
    @test bits(DI.value_and_derivative(B_f_inv_br, B_REV, Inf)[2]) == NEGZERO
    # pullback / value_and_pullback (seed explicite 1.0) : [1] = gradient de l'unique entrée.
    @test bits(DI.pullback(B_f_inv, B_REV, Inf, (1.0,))[1]) == NEGZERO
    @test bits(DI.pullback(B_f_inv_br, B_REV, Inf, (1.0,))[1]) == NEGZERO
    @test bits(DI.value_and_pullback(B_f_inv, B_REV, -Inf, (1.0,))[2][1]) == NEGZERO
    # Règle d'accumulation scalaire (B2-ATK-2) : première contribution gagnante puis
    # addition IEEE — `1/x - 1/x` à Inf : contributions -0.0 et +0.0 → +0.0 (annulation
    # exacte RNE), `1/x + 1/x` → -0.0 (deux contributions -0.0).
    @test bits(DI.derivative(B_f_sub, B_REV, Inf)) == 0x0000000000000000
    @test bits(DI.derivative(B_f_add, B_REV, Inf)) == NEGZERO
end

@testset "B2: MAIN-11 — primal à effet de bord exécuté une seule fois en reverse" begin
    for (f, x, kinds) in (
        (B_g_nb, 2.0, (:derivative, :value_and_derivative, :value_and_pullback, :pullback)),
        (B_g_br, 2.0, (:derivative, :value_and_derivative, :value_and_pullback, :pullback)),
        (B_h_nb, [2.0], (:gradient, :value_and_gradient, :value_and_pullback, :pullback)),
        (B_h_br, [2.0], (:gradient, :value_and_gradient, :value_and_pullback, :pullback)))
        for kind in kinds
            B_COUNTER[] = 0
            if kind == :derivative
                DI.derivative(f, B_REV, x)
            elseif kind == :value_and_derivative
                DI.value_and_derivative(f, B_REV, x)
            elseif kind == :gradient
                DI.gradient(f, B_REV, x)
            elseif kind == :value_and_gradient
                DI.value_and_gradient(f, B_REV, x)
            elseif kind == :value_and_pullback
                DI.value_and_pullback(f, B_REV, x, (1.0,))
            else
                DI.pullback(f, B_REV, x, (1.0,))
            end
            @test B_COUNTER[] == 1
        end
    end
    # B2-ATK-4 : pas de cache de primal — la préparation n'exécute pas le primal, et
    # la même prep à deux points l'exécute une fois par point.
    B_COUNTER[] = 0
    prep = DI.prepare_derivative(B_g_nb, B_REV, 2.0)
    @test B_COUNTER[] == 0
    r1 = DI.derivative(B_g_nb, prep, B_REV, 2.0)
    r2 = DI.derivative(B_g_nb, prep, B_REV, 4.0)
    @test B_COUNTER[] == 2
    @test r1 ≈ -0.25 && r2 ≈ -0.0625
    # Q4 (arbitrage parent) : contrat documenté — une prep est liée à la méthode/au world
    # au moment de `prepare`. Après redéfinition de f (même nom, même signature) :
    # les appels frais et les preps FRAÎCHES voient la nouvelle méthode ; une ANCIENNE
    # prep tenue sert l'ancienne méthode (comportement documenté, convention préexistante
    # des preps natifs IRDiff — identique sur le chemin gradient). Il faut re-preparer.
    @eval B_g_nb(x) = (B_bump!(); 5.0 / x)
    B_COUNTER[] = 0
    @test Base.invokelatest(DI.derivative, B_g_nb, B_REV, 2.0) ≈ -1.25  # appel frais
    @test B_COUNTER[] == 1
    prep_fresh = Base.invokelatest(DI.prepare_derivative, B_g_nb, B_REV, 2.0)
    @test Base.invokelatest(DI.derivative, B_g_nb, prep_fresh, B_REV, 2.0) ≈ -1.25  # prep fraîche
    @test Base.invokelatest(DI.derivative, B_g_nb, prep, B_REV, 2.0) ≈ -0.25  # ancienne prep : ancienne méthode (documenté)
end

@testset "B2: Q5 — derivative rejette explicitement les entrées non scalaires (deux modes)" begin
    f_sum(x) = sum(x)
    # L'API `derivative` est scalaire en entrée (seed oneunit(x) côté DI) : entrée
    # tableau → ArgumentError explicite dans les DEUX modes (plus de MethodError interne
    # `one(::Vector)` du fallback générique).
    @test_throws ArgumentError DI.derivative(f_sum, B_REV, [1.0, 2.0])
    @test_throws ArgumentError DI.derivative(f_sum, B_FWD, [1.0, 2.0])
    # Le rejet suit exactement le contrat DI (seed `oneunit(x)` → `one(x)` défini) :
    # les entrées pour lesquelles `one(x)` existe restent acceptées, comme dans le
    # fallback générique DI ; les autres reçoivent une ArgumentError explicite.
    # Contrôles : entrée scalaire inchangée dans les deux modes, y compris via prep.
    g_sq(x) = x^2
    @test DI.derivative(g_sq, B_REV, 3.0) == 6.0
    @test DI.derivative(g_sq, B_FWD, 3.0) == 6.0
    prep_r = DI.prepare_derivative(g_sq, B_REV, 3.0)
    prep_f = DI.prepare_derivative(g_sq, B_FWD, 3.0)
    @test DI.derivative(g_sq, prep_r, B_REV, 3.0) == 6.0
    @test DI.derivative(g_sq, prep_f, B_FWD, 3.0) == 6.0
    # Sortie tableau : déléguée au fallback DI dans les deux modes (comportement main).
    h_vec(x) = [sin(x), x^2]
    @test DI.derivative(h_vec, B_REV, 1.0) == DI.derivative(h_vec, B_FWD, 1.0)
end

@testset "B3: MAIN-14 — nombreux if séquentiels (n=39/40/100/200, deux variantes)" begin
    # Suppression de la passe RB (arbitrage parent, patch de référence appliqué) : les
    # branches ne sont plus
    # éliminées. Convention documentée (docs/src/explanation/limitations.md) : au
    # point de branchement, la dérivée suit le CÔTÉ PRIS. Mesures (sonde
    # /tmp/fixb_m14_probe.jl, deux modes concordants) : en x=1.0 le bras pris de
    # a_1 est une constante (dérivée 0) et les n-1 autres bras valent 2 → 2(n-1) ;
    # en x=0.5 (point lisse, aucune branche prise) → 2n exact, deux variantes.
    for n in (39, 40, 100, 200)
        for red in (true, false)
            f = B_make_many(n; redundant = red)
            # Point lisse x=0.5 : aucune branche prise → polynôme 2nx - n(n+1),
            # dérivée 2n exacte, deux variantes, deux modes.
            @test Base.invokelatest(DI.derivative, f, B_FWD, 0.5) == 2.0 * n
            @test Base.invokelatest(DI.derivative, f, B_REV, 0.5) == 2.0 * n
            # Point de branchement x=1.0 : convention « côté pris » → 2(n-1),
            # deux variantes, deux modes concordants.
            d_fwd = Base.invokelatest(DI.derivative, f, B_FWD, 1.0)
            d_rev = Base.invokelatest(DI.derivative, f, B_REV, 1.0)
            @test d_fwd == 2.0 * (n - 1)
            @test d_rev == 2.0 * (n - 1)
            @test d_fwd == d_rev
        end
    end
end

@testset "B3: récursion — règle définie supportée, garde documentée sinon" begin
    # Récursion SANS règle : ArgumentError explicite (garde anti-récursion, tape infini).
    @test DI.derivative(B_f_r, B_FWD, 2.0) ≈ 2.0
    @test_throws ArgumentError DI.derivative(B_f_r, B_REV, 2.0)
    # MAIN-15 : mapreduce — l'arbitrage parent « reset » (redirection de l'appel public
    # mapreduce vers les boucles IRS séquentielles `_irc_mapreduce*`, testset
    # « B3: MAIN-15 » ci-dessous) REMPLACE l'ancienne limite : le reverse est
    # désormais supporté (primal === appel direct Base, dérivée 129.0) au lieu de
    # tomber sur la garde anti-récursion.
    @test DI.derivative(B_f_mr, B_FWD, 2.0) ≈ 129.0
    @test DI.derivative(B_f_mr, B_REV, 2.0) ≈ 129.0
    # Récursion inactive (pas de dépendance active) : supportée dans les deux modes.
    @test DI.derivative(B_f_fibx, B_REV, 2.0) ≈ 8.0
    # Récursion AVEC règle ChainRules définie : supportée en reverse (nécessite
    # chainrules_fallback=true, qui active justement la consultation de ChainRules).
    REV_CR = AutoIRDiff(chainrules_fallback = true, chainrules_warn = false)
    @test DI.derivative(B_f_rr, REV_CR, 2.0) ≈ 2.0
end

@testset "B3: MAIN-6 — ccall sur valeur active : ArgumentError explicite (arbitrage final)" begin
    # Arbitrage utilisateur final (remplace l'ancien Q3) : TOUT ccall sur une valeur
    # active doit lever une ArgumentError IRDiff explicite — aucune règle AD ciblée,
    # aucune réécriture (pas de passage par sqrt_llvm), dans les DEUX modes et aux DEUX
    # points, y compris le forward à x=1.0 (bras non pris) qui retournait avant
    # silencieusement 0.0 : le throw forward est désormais compile-time.
    for backend in (B_FWD, B_REV), x in (1.0, 4.0)
        @test_throws ArgumentError DI.derivative(B_f_ccall, backend, x)
    end
    # Le message erreur nomme bien le foreign call (pas de MethodError/TypeError interne).
    for backend in (B_FWD, B_REV), x in (1.0, 4.0)
        msg = try
            DI.derivative(B_f_ccall, backend, x)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("foreign call", msg)
        @test occursin("sqrt", msg)
    end
    # Un ccall réellement INACTIF n'est pas nouvellement rejeté (garde-fou non élargi) :
    # entrée Int inactive → dérivée nulle dans les deux modes.
    @test DI.derivative(B_f_cint, B_FWD, 4) == 0
    @test DI.derivative(B_f_cint, B_REV, 4) == 0
    # Autre foreign call actif (autre nom) : toujours refusé explicitement, deux modes.
    B_f_abs(x) = x == 1.0 ? 0.0 : ccall(:abs, Float64, (Float64,), x)
    @test_throws ArgumentError DI.derivative(B_f_abs, B_FWD, 4.0)
    @test_throws ArgumentError DI.derivative(B_f_abs, B_REV, 4.0)
    @test_throws ArgumentError DI.derivative(B_f_abs, B_FWD, 1.0)
    @test_throws ArgumentError DI.derivative(B_f_abs, B_REV, 1.0)
end

@testset "B3: foreigncall — défaut Enzyme + handlers sémantiques (arbitrage parent)" begin
    # Arbitrage parent : défaut aligné sur Enzyme — tout foreign call actif sans
    # sémantique connue produit une erreur explicite, Y COMPRIS les internes `jl_*`
    # (aucune exemption fondée sur le préfixe du nom). Des handlers sémantiques
    # ciblés, au niveau IRS uniquement (pas de LLVM/codegen), déclarent la sémantique
    # d'internes précis nécessaires aux tests existants ; chacun raisonne sur
    # l'activité RÉELLE des arguments et du résultat
    # (`IRDiff._active_foreigncall_decision`, src/analysis/foreign_calls.jl). Signature
    # inconnue → erreur explicite, jamais de dérivée silencieusement fausse.
    D = IRDiff._active_foreigncall_decision
    TR = IRDiff.TypeRef

    # --- Décision du handler : activité réelle des arguments et du résultat ---
    # Layout observé (Julia 1.13) : résultat UInt64 (index inactif), seule la table
    # porte une tangente, signature Base 1.13 valide → `:lazy` (le throw
    # runtime-lazy préexistant est conservé : un chemin exécuté avec des valeurs
    # actives erreur explicitement).
    @test D(:jl_eqtable_nextind, TR(UInt64), Bool[1, 0, 0], true) === :lazy
    # Résultat actif → sémantique inconnue → erreur.
    @test D(:jl_eqtable_nextind, TR(Float64), Bool[1, 0, 0], true) === :error
    # Opérande index actif → erreur.
    @test D(:jl_eqtable_nextind, TR(UInt64), Bool[1, 1, 0], true) === :error
    # Signature inconnue (sig_ok = false) → erreur.
    @test D(:jl_eqtable_nextind, TR(UInt64), Bool[1, 0, 0], false) === :error
    # AUCUNE exemption par préfixe : un interne `jl_*` non listé garde le défaut
    # erreur, exactement comme un ccall utilisateur.
    @test D(:jl_eqtable_get, TR(Any), Bool[1, 0, 0], true) === :error
    @test D(:jl_eqtable_put, TR(Any), Bool[1, 0, 0], true) === :error
    @test D(:sqrt, TR(Float64), Bool[1], true) === :error
    # Signature Base 1.13 isolée dans `_svec_sig_ok` (dispatch concret sur
    # `Core.SimpleVector`, appelé après un check `isa` au site d'appel).
    @test IRDiff._svec_sig_ok(Core.svec(Any, Csize_t)) === true
    @test IRDiff._svec_sig_ok(Core.svec(Any, Any, UInt64)) === false  # arité
    @test IRDiff._svec_sig_ok(Core.svec(Any, Float64)) === false      # 2e arg non entier
    @test IRDiff._svec_sig_ok(Core.svec(Any)) === false               # arité

    # --- Intégration : chemin `jl_*` ACTIF exécuté → erreur explicite, deux modes ---
    # `sum(values(::IdDict))` itère une table active : `jl_eqtable_nextind` s'exécute.
    # Comportement identique à main (sondes prepare/exec : /tmp/fixb_split_probe_mine.log
    # vs /tmp/fixb_split_probe_main.log) : erreur compile-time en reverse
    # (`_check_lost_derivatives` préexistant), runtime-lazy en forward.
    for backend in (B_FWD, B_REV)
        @test_throws ArgumentError DI.gradient(B_f_iddict_values, backend, 1.2)
        msg = try
            DI.gradient(B_f_iddict_values, backend, 1.2)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("jl_eqtable_nextind", msg)
        @test occursin("foreign call", msg)
    end

    # --- Intégration : cas supportés préservés (IRDiff supporte plus qu'Enzyme) ---
    # Enzyme 0.13.224 échoue en forward sur iddict_get (« Not yet implemented forward
    # for jl_eqtable_put ») ; IRDiff réussit dans les deux modes grâce aux règles
    # sémantiques Dict/IdDict (src/rules/dict_rules.jl). dict_values : parité (OK partout).
    @test DI.gradient(B_f_iddict_get, B_FWD, 1.2) ≈ 1.0
    @test DI.gradient(B_f_iddict_get, B_REV, 1.2) ≈ 1.0
    @test DI.gradient(B_f_dict_values, B_FWD, 1.2) ≈ 1.0
    @test DI.gradient(B_f_dict_values, B_REV, 1.2) ≈ 1.0

    # --- Intégration : chemin nextind JAMAIS exécuté (machinerie second ordre) ---
    # Miroir de test/dict_bigfloat.jl « IdDict: arrays as keys and values » : sans le
    # handler, le forward externe du hessian lève l'ArgumentError compile-time sur
    # `jl_eqtable_nextind` bien que le chemin ne soit jamais exécuté ; avec le handler
    # (`:lazy`) ça compile et le résultat reste numériquement correct.
    x0 = [0.3, 1.2, 0.7]
    H = DI.hessian(B_f_iddict_arrays, DI.SecondOrder(B_FWD, B_REV), x0)
    @test all(isfinite, H)
    @test H≈B_fd_hessian(B_f_iddict_arrays, x0, 1e-4) rtol=1e-4
end

@testset "B3: MAIN-15 — boucles IRS génériques sur l'appel public mapreduce (arbitrage parent « reset »)" begin
    # Arbitrage parent « reset mapreduce — boucles IRS génériques, plus de pairwise
    # spécial » : la redirection remonte à l'appel PUBLIC `mapreduce` (3 arguments +
    # forme kwcall `init`), dans `_rewritten_call` (pipeline REVERSE) ET
    # `_rewrite_forward_block!` (pipeline FORWARD), vers des boucles Julia ordinaires
    # séquentielles diferenciées nativement (`IRDiff._irc_mapreduce*`,
    # src/compiler/call_rewrites.jl) — sur le modèle de l'override Enzyme (simple boucle
    # séquentielle, pas d'arbre pairwise), niveau IRS uniquement. Deux chemins :
    # AbstractArray CPU IndexLinear (boucle d'indices sur `LinearIndices`, axes
    # respectés, pas d'hypothèse 1:length ; IndexCartesian → chemin itérateur comme
    # Base) et itérateur quelconque (boucle `iterate`/`Iterators.rest`, sans exiger
    # length/getindex/axes). Garde anti-récursion : les corps n'appellent jamais
    # mapreduce/_mapreduce/mapreduce_impl/mapfoldl. Sémantiques Base (Julia 1.13) :
    # vide → `mapreduce_empty_iter` ; singleton → `mapreduce_first` ; `init` utilisé
    # exactement une fois au début, retourné tel quel si la collection est vide.
    # ORDRE DE CALCUL : la redirection est séquentielle ; Base peut être pairwise
    # sur les grandes collections. Aucun bit-à-bit général n'est exigé : les tests
    # vérifient les valeurs et dérivées, avec les tolérances documentées ci-dessous.
    # NON couvert (chemin Base natif conservé, listé) : `dims`, entrées multiples
    # `mapreduce(f, op, itr, itrs...)`, `Tuple`/`NamedTuple` (chemin natif `afoldl`
    # non reproduit — règle parent « pas de déroulage massif »), `SkipMissing` ;
    # `mapreduce(f, op, ::Number)` garde exclue (méthode Base dédiée, testée
    # ci-dessous) ; GPU exclu par les gardes (comportement existant conservé).

    # --- MWE du chantier, sans le hardcoder : mapreduce(i -> x^i, +, 1:5) à x = 2 ---
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_mwe, backend, 2.0)
        @test y === 62.0
        @test y === Base.mapreduce(i -> 2.0^i, +, 1:5)  # primal === appel direct Base
        @test d == 129.0
        @test d≈B_mr_fd(B_mr_mwe, 2.0) rtol=1e-6      # différences finies
    end

    # --- Familles de collections : range, Vector, vue, matrice, reshaped ---
    # n ≤ 1024 : Base est séquentiel dans le même ordre → primal === direct (mesuré
    # ulp = 0, deux modes, sonde /tmp/fixb_mr_refonte_probe3.log).
    for (f, direct) in (
        (B_mr_r16, Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * 0.5, +, 1:16)),
        (B_mr_r64, Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * 0.5, +, 1:64)),
        (B_mr_r65, Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * 0.5, +, 1:65)),
        (B_mr_r100, Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * 0.5, +, 1:100)),
        (B_mr_r1024,
            Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * 0.5, +, 1:1024)),
        (B_mr_vec, Base.mapreduce(v -> v * 2.0, +, [1.0, 2.0, 3.0])),
        (B_mr_mat, Base.mapreduce(v -> v * 2.0, +, [1.0 2.0; 3.0 4.0]))
    )
        x = f === B_mr_vec || f === B_mr_mat ? 2.0 : 0.5
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(f, backend, x)
            @test y === direct
            @test isfinite(d)
        end
    end
    # op = * sur petite taille (produit) : primal === direct, deux modes.
    for (f, n) in ((B_mr_p16, 16), (B_mr_p64, 64))
        direct = Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3) * 0.5, *, 1:n)
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(f, backend, 0.5)
            @test y === direct
            @test isfinite(d)
        end
    end
    # Vue, eltype struct (via vue), reshaped : écarts mesurés ≤ 1/1/2 ulp vs l'appel
    # direct Base (classe préexistante d'arithmétique compilée AD — le forward
    # diverge aussi sans redirection) ; bornés et documentés, pas masqués.
    let direct = Base.mapreduce(t -> t^2 + 0.1 * 0.5, +, view(B_MR_A100, 11:90))
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(B_mr_view, backend, 0.5)
            @test isapprox(y, direct; rtol = 1e-15)
            @test B_mr_ulp(y, direct) <= 2        # mesuré : 1 ulp (deux modes)
            @test isfinite(d)
        end
    end
    let direct = Base.mapreduce(p -> p.a * 0.5 + p.b, +, view(B_MR_PTS, 1:40))
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(B_mr_struct, backend, 0.5)
            @test isapprox(y, direct; rtol = 1e-15)
            @test B_mr_ulp(y, direct) <= 2        # mesuré : 1 ulp (deux modes)
            @test isapprox(d, sum(p.a for p in view(B_MR_PTS, 1:40)); rtol = 1e-14)
        end
    end
    let direct = Base.mapreduce(t -> t^2 + 0.1 * 0.5, +, reshape(B_MR_A100, 10, 10))
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(B_mr_reshaped, backend, 0.5)
            @test isapprox(y, direct; rtol = 1e-15)
            @test B_mr_ulp(y, direct) <= 4        # mesuré : 2 ulp (deux modes)
            @test isfinite(d)
        end
    end

    # --- Itérateurs quelconques : générateur, itérateur custom (Tuple/NamedTuple exclus
    # de la redirection : chemin natif Base `afoldl` conservé — voir la garde ; les
    # assertions ci-dessous valident ce chemin natif, correct sur main comme ici) ---
    # Générateur et itérateur custom : Base est déjà séquentiel (mapfoldl) dans le
    # même ordre → primal === direct, deux modes.
    for (f, direct) in (
        (B_mr_gen, Base.mapreduce(i -> 2.0^i, +, (i for i in 1:5))),
        (B_mr_custom, Base.mapreduce(v -> v * 2.0, +, B_MRIter(3)))
    )
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(f, backend, 2.0)
            @test y === direct
            @test d≈B_mr_fd(f, 2.0) rtol=1e-6
        end
    end
    # Tuple / NamedTuple : NON redirigés (garde) — chemin natif Base conservé ;
    # on vérifie qu'il reste correct (primal === direct, dérivée ≈ différences
    # finies), deux modes.
    for (f, direct) in (
        (B_mr_tuple, Base.mapreduce(v -> v * 2.0, +, (1.0, 2.0, 3.0))),
        (B_mr_nt, Base.mapreduce(v -> v * 2.0, +, (a = 1.0, b = 2.0)))
    )
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(f, backend, 2.0)
            @test y === direct
            @test d≈B_mr_fd(f, 2.0) rtol=1e-6
        end
    end
    # Cas Iterators.product du parent : mapreduce(X -> X[1]*X[2], +, product(x, x)).
    for backend in (B_FWD, B_REV)
        @test DI.gradient(B_mr_product, backend, [1.0, 2.0]) == [6.0, 6.0]
    end

    # --- empty / singleton / init (sémantiques Base, deux modes) ---
    # Vide sans init : même ArgumentError que l'appel direct Base, deux modes.
    for backend in (B_FWD, B_REV)
        @test_throws ArgumentError DI.value_and_derivative(B_mr_empty, backend, 2.0)
        msg = try
            DI.value_and_derivative(B_mr_empty, backend, 2.0)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("empty", msg)
    end
    # Vide avec init : init retourné tel quel, dérivée nulle.
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_empty_init, backend, 2.0)
        @test y === 1.5
        @test y === Base.mapreduce(v -> v * 2.0, +, Float64[]; init = 1.5)
        @test d === 0.0
    end
    # Singleton : mapreduce_first (reduce_first(op, f(a1))).
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_singleton, backend, 2.0)
        @test y === 4.0
        @test y === Base.mapreduce(v -> v * 2.0, +, [2.0])
        @test d === 2.0
    end
    # init utilisé exactement une fois, au début (sémantique Base _mapreduce_dim /
    # mapfoldl) : (10 + x) + 2x = 16 à x = 2, dérivée 3 ; idem sur générateur.
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_init, backend, 2.0)
        @test y === 16.0
        @test y === Base.mapreduce(v -> v * 2.0, +, [1.0, 2.0]; init = 10.0)
        @test d === 3.0
        y2, d2 = DI.value_and_derivative(B_mr_init_gen, backend, 2.0)
        @test y2 === 114.0
        @test y2 === Base.mapreduce(i -> 2.0^i, +, (i for i in 1:3); init = 100.0)
        @test d2 === 17.0
    end

    # --- n ≥ 1025 (pairwise chez Base) : ça marche, ordre séquentiel documenté ---
    # Vecteur n = 1025 : valeurs exactement représentables → primal === direct et
    # dérivée 525825.0 exacte (valeur de référence Enzyme/ForwardDiff/Zygote du
    # parent), deux modes.
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_vec1025, backend, 2.0)
        @test y === Base.mapreduce(v -> v * 2.0, +, collect(1.0:1025.0))
        @test d == 525825.0
    end
    # Range n = 1025 : Base est pairwise → écart mesuré 4 ulp (deux modes), borné ;
    # dérivée analytique 0.1 * 1025 = 102.5.
    let direct = Base.mapreduce(i -> (sin(i * 0.7) + i * 1e-3)^2 + 0.1 * 0.5, +, 1:1025)
        for backend in (B_FWD, B_REV)
            y, d = DI.value_and_derivative(B_mr_r1025, backend, 0.5)
            @test isapprox(y, direct; rtol = 1e-14)
            @test B_mr_ulp(y, direct) <= 8       # mesuré : 4 ulp (deux modes)
            @test isapprox(d, 102.5; rtol = 1e-12)
        end
    end
    # n = 2000 (sin) : écart mesuré 16 ulp vs Base pairwise (deux modes), borné ;
    # dérivées forward/reverse cohérentes entre elles et avec les différences finies.
    let direct = Base.mapreduce(v -> sin(v * 0.5), +, collect(1.0:2000.0))
        ds = map((B_FWD, B_REV)) do backend
            y, d = DI.value_and_derivative(B_mr_vec2000, backend, 0.5)
            @test isapprox(y, direct; rtol = 1e-14)
            @test B_mr_ulp(y, direct) <= 32      # mesuré : 16 ulp (deux modes)
            d
        end
        @test ds[1]≈ds[2] rtol=1e-12
        @test ds[1]≈B_mr_fd(B_mr_vec2000, 0.5) rtol=1e-3
    end

    # --- Vecteur dense : gradient = 2x (chemin 3-arg, deux modes) ---
    xv = [0.7, 1.3, -2.1, 0.4]
    for backend in (B_FWD, B_REV)
        @test DI.gradient(B_mr_dense, backend, copy(xv)) ≈ 2 .* xv
    end

    # --- Appels transitifs : mapreduce dans les corps Base de sum et reduce ---
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_sum_gen, backend, 2.0)
        @test y === 62.0
        @test d == 129.0
        y2, d2 = DI.value_and_derivative(B_mr_reduce_range, backend, 2.0)
        @test y2 === 12.0
        @test d2 == 6.0
    end

    # --- Nombre d'appels à getindex / f / op : identique à l'appel direct Base ---
    # Base direct : getindex = n, f = n, op = n - 1. Les deux modes doivent matcher
    # exactement (mesuré : (20, 20, 19) partout, sonde probe3).
    B_MR_GI[] = 0
    B_MR_FC[] = 0
    B_MR_OPC[] = 0
    direct = Base.mapreduce(t -> (B_MR_FC[] += 1; t^2 + 0.1 * 0.5),
        (a, b) -> (B_MR_OPC[] += 1; a + b), B_MRCounted(B_MR_A100[1:20], B_MR_GI))
    base_counts = (B_MR_GI[], B_MR_FC[], B_MR_OPC[])
    for backend in (B_FWD, B_REV)
        B_MR_GI[] = 0
        B_MR_FC[] = 0
        B_MR_OPC[] = 0
        y, _ = DI.value_and_derivative(B_mr_counted, backend, 0.5)
        @test (B_MR_GI[], B_MR_FC[], B_MR_OPC[]) == base_counts == (20, 20, 19)
        @test y === direct
    end

    # --- fallback = true : pas de régression (mêmes résultats qu'en fallback = false) ---
    rev_fb = AutoIRDiff(chainrules_fallback = true)
    fwd_fb = AutoIRDiffForward(chainrules_fallback = true)
    for backend in (rev_fb, fwd_fb), f in (B_mr_mwe, B_mr_gen)
        y, d = DI.value_and_derivative(f, backend, 2.0)
        @test y === 62.0
        @test d == 129.0
    end

    # --- Gardes : GPU, scalaire Number et Tuple/NamedTuple exclus de la redirection ---
    @test !IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(JLArrays.JLArray{Float64,1}))
    @test !IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(Float64))
    @test !IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(Tuple{Float64,Float64}))
    @test !IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(NamedTuple{
        (:a,),Tuple{Float64}}))
    @test IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(UnitRange{Int}))
    @test IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(Vector{Float64}))
    @test IRDiff._is_mapreduce_redirectable(IRDiff.TypeRef(B_MRIter))
    # Scalaire : méthode Base dédiée conservée (chemin natif, deux modes).
    for backend in (B_FWD, B_REV)
        y, d = DI.value_and_derivative(B_mr_num, backend, 2.0)
        @test y === 6.0
        @test d === 3.0
    end
end

end # module

module KnownBounds
using IRDiff, LinearAlgebra, SparseArrays, Test
import DifferentiationInterface as DI
const R, F = AutoIRDiff(), AutoIRDiffForward()

function by_index(x)
    s = 0.0
    for i in 2:length(x)
        s += x[i] * x[i - 1]
    end
    return s
end
function steps(x, first, step)
    s = 0.0
    for i in first:step:length(x)
        s += i * x[i]^2
    end
    return s
end
function downwards(x)
    s = 1.0
    for i in length(x):-1:1
        s = s * x[i] + i
    end
    return s
end
function matrix(A)
    s = 0.0
    for j in axes(A, 2), i in j:size(A, 1)
        s += A[i, j]^2 * sin(A[j, j])
    end
    return s
end
function on_size(x)
    s = x[1]
    for v in x
        length(x) > 3 && (s *= v)
        isodd(length(x)) || (s += v^2)
    end
    return length(x) < 5 ? s : s^2
end
last_element(x) = x[end]^2 * x[length(x) - 1]
# The size at the start is not the one that the reverse pass finds
function grown(x)
    s = 0.0
    for i in 1:length(x)
        s += x[i]^2
    end
    push!(x, s)
    for i in 1:length(x)
        s += sin(x[i])
    end
    return s
end
function resized_constant(x, buffer)
    s = 0.0
    for i in 1:length(buffer)
        s += x[i]^3
    end
    pop!(buffer)
    for i in 1:length(buffer)
        s *= x[i]
    end
    empty!(buffer)
    return s
end
shrink!(b) = (resize!(b, 1); nothing)
function resized_by_call(x, buffer)
    s = 0.0
    n = length(buffer)
    for i in 1:n
        s += x[i]^3
    end
    shrink!(buffer)
    return n > 2 ? s^2 : s
end
function resized_capture(c)
    function (x)
        s = 0.0
        for i in 1:length(c)
            s += x[i]^3
        end
        push!(c, 1.0)
        return s
    end
end

# The reverse pass computes sizes and bounds again, unless the function may have changed them
@testset "Sizes and bounds known from the arguments" begin
    for n in (0, 1, 2, 3, 4, 5, 9)
        x = collect(1.0:n) ./ 3
        fs = Any[by_index, x -> steps(x, 1, 2), x -> steps(x, 2, 3), downwards]
        n > 0 && push!(fs, on_size)
        n > 1 && push!(fs, last_element)
        for f in fs
            y, g = DI.value_and_gradient(f, R, x)
            @test y === f(x)
            @test g ≈ DI.gradient(f, F, x)
        end
        @test DI.gradient(steps, R, x, DI.Constant(1), DI.Constant(2)) ≈
              DI.gradient(steps, F, x, DI.Constant(1), DI.Constant(2))
        n > 1 && @test DI.hessian(by_index, DI.SecondOrder(F, R), x) ≈
              SymTridiagonal(zeros(n), ones(n - 1))
    end
    A = [sin(3i + j) for i in 1:4, j in 1:3]
    @test DI.gradient(matrix, R, A) ≈ DI.gradient(matrix, F, A)
    for f in (by_index, downwards, x -> steps(x, 1, 2))
        x = collect(1.0:9) ./ 7
        @test DI.gradient(f, AutoIRDiff(checkpointing = IRDiff.Revolve(2)), x) ≈
              DI.gradient(f, F, x)
    end
end

square!(y, x) = (y .= x .^ 2; nothing)
overwrite!(y, x) = (y .= x; y .= y .* x; nothing)
gradient_bytes(f, g, p, b, x) = @allocated DI.gradient!(f, g, p, b, x)

# What depends on the size is allocated again
@testset "Preparation used for another size" begin
    x = [0.1, 0.4, 0.7]
    fs = (by_index, downwards, v -> sum(abs2, v), v -> sum(sin.(v) .* v))
    for b in (R, F, AutoIRDiff(checkpointing = IRDiff.Revolve(2))), f in fs
        p = DI.prepare_gradient(f, b, x)
        for n in (1, 6, 0, 500, 3)
            z = collect(1.0:n) ./ 400
            g = DI.gradient(f, F, z)
            @test DI.gradient(f, p, b, z) ≈ g
            y, dz = DI.value_and_gradient!(f, similar(z), p, b, z)
            @test y === f(z)
            @test dz ≈ g
        end
    end
    # Only the first call of a new size allocates
    p, z, g = DI.prepare_gradient(by_index, R, x), collect(1.0:9), zeros(9)
    gradient_bytes(by_index, g, p, R, z)
    @test gradient_bytes(by_index, g, p, R, z) == 0

    p = DI.prepare_gradient(matrix, R, ones(3, 2))
    for A in (sin.(reshape(1.0:12, 4, 3)), sin.(reshape(1.0:9, 3, 3)), ones(3, 2))
        @test DI.gradient(matrix, p, R, A) ≈ DI.gradient(matrix, F, A)
    end
    for f! in (square!, overwrite!)
        p = DI.prepare_pullback(f!, zeros(3), R, x, (ones(3),))
        for n in (1, 6, 3)
            z = collect(1.0:n)
            @test only(DI.pullback(f!, zeros(n), p, R, z, (ones(n),))) ≈ 2z
        end
    end
    # Several cotangents at once
    double(x) = 2 .* x
    for f in (double, x -> sin.(x) .* x[1]), n in (1, 6, 3)
        z = collect(1.0:n)
        dys = (ones(n), collect(1.0:n))
        p = DI.prepare_pullback(f, R, x, (x, x))
        for (g, dy) in zip(DI.pullback(f, p, R, z, dys), dys)
            @test g ≈ only(DI.pullback(f, R, z, (dy,)))
        end
    end
    for f! in (square!, overwrite!), n in (1, 6, 3)
        p = DI.prepare_pullback(f!, zeros(3), R, x, (x, x))
        z = collect(1.0:n)
        dys = (ones(n), fill(3.0, n))
        gs = (zeros(n), zeros(n))
        @test all(DI.pullback(f!, zeros(n), p, R, z, dys) .≈ (2z, 6z))
        DI.pullback!(f!, zeros(n), gs, p, R, z, dys)
        @test all(gs .≈ (2z, 6z))
    end
    for b in (DI.SecondOrder(F, R), DI.SecondOrder(F, F))
        p = DI.prepare_hvp(by_index, b, x, (x,))
        z = collect(1.0:6)
        @test only(DI.hvp(by_index, p, b, z, (ones(6),))) ≈ [1, 2, 2, 2, 2, 1]
    end
end

struct Pair2{V}
    a::V
    b::V
end
struct Scaled
    k::Float64
    v::Vector{Float64}
end
mutable struct Chain
    v::Vector{Float64}
    next::Union{Nothing,Chain}
end
function total(c::Chain)
    s = sum(abs2, c.v)
    while c.next !== nothing
        c = c.next::Chain
        s = 2s + sum(abs2, c.v)
    end
    return s
end
squares(xs) = sum(x -> sum(abs2, x), xs)
function flat(x)
    x isa Number ? [x] :
    x isa AbstractDict ? reduce(vcat, [flat(x[k]) for k in sort(collect(keys(x)))]) :
    x isa SparseMatrixCSC ? vec(Matrix(x)) :
    x isa Union{AbstractArray,Tuple} ? reduce(vcat, map(flat, collect(x))) :
    x === nothing ? Float64[] :
    reduce(vcat, [flat(getfield(x, k)) for k in fieldnames(typeof(x))])
end

# One preparation for values that differ by their sizes, their keys, their stored entries or by what they share
@testset "Preparation used for another structure" begin
    a, b, c = [1.0, 2], [3.0, 4], [5.0, 6, 7]
    A = reshape(collect(1.0:12), 3, 4)
    cases = [
        (s -> sum(abs2, s.a) + sum(s.b),
            [Pair2(a, b), Pair2(a, a), Pair2(c, a), Pair2(c, c)]),
        (s -> sum(abs2, s[1]) + sum(s[2]), [(a, b), (a, a), (c, a), (c, c)]),
        (s -> s.k * sum(abs2, s.v), [Scaled(2.0, a), Scaled(3.0, c)]),
        (total,
            [Chain(a, nothing), Chain(a, Chain(c, nothing)), Chain(c, Chain(c, nothing))]),
        (squares,
            [[a, b], [a, a], [a, b, c], [c], [c, a, c], [fill(1.0i, 2) for i in 1:50]]),
        (v -> sum(abs2, v), [view(A, :, 1), view(A, :, 3), view(2A, :, 2)]),
        (d -> sum(abs2, values(d)),
            [Dict(1 => 1.0), Dict(2 => 5.0), Dict(i => 1.0i for i in 1:40)]),
        (d -> squares(values(d)), [Dict(1 => a), Dict(1 => c), Dict(1 => a, 2 => a)]),
        (x -> sum(abs2, nonzeros(x)),
            [sparse([1, 2], [1, 2], a), sparse([2, 1], [1, 2], a),
                sparse([1, 2, 2], [1, 1, 2], c)])]
    for (f, values) in cases, first in values
        p = IRDiff.prepare_gradient(f, first)
        for x in values
            typeof(x) === typeof(first) || continue
            @test flat(IRDiff.gradient(p, f, x)) ≈ flat(IRDiff.gradient(f, x))
        end
    end
    # A captured array
    scale(c) = x -> sum(abs2, c) * x^2
    p = IRDiff.prepare_gradient(scale(a), 2.0)
    @test IRDiff.gradient(p, scale(c), 2.0) ≈ 4 * sum(abs2, c)
end

@testset "Sizes that the function changes" begin
    x = [0.3, 0.5, 0.7]
    s = sum(abs2, x)
    g = 2x .+ cos.(x) .+ cos(s) .* 2x
    @test DI.gradient(z -> grown(copy(z)), R, x) ≈ g
    c3 = 3 .* x .^ 2
    s = sum(x .^ 3)
    @test DI.gradient(resized_constant, R, x, DI.Constant(ones(3))) ≈
          c3 .* x[1] .* x[2] .+ s .* [x[2], x[1], 0]
    @test DI.gradient(resized_by_call, R, x, DI.Constant(ones(3))) ≈ 2s .* c3
    @test DI.gradient(resized_capture(ones(2)), R, x) ≈ [c3[1], c3[2], 0]
end
end # module
