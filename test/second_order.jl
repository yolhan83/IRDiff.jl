# Second derivatives: IRDiff over itself, over ForwardDiff and under ForwardDiff
module SecondOrderTests

using IRDiff, ForwardDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder, AutoForwardDiff

const A = [1.0 2 3 4; 0 1 5 1; 2 2 1 0; 1 1 1 3]
const X = [0.3, 1.2, 0.7, 0.9]
const V = [1.0, -1.0, 0.5, 2.0]

function in_place(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]^2 * x[end]
    end
    return sum(y)
end
function while_loop(x)
    y = x[1]
    while y < 10
        y = y * 1.5 + x[2]^2
    end
    return y * x[3]
end
function iterated(x)
    s = x
    for _ in 1:5
        s = sin(s) * x
    end
    return s
end

const FUNCTIONS = [
    "broadcast" => x -> sum(sin.(x) .* x) + x[1] * x[2],
    "loop" => x -> (s = 0.0;
    for i in eachindex(x)
        s += x[i]^3 * x[1]
    end;
    s),
    "branch" => x -> x[1] > 0 ? exp(x[1] * x[2]) : sum(abs2, x),
    "linear algebra" => x -> dot(x, A * x) * sum(x),
    "in place" => in_place,
    "logsumexp" => x -> log(sum(exp.(x))),
    "while" => while_loop,
    "nested arrays, push!" => x -> (v = [x .* 2]; push!(v, v[1] .* x[1]); sum(sum, v))
]

const F, R, D = AutoIRDiffForward(), AutoIRDiff(), AutoForwardDiff()
const BACKENDS = [
    "reverse" => R, "forward" => F,
    "forward over reverse" => SecondOrder(F, R), "forward over forward" => SecondOrder(F, F),
    "reverse over forward" => SecondOrder(R, F),
    "ForwardDiff over reverse" => SecondOrder(D, R), "ForwardDiff over forward" => SecondOrder(
        D, F),
    "forward over ForwardDiff" => SecondOrder(F, D), "reverse over ForwardDiff" => SecondOrder(
        R, D)
]

# A derivative inside a loss, as in physics-informed networks
network(t, w) = sum(w[1:2] .* tanh.(w[3:4] .* t))
function residual(w, derivative)
    s = 0.0
    for t in (0.1, 0.5, 0.9)
        s += (derivative(t -> network(t, w), t) + network(t, w))^2
    end
    return s
end

@testset "Second order" begin
    @testset "$name" for (name, backend) in BACKENDS
        # With ForwardDiff, only the way the two packages work together is tested
        functions = occursin("ForwardDiff", name) ? FUNCTIONS[1:2] : FUNCTIONS
        @testset "$fname" for (fname, f) in functions
            H = ForwardDiff.hessian(f, X)
            @test DI.hessian(f, backend, X) ≈ H
            @test DI.hvp(f, backend, X, (V,))[1] ≈ H * V
        end
        for g in (x -> sin(x) * x^2, iterated)
            @test DI.second_derivative(g, backend, 0.7) ≈
                  ForwardDiff.derivative(t -> ForwardDiff.derivative(g, t), 0.7)
        end
    end

    @testset "Prepared, in place" begin
        f = last(FUNCTIONS[1])
        H = ForwardDiff.hessian(f, X)
        prep = DI.prepare_hessian(f, R, X)
        y, g, h = DI.value_gradient_and_hessian!(f, zeros(4), zeros(4, 4), prep, R, X)
        @test y ≈ f(X) && g ≈ ForwardDiff.gradient(f, X) && h ≈ H
        prep = DI.prepare_hvp(f, R, zero(X), (zero(V),))
        out = (zeros(4),)
        DI.hvp!(f, out, prep, R, X, (V,))
        @test out[1] ≈ H * V
        DI.hvp!(f, out, prep, R, 2X, (V,))
        @test out[1] ≈ ForwardDiff.hessian(f, 2X) * V
    end

    @testset "Accumulation across adjacent indices" begin
        function loss(x)
            y = similar(x, length(x) - 1)
            for i in eachindex(y)
                y[i] = x[i] * x[i + 1] + x[i]^2
            end
            return sum(y)^2
        end
        b = SecondOrder(F, R)
        directions = (V, reverse(V))
        p = DI.prepare_hvp(loss, b, X, directions)
        for x in (X, 2X)
            H = ForwardDiff.hessian(loss, x)
            @test DI.hvp(loss, b, x, (V,))[1] ≈ H * V
            hv = DI.hvp(loss, p, b, x, directions)
            @test hv[1] ≈ H * V
            @test hv[2] ≈ H * reverse(V)
            @test DI.hessian(loss, b, x) ≈ H
        end
    end

    @testset "Reusing intermediate arrays" begin
        function varying(x)
            n = x[1] > 0 ? length(x) : length(x) - 1
            y = similar(x)
            for i in eachindex(x)
                y[i] = x[i]^2
            end
            z = y[1:n]
            return sum(sin.(z) .* cos.(z) .+ z)
        end
        b = SecondOrder(F, R)
        p = DI.prepare_hessian(varying, b, X)
        for x in (X, -X, 2X)
            H = ForwardDiff.hessian(varying, x)
            @test DI.hessian(varying, p, b, x) ≈ H
            y, g, h = DI.value_gradient_and_hessian(varying, p, b, x)
            @test y ≈ varying(x)
            @test g ≈ ForwardDiff.gradient(varying, x)
            @test h ≈ H
        end

        # A broadcast returned to the caller must keep its own storage.
        output(x) = sin.(x) .* x
        pp = DI.prepare_pullback(output, R, X, (V,))
        first_y, _ = DI.value_and_pullback(output, pp, R, X, (V,))
        next_y, _ = DI.value_and_pullback(output, pp, R, 2X, (V,))
        @test first_y ≈ output(X)
        @test next_y ≈ output(2X)
        @test !Base.mightalias(first_y, next_y)

        # A captured preparation is constant memory in single and batched forward mode.
        for f_cap in (varying, x -> sum(sin.(x) .* x .+ 1.0))
            P = IRDiff.prepare_gradient(f_cap, X)
            h_cap = x -> IRDiff.value_and_gradient(P, f_cap, x)[2]
            @test_throws "declared constant" IRDiff.value_and_pushforward(
                IRDiff.prepare_pushforward(h_cap, X), h_cap, X, V)
            @test_throws "declared constant" IRDiff.value_and_pushforward_batch(
                IRDiff.prepare_pushforward(h_cap, X; width = 2), h_cap, X, (V, reverse(V)))
        end
    end

    @testset "Derivative inside a loss" begin
        ref = ForwardDiff.gradient(w -> residual(w, ForwardDiff.derivative), X)
        for (outer, inner) in ((R, F), (F, R), (F, F))
            @test DI.gradient(
                w -> residual(w, (u, t) -> DI.derivative(u, inner, t)), outer, X) ≈ ref
        end
    end
end

include(joinpath(@__DIR__, "..", "benchmark", "loop_losses.jl"))

@testset "Reused HVP tapes with nested loops" begin
    backend = SecondOrder(F, R)
    x = [-1.4, -0.6, 0.1, 0.63, 1.2]
    for f in (stencil_loss, early_exit_loss), width in (1, 2, 4)
        dirs = ntuple(i -> cos.(i .* eachindex(x)), width)
        p = DI.prepare_hvp(f, backend, x, dirs)
        out = map(similar, dirs)
        for y in (x, -x, x)
            before = copy(y)
            H = ForwardDiff.hessian(f, y)
            DI.hvp!(f, out, p, backend, y, dirs)
            @test y == before
            for i in eachindex(dirs)
                @test out[i] ≈ H * dirs[i]
            end
        end
    end
end

@testset "Captured DI gradient workspace" begin
    function swap_loss(x)
        a, b = copy(x), similar(x)
        for _ in 1:3
            for i in eachindex(a)
                j = i == length(a) ? 1 : i + 1
                b[i] = sin(a[i]) + 0.2a[j]^2
            end
            a, b = b, a
        end
        return sum(abs2, a)
    end
    x = [0.5, -0.7, 0.9, 1.1]
    u, v = [1.0, 2.0, -1.0, 0.3], [2.0, 3.0, 0.4, -0.8]
    g(y) = swap_loss(y)
    prep = DI.prepare_gradient(g, R, copy(x))
    pg(y) = DI.gradient(g, prep, R, y)
    for tx in ((u,), (u, v))
        p = DI.prepare_pushforward(pg, F, x, tx)
        for y in (x, -x, x)
            grad, hv = DI.value_and_pushforward(pg, p, F, y, tx)
            @test grad ≈ ForwardDiff.gradient(g, y)
            H = ForwardDiff.hessian(g, y)
            for i in eachindex(tx)
                @test hv[i] ≈ H * tx[i]
            end
        end
    end
end

@testset "Forward over forward over reverse" begin
    f(x) = x[1]^3 + sin(x[1] * x[2]) + x[2]^4
    x, u, v = [0.5, 1.0], [1.0, 2.0], [2.0, 3.0]
    g(y) = DI.gradient(f, R, y)
    h(y) = DI.pushforward(g, F, y, (v,))[1]
    H = ForwardDiff.hessian(f, x)
    third(a, b) = ForwardDiff.gradient(y -> dot(a, ForwardDiff.hessian(f, y) * b), x)
    @test only(DI.pushforward(h, F, x, (u,))) ≈ third(u, v)
    for inner in ((v,), (v, u)), outer in ((u,), (u, v))
        hv, dhv = DI.value_and_pushforward(y -> DI.pushforward(g, F, y, inner), F, x, outer)
        for j in eachindex(inner)
            @test hv[j] ≈ H * inner[j]
            for i in eachindex(outer)
                @test dhv[i][j] ≈ third(outer[i], inner[j])
            end
        end
    end
end

energy(x) = x[1]^3 + sin(x[1] * x[2]) + x[2]^4 + exp(x[3] * x[4])
flat(y::Number) = [y]
flat(y::AbstractArray) = vec(y)
flat(y::Tuple) = vcat(map(flat, y)...)
scalarize(y::Number) = y
scalarize(y::AbstractArray) = sum(i * y[i] for i in eachindex(y))
forward_layer(f, dirs) = x -> flat(DI.pushforward(f, F, x, dirs))
function reverse_layer(f)
    g(x) = scalarize(f(x))
    return x -> DI.gradient(g, R, x)
end

@testset "Flattened forward layers over a wrapped gradient" begin
    x = [0.5, -0.7, 0.9, 1.1]
    u, v, w = [1.0, 2.0, -1.0, 0.3], [2.0, 3.0, 0.4, -0.8], [-0.4, 0.6, 1.2, 0.7]
    g = reverse_layer(energy)
    third(z, a, b) = ForwardDiff.gradient(
        y -> dot(a, ForwardDiff.hessian(energy, y) * b), z)
    for inner in ((v,), (v, w)), outer in ((u,), (u, v))
        k = forward_layer(forward_layer(g, inner), outer)
        for z in (x, -x)
            expected = reduce(vcat, [third(z, a, b) for a in outer for b in inner])
            @test k(z) ≈ expected
        end
    end
end

@noinline union_next(x, i = 1) = i > length(x) ? nothing : (x[i], i + 1)
function union_loop(x)
    s = zero(x[1])
    n = union_next(x)
    while n !== nothing
        s += n[1]^2 * x[1]
        n = union_next(x, n[2])
    end
    return s
end
union_reduction(x) = sum(x^i for i in 1:3) + evalpoly(x, (1, 2, 3)) + tanpi(x)

@testset "Union results in nested forward plans" begin
    R0 = AutoIRDiff(chainrules_fallback = false)
    F0 = AutoIRDiffForward(chainrules_fallback = false)
    x = big"1.3"
    h = big"1e-20"
    expected = (union_reduction(x + h) - 2union_reduction(x) + union_reduction(x - h)) / h^2
    for backend in (SecondOrder(R0, F0), SecondOrder(F0, R0))
        @test DI.hessian(union_loop, backend, [0.3, 1.2, 0.7]) ≈
              [1.8 2.4 1.4; 2.4 0.6 0.0; 1.4 0.0 0.6]
        @test isapprox(DI.second_derivative(union_reduction, backend, x), expected;
            rtol = 1e-12, atol = 1e-12)
    end
end

# One function that adds a term per function of `fs`: compiling one Hessian per function takes minutes. `term(f, i)` is
# the expression of the term, which only reads `x[i]` and the weight `x[end]`: the diagonal has one second derivative each.
function sum_of_terms(term, fs)
    @eval x -> $(Expr(:call, :+, (term(f, i) for (i, f) in enumerate(fs))...))
end

# A zero first derivative may have a derivative that is not zero: the guard against `Inf * 0` must not drop it
@testset "Zero derivatives that vary" begin
    even = [log1p, z -> sqrt(1 + z), z -> cbrt(1 + z), z -> inv(1 + z),
        z -> log(1 + z), z -> log2(1 + z), z -> log10(1 + z), asin, z -> acos(z / 2),
        z -> acosh(2 + z), atanh, sin, tanh, expm1]
    n = length(even)
    # f'(0) * 2, by a finite difference that only reads `f`
    d = [(f(1e-6) - f(0.0)) / 1e-6 for f in even]
    expected = [i == j <= n ? 2d[i] : 0.0 for i in 1:(n + 1), j in 1:(n + 1)]
    x = [zeros(n); 1.0]
    scalars = sum_of_terms((f, i) -> :($f(x[$i]^2) * x[end]), even)
    reductions = sum_of_terms((f, i) -> :(sum(z -> $f(z^2), x[($i):($i)])), even)
    broadcasts = sum_of_terms((f, i) -> :(sum($f.(x[($i):($i)] .^ 2))), even)
    pairs = [(log, inv), (sqrt, z -> inv(2sqrt(z))), (sin, cos),
        (tanh, z -> 1 - tanh(z)^2), (inv, z -> -inv(z)^2)]
    m = length(pairs)
    # The cotangent of each `f(x[i])` is `x[end]`, zero here
    weighted = sum_of_terms((f, i) -> :($f(x[$i]) * x[end]), first.(pairs))
    border = [df(2.0) for (_, df) in pairs]
    @testset "$name" for (name, b) in BACKENDS
        for g in (scalars, reductions, broadcasts)
            @test DI.hessian(g, b, x)≈expected rtol=1e-5
        end
        @test DI.hessian(weighted, b, [fill(2.0, m); 0.0]) ≈
              [zeros(m, m) border; border' 0]
    end
    # The guard still holds where the derivative is infinite
    @test DI.gradient(x -> sqrt(x[1]) * x[2], R, [0.0, 0.0]) == [0, 0]
    @test DI.gradient(x -> sqrt(x[1]) * 0 + x[1], F, [0.0]) isa Vector{Float64}
    @test DI.derivative(x -> sqrt(zero(x) * x), F, 1.0) == 0
end

@testset "Second derivatives of the elementary functions" begin
    fs = collect(IRDiff._SCALAR_UNARY_FUNCS)
    n = length(fs)
    g = sum_of_terms((f, i) -> :($f(x[$i]) * x[end]), fs)
    for T in (Float32, Float64)
        x = [f === acosh ? T(1.3) : T(0.3) for f in fs]
        # ForwardDiff has no rule for `tanpi`
        d2 = map(fs, x) do f, z
            same = f === tanpi ? t -> sinpi(t) / cospi(t) : f
            ForwardDiff.derivative(t -> ForwardDiff.derivative(same, t), z)
        end
        for b in (SecondOrder(F, R), SecondOrder(F, F))
            H = DI.hessian(g, b, [x; T(2)])
            @test eltype(H) == T
            for i in 1:n
                @test H[i, i] ≈ 2d2[i]
            end
        end
    end
end

# The same code for every order: nothing in IRDiff may only serve the second one. `inner` computes the first derivative.
nth_derivative(::Val{1}, inner, outer, f, x) = DI.derivative(f, inner, x)
function nth_derivative(::Val{N}, inner, outer, f, x) where {N}
    return DI.derivative(y -> nth_derivative(Val(N - 1), inner, outer, f, y), outer, x)
end
@noinline checked_log(x) = x > 0 ? log(x) : error("negative")
function with_try(x)
    y = try
        checked_log(x)
    catch
        zero(x)
    end
    return y * x^2
end
function with_array(x)
    v = [x, 2x, x^2]
    s = zero(x)
    for i in eachindex(v)
        s += v[i]^3
    end
    return s + sum(sin.(v))
end
# Beyond 32 arguments, Julia does not infer `f(xs...)`
weighted(xs...) = sum(i -> xs[i]^2 * i, eachindex(xs))
many_arguments(x) = weighted(ntuple(i -> x * i, Val(40))...)
@testset "Every order: $f" for (f, exact) in (
    (x -> sin(x) * x^3, x -> sin(x) * x^3), (with_array, with_array),
    (with_try, x -> log(x) * x^2))
    for inner in (F, R), N in 1:4
        @test nth_derivative(Val(N), inner, F, f, 1.3) ≈
              nth_derivative(Val(N), D, D, exact, 1.3)
    end
end
@testset "A function of 40 arguments" for inner in (F, R)
    @test nth_derivative(Val(2), inner, F, many_arguments, 1.3) ≈ 2 * sum(i -> i^3, 1:40)
end

const _RR_POLY_F = x -> x[1]^3 + 2.0 * x[1] * x[2]^2 + x[2]^3
const _RR_POLY_P = DI.prepare_gradient(_RR_POLY_F, R, [1.0, 1.0])
const _RR_LD_A0 = [1.2 0.3; -0.4 0.8]
_rr_ld(M) = logdet(M * M' + I)
const _RR_LD_PR = DI.prepare_gradient(_rr_ld, R, _RR_LD_A0)
const _RR_LD_PF = DI.prepare_gradient(_rr_ld, F, _RR_LD_A0)
_rr_quad(x, M) = dot(x, M * x)
const _RR_QUAD_M = [2.0 0.5; 0.5 3.0]
const _RR_QUAD_P = DI.prepare_gradient(_rr_quad, R, [1.0, 1.0], DI.Constant(_RR_QUAD_M))
const _RR_RAW_P = IRDiff.prepare_gradient(_RR_POLY_F, [1.0, 1.0])

@testset "Reverse over reverse without an inner preparation" begin
    rr = SecondOrder(R, R)
    @test DI.hessian(sum, rr, X) == zeros(length(X), length(X))
    @test DI.second_derivative(sin, rr, 0.7) ≈ -sin(0.7)
    x = [3.0, 2.0]
    H = [18.0 8.0; 8.0 24.0]
    @test DI.hessian(_RR_POLY_F, rr, x) ≈ H
    @test only(DI.hvp(_RR_POLY_F, rr, x, ([1.0, -2.0],))) ≈ H * [1.0, -2.0]
    # The plan is shared, but the tape and the shadows must be fresh for each call.
    g(x) = sum(DI.gradient(_RR_POLY_F, R, x))
    p = DI.prepare_gradient(g, R, x)
    @test DI.gradient(g, p, R, x) ≈ [26.0, 32.0]
    @test DI.gradient(g, p, R, [-1.0, 4.0]) ≈ [10.0, 36.0]
end

@testset "Reverse over reverse (const preparation)" begin
    g_poly(x) = sum(DI.gradient(_RR_POLY_F, _RR_POLY_P, R, x))
    p_outer = DI.prepare_gradient(g_poly, R, [1.0, 1.0])
    @test DI.gradient(g_poly, p_outer, R, [3.0, 2.0]) ≈ [26.0, 32.0]
    @test DI.gradient(g_poly, p_outer, R, [-1.0, 4.0]) ≈ [10.0, 36.0]

    g_vg(x) = ((y, g) = DI.value_and_gradient(_RR_POLY_F, _RR_POLY_P, R, x); y + sum(g))
    @test DI.gradient(g_vg, R, [3.0, 2.0]) ≈ [61.0, 68.0]

    g_ip(x) = (out = similar(x); DI.gradient!(_RR_POLY_F, out, _RR_POLY_P, R, x); sum(out))
    @test DI.gradient(g_ip, R, [3.0, 2.0]) ≈ [26.0, 32.0]

    g_ld(M) = sum(DI.gradient(_rr_ld, _RR_LD_PR, R, M))
    g_ld_ref(M) = sum(DI.gradient(_rr_ld, _RR_LD_PF, F, M))
    @test DI.gradient(g_ld, R, _RR_LD_A0)≈DI.gradient(g_ld_ref, F, _RR_LD_A0) rtol=1e-6

    g_quad(x) = sum(DI.gradient(_rr_quad, _RR_QUAD_P, R, x, DI.Constant(_RR_QUAD_M)))
    @test DI.gradient(g_quad, R, [3.0, 2.0]) ≈ [5.0, 7.0]

    # A raw IRDiff `ADPrep` captured as a constant (without DI's workspace rule) is refused
    @test_throws ArgumentError DI.gradient(
        x -> sum(IRDiff.gradient(_RR_RAW_P, _RR_POLY_F, x)), R, [3.0, 2.0])
end

# The captured plan stays constant. Only its mutable buffers follow the
# active input, which can be the cotangent alone in a pullback.
_ws_poly(x) = x^5
const _WS_DR = DI.prepare_derivative(_ws_poly, R, 2.0)
const _WS_DF = DI.prepare_derivative(_ws_poly, F, 2.0)
_ws_dr(x) = DI.derivative(_ws_poly, _WS_DR, R, x)
_ws_df(x) = DI.derivative(_ws_poly, _WS_DF, F, x)
const _WS_RF = DI.prepare_derivative(_ws_df, R, 2.0)
const _WS_RR = DI.prepare_derivative(_ws_dr, R, 2.0)
_ws_rf(x) = DI.derivative(_ws_df, _WS_RF, R, x)
_ws_rr(x) = DI.derivative(_ws_dr, _WS_RR, R, x)
const _WS_P = DI.prepare_pullback(_ws_poly, R, 2.0, (1.0,))
const _WS_B = DI.prepare_pullback(_ws_poly, R, 2.0, (1.0, 2.0))
_ws_seed(t) = only(DI.pullback(_ws_poly, _WS_P, R, 2.0, (t,)))
_ws_both(x) = only(DI.pullback(_ws_poly, _WS_P, R, x, (x,)))
_ws_batch(t) = sum(DI.pullback(_ws_poly, _WS_B, R, 2.0, (t, 2t)))
_ws_out!(y, x) = (y[1] = x^3; nothing)
const _WS_IP = DI.prepare_pullback(_ws_out!, [0.0], R, 2.0, ([1.0], [2.0]))
_ws_ip(x) = sum(DI.pullback(_ws_out!, [0.0], _WS_IP, R, x, ([1.0], [2.0])))

@testset "Captured reverse workspaces" begin
    for b in (F, R),
        (f, expected) in (
            (_ws_rf, x -> 60x^2), (_ws_rr, x -> 60x^2),
            (_ws_seed, x -> 80.0), (_ws_both, x -> 25x^4),
            (_ws_batch, x -> 240.0), (_ws_ip, x -> 18x))

        p = DI.prepare_derivative(f, b, 2.0)
        for x in (2.0, -1.5, 2.0)
            @test DI.derivative(f, p, b, x) ≈ expected(x)
        end
    end
end

const _WS_PRODUCT = Base.Experimental.@opaque (a::Float64, b::Float64) -> a * b
_ws_product(x, op) = op(x[1], x[2])
const _WS_PRODUCT_P = DI.prepare_gradient(
    _ws_product, R, [1.0, 0.5], DI.Constant(_WS_PRODUCT))
function _ws_product_grad(x)
    sum(DI.gradient(
        _ws_product, _WS_PRODUCT_P, R, x, DI.Constant(_WS_PRODUCT)))
end
function _ws_product_value(x)
    y, dx = DI.value_and_gradient(
        _ws_product, _WS_PRODUCT_P, R, x, DI.Constant(_WS_PRODUCT))
    return y + sum(dx)
end

@testset "Scalar arguments carried by the opaque record" begin
    for b in (F, R)
        pg = DI.prepare_gradient(_ws_product_grad, b, [1.0, 0.5])
        pv = DI.prepare_gradient(_ws_product_value, b, [1.0, 0.5])
        for x in ([1.0, 0.5], [-2.0, 3.0], [1.0, 0.5])
            @test DI.gradient(_ws_product_grad, pg, b, x) == [1.0, 1.0]
            @test DI.gradient(_ws_product_value, pv, b, x) == [1 + x[2], 1 + x[1]]
        end
    end
end

const _ORD3_F = x -> x[1]^4 + x[2]^4
const _ORD3_X = [3.0, 2.0]
const _ORD3_P1_F = DI.prepare_gradient(_ORD3_F, F, _ORD3_X)
const _ORD3_P1_R = DI.prepare_gradient(_ORD3_F, R, _ORD3_X)
_ord3_g1_f(x) = sum(DI.gradient(_ORD3_F, _ORD3_P1_F, F, x))
_ord3_g1_r(x) = sum(DI.gradient(_ORD3_F, _ORD3_P1_R, R, x))
const _ORD3_P2_FF = DI.prepare_gradient(_ord3_g1_f, F, _ORD3_X)
const _ORD3_P2_FR = DI.prepare_gradient(_ord3_g1_r, F, _ORD3_X)
const _ORD3_P2_RF = DI.prepare_gradient(_ord3_g1_f, R, _ORD3_X)
const _ORD3_P2_RR = DI.prepare_gradient(_ord3_g1_r, R, _ORD3_X)
_ord3_g2_ff(x) = sum(DI.gradient(_ord3_g1_f, _ORD3_P2_FF, F, x))
_ord3_g2_fr(x) = sum(DI.gradient(_ord3_g1_r, _ORD3_P2_FR, F, x))
_ord3_g2_rf(x) = sum(DI.gradient(_ord3_g1_f, _ORD3_P2_RF, R, x))
_ord3_g2_rr(x) = sum(DI.gradient(_ord3_g1_r, _ORD3_P2_RR, R, x))

@testset "All 8 order-3 mode combinations" begin
    for (name, g2, b3) in (
        ("FFF", _ord3_g2_ff, F), ("FFR", _ord3_g2_fr, F),
        ("FRF", _ord3_g2_rf, F), ("FRR", _ord3_g2_rr, F),
        ("RFF", _ord3_g2_ff, R), ("RFR", _ord3_g2_fr, R),
        ("RRF", _ord3_g2_rf, R), ("RRR", _ord3_g2_rr, R))
        @testset "$name" begin
            @test DI.gradient(g2, b3, _ORD3_X) ≈ [72.0, 48.0]
        end
    end
end

@testset "Nested preparations with active contexts, caches, and batched Hessians" begin
    # 1) Captured ForwardADPrep with DI.Cache in both outer R and outer F
    x_pf = [1.0, 2.0, 3.0]
    v_pf = [1.0, 0.0, 0.0]
    a_pf = [2.0, 3.0]
    ref_pf = [2 * cos(5.0) - 4 * sin(5.0), -4 * sin(5.0)]
    function f_cache_bc(x, buf, α)
        buf .= α[1] .* x .^ 2 .+ α[2]
        return sum(sin.(buf))
    end
    function f_cache_loop(x, buf, α)
        for i in eachindex(x)
            buf[i] = α[1] * x[i]^2 + α[2]
        end
        s = 0.0
        for i in eachindex(buf)
            s += sin(buf[i])
        end
        return s
    end
    for fn in (f_cache_bc, f_cache_loop)
        p_pf = DI.prepare_pushforward(
            fn, F, x_pf, (v_pf,), DI.Cache(zeros(3)), DI.Constant(a_pf))
        loss_pf = α -> only(DI.pushforward(
            fn, p_pf, F, x_pf, (v_pf,), DI.Cache(zeros(3)), DI.Constant(α)))
        for b in (R, AutoIRDiffForward(; chunksize = 1), F)
            @test DI.gradient(loss_pf, b, a_pf)≈ref_pf rtol=1e-12
        end
    end

    # 2) Two-arg batched pushforward with DI.Cache in outer R and F
    function f_ip_cache!(y, x, buf, α)
        buf .= α[1] .* x .^ 2 .+ α[2]
        y .= sin.(buf)
        return nothing
    end
    x4 = [0.1, 0.2, 0.3, 0.4]
    v4 = [1.0, -1.0, 0.5, 0.2]
    a2 = [0.5, -0.3]
    p_pf2 = DI.prepare_pushforward(
        f_ip_cache!, zeros(4), F, x4, (v4, 2 .* v4), DI.Cache(zeros(4)), DI.Constant(a2))
    loss_pf2 = α -> begin
        t1, t2 = DI.pushforward(
            f_ip_cache!, zeros(4), p_pf2, F, x4, (v4, 2 .* v4),
            DI.Cache(zeros(4)), DI.Constant(α))
        sum(t1) + sum(t2)
    end
    ref_pf2 = DI.gradient(
        α -> 3.0 * sum(cos.(α[1] .* x4 .^ 2 .+ α[2]) .* (2.0 .* α[1] .* x4 .* v4)), R, a2)
    for b in (R, F)
        @test DI.gradient(loss_pf2, b, a2)≈ref_pf2 rtol=1e-10
    end

    # 3) Reverse workspaces tied to closure `f`, multi-seed pullback, and 2-arg pullback with overwrite
    u_clos(α) = x -> sum(tanh.(α[1] .* x .+ α[2]))
    p_cl = DI.prepare_gradient(u_clos(a2), R, x4)
    loss_cl = α -> sum(abs2, DI.gradient(u_clos(α), p_cl, R, x4))
    ref_cl = DI.gradient(
        α -> sum(abs2, α[1] .* (1.0 .- tanh.(α[1] .* x4 .+ α[2]) .^ 2)), R, a2)
    for b in (R, F)
        @test DI.gradient(loss_cl, b, a2)≈ref_cl rtol=1e-10
    end

    f_vec(x, α) = tanh.(α[1] .* x .+ α[2])
    dy1, dy2 = [1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.5, -0.5]
    p_mpb = DI.prepare_pullback(f_vec, R, x4, (dy1, dy2), DI.Constant(a2))
    loss_mpb = α -> begin
        t1, t2 = DI.pullback(f_vec, p_mpb, R, x4, (dy1, dy2), DI.Constant(α))
        sum(abs2, t1) + sum(abs2, t2)
    end
    ref_mpb = DI.gradient(
        α -> begin
            d = α[1] .* (1.0 .- tanh.(α[1] .* x4 .+ α[2]) .^ 2)
            sum(abs2, dy1 .* d) + sum(abs2, dy2 .* d)
        end, R, a2)
    for b in (R, F)
        @test DI.gradient(loss_mpb, b, a2)≈ref_mpb rtol=1e-10
    end

    function f_ip_ow!(y, x, α)
        y .= sin.(α[1] .* x .+ α[2])
        y .*= y
        return nothing
    end
    x3 = [0.2, 0.5, -0.3]
    a_ip = [1.3, -0.4]
    dy3 = [1.0, -0.5, 0.8]
    p_pb2 = DI.prepare_pullback(f_ip_ow!, zeros(3), R, x3, (dy3,), DI.Constant(a_ip))
    loss_pb2 = α -> sum(only(DI.pullback(
        f_ip_ow!, zeros(3), p_pb2, R, x3, (dy3,), DI.Constant(α))))
    ref_pb2 = DI.gradient(
        α -> sum(dy3 .* (α[1] .* sin.(2.0 .* (α[1] .* x3 .+ α[2])))), R, a_ip)
    for b in (R, F)
        @test DI.gradient(loss_pb2, b, a_ip)≈ref_pb2 rtol=1e-10
    end

    # 4) Order-3 R/F/R and F/F/R: HVP and batched Hessian (chunksize 1 and 4) with active DI.Constant(α)
    u_lap(x, α) = sum(tanh.(α[1] .* x .+ α[2])) + 0.5 * dot(x, x) * α[3]
    x8 = collect(1.0:8.0) .* 0.1
    a3 = [0.3, -0.2, 0.5]
    v8 = ones(8)
    ref_lap = DI.gradient(
        α -> begin
            th = tanh.(α[1] .* x8 .+ α[2])
            sum((-2.0 .* th .* (1.0 .- th .^ 2) .* α[1]^2 .+ α[3]) .* v8)
        end, R, a3)
    bk_fr = SecondOrder(F, R)
    p_hvp = DI.prepare_hvp(u_lap, bk_fr, x8, (v8,), DI.Constant(a3))
    loss_hvp = α -> sum(only(DI.hvp(u_lap, p_hvp, bk_fr, x8, (v8,), DI.Constant(α))))
    @test DI.gradient(loss_hvp, R, a3)≈ref_lap rtol=1e-10
    @test DI.gradient(loss_hvp, F, a3)≈ref_lap rtol=1e-10

    for cs in (1, 4)
        bk_h = SecondOrder(AutoIRDiffForward(; chunksize = cs), R)
        p_h = DI.prepare_hessian(u_lap, bk_h, x8, DI.Constant(a3))
        loss_h = α -> tr(DI.hessian(u_lap, p_h, bk_h, x8, DI.Constant(α)))
        @test DI.gradient(loss_h, R, a3)≈ref_lap rtol=1e-10
    end
end

@testset "Second-order F/R through closures capturing constant arrays (_shadow_like)" begin
    # Regression: `shadow_of_new` calls `_shadow_like(x, nothing)` for constant array captures;
    # routing through `_zero_immutable_shadow` lets outer forward/batch AD stop at its rule
    # instead of differentiating into `IdDict` (`jl_eqtable_get`).
    f_min_const(C, P) = minimum(j -> sum(abs2, view(C, j, :) .- view(P, 1, :)), axes(C, 1))
    function f_kmeans_const(C, P)
        return sum(axes(P, 1)) do i
            Pi = view(P, i, :)
            minimum(axes(C, 1)) do j
                Cj = view(C, j, :)
                mapreduce(abs2 ∘ -, +, Cj, Pi)
            end
        end
    end

    C = [0.2 -0.5 0.8;
         -1.1 0.7 -0.3;
         0.9 1.2 0.1]
    P = [0.1 -0.4 0.9;
         -1.0 0.6 -0.2;
         0.8 1.1 0.2;
         0.3 -0.6 0.7]
    dC = ones(size(C))
    ref_bk = SecondOrder(AutoForwardDiff(), AutoForwardDiff())

    for fn in (f_min_const, f_kmeans_const)
        ref_g, ref_hv = DI.gradient_and_hvp(fn, ref_bk, C, (dC,), DI.Constant(P))
        ref_H = DI.hessian(fn, ref_bk, C, DI.Constant(P))
        for cs in (1, 4)
            bk = SecondOrder(AutoIRDiffForward(; chunksize = cs), R)
            p_hvp = DI.prepare_hvp(fn, bk, C, (dC,), DI.Constant(P))
            g, hv = DI.gradient_and_hvp(fn, p_hvp, bk, C, (dC,), DI.Constant(P))
            @test g ≈ ref_g
            @test only(hv) ≈ only(ref_hv)
            @test only(DI.hvp(fn, p_hvp, bk, C, (dC,), DI.Constant(P))) ≈ only(ref_hv)

            p_hess = DI.prepare_hessian(fn, bk, C, DI.Constant(P))
            @test DI.hessian(fn, p_hess, bk, C, DI.Constant(P)) ≈ ref_H
        end
    end
end

import DifferentiationInterfaceTest as DIT
@testset "DifferentiationInterfaceTest, second order" begin
    DIT.test_differentiation([R, SecondOrder(R, F)], DIT.default_scenarios();
        excluded = DIT.FIRST_ORDER, logging = false)
    DIT.test_differentiation(
        [SecondOrder(F, R), SecondOrder(R, F), F], DIT.gpu_scenarios();
        excluded = DIT.FIRST_ORDER, logging = false)
end

end # module
