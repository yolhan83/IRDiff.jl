# Second-order derivatives through union results and zero first derivatives that vary.
module SecondOrderZerosUnionsTests
include("helpers/second_order.jl")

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

end # module
