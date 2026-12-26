# Reverse-over-reverse second derivatives, captured reverse workspaces, and opaque records.
module SecondOrderReverseOverReverseTests
include("helpers/second_order.jl")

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

end # module
