# Third-order derivatives: all 8 mode combinations (FFF..RRR).
module ThirdOrderModesTests
include("helpers/second_order.jl")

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

@testset "Third order: all 8 mode combinations" begin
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
end # module
