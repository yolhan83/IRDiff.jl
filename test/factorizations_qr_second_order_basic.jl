# QR factorization second-order Hessians (part 1: R, Q, destructured, solve).
module FactorizationsQRSecondOrderPart1Tests
include("helpers/structured.jl")

@testset "Factorizations: QR second order (basic & solve)" begin
    R, FWD = AutoIRDiff(), AutoIRDiffForward()
    @testset "$name" for (name, (f, A)) in QR_CALLS[1:5]
        H = fd_matrix(B -> vec(DI.gradient(f, R, B)), A, 1e-6)
        for b in (DI.SecondOrder(FWD, R), DI.SecondOrder(R, FWD), DI.SecondOrder(FWD, FWD))
            @test DI.hessian(f, b, A)≈H rtol=1e-5
        end
    end
end
end # module
