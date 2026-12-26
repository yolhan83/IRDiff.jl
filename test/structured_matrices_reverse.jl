# Structured matrix wrappers (`Symmetric`, `Hermitian`, `Triangular`, `Diagonal`, etc.) in reverse mode.
module StructuredMatricesReverseTests
include("helpers/structured.jl")

@testset "Structured matrices: reverse mode" begin
    b = AutoIRDiff()
    @testset "$name" for (name, W) in WRAPPERS
        ops = name in ("Symmetric, upper", "Symmetric, lower", "Hermitian") ?
              [OPERATIONS; SYMMETRIC] : OPERATIONS
        for (op, g) in ops
            f = A -> g(W(A))
            ref = fd(f, A)
            @testset "$op" begin
                @test DI.gradient(f, b, A)≈reshape(ref, 3, 3) rtol=1e-5 atol=1e-7
            end
        end
    end
end
end # module
