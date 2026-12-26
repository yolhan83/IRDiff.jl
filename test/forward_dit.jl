# Official DifferentiationInterfaceTest scenarios in forward mode (CPU and GPU).
module ForwardDITTests

using IRDiff, JLArrays, Test
import DifferentiationInterfaceTest as DIT

@testset "DifferentiationInterfaceTest: forward mode" begin
    backend = AutoIRDiffForward()
    # The second order is forward over forward
    excluded = [:pullback]
    DIT.test_differentiation(backend, DIT.default_scenarios(); excluded, logging = false)
    DIT.test_differentiation(backend, DIT.gpu_scenarios(); excluded, logging = false)
end

end # module
