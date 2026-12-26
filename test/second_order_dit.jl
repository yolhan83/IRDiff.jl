# Official DifferentiationInterfaceTest second-order scenarios (CPU and GPU).
module SecondOrderDITTests
using IRDiff, JLArrays, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder
const F, R = AutoIRDiffForward(), AutoIRDiff()

import DifferentiationInterfaceTest as DIT
@testset "DifferentiationInterfaceTest, second order" begin
    DIT.test_differentiation([R, SecondOrder(R, F)], DIT.default_scenarios();
        excluded = DIT.FIRST_ORDER, logging = false)
    DIT.test_differentiation(
        [SecondOrder(F, R), SecondOrder(R, F), F], DIT.gpu_scenarios();
        excluded = DIT.FIRST_ORDER, logging = false)
end

end # module
