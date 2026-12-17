module AquaTests

using Aqua, IRDiff, Test
import DifferentiationInterface

@testset "Aqua" begin
    Aqua.test_all(IRDiff)
    ext = Base.get_extension(IRDiff, :IRDiffDifferentiationInterfaceExt)
    # The extension only adds methods for the types of IRDiff, rules, and `static_prep` for the preparations of
    # DifferentiationInterface
    own = [IRDiff.AutoIRDiff, IRDiff.AutoIRDiffForward, IRDiff.jvp, IRDiff.jvp_batch,
        IRDiff.static_prep]
    Aqua.test_piracies(ext; treat_as_own = own)
    # Each of them is needed
    for T in own
        @test !isempty(Aqua.Piracy.hunt(ext; treat_as_own = filter(!=(T), own)))
    end
    Aqua.test_ambiguities(ext)
end

end # module
