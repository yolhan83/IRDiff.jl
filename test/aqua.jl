module AquaTests

using Aqua, IRDiff, Test
import DifferentiationInterface, ComponentArrays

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
    # The extension for ComponentArrays only names functions with `@ignore_rules`, a predicate of IRDiff
    ca = Base.get_extension(IRDiff, :IRDiffComponentArraysExt)
    Aqua.test_piracies(ca; treat_as_own = [IRDiff._is_ignored_rule])
    @test !isempty(Aqua.Piracy.hunt(ca))
end

end # module
