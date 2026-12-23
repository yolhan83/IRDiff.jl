module IRDiffDifferentiationInterfaceExt

using PrecompileTools: @compile_workload, @setup_workload
using IRDiff
import ADTypes
import DifferentiationInterface as DI

# What this extension uses of IRDiff, beside its exported functions, is listed in `src/extension_interface.jl`
include("contexts.jl")
include("pullback_one_argument.jl")
include("pullback_two_arguments.jl")
include("derivative.jl")
include("gradient.jl")
include("forward.jl")
include("forward_objects.jl")
include("second_order.jl")
include("static.jl")
include("precompile.jl")

end # module IRDiffDifferentiationInterfaceExt
