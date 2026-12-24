module IRDiffKernelAbstractionsExt

using IRDiff
import KernelAbstractions as KA
import KernelInterface as KI
using IRDiff: IRDiffConfig, ReverseConfig, @kernel_rules, ACT_CONST, ACT_DUPLICATED,
              KernelArray, by_value,
              record_kernel, kernel_arrays, ForwardKernel,
              argument_tangents, directions, from_directions, hold_types,
              kernel_memory, new_memory,
              new_tangents,
              KernelWithMemory, wrapped_tangent, call_with_memory, with_launch

# Before this version, a kernel is not launched by KernelInterface: it is left as it is
pkgversion(KA) >= v"0.10.9" && include("launches.jl")

end
