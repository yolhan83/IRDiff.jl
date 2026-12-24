# Kernels

IRDiff differentiates the kernels of [KernelAbstractions](https://github.com/JuliaGPU/KernelAbstractions.jl) and of
KernelInterface, the smaller package on which it is built, in **forward mode**. Reverse mode is [planned](@ref Planned).

```julia
using IRDiff, KernelAbstractions
import DifferentiationInterface as DI

@kernel function square!(y, @Const(x), a)
    i = @index(Global)
    @inbounds y[i] = a * x[i]^2
end

function f(x)
    y = similar(x)
    square!(get_backend(x))(y, x, x[1]; ndrange = length(x))
    return sum(y)
end

DI.gradient(f, AutoIRDiffForward(), [1.0, 2.0, 3.0])
```

Nothing has to be declared for a kernel. A kernel launched with KernelInterface alone works in the same way:

```julia
import KernelInterface as KI

function square_item!(y, x)
    i = KI.get_global_id().x
    i <= length(y) && (@inbounds y[i] = x[i]^2)
    return nothing
end

function g(x)
    y = similar(x)
    KI.@launch KI.get_backend(x) ndrange=length(x) square_item!(y, x)
    return sum(y)
end
```

## How it works

IRDiff replaces the launch by that of another kernel, which computes the values and their derivatives together. The back
end compiles this kernel as any other: IRDiff has no code for a given GPU. The tests run on `Array` and on `JLArray`, which use the
processor.

KernelAbstractions 0.10.9 or later is needed.

## What works

| In the kernel | |
| :--- | :--- |
| Loops, conditions, functions of the program | yes |
| Arrays, views and transposes of arrays, numbers and structs as arguments | yes |
| Arrays captured by the function | yes |
| `@index`, `@ndrange`, `@groupsize`, and the functions of KernelInterface that give a position or a size | yes |
| `@private` | yes |
| `@synchronize`, `KI.barrier`, `KI.sub_group_barrier` | yes |
| `@atomic y[i] += x`, `@atomic y[i] -= x` | yes |
| Any `@atomic` on an array of integers | yes |

Second derivatives work with forward over forward:

```julia
DI.hessian(f, DI.SecondOrder(AutoIRDiffForward(), AutoIRDiffForward()), x)
```

A struct that holds arrays needs `Adapt.@adapt_structure`, as for the kernel itself.

An array that receives derivatives must have one. A buffer that is a global or a `DI.Constant` has none: IRDiff throws an error
which says to pass it as a `DI.Cache`.

## Planned

These throw an error that names the function, and never give a wrong derivative.

- Reverse mode, for all kernels.
- `@localmem`, and `KI.localmemory`.
- The functions of KernelInterface that exchange values between the items of a group: `shfl`, `shfl_up`, `shfl_down`,
  `shfl_xor`, `sub_group_any`, `sub_group_all`, `sub_group_ballot`, `sub_group_reduce`, `sub_group_scan` and
  `sub_group_exclusive_scan`.
- `@print` and `KI._print`.
- `@atomic` with another operation than `+` and `-`, and the atomic reads and writes, on an array with derivatives.
