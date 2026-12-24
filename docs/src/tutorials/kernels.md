# Kernels

IRDiff differentiates the kernels of [KernelAbstractions](https://github.com/JuliaGPU/KernelAbstractions.jl) and of
KernelInterface, the smaller package on which it is built, in both modes.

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

DI.gradient(f, AutoIRDiff(), [1.0, 2.0, 3.0])          # reverse mode
DI.gradient(f, AutoIRDiffForward(), [1.0, 2.0, 3.0])   # forward mode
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

In forward mode, IRDiff replaces the launch by that of another kernel, which computes the values and their derivatives
together. In reverse mode there are two: one for the values, which keeps what the derivative needs, then one that goes backwards.
The back end compiles these kernels as any other: IRDiff has no code for a given GPU. The tests run on `Array` and on `JLArray`,
which use the processor.

The first kernel keeps little: the second one computes again what follows from the arguments, from the position of the item and from the
arrays that the kernel only reads.

A kernel cannot make an array longer, so the memory of the reverse mode is reserved before the launch. When something must be kept at
each iteration of a loop, a first launch counts how much, on copies of the arrays that the kernel writes: a gradient then launches
three kernels. This memory grows with the number of items and of iterations.

The memory of a group (`@localmem`) and that of an item (`@private`) end with the kernel, but the reverse pass needs them again. In
the derivative, in both modes, they are parts of an array of the back end, also reserved before the launch. The items wait at the same
barriers in the reverse pass, in the opposite order.

Items that read the same entry of an array add to the same derivative. These sums are atomic, and their order is not fixed: the last
digits of a gradient may change from one run to the next.

KernelAbstractions 0.10.9 or later is needed: before, its kernels did not go through KernelInterface. The rest of IRDiff works with
KernelAbstractions 0.9 too.

## What works

| In the kernel | Forward | Reverse |
| :--- | :--- | :--- |
| Loops, conditions, functions of the program | yes | yes |
| Arrays, views and transposes of arrays, numbers and structs as arguments | yes | yes |
| Arrays captured by the function | yes | yes |
| `@index`, `@ndrange`, `@groupsize`, and the functions of KernelInterface that give a position or a size | yes | yes |
| `@atomic y[i] += x`, `@atomic y[i] -= x` | yes | yes |
| Any `@atomic` on an array of integers | yes | yes |
| `@localmem`, `KI.localmemory`, `@private` | yes | yes |
| `@synchronize`, `KI.barrier`, `KI.sub_group_barrier` | yes | yes |
| `KI.shfl`, `KI.shfl_up`, `KI.shfl_down`, `KI.shfl_xor` | yes | yes |
| `KI.sub_group_reduce`, `KI.sub_group_scan`, `KI.sub_group_exclusive_scan`, with any operation | yes | yes |
| `KI.sub_group_any`, `KI.sub_group_all`, `KI.sub_group_ballot` | yes | yes |

Second derivatives work with forward over reverse, and forward over forward:

```julia
DI.hessian(f, DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()), x)
```

A struct that holds arrays needs `Adapt.@adapt_structure`, as for the kernel itself.

An array that receives derivatives must have one. A buffer that is a global or a `DI.Constant` has none: IRDiff throws an error
which says to pass it as a `DI.Cache`.

## Planned

These throw an error that names the function, and never give a wrong derivative.

- In reverse mode: a number that depends on the differentiated arguments and that the function captures (pass it as an argument);
  arrays whose elements mix numbers of several types.
- The second derivative, forward over reverse, of a kernel whose function captures arrays with derivatives.
- `@print` and `KI._print`.
- `@atomic` with another operation than `+` and `-`, and the atomic reads and writes, on an array with derivatives.
- Groups as large as those of the kernel itself: a derivative uses more memory on the stack, so the back end may only accept smaller groups
  for it. Its error gives the largest size.
- A kernel that works in sub-groups, compiled by `KI.kernel_function` with other keyword arguments than `sub_group_size`: IRDiff cannot
  find the width of its sub-groups.
