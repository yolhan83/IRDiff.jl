# IRDiff.jl

**Derivatives of the Julia code that you already write: loops, mutation, structs, threads and GPU kernels.**

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://yolhan83.github.io/IRDiff.jl/dev)
[![Tests](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Test.yml/badge.svg?branch=main)](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Test.yml?query=branch%3Amain)

Write your function as usual, and ask for its gradient:

```julia
using IRDiff
import DifferentiationInterface as DI

# How far does a ball go in one second, with the friction of the air?
function distance(throw)
    speed, angle = throw
    position = [0.0, 0.0]
    velocity = [speed * cos(angle), speed * sin(angle)]
    for _ in 1:100
        position .+= 0.01 .* velocity
        velocity .*= 0.999
        velocity[2] -= 0.0981
    end
    return position[1]
end

DI.gradient(distance, AutoIRDiff(), [10.0, 0.8])
```

A loop, arrays modified in place, no special type and no rewriting.

## Features

- **Ordinary Julia code**: loops, branches, mutation, structs, closures, dictionaries, views, broadcasts and linear algebra.
- **Reverse and forward modes**: `AutoIRDiff()` for gradients, `AutoIRDiffForward()` for a few directions, and both together for
  Hessians.
- **Threads and GPU**: `Threads.@threads`, GPU arrays, and kernels written with KernelAbstractions.
- **Prepared derivatives**: that of a type-stable loop over numbers runs without allocation.
- **Rules**: those of ChainRules and of EnzymeRules are used, and `find_rules` shows which ones.
- **Clear errors**: code that IRDiff cannot differentiate throws, with the reason. The few cases that are up to you are
  [listed](https://yolhan83.github.io/IRDiff.jl/dev/explanation/limitations/).
- **Small binaries**: derivatives compile with `juliac --trim=safe`.

## Installation

IRDiff needs Julia 1.13 or 1.14.

```julia
using Pkg
Pkg.add(url = "https://github.com/yolhan83/IRDiff.jl")
Pkg.add("DifferentiationInterface")
```

## A quick tour

### Repeat a gradient without paying the preparation again

```julia
loss(x) = sum(abs2, x) + prod(x)
x = [1.0, 2.0, 3.0]

prep = DI.prepare_gradient(loss, AutoIRDiff(), x)
grad = similar(x)
DI.gradient!(loss, grad, prep, AutoIRDiff(), x)
```

### Second derivatives

```julia
DI.hessian(loss, DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()), x)
```

### A kernel, on the CPU or on a GPU

With KernelAbstractions 0.10.9 or later:

```julia
using KernelAbstractions

@kernel function wave!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = sin(x[i]) * x[i]
end

function energy(x)
    y = similar(x)
    wave!(get_backend(x))(y, x; ndrange = length(x))
    return sum(abs2, y)
end

DI.gradient(energy, AutoIRDiff(), x)
```

### See where a derivative comes from

```julia
find_rules(distance, [10.0, 0.8]; recursive = true)
```

## Learn more

| I want to... | Read |
| :--- | :--- |
| start | [Getting started](https://yolhan83.github.io/IRDiff.jl/dev/tutorials/getting_started/) |
| compute Hessians, or use sparse matrices | [Second order and sparsity](https://yolhan83.github.io/IRDiff.jl/dev/tutorials/second_order_sparse/) |
| use several threads | [Multithreading](https://yolhan83.github.io/IRDiff.jl/dev/tutorials/multithreading/) |
| differentiate GPU kernels | [Kernels](https://yolhan83.github.io/IRDiff.jl/dev/tutorials/kernels/) |
| write a rule, or see which ones are used | [Rules](https://yolhan83.github.io/IRDiff.jl/dev/tutorials/rules/) |
| build a small binary | [Standalone binaries](https://yolhan83.github.io/IRDiff.jl/dev/tutorials/juliac/) |
| compare the speed with Enzyme, Mooncake and ForwardDiff | [Performance](https://yolhan83.github.io/IRDiff.jl/dev/performance/) |

## Good to know

- IRDiff is young, and works on the internals of the compiler of Julia.
- It likes code whose types are inferred, as Julia does.
- The `catch` of a `try` is not supported when an error happens, nor recursive functions in reverse mode. The
  [limitations](https://yolhan83.github.io/IRDiff.jl/dev/explanation/limitations/) give the whole list, with what to write instead.

Something fails, or gives a wrong result? Please [open an issue](https://github.com/yolhan83/IRDiff.jl/issues) with a small example.
