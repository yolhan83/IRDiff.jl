# Getting started

```@setup start
using IRDiff
import DifferentiationInterface as DI
```

## Reverse or forward

Reverse mode computes the gradient of a function that returns a number, whatever the number of inputs. Forward mode
propagates one or several directions in a single pass (chunks of up to 12 by default, configurable with
`AutoIRDiffForward(; chunksize = ...)`): prefer it for few inputs or tall Jacobians.

For dense Julia arrays of `Float32` or `Float64`, `DI.gradient` with `AutoIRDiffForward()` uses
the same batch size as `DI.jacobian`. A prepared gradient reuses one seed array per direction
in a batch. Use `chunksize = 1` to process one direction at a time and minimize scratch space.

```@example start
f(x) = sum(abs2, x) + x[1] * x[2]
x = [1.0, 2.0, 3.0]
DI.gradient(f, AutoIRDiff(), x)
```

```@example start
DI.derivative(t -> sin(t)^2, AutoIRDiffForward(), 0.5)
```

## Preparation

Compiling the derivative and allocating its memory is done once, by the preparation. It can be reused for any input of
the same type and size, but not by several tasks at once (see [Multithreading](@ref)).

A preparation keeps the code compiled when you created it. After redefining the function, a callee or a
differentiation rule, prepare again to use the new definition. Calls without an explicit preparation look up
a plan in the caller's world, including when one derivative calls another.

!!! warning "Use the same size for the preparation and the execution"
    We strongly recommend to prepare with an input of the size that you will run. With another size, the gradient is
    still correct, but **the buffers are built again**, which allocates and costs time: **at every call** in forward
    mode, and in reverse mode for matrices, structs and other containers; when the size grows in reverse mode for a
    vector of numbers. If you work with several sizes, make one preparation for each. DifferentiationInterface requires
    the same size, and other packages may throw an error or give a wrong result with another one.

```@example start
prep = DI.prepare_gradient(f, AutoIRDiff(), x)
grad = similar(x)
DI.gradient!(f, grad, prep, AutoIRDiff(), [4.0, 5.0, 6.0])
```

## Other arguments

`DI.Constant` stands for an argument without derivative, and `DI.Cache` for memory that the function writes into.

```@example start
function scaled_norm(x, a, tmp)
    tmp .= a .* x
    return sum(abs2, tmp)
end
DI.gradient(scaled_norm, AutoIRDiff(), x, DI.Constant(2.0), DI.Cache(similar(x)))
```

## Functions that write their result

```@example start
function double!(y, x)
    for i in eachindex(y, x)
        y[i] = 2 * x[i]
    end
    return nothing
end
DI.value_and_pullback(double!, zeros(3), AutoIRDiff(), x, (ones(3),))
```

## Several directions

```@example start
DI.pushforward(x -> x .^ 2, AutoIRDiffForward(), x, ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
```

## Long loops

Reverse mode records what it needs at each iteration. [`Revolve`](@ref) keeps a few states only, and computes the others
again: less memory for more time.

```@example start
function simulate(x)
    for _ in 1:1000
        x = x + 0.01 * sin(x)
    end
    return x
end
DI.derivative(simulate, AutoIRDiff(; checkpointing = Revolve(10)), 0.5)
```

## GPU arrays

Operations on whole arrays (broadcasts, reductions, products...) are differentiated as such and give kernels of the same
kind, without scalar indexing. Nothing has to be done: pass a GPU array. The kernels that you write are differentiated too,
see [Kernels](kernels.md).

## Without DifferentiationInterface

```@example start
value_and_gradient(f, x)
```

See the [API reference](@ref).
