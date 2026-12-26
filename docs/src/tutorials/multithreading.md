# Multithreading

There are two ways to use several threads with IRDiff:

- **differentiate a function that contains `Threads.@threads` loops**, in reverse and in forward mode;
- **compute several derivatives at the same time**, one per task.

Start Julia with several threads, for example `julia --threads=4`. Nothing has to be set in IRDiff.

```@setup threads
using IRDiff
using Base.Threads
import DifferentiationInterface as DI
message(f, backend, x) =
    try
        DI.gradient(f, backend, x)
        error("this should throw")
    catch e
        Text(first(split(sprint(showerror, e), "\n\n")))
    end
```

## A loop with `@threads`

Write the loop as usual, and differentiate the function that contains it:

```@example threads
function energy(x)
    y = similar(x)
    @threads for i in eachindex(x)
        y[i] = sin(x[i]) * x[1]
    end
    return sum(abs2, y)
end

x = [0.1, 0.2, 0.3, 0.4]
DI.gradient(energy, AutoIRDiff(), x)
```

```@example threads
only(DI.pushforward(energy, AutoIRDiffForward(), x, ([1.0, 0.0, 0.0, 0.0],)))
```

All the tasks read `x[1]` here. That is safe: in reverse mode, IRDiff makes sure that two tasks never add to the same
cotangent at the same time.

The function itself must be free of data races, as for any code with threads: a loop whose result depends on the order of
the tasks has no well-defined derivative.

## Reductions

A sum cannot be written `s += x[i]` in the loop, because all the tasks would assign the same variable. IRDiff refuses it:

```@example threads
function racy_sum(x)
    s = 0.0
    @threads for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
message(racy_sum, AutoIRDiff(), x)
```

Cut the iterations into groups, give each group its own element of an array, and reduce this array after the loop:

```@example threads
function threaded_sum(x)
    groups = collect(Iterators.partition(eachindex(x), cld(length(x), nthreads())))
    partial = zeros(eltype(x), length(groups))
    @threads for k in eachindex(groups)
        s = zero(eltype(x))
        for i in groups[k]
            s += x[i]^2
        end
        partial[k] = s
    end
    return sum(partial)
end
DI.gradient(threaded_sum, AutoIRDiff(), x)
```

The variable `s` is now created inside the loop, so each iteration has its own.

## When the reverse pass is parallel

The forward mode always keeps the tasks of the loop. So does the first half of the reverse mode, which runs the function
and records what it needs. The second half, which goes back through the loop, is parallel only if IRDiff can prove that
the tasks do not disturb each other. Otherwise it runs them one after the other: **the gradient is right in both cases,
only the time changes.**

| In the loop | Reverse pass |
| :--- | :--- |
| Arrays of numbers used by their indices: `x[i]`, `x[i - 1]`, `A[i, j]`, `x[a:b]` | parallel |
| The same accesses, in a function called by the loop | parallel |
| Views of an array of the function: `view(x, a:b)`, `@view A[:, j]` | one task after the other |
| Structs that contain arrays, vectors of vectors | one task after the other |
| An array that some tasks read and others write, at different indices | one task after the other |
| Buffers chosen by `threadid()` | one task after the other |
| A light loop that captures much larger arrays | one task after the other |
| Second order | one task after the other |

If the gradient of a large loop is slower than expected, look for a view first, and replace it by the indices:

```julia
s += sum(view(x, groups[k]))    # one task after the other

for i in groups[k]              # parallel
    s += x[i]
end
```

An array that several tasks read, such as `x[1]` above, costs one copy of its cotangent per task: count on this memory for
large arrays.

## Is it worth it?

Median times of the sum of `sin(x[i]) * exp(x[i])`, written in an array by a plain loop or by a `@threads` loop, with four
threads on an Apple M1 (Julia 1.13.5):

| N | Function: plain | Function: threads | Gradient: plain | Gradient: threads |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 5.2 μs | 8.0 μs | 12.2 μs | 19.8 μs |
| 4,000 | 21.2 μs | 17.3 μs | 53.0 μs | 51.4 μs |
| 16,000 | 86.9 μs | 38.7 μs | 215 μs | 126 μs |
| 256,000 | 1.44 ms | 0.41 ms | 3.43 ms | 1.30 ms |

Starting the tasks takes a few microseconds, twice in reverse mode. As a rule, the gradient is worth threading when the
function is. See the *Threads* rows of [Performance](@ref) for other loops and other packages.

## Second order

Use forward over reverse:

```@example threads
second = DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff())
only(DI.hvp(threaded_sum, second, x, ([1.0, 0.0, 0.0, 0.0],)))
```

The loop back runs one task after the other, so threads help less than for a gradient. Reverse over forward and reverse
over reverse throw for a function with `@threads` (and are not supported for OhMyThreads either).

## OhMyThreads

`tmapreduce`, `treduce`, `treducemap`, `tmap`, `tmap!`, `tcollect` and `tforeach` of OhMyThreads work in both modes, and for second
derivatives as above:

```julia
using OhMyThreads
f(x) = (a = x[1]; tmapreduce(i -> a * sin(x[i]), +, eachindex(x); ntasks = 4))
DI.gradient(f, AutoIRDiff(), x)
```

OhMyThreads runs the tasks, with the scheduler of the program, and the function runs once per element. The reverse pass runs
the chunks in parallel too. Each task adds to its own copy of the derivative of the arrays that the function captures, so an
array given as an argument (`tmap(f, x)`) takes less memory than one captured (`tmap(i -> f(x[i]), 1:n)`). When the function
writes in an array that it captures, as most `tforeach` loops do, or when two chunks may use the same memory, the reverse pass
runs one chunk after the other.

Julia does not know the type of `tmap(f, x; scheduler = :static)`: the scheduler is only chosen when the program runs. Reverse
mode needs this type. Write `scheduler = StaticScheduler()`, or give the type of the elements: `tmap(f, Float64, x; scheduler =
:static)`. `tmapreduce` takes any form.

`@tasks` calls these functions, and works too. Buffers in a `TaskLocalValue` are refused. A buffer per task works with `WithTaskIndex`.

## What is refused

A loop that IRDiff cannot differentiate throws an error, which says what to write instead.

| In the loop | Reverse | Forward |
| :--- | :--- | :--- |
| Assigning a variable of the function (`s += x[i]`) | error | error |
| `SpinLock` | error | yes |
| `ReentrantLock`, `Semaphore`, `Event`, `Channel` | error | error |
| `@threads :greedy` (`:dynamic` and `:static` work) | error | yes |
| `Threads.Atomic` or `@atomic` update of an active value | error | error |
| `Threads.@spawn`, `@async` | error | error |

Reverse mode has to go through the operations backwards. A lock puts the tasks in an order that changes at each run and is
not recorded:

```@example threads
function product_with_lock(x)
    r, l = Ref(1.0), SpinLock()
    @threads for i in eachindex(x)
        lock(l)
        r[] *= x[i]
        unlock(l)
    end
    return r[]
end
message(product_with_lock, AutoIRDiff(), x)
```

```@example threads
DI.gradient(product_with_lock, AutoIRDiffForward(), x)
```

## Several derivatives at the same time

To differentiate the same function at many points, thread the outer loop. **A preparation holds buffers, so two tasks must
never use the same one**: make one per group of points.

```@example threads
loss(x) = sum(abs2, x) * x[1]

function all_gradients(f, points)
    backend = AutoIRDiff()
    grads = [similar(p) for p in points]
    groups = collect(Iterators.partition(
        eachindex(points), cld(length(points), nthreads())))
    preps = [DI.prepare_gradient(f, backend, first(points)) for _ in groups]
    @threads for k in eachindex(groups)
        for j in groups[k]
            DI.gradient!(f, grads[j], preps[k], backend, points[j])
        end
    end
    return grads
end

all_gradients(loss, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
```

!!! warning "Do not choose the preparation with `threadid()`"
    A task can move to another thread while it runs, and two tasks would then use the same preparation. Choose it with
    the number of the group, as above.

This is often the best choice when there are many independent points: the tasks start once, and each gradient stays an
ordinary one. All the points need the same size, see [Preparation](@ref).
