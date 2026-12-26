# Limitations

```@setup limits
using IRDiff
import DifferentiationInterface as DI
import ADTypes
message(f, backend, x) =
    try
        DI.gradient(f, backend, x)
        error("this should throw")
    catch e
        Text(first(split(sprint(showerror, e), "\n\n")))
    end
```

IRDiff aims at a right derivative or an error. This page lists what throws, then the few cases that are up to you.

| Construct | Reverse | Forward | Instead |
| :--- | :--- | :--- | :--- |
| `try`/`catch`/`finally` | yes when no error happens in the `try`, error otherwise, see [Exceptions](@ref) | same | a branch, or a rule |
| Scope of a `ScopedValue` (`with(v => 1) do`) | error | error | an argument, or a scope around the differentiation |
| `Threads.@threads` | yes. The reverse pass is parallel too when the captured arrays are used by their indices (`x[i]`, `x[a:b]`), and runs the tasks one after the other otherwise: views, buffers by `threadid()`, light loops over large arrays, second order | yes | see [Multithreading](@ref) |
| `Threads.@threads` loop with a lock, or that waits for another task | error | yes for a `SpinLock` | `AutoIRDiffForward()`, or one element of an array for each group of iterations |
| `Threads.@threads :greedy` | error | yes | `:dynamic` or `:static` |
| `Threads.@threads` loop that assigns a variable of the function (`s += x[i]`) | error | error | one element of an array for each group of iterations |
| `Threads.@spawn`, other tasks | error | error | `tmap`, `tmapreduce` of OhMyThreads, or parallelize around the differentiation |
| `TaskLocalValue` of OhMyThreads | error | error | `WithTaskIndex`, see [Multithreading](@ref) |
| Atomic read-modify-write update of an active value (`atomic_add!`, `@atomic a.v += x`, `@atomicswap`, `@atomicreplace`) | error | error | one element of an array for each group of iterations |
| `ccall` and `llvmcall` on active values, LAPACK without rule (`schur`, `qr` with pivots) | error | error | a rule |
| `qr` of a matrix with more columns than rows, last columns of its square `Q` | error | error | `Matrix(F.Q)` |
| Number rebuilt from its bits (`reinterpret`), or written through them (`reinterpret(Int64, y)[1] = i`) | error | error | a rule |
| Integers as the argument to differentiate (`3`, `[1, 2]`) | error | error | `3.0`, `float(x)` |
| Memory accessed through a pointer | error | yes | the array itself |
| Values whose type is not inferred (`Any`, globals that are not `const`) | error | yes, slower | `@code_warntype` |
| Variable modified by a closure, without a type (`Core.Box`) | yes, slower. Error for an array assigned again before the closure, a recursive local function, a variable with more than 3 types | yes, slower | see [Types that are not inferred](@ref) |
| Function that depends on how many times it is called (a counter, `rand`), applied to the elements of an array that is not an `Array` | error in some cases | error in some cases | see [Functions that depend on the number of calls](@ref) |
| Active value written into a global, a captured buffer or a `DI.Constant`, then read | error | error, also if it is not read | `DI.Cache`, or a rule |
| `Dict` whose keys are active | error | yes | active values, not keys |
| `IdDict` whose type of values is not concrete, iteration on one whose keys may be active | error | error | `IdDict{Symbol,Float64}()` |
| Function only known when the program runs (`Ref{Any}`, arguments splatted from an `Any`) | error | yes | an argument or a `const` |
| `invoke` of a method that is not the most specific one, on active values | error | error | a function with its own name |
| Active value whose inferred type is abstract (a type of your own), returned by a call or read from a field, an array or a `Dict` | error | yes | a concrete type, or a small `Union` |
| Recursive functions | error | yes | a loop, or a rule |
| `Base.invokelatest`, `eval` | error | error | call the function itself |
| `setprecision(f, n)` whose result has a type that is not inferred | error | error | a result of a single type |
| `deepcopy` of an immutable struct | works when Julia eliminates the copy, as for two `Float64` fields. Can fail when a field is an array | yes | construct a new value and copy its arrays explicitly |
| Array of structs with both a `Float64` and a `Vector{Float64}` field | yes for construction, indexing and reductions such as `sum(t -> t.a * sum(t.w), v)` | yes | |
| `Dict` with the same mixed struct as its value type | can fail when reading or storing values | yes | separate the scalar and array fields into two dictionaries |
| Array of structs with a field of abstract type, built by a comprehension | error | yes | a concrete type of field |
| `A \ b` where `A` has more rows than columns, or fewer, and not a full rank | error | error | a full rank |
| Local `Core.OpaqueClosure` (`@opaque`) capturing an active value | error if the closure creation remains in the IR | same | a regular closure |
| `Threads.@threads` or OhMyThreads with reverse over forward or reverse over reverse | error | | `AutoIRDiff()` (`SecondOrder(AutoIRDiffForward(), AutoIRDiff())`) |

Julia can inline a direct call to a local `@opaque` and eliminate the closure before IRDiff sees it.
Passing the same closure through an `@noinline` helper can therefore turn a working example into an error in both modes.

`Dict`s and `IdDict`s of active values, `BigFloat` with all its digits, `setprecision(f, n)`, `deepcopy`, lists and trees, `@goto`, comprehensions, generators, `while`, keyword arguments, `sort`, `Core.OpaqueClosure` (constant or passed as an argument), reverse mode inside reverse mode (see [Combinations](@ref)),
arrays and dictionaries of structs or of arrays, vectors whose length changes (`push!`, `pop!`, `append!`, `insert!`, `filter!`...), complex numbers, and
the factorizations `cholesky`, `lu`, `qr`, thin `svd`, and `eigen` and `eigvals` of symmetric matrices work.

IRDiff has native rules for dense real `Float32` and `Float64` matrices for thin `svd`, `svdvals`, the spectral
norm (`opnorm(A)`), and the matrix exponential. Use a real `Symmetric` or `Hermitian` wrapper for `eigen` and
`eigvals`, for `A^2.5`, `exp`, `cos`, `cbrt`... of a symmetric matrix, whose eigenvalues may be equal, and a positive
definite matrix in such a wrapper for the principal matrix square root. The derivatives
of LU assume that the pivot choices stay fixed. For singular vectors, use full-rank inputs with distinct singular
values. Only the leading singular value needs to be simple and nonzero for the first derivative of the spectral norm.

## Foreign calls

The code behind a `ccall` is unknown, so it is refused as soon as it may read or write an active value, even through a
pointer. The calls that only see constants are kept.

```@example limits
c_sin(x) = ccall(:sin, Float64, (Float64,), x[1])
message(c_sin, AutoIRDiff(), [0.5])
```

See [Rules](../tutorials/rules.md).

## Exceptions

A `try` is differentiated as if no error happened in it:

```@example limits
@noinline checked_log(x) = x > 0 ? log(x) : error("x must be positive")
safe_log(x) = try
    checked_log(x[1])
catch
    0.0
end
DI.gradient(safe_log, AutoIRDiff(), [0.5])
```

When an error happens, the `catch` does not run, and the error leaves the function. You get this error, never a wrong derivative:

```@example limits
message(safe_log, AutoIRDiff(), [-0.5])
```

The code of a `finally` runs when all goes well, but not after an error: a lock taken by `lock(l) do` then stays taken, and a
file stays open. When errors are a normal case of your function, replace the `try` by a branch, or write a
[rule](../tutorials/rules.md) for the function that contains it.

## Buffers

A global, an object captured by the function and a `DI.Constant` have no place for a derivative. Writing an active value
there and reading it back would lose this derivative:

```@example limits
const BUFFER = zeros(2)
function with_buffer(x)
    BUFFER .= x .^ 2
    return sum(BUFFER)
end
message(with_buffer, AutoIRDiff(), [1.0, 2.0])
```

Give the buffer to the function as an argument, and pass it as a `DI.Cache`:

```@example limits
with_buffer(x, buffer) = (buffer .= x .^ 2; sum(buffer))
DI.gradient(with_buffer, AutoIRDiff(), [1.0, 2.0], DI.Cache(zeros(2)))
```

When the arguments cannot change, write a [rule](../tutorials/rules.md) for the function that writes and reads the buffer.
This is also true for a buffer that is stored in an object (a structure, a tuple, a `Ref`), and written through this
object. In forward mode, a value whose derivative is zero can be written into constant memory, unless this memory is stored
in such an object.
Reverse mode accepts a value that is written and never read back, such as a log. It takes two different arguments, or two
fields of an argument, for different memory, and trusts a rule for what it writes.

## Functions that depend on the number of calls

Julia does not promise that `map`, `sum`, `mapreduce` or `g.(A)` call the function once per element. For a sparse matrix,
`sum(g, A)` calls `g` once for all the zeros. For a `Diagonal`, `g.(A)` first calls `g` with a zero, to know whether the
zeros stay zero. The result of a function that counts its calls is then a detail of the type of the array.

IRDiff differentiates such functions over an `Array`. Over other arrays it does so when it makes the same calls as Julia, and
throws otherwise. In reverse mode, a broadcast over a matrix with a structure (`Diagonal`, `UpperTriangular`...) throws when
these three conditions are met:

1. the matrix has a structure;
2. the function modifies memory: a counter, `rand`, a buffer, a lock;
3. the function captures an active value, here `a`.

```@example limits
using LinearAlgebra
function counted(x)
    n, a = Ref(0), x[1]
    g = v -> (n[] += 1; n[] * v * a)
    return sum(g.(Diagonal(x)))
end
message(counted, AutoIRDiff(), [1.0, 2.0])
```

The other cases that throw, for a function that modifies memory:

- the reductions of a sparse matrix (`sum(g, A)`, `maximum`, `mapreduce`) in both modes, and `map` in reverse mode;
- `map!` into an array that is not an `Array`, in forward mode;
- `g.(A)` over a sparse matrix in both modes, or over some arrays of packages in forward mode, when `g` also captures an active
  value.

IRDiff does not know whether the result depends on the number of calls: it also refuses a buffer that each call fills again.

Instead, write the loop, which says how many times the function is called:

```@example limits
function counted_loop(x)
    s = 0.0
    for i in eachindex(x)
        s += i * x[i] * x[1]
    end
    return s
end
DI.gradient(counted_loop, AutoIRDiff(), [1.0, 2.0])
```

Or convert to a `Matrix`. The function is then called for the zeros too, and a counter gives another value.

## Types that are not inferred

Julia keeps a variable that a closure modifies in a box, without its type. IRDiff finds the type and differentiates such
code, in both modes:

```@example limits
function boxed(x)
    s = 0.0
    foreach(v -> (s += v^2), x)
    return s
end
DI.gradient(boxed, AutoIRDiff(), [1.0, 2.0])
```

The function itself is slow, and so is its derivative. IRDiff warns once for each such variable of your code, with its name
and the line of the closure; `boxes_warn = false` in the backend removes this warning. A `Ref` keeps the type, and is
much faster:

```@example limits
function with_ref(x)
    s = Ref(0.0)
    foreach(v -> (s[] += v^2), x)
    return s[]
end
DI.gradient(with_ref, AutoIRDiff(), [1.0, 2.0])
```

## What does not throw

- **A branch point** gives the derivative of the taken side, or zero, even where the function is smooth. Rewrite the
  function branch-free or provide a rule if another convention is needed.
- **Rounding of derivatives.** In a loop such as `s += f(x[i])`, forward mode may add the tangents in any order, which
  lets the compiler process several terms at a time. The last digits of the derivative can differ from a sum in the
  order of the program. The value of the function keeps its order, and `NaN` and infinite values still propagate.
- **A function that modifies its argument** is evaluated once per pass. Forward mode makes several for a gradient, each on
  the already modified argument. Copy the argument inside the function.
- **The same buffer given twice**, as two constant arguments or in two fields of a captured object: an active value written
  through one and read through the other has no derivative.
- **Points without derivative** give the one of a side, or zero, as most tools do: `abs(0.0)`, `max(x, x)`.
- **Vectors of `eigen` and `svd`** have no derivative when eigenvalues or singular values are equal. Results can be
  nonfinite or depend on the basis chosen by the factorization.
- **The same array twice in the argument**, as in `(A, A)` or in two fields of a struct, has a single shadow: each of its
  two places in the gradient holds the total.
- **Large reductions** (`sum`, `mapreduce`) of the differentiated function are computed from left to right, not pairwise:
  the last bits of the value may differ from those of Base.
- **A wrong rule** gives a wrong derivative.
- **A result read from a cache** that an earlier call has filled, such as a global `Dict`, is a constant: its derivative is
  zero.
- **Your own methods of Base functions** (`size`, `similar`, `==`, `copyto!`...) must keep the meaning of those of Julia: a
  `size` that modifies its argument, or a `similar` whose content is used, gives a wrong derivative.
- **A prepared object** holds memory that is reused: do not share it between tasks, and
  do not run it again inside the function that it differentiates (a DifferentiationInterface preparation captured by an
  outer derivative gets its own workspace). Plain arrays returned by
  [`value_and_gradient`](@ref) are copied (use [`value_and_gradient!`](@ref) to avoid allocating), but mutable fields
  inside a hybrid ([`Mixed`](@ref)) struct gradient alias the preparation's shadow memory and are overwritten by the
  next call.
