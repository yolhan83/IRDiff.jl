# Architecture

## From a function to its derivative

1. **Capture.** The compiler of Julia infers and optimizes the function with `IRDiffInterpreter`, which keeps the calls
   that have a rule instead of inlining them.
2. **Structure.** IRStructurizer turns the basic blocks into nested `if`, `for` and `while` operations.
3. **Analyses.** Which values depend on the arguments, which ones the reverse pass reads again, which arrays a call
   modifies. A last one looks for derivatives that would be lost, and throws.
4. **Differentiation.** Reverse mode builds two functions: a forward pass that records values on a typed tape, and a
   reverse pass that reads it backwards. Forward mode builds a single one, without tape.
5. **Compilation.** The new code is turned back to the representation of Julia, and compiled as an opaque closure (or as
   an ordinary `@generated`-backed function via [`static_prep`](@ref) for `juliac --trim=safe` binaries).
6. **Execution.** The preparation ([`ADPrep`](@ref), [`ForwardADPrep`](@ref)) holds the closures, the shadows and the
   tape, so that the next calls reuse them instead of allocating. Before each run, reverse mode checks that the shadows
   have the sizes, the keys, the stored entries and the shared arrays of the new arguments. If not, it allocates them
   again.

Structured control flow is what makes the reverse of a loop a loop: the number of iterations and the branches taken are
recorded, rather than the list of the blocks that were visited. Those that depend only on the arguments, such as the size
of an array that is never written, are computed again instead of recorded.

The numbers of a loop follow the same idea: the forward pass records as few of them as possible. It keeps those that the reverse pass
cannot find again, such as an element of an array that is written later, and those that are expensive (`exp`, `sin`). The reverse pass
computes the others from them, up to 32 cheap operations or 4 divisions for one recorded number.

In reverse mode, `for v in x` over an array becomes a loop on the indices of `x`: the reverse pass then needs neither
the elements nor the test of the end. The loop is kept as it is when it has a `break`, or when its body calls a function
that may change the size of `x`.

## Shared analysis of structured IR

Both modes build an `_AnalysisIndex` from the IR after their capture and rewrite passes. Each index belongs to one
version of the IR. A pass that changes instructions, arguments or terminators must rebuild the index before the next
analysis. Forward and reverse capture can produce different IR for the same Julia function.

The index links definitions and consumers, records loop ownership and nesting depth, and tracks value transfers by
output field. A `continue` feeds the next iteration. A `break` feeds the loop result, whose fields can differ from
the carried values. An exit inside an `if` still belongs to the enclosing loop. Each region has a contiguous range
of transfers and expressions, so a query on a loop body can ignore its siblings.

Forward mode follows these transfers to find potentially undefined values and to propagate tangent activity.
Only the activity query adds edges for known derivative rules. Reverse mode uses the same loop and branch records
to propagate activity and aliases, collect required primal values and generate both passes. Memory facts distinguish
an allocation that needs a tangent from an argument that can safely be read again. Call effects, work queues and
reachability seeds belong to individual queries. They never alter the structural facts seen by another query.

## Where the code is

| Folder | Content |
| :--- | :--- |
| `src/core/` | types and configuration, shadows, tape, plans already compiled |
| `src/compiler/` | capture of the code, passes that change it before it is differentiated, compilation of the result |
| `src/analysis/` | facts about the code: activity, memory, values to record, derivatives that would be lost |
| `src/rules/` | the rules: how they are written is in `rule_system.jl`. `arrays/` for whole arrays, `forward/` and `batch/` for forward mode |
| `src/reverse/` | the two passes of reverse mode, and the functions that prepare and run them |
| `src/forward/` | the single pass of forward mode, and the functions that prepare and run it |

A function with its own treatment has its own method, `_forward_builtin!(::typeof(f), call)` for instance: supporting
another function means writing a method, not adding a case to a list. The passes find the method by comparing the
function with a table, so that no method is chosen when the program runs.

Each cache belongs to one file, which defines how to empty it; `clear_plan_cache!` calls them all. The extensions use
the exported functions and the names listed in `src/extension_interface.jl`.

## Numbers and memory

A number has a *cotangent*, returned by the reverse pass. An array has a *shadow*, an array of the same size in which
its cotangent is accumulated; two views of an array have shadows that are views of its shadow. A struct that holds both
is [`Mixed`](@ref).

A value overwritten by the function is restored by the reverse pass, so that the rules read the arguments as they were.

## Second and higher orders

Both `AutoIRDiffForward` and `AutoIRDiff` differentiate generated `Core.OpaqueClosure`s as ordinary code (by assigning a
typed wrapper when the closure is known at compile time, and falling back to runtime dispatch when it is only known at
execution). The compiled plans of an inner derivative stay constants of the outer one so they are compiled once, while
its mutable buffers (shadows and tape) receive an outer workspace. This supports all four second-order combinations
(`F/R`, `F/F`, `R/F`, `R/R`) as well as higher orders.

## Next to other tools

| | IRDiff | Enzyme | Mooncake | ForwardDiff |
| :--- | :--- | :--- | :--- | :--- |
| Works on | typed Julia code, with structured control flow | LLVM code | typed Julia code | dual numbers |
| Modes | reverse, forward | reverse, forward | reverse, forward | forward |
| Foreign calls | need a rule | many are handled | need a rule | need a method |
| Rules | `EnzymeRules`, ChainRules | `EnzymeRules` | its own, imports ChainRules | methods for duals |

Enzyme supports more of the language and is the reference for low level code. ForwardDiff is the simplest choice for
few inputs and generic code.
