# Rules

A rule gives the derivative of a function instead of its code. Most code needs none: IRDiff differentiates loops,
branches, mutation, structs and linear algebra itself. A rule is for code that IRDiff cannot differentiate (a call to C,
a `try` that catches an error), or whose derivative is simpler or faster written by hand.

IRDiff reads the rules of two formats, the same ones that other backends read:

| Format | Reverse mode | Forward mode | May modify its arguments |
| :--- | :--- | :--- | :--- |
| `EnzymeRules` (EnzymeCore) | `augmented_primal` and `reverse` | `forward` | yes |
| `ChainRulesCore` | `rrule` | `frule` | [not in reverse mode](@ref modifying_chainrules) |

A package that already has rules for Enzyme or Zygote works with IRDiff without any change.

## Which rule is used

For each call, IRDiff takes the first of these that exists:

1. **Inactive**: the function is marked with `EnzymeRules.inactive`, or has no derivative (`println`, `string`...).
2. **The rules of IRDiff** for numbers, arrays, broadcasts and linear algebra. They cannot be replaced. Those for the
   functions of a package (OhMyThreads) give way to a rule named with [`@import_chainrule`](@ref).
3. **An `rrule` or `frule` named with [`@import_chainrule`](@ref).**
4. **`EnzymeRules`**: `augmented_primal` and `reverse`, or `forward`.
5. **`ChainRulesCore`**: `rrule` or `frule`. One that always returns `nothing` for these types, as with
   `ChainRulesCore.@opt_out`, does not count.
6. **No rule**: the code of the function is differentiated.

A function named with [`@ignore_rules`](@ref) skips 3, 4 and 5: its code is differentiated.

The `rrule`s of ChainRules.jl itself are only used for the code of LinearAlgebra: for the functions of Base,
differentiating their code is faster. The rules of other packages and your own are always used.

A broadcast or a reduction (`g.(x)`, `sum(g, x)`) follows the rules of `g`, and of the functions that `g` calls. It then
calls `g` for one element at a time, which is slower than the broadcast of a function without rule. On a GPU it stays a
broadcast: the rule of `g` must then be code that the GPU can run.

A rule defined after a first derivative is taken into account: the derivatives already compiled are compiled again.

## See which rules are used

[`find_rules`](@ref) gives the rules that exist for a call, without running it. The first one is the one that IRDiff uses:

```@example find
using IRDiff, ChainRulesCore, LinearAlgebra
find_rules(sin, 1.0)
```

Here IRDiff has its own rule, and the one of ChainRules is not used. With `recursive = true`, `find_rules` follows the code of the
function, and shows the rule taken for each call:

```@example find
@noinline cube(x) = x^3
ChainRulesCore.rrule(::typeof(cube), x::Float64) = cube(x), dy -> (NoTangent(), 3dy * x^2)

@noinline energy(x) = norm(x) + cube(x[1])
loss(x) = energy(x) * sin(x[2])
find_rules(loss, [1.0, 2.0]; recursive = true)
```

- **"its code"**: no rule, IRDiff differentiates the code of the function, whose calls are below it.
- **`ChainRules` or `EnzymeRules`**: followed by the package and the line where the rule is written.
- **"no derivative"**: the function is marked as inactive.
- A name such as `_broadcast_loop` is the loop of IRDiff that replaces a broadcast or a reduction.
- The calls for which IRDiff has the only rule are hidden: `hide_irdiff = false` shows them.
- A small function that Julia inlines does not appear, but the calls that it makes do. The rules of ChainRules.jl for such a function
  (`sort`, `cat`) are used when it is differentiated itself, not inside other code.

This derivative uses the rule of `cube`. To differentiate its code instead, ignore the rule, and check:

```@example find
IRDiff.@ignore_rules cube(::Float64)
find_rules(cube, 1.0)
```

| You see | You want | What to do |
| :--- | :--- | :--- |
| `ChainRules` or `EnzymeRules` | the code of the function | [`@ignore_rules`](@ref) |
| `EnzymeRules`, or the rule of IRDiff for a function of a package | the rule of ChainRules | [`@import_chainrule`](@ref) |
| "its code", and an error or a slow derivative | a rule | write one, as below |
| rules of other packages that you never want | none of them | `AutoIRDiff(chainrules_fallback = false, enzyme_rules = false)` |

!!! note "A rule of `EnzymeRules` never replaces that of IRDiff"
    When both exist, as for `sin`, `*` or `sum`, IRDiff uses its own, and there is no option to change it. This is on purpose:
    broadcasts, GPU arrays and second derivatives rely on these rules, and loading a package that defines rules for the same
    functions must not change them. For a function of your own, or of a package that IRDiff has no rule for, the rule of
    `EnzymeRules` is used.

`find_rules` takes the `backend` of the derivative, and leaves out the rules that its options turn off. The two modes do not have the
same rules: `backend = AutoIRDiffForward()` gives those of the forward mode.

## ChainRules

```@example rules
using IRDiff, ChainRulesCore
import DifferentiationInterface as DI

c_sin(x::Float64) = ccall(:sin, Float64, (Float64,), x)

function ChainRulesCore.rrule(::typeof(c_sin), x::Float64)
    c_sin_pullback(dy) = (NoTangent(), dy * cos(x))
    return c_sin(x), c_sin_pullback
end

DI.derivative(x -> c_sin(x)^2, AutoIRDiff(), 0.5)
```

Forward mode uses `frule`:

```@example rules
ChainRulesCore.frule((_, dx), ::typeof(c_sin), x::Float64) = (c_sin(x), cos(x) * dx)
DI.derivative(x -> c_sin(x)^2, AutoIRDiffForward(), 0.5)
```

### [Functions that modify their arguments](@id modifying_chainrules)

**An `rrule` should not modify its arguments**, as in Zygote: nothing in its format says so. A function may modify arrays of its own:

```julia
function sum_of_squares(x)          # an `rrule` is fine: `y` is its own array
    y = similar(x)
    y .= x .^ 2
    return sum(y)
end

function square!(y, x)              # no `rrule`: it modifies its argument `y`
    y .= x .^ 2
    return y
end
```

For a function like `square!`, write no rule (IRDiff differentiates it), a rule of `EnzymeRules` (next section), or an
`rrule` for a version that does not modify its arguments, such as `square(x) = square!(similar(x), x)`, and call that
one.

Some packages have such rules all the same. In reverse mode, IRDiff uses them only where they are right, when nothing
else uses the modified argument:

```julia
z = act!(y); sum(z)                        # only `z` is used: the `rrule` of `act!` is used
s = sum(abs2, y); z = act!(y); s + sum(z)  # `y` is used elsewhere: IRDiff differentiates the code of `act!`
```

In the second case, a warning says that the rule is not used. `IRDiff.@ignore_rules act!(::T)` or
`chainrules_warn = false` removes it. In forward mode, an `frule` may modify its arguments, and must then update their
derivatives too: IRDiff gives it the first values again for each direction.

IRDiff reads the code of the function to find what it modifies, and knows BLAS and LAPACK. It cannot see what another C
library writes: such a function needs a rule of `EnzymeRules`.

The result of an `rrule` must not share the memory of an argument when the code writes in it later, as in
`getproperty(u, :b)[1] = 0.0` for a `ComponentVector`: the rule does not see this write. IRDiff then stops with an
error that names the function: ignore its rules with `IRDiff.@ignore_rules` (below), or write a rule of `EnzymeRules`
for it, whose shadow can share the memory of that of the argument. IRDiff ignores the rules of ComponentArrays itself,
which are written for Zygote.

## EnzymeRules

These may modify their arguments: an argument given as `Duplicated` holds its value and its derivative, and the rule
may write into both. This suits the functions that modify arrays.

```@example rules
using EnzymeCore
import EnzymeCore.EnzymeRules

function cube!(y, x)
    y .= x .^ 3
    return nothing
end

function EnzymeRules.augmented_primal(::EnzymeRules.RevConfig, ::Const{typeof(cube!)}, ::Type{<:Const},
        y::Duplicated, x::Duplicated)
    cube!(y.val, x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, copy(x.val))
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(cube!)}, ::Type{<:Const}, x_old,
        y::Duplicated, x::Duplicated)
    x.dval .+= 3 .* x_old .^ 2 .* y.dval
    y.dval .= 0   # `y` was overwritten
    return (nothing, nothing)
end

function total(x)
    y = similar(x)
    cube!(y, x)
    return sum(y)
end
DI.gradient(total, AutoIRDiff(), [1.0, 2.0])
```

The rule saves in its tape (third field of `AugmentedReturn`) what its `reverse` needs: here `x`, which the code after
the call may modify. The arrays that the rule overwrites and that the code before the call has read are saved by
IRDiff itself.

The configuration of the rule tells what it must keep: `needs_primal`, `needs_shadow`, `width`, and `overwritten`,
one entry for the function and for each argument. IRDiff gives `true` for every argument in `overwritten`: the rule
keeps what it reads in its `reverse`. `needs_shadow` is `true` when the result is `Duplicated`, such as an array, and `false` for a
number. The rules made by `Enzyme.@import_rrule` and `Enzyme.@import_frule` are
rules of `EnzymeRules`, used as such.

IRDiff passes keywords unchanged to `forward` or to both `augmented_primal` and `reverse`.
The corresponding methods must accept the keyword names, explicitly or through `kwargs...`.
For example, `f(x; size = (8, 8), align_corners = true)` needs no extra declaration because the
integer tuple and the boolean cannot carry derivatives.

A batched pushforward first looks for a `BatchDuplicated` method that accepts the requested
width and keywords. If only a scalar method matches, IRDiff checks whether Julia can prove
that repeating it has no side effects. If so, preparation emits a warning and IRDiff applies
the method once per direction. If that check fails or the rule supports only other widths,
IRDiff reports an error for an explicit batch. A tuple of directions passed to
`DI.pushforward` always specifies the width.

For a dense gradient, `AutoIRDiffForward()` lets IRDiff choose the width. If a rule requires
a different width, preparation retries with compatible widths up to 12 and at most the input
length. It prefers fewer passes, then fewer unused directions. For example, with 12 inputs
and methods for widths 4 and 8, IRDiff chooses 8 and pads the last four directions with zeros.
If the rules have no common width, preparation fails. Setting `chunksize = 12` explicitly
disables this automatic retry.

For potentially active keywords such as `scale = 2.0`, IRDiff differentiates the Julia body by default,
even when the value is a literal. Only if **all** keywords can safely be treated as constants, declare

```julia
EnzymeRules.inactive_kwarg(::typeof(f), args...; kwargs...) = nothing
```

This declaration also suppresses derivatives through expressions such as `scale = x[2]`.

Some external rules call `EnzymeCore.make_zero` on arrays. Load Enzyme.jl for its implementation.

The rules written with `EnzymeRules.@easy_rule` are read like the others, but they only work when Enzyme.jl is loaded:
the code that they run (`EnzymeRules.multiply_fwd_into` and `multiply_rev_into`) is defined in Enzyme.jl, not in
EnzymeCore. Without Enzyme.jl, a call with such a rule fails with a `MethodError`. For IRDiff alone, write the rule
with `augmented_primal` and `reverse`, or as an `rrule`.

## Functions and types without derivative

```@example rules
log_step(x) = (println("x = ", x); nothing)
EnzymeRules.inactive(::typeof(log_step), args...) = nothing
nothing # hide
```

Concrete structs with no differentiable content can be marked with `EnzymeRules.inactive_type(::Type{MyType}) = true`.
Both are always respected, whatever the options below.

## Choosing the rules

### A warning for the rules of ChainRules

When IRDiff takes an `rrule` or an `frule` of another package without [`@import_chainrule`](@ref), it warns once for
each function and types of arguments: IRDiff may differentiate the code of the function, which is often faster. Try
`IRDiff.@ignore_rules f(::T)`. To keep the rule without the warning, name it with `IRDiff.@import_chainrule f(::T)`,
or pass `chainrules_warn = false` to the backend:

```julia
AutoIRDiff(chainrules_warn = false)
AutoIRDiffForward(chainrules_warn = false)
```

The rules of ChainRules.jl itself, used in the code of LinearAlgebra, give no warning.

### For a function: `@import_chainrule` and `@ignore_rules`

When a function has rules in both formats, IRDiff takes the one of `EnzymeRules`. [`@import_chainrule`](@ref) makes it
take the `rrule` (and the `frule`, if there is one) instead:

```julia
IRDiff.@import_chainrule MyPkg.f                           # every method of `f`
IRDiff.@import_chainrule MyPkg.f(::AbstractArray, ::Real)  # these argument types only
```

[`@ignore_rules`](@ref) makes IRDiff differentiate the code of the function, whatever rules it has:

```julia
IRDiff.@ignore_rules MyPkg.g
```

### For a package that has rules for other backends

A package chooses what IRDiff uses in an extension, loaded only with IRDiff. Its `Project.toml`:

```toml
[weakdeps]
IRDiff = "92d21c81-0b52-4009-8238-f3f47393780a"

[extensions]
MyPkgIRDiffExt = "IRDiff"
```

and `ext/MyPkgIRDiffExt.jl`:

```julia
module MyPkgIRDiffExt
using MyPkg, IRDiff
IRDiff.@import_chainrule MyPkg.f    # its `rrule`, rather than its rule of `EnzymeRules`
IRDiff.@ignore_rules MyPkg.g        # no rule: IRDiff differentiates the code of `g`
end
```

Enzyme and Zygote still use the rules of the package as before.

| For IRDiff, the package wants | It writes |
| :--- | :--- |
| its rule of `EnzymeRules` | nothing |
| its `rrule`, rather than its rule of `EnzymeRules` | `@import_chainrule f` |
| no rule: the code is differentiated | `@ignore_rules f` |

### For a whole derivative: options of the backend

```julia
AutoIRDiff(; chainrules_fallback = false)   # no `rrule`, except those named with `@import_chainrule`
AutoIRDiff(; enzyme_rules = false)          # no rule of `EnzymeRules` from other packages
AutoIRDiffForward(; chainrules_fallback = false, enzyme_rules = false)
```

The rules of IRDiff and `EnzymeRules.inactive` stay. With `DI.SecondOrder` or a Hessian, the options of each backend
apply to its own pass.

## Rules that differentiate their arguments

An `rrule` that takes a [`IRDiffRuleConfig`](@ref) may call `rrule_via_ad`, which comes back to IRDiff.
