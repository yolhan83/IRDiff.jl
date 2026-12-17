# Writing rules

A rule gives the derivative of a function whose code should not be, or cannot be, differentiated. For each call, IRDiff
takes the first that exists:

1. inactive functions (`EnzymeRules.inactive`);
2. its own rules, for numbers, arrays and broadcasts;
3. `EnzymeRules` (`augmented_primal` and `reverse`, or `forward`);
4. `ChainRulesCore` (`rrule` or `frule`);
5. otherwise, the code of the function is differentiated.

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

`AutoIRDiff(; chainrules_fallback = false)` ignores these rules, except those named with [`@import_chainrule`](@ref).

## EnzymeRules

These can write into the shadows of their arguments, hence suit functions that modify arrays.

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

`AutoIRDiff(; enzyme_rules = false)` and `AutoIRDiffForward(; enzyme_rules = false)` ignore the rules of `EnzymeRules`
defined by other packages: IRDiff then differentiates the code of these functions. `EnzymeRules.inactive` is still
respected.

## Functions and types without derivative

```@example rules
log_step(x) = (println("x = ", x); nothing)
EnzymeRules.inactive(::typeof(log_step), args...) = nothing
nothing # hide
```

Concrete structs with no differentiable content can be marked with `EnzymeRules.inactive_type(::Type{MyType}) = true`.

## Rules that differentiate their arguments

An `rrule` that takes a [`IRDiffRuleConfig`](@ref) may call `rrule_via_ad`, which comes back to IRDiff.
