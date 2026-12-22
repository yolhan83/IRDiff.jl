# Docstrings of the exported functions that have several methods

@doc """
    ActivityKind

How a value takes part in the differentiation:

- `ACT_CONST`: no derivative;
- `ACT_ACTIVE`: immutable numbers, whose cotangent is returned;
- `ACT_DUPLICATED`: memory, whose cotangent is accumulated in a *shadow* of the same shape;
- `ACT_MIXED`: an immutable struct that holds both.
""" ActivityKind
@doc "See [`ActivityKind`](@ref)." ACT_CONST
@doc "See [`ActivityKind`](@ref)." ACT_ACTIVE
@doc "See [`ActivityKind`](@ref)." ACT_DUPLICATED
@doc "See [`ActivityKind`](@ref)." ACT_MIXED

@doc """
    IRDiffStructurizationError

Thrown when the control flow of a function cannot be rebuilt from its code, for instance because of `try`/`catch`.
""" IRDiffStructurizationError

@doc """
    prepare_gradient(f, x, contexts...; backend=AutoIRDiff()) -> ADPrep

Compile the gradient of `f(x, contexts...)` with respect to `x` and allocate its memory. The result can be given to
[`value_and_gradient`](@ref) and the like for any argument of the same type. It must not be used by several tasks at
once. Wrap a context in `Const` when it has no derivative.

!!! warning
    Prepare with an argument of the size that you will run. With another size, the gradient is still correct, but the
    buffers are built again: at every call, or when the size grows for a vector of numbers.
""" prepare_gradient
@doc """
    prepare_pullback(f, x, contexts...; backend=AutoIRDiff()) -> ADPrep

Same as [`prepare_gradient`](@ref), for [`value_and_pullback`](@ref).
""" prepare_pullback
@doc """
    value_and_gradient([prep,] f, x, contexts...) -> (y, dx)

Value of `f(x, contexts...)`, which must be a number, and its gradient with respect to `x`. With a `prep`, arrays are
copied into `dx` (use [`value_and_gradient!`](@ref) to avoid allocating); mutable fields inside a hybrid ([`Mixed`](@ref))
struct gradient still share `prep`'s shadow memory and are overwritten by the next call.
""" value_and_gradient
@doc """
    value_and_gradient!(prep, dx, f, x, contexts...) -> (y, dx)

Same as [`value_and_gradient`](@ref), but write the gradient in `dx`.
""" value_and_gradient!
@doc """
    gradient([prep,] f, x, contexts...) -> dx

The gradient of [`value_and_gradient`](@ref).
""" gradient
@doc """
    gradient!([prep,] dx, f, x, contexts...) -> dx

The gradient of [`value_and_gradient!`](@ref).
""" gradient!
@doc """
    value_and_pullback([prep,] f, x, dy, contexts...) -> (y, dx)
    value_and_pullback(prep, f!, y, x, dy, contexts...) -> (y, dx)

Value of `f(x, contexts...)` and product of `dy` with its Jacobian: `dx = Jᵀ dy`. The second form is for functions that
write their result in `y`.
""" value_and_pullback
@doc """
    value_and_pullback!(prep, dx, f, x, dy, contexts...) -> (y, dx)

Same as [`value_and_pullback`](@ref), but write the result in `dx`.
""" value_and_pullback!
@doc """
    pullback([prep,] f, x, dy, contexts...) -> dx

The cotangent of [`value_and_pullback`](@ref).
""" pullback
@doc """
    pullback!([prep,] dx, f, x, dy, contexts...) -> dx

The cotangent of [`value_and_pullback!`](@ref).
""" pullback!

@doc """
    clear_plan_cache!()

Forget all the compiled derivatives. Existing preparations still work. The code that [`static_prep`](@ref) generated is
kept, since the static preparations refer to it.
""" clear_plan_cache!
@doc """
    is_inactive_type(T) -> Bool

Whether the values of type `T` have no derivative.
""" is_inactive_type
@doc """
    classify_type(T) -> ActivityKind

The [`ActivityKind`](@ref) of the values of type `T`.
""" classify_type
@doc """
    make_shadow(x)

Memory for the cotangent of `x`, set to zero. `nothing` when `x` has none.
""" make_shadow
@doc """
    zero_shadow!(dx)

Set a shadow to zero.
""" zero_shadow!
@doc """
    accumulate_tangent(a, b)

Sum of two cotangents, either of which may be `nothing` or a tangent of ChainRulesCore.
""" accumulate_tangent
@doc """
    accumulate_tangent!(dx, b) -> dx

Add the cotangent `b` to the shadow `dx`.
""" accumulate_tangent!

@doc """
    push_tape!(stack, x)

Record `x`.
""" push_tape!
@doc """
    pop_tape!(stack)

Remove the last recorded value and return it.
""" pop_tape!
@doc """
    get_stack(tape, Val(i))

The `i`-th stack of a tape.
""" get_stack
@doc """
    reset!(tape)

Empty a tape or a stack. Its memory is kept, but not the references to the objects that were recorded (arrays used as
shadows excepted, which the next execution takes again).
""" reset!
@doc """
    checkpoint_ptrs(tape)

The positions of the stacks of a tape, for [`restore_ptrs!`](@ref).
""" checkpoint_ptrs
@doc """
    restore_ptrs!(tape, ptrs)

Bring the stacks of a tape back to the positions given by [`checkpoint_ptrs`](@ref).
""" restore_ptrs!
