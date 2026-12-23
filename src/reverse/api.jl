#=============================================================================
 Public High-Level AD API (ADTypes / DifferentiationInterface-aligned)
=============================================================================#

function prepare_pullback(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())::ADPrep
    _check_input(x)
    acts = (ACT_CONST, _arg_activity(x), map(_arg_activity, contexts)...)
    return prepare_ad(f, x, contexts...; activities = acts, config = IRDiffConfig(backend))
end

"""
    prepare_pullback_inplace(f!, y, x, contexts...; backend=AutoIRDiff()) -> ADPrep

Prepare a reverse-mode pullback for an in-place function `f!(y, x, contexts...)`.
"""
function prepare_pullback_inplace(
        f!, y, x, contexts...; backend::AutoIRDiff = AutoIRDiff())::ADPrep
    _check_input(x)
    acts = (ACT_CONST, ACT_DUPLICATED, _arg_activity(x), map(_arg_activity, contexts)...)
    cfg = _with_discarded_result(IRDiffConfig(backend), true)
    return prepare_ad(
        f!, y, x, contexts...; activities = acts, config = cfg, inplace = true)
end

function prepare_gradient(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())::ADPrep
    _check_input(x)
    acts = (ACT_CONST, _arg_activity(x), map(_arg_activity, contexts)...)
    return prepare_ad(f, x, contexts...; activities = acts, config = IRDiffConfig(backend))
end

# --- Value and Pullback ---

@inline function value_and_pullback(prep::ADPrep, f, x, dy)
    y, grads, shadows = execute_ad!(prep, dy, f, x)
    dx = _extract_arg_grad(grads[2], shadows[2], x)
    return (y, dx)
end

@inline function value_and_pullback(prep::ADPrep, f, x, dy, contexts...)
    if _is_inplace(prep)
        # In-place f!(y, x, contexts_rest...) where signature is (prep, f!, y, x, dy, contexts_rest...)
        y_arg = x
        x_arg = dy
        dy_arg = contexts[1]
        rest = Base.tail(contexts)
        y_out, grads, shadows = execute_inplace_ad!(prep, dy_arg, f, y_arg, x_arg, rest...)
        dx = _extract_arg_grad(grads[3], shadows[3], x_arg)
        return (y_out, dx)
    else
        y, grads, shadows = execute_ad!(prep, dy, f, x, contexts...)
        dx = _extract_arg_grad(grads[2], shadows[2], x)
        return (y, dx)
    end
end

@inline function value_and_pullback!(prep::ADPrep, dx, f, x, dy)
    y, grads, shadows = execute_ad!(prep, dy, f, x)
    _store_grad!(dx, grads[2], shadows[2])
    return (y, dx)
end

@inline function value_and_pullback!(prep::ADPrep, dx, f, x, dy, contexts...)
    if _is_inplace(prep)
        y_arg = x
        x_arg = dy
        dy_arg = contexts[1]
        rest = Base.tail(contexts)
        y_out, grads, shadows = execute_inplace_ad!(prep, dy_arg, f, y_arg, x_arg, rest...)
        _store_grad!(dx, grads[3], shadows[3])
        return (y_out, dx)
    else
        y, grads, shadows = execute_ad!(prep, dy, f, x, contexts...)
        _store_grad!(dx, grads[2], shadows[2])
        return (y, dx)
    end
end

function value_and_pullback(f, x, dy, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_pullback(f, x, contexts...; backend = backend)
    return value_and_pullback(prep, f, x, dy, contexts...)
end

@inline pullback(prep::ADPrep, f, x, dy, contexts...) = value_and_pullback(
    prep, f, x, dy, contexts...)[2]

@inline pullback!(prep::ADPrep, dx, f, x, dy, contexts...) = value_and_pullback!(
    prep, dx, f, x, dy, contexts...)[2]

function pullback(f, x, dy, contexts...; backend::AutoIRDiff = AutoIRDiff())
    return value_and_pullback(f, x, dy, contexts...; backend = backend)[2]
end

function pullback!(dx, f, x, dy, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_pullback(f, x, contexts...; backend = backend)
    return pullback!(prep, dx, f, x, dy, contexts...)
end

# --- Value and Gradient ---

@inline function value_and_gradient(
        prep::ADPrep, f::F, x, contexts::Vararg{
            Any,C}) where {F,C}
    y, grads, shadows = execute_ad!(prep, nothing, f, x, contexts...)
    grad = _extract_arg_grad(grads[2], shadows[2], x)
    return (y, grad)
end

@inline function value_and_gradient!(
        prep::ADPrep, grad, f::F, x, contexts::Vararg{Any,C}) where {F,C}
    y, grads, shadows = execute_ad!(prep, nothing, f, x, contexts...)
    _store_grad!(grad, grads[2], shadows[2])
    return (y, grad)
end

function value_and_gradient(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_gradient(f, x, contexts...; backend = backend)
    return value_and_gradient(prep, f, x, contexts...)
end

@inline function gradient(prep::ADPrep, f::F, x, contexts::Vararg{Any,C}) where {F,C}
    _, grads, shadows = _execute_ad!(
        prep.plan.gradient_mc, prep, nothing, f, x, contexts...)
    return _extract_arg_grad(grads[2], shadows[2], x)
end

@inline function gradient!(prep::ADPrep, grad, f::F, x, contexts::Vararg{Any,C}) where {F,C}
    _, grads, shadows = _execute_ad!(
        prep.plan.gradient_mc, prep, nothing, f, x, contexts...)
    _store_grad!(grad, grads[2], shadows[2])
    return grad
end

function gradient(f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_gradient(f, x, contexts...; backend = backend)
    return gradient(prep, f, x, contexts...)
end

function gradient!(grad, f, x, contexts...; backend::AutoIRDiff = AutoIRDiff())
    prep = prepare_gradient(f, x, contexts...; backend = backend)
    return gradient!(prep, grad, f, x, contexts...)
end
