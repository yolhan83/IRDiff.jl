#=============================================================================
 Functions given to broadcasts and reductions

 Before the code is differentiated, in both modes, each function is replaced by a `_Derived`, with the derivative that IRDiff writes
 from its code (see `rules/elementwise.jl`). On a GPU, the numbers that a function captures become arguments of the broadcast.
=============================================================================#

# What replaces a function: its type and its closures. The numbers that it captures become arguments: their place in its fields, and
# their types
struct _KernelFunction
    type::TypeRef
    closures::Operand
    numbers::Vector{Vector{Int}}
    number_types::TypeList
    rest::Vector{Vector{Int}}
end

# The replacement of a function of type `F`, called with elements of these types, or `nothing` when they are not all numbers
function _kernel_function(F::TypeRef, elements::TypeList, config::IRDiffConfig,
        on_gpu::Bool)::Union{Nothing,_KernelFunction}
    F.type isa DataType && Base.isconcretetype(F.type) && !_is_derived(F) ||
        return nothing
    all(E -> _is_kernel_number(E) || _inactive(E.type), elements) || return nothing
    if on_gpu && _is_active_function(F)
        k = _uncaptured(F)
        k === nothing ||
            return _with_derivative(
                k, TypeList((_raw_types(elements)...,
                    _raw_types(k.number_types)...)),
                config)
    end
    return _with_derivative(
        _KernelFunction(F, Operand(nothing), Vector{Int}[], TypeList(), Vector{Int}[]),
        elements, config)
end
function _with_derivative(
        k::_KernelFunction, elements::TypeList, config::IRDiffConfig)::_KernelFunction
    F, closures = _derivative_closures(k.type, elements, config)
    T = TypeRef(_Derived{_tuple_type(elements),F.type,Core.Typeof(_raw(closures))})
    return _KernelFunction(T, closures, k.numbers, k.number_types, k.rest)
end
_is_derived(F::TypeRef)::Bool = F.type isa DataType && F.type <: _Derived
function _holds_rule_function(T::TypeRef)::Bool
    T.type isa DataType || return false
    return T.type <: _Derived || any(_holds_rule_function, _type_params(T))
end

_is_kernel_number(E::TypeRef)::Bool = _n_partials(E) > 0
# The type of the numbers that an argument gives to the function: that of all of them for a tuple with integers
function _argument_number(A::TypeRef)::TypeRef
    E = _broadcast_eltype(A)
    A.type isa DataType && A.type <: Tuple{Vararg{Number}} && Base.isconcretetype(A.type) &&
        fieldcount(A.type) > 0 && !Base.isconcretetype(E.type) || return E
    return TypeRef(promote_type(_raw_types(_raw_field_types(A.type))...))
end

# `nothing` if the function captures something else than numbers that may have a derivative, such as an array
function _uncaptured(F::TypeRef)::Union{Nothing,_KernelFunction}
    k = _KernelFunction(F, Operand(nothing), Vector{Int}[], TypeList(), Vector{Int}[])
    rest = TypeList()
    tree = _capture_tree!(k, rest, F, Int[])
    tree === nothing && return nothing
    U = TypeRef(_Uncaptured{F.type,_raw(tree),_tuple_type(rest)})
    return _KernelFunction(U, k.closures, k.numbers, k.number_types, k.rest)
end
function _capture_tree!(k::_KernelFunction, rest::TypeList, T::TypeRef,
        path::Vector{Int})::Union{Nothing,Operand}
    if _is_kernel_number(T) && isbitstype(T.type)
        push!(k.numbers, path)
        push!(k.number_types, T.type)
        return Operand(length(k.numbers))
    elseif isbitstype(T.type) && _inactive(T.type)
        push!(k.rest, path)
        push!(rest, T.type)
        return Operand(-length(k.rest))
    end
    isbitstype(T.type) && !(T.type <: AbstractArray) || return nothing
    trees = Operand[]
    for i in 1:fieldcount(T.type)
        sub = _capture_tree!(k, rest, TypeRef(fieldtype(T.type, i)), Int[path; i])
        sub === nothing && return nothing
        push!(trees, sub)
    end
    return Operand(Tuple(_raws(trees)))
end

# The derivatives of a function that takes numbers, in forward mode, one for each argument, and the type of the function that they
# take. In reverse mode they follow the reverse rules. A function that is a type becomes a `_Constructor`, which has a type of its own.
function _derivative_closures(F::TypeRef, elements::TypeList,
        config::IRDiffConfig)::Tuple{TypeRef,Operand}
    Base.isType(F.type) && (F = TypeRef(_Constructor{_params(F.type)[1]}))
    types = TypeList((F.type, _raw_types(elements)...))
    closures = map(eachindex(elements)) do i
        n = _n_partials(elements[i])
        n == 0 && return Operand(nothing)
        once = _derived_config(
            IRDiffConfig(; chainrules_fallback = config.chainrules_fallback,
                forward = true, width = n, enzyme_rules = config.enzyme_rules,
                chainrules_warn = config.chainrules_warn, boxes_warn = config.boxes_warn);
            reverse_rules = !config.forward)
        return _construct(_make_closure, types, Bool[k == i + 1 for k in eachindex(types)],
            once)::Operand
    end
    return F, Operand(Tuple(_raws(closures)))
end
function _make_closure(types::TypeList, flags::Vector{Bool}, config::IRDiffConfig)
    plan = try
        _forward_plan(_tuple_type(types), Tuple(flags), config)
    catch err
        _rethrow_interrupt()
        # The error of the derivative, for when it is needed: that of a constant is not
        return Operand(_FailedDerivative(sprint(showerror, err)))
    end
    closure = try
        _to_static_closure(plan.closure.oc)
    catch
        _rethrow_interrupt()
        # A function that calls itself, on a CPU
        return Operand(plan.closure)
    end
    _always_inline!(closure)
    return Operand(_StaticForwardClosure(closure))
end

_field!(c::_CallSite, x::Operand, k::Int, T::TypeRef)::Operand = _insert_before!(
    c, Expr(:call, Core.getfield, _raw(x), k), T)
function _field_at!(c::_CallSite, x::Operand, T::TypeRef, path::Vector{Int})::Operand
    for k in path
        T = TypeRef(fieldtype(T.type, k))
        x = _field!(c, x, k, T)
    end
    return x
end
# The statements that make the new function from `f`, of type `F`
function _make_function!(
        c::_CallSite, f::Operand, F::TypeRef, k::_KernelFunction)::Operand
    U = TypeRef(_params(k.type.type)[2])
    if U.type <: _Uncaptured
        R = TypeRef(_params(U.type)[3])
        rest = Operand[_field_at!(c, f, F, path) for path in k.rest]
        r = _insert_before!(c, Expr(:call, Core.tuple, _raws(rest)...), R)
        f = _insert_before!(c, Expr(:new, U.type, _raw(r)), U)
    elseif U.type <: _Constructor
        f = Operand(U.type.instance)
    end
    return _insert_before!(c, Expr(:new, k.type.type, _raw(f), _raw(k.closures)), k.type)
end

# On a GPU the functions are replaced first: what rewrites these calls relies on it
_derive_gpu_functions!(c::_CallSite)::Bool = any(_type_contains_gpu, c.types) &&
                                             _derive_functions!(c)
# On a CPU, the call that is left after it was rewritten to `new`, `nothing` when it was not: a loop, or the function of a package of
# arrays, takes the functions of the user
function _with_derivatives!(c::_CallSite, new::Union{Nothing,Expr,Operand})
    any(_type_contains_gpu, c.types) && return new
    fn = c.fn
    if new !== nothing
        new isa Expr && new.head === :call && new.args[2:end] == _raws(c.args) &&
            new.args[1] === Base.Broadcast.materialize || return new
        fn = FuncRef(Base.Broadcast.materialize)
    end
    site = _CallSite(c.block, c.inst, fn, c.args, c.types, c.numbers, c.config,
        c.arg_types, c.ssa_types)
    return _derive_functions!(site) ? Expr(:call, fn.f, _raws(site.args)...) : new
end
# `find_rules` shows what the functions of a broadcast call below this broadcast, and nothing before the code that contains it is
# being differentiated
function _derive_functions!(c::_CallSite)::Bool
    notes = _RULE_NOTES[]
    notes === nothing && return _replace_functions!(c)
    types = TypeRef(_tuple_type(c.types))
    if length(notes.open) == 1 || !any(_is_user_code, c.types)
        replaced = Base.ScopedValues.with(
            () -> _replace_functions!(c), _RULE_NOTES => nothing)::Bool
        replaced && length(notes.open) > 1 && _note_call!(notes, c.fn, types, :rule)
        return replaced
    end
    call = _note_call!(notes, c.fn, types, :rule)
    if call.plan == 0
        push!(notes.calls, _NotedCall[])
        call.plan = length(notes.calls)
    end
    push!(notes.open, call.plan)
    try
        return _replace_functions!(c)
    finally
        pop!(notes.open)
    end
end
function _is_user_code(T::TypeRef)::Bool
    T.type isa DataType && T.type <: Union{Function,Base.Broadcast.Broadcasted} ||
        return false
    T.type <: Function && return !_is_library_type(T)
    ps = _params(T.type)
    length(ps) == 4 || return false
    return _is_user_code(TypeRef(ps[3])) || any(_is_user_code, _type_params(TypeRef(ps[4])))
end
# Whether an argument of the call was replaced
function _replace_functions!(c::_CallSite)::Bool
    changed = false
    if _among(c.fn.f, _BROADCAST_USERS)
        for k in eachindex(c.args)
            B = c.types[k]
            _is_broadcasted(B) && _follows_broadcast_rule(B, c) || continue
            on_gpu = _type_contains_gpu(B)
            c.args[k], c.types[k] = _broadcast_with_kernels!(c, c.args[k], B, on_gpu)
            changed = true
        end
    end
    at, from, fn = _reduction(c)
    at == 0 && return changed
    on_gpu = any(_type_contains_gpu, c.types)
    on_gpu || _follows_reduction_rule(c, fn, at, from) || return changed
    k = _kernel_function(c.types[at], _array_elements(c, from), c.config, on_gpu)
    # The numbers that it captures: see `_rewritten_gpu_reduction`
    (k === nothing || !isempty(k.numbers)) && return changed
    c.args[at] = _make_function!(c, c.args[at], c.types[at], k)
    c.types[at] = k.type
    return true
end
_array_elements(c::_CallSite, from::Int)::TypeList = _map_types(
    A -> _eltype(A.type), c.types[from:end])
function _node_function(
        B::TypeRef, config::IRDiffConfig, on_gpu::Bool)::Union{Nothing,_KernelFunction}
    ps = _params(B.type)
    return _kernel_function(TypeRef(ps[3]),
        _map_types(a -> _argument_number(a).type, _type_params(TypeRef(ps[4]))), config, on_gpu)
end
# Whether the rule for broadcasts differentiates `B`. Otherwise its code is differentiated: a loop when a function captures numbers or
# gives structs, or when the elements are the dual numbers of another package, and the code of Base for immutable arrays.
function _follows_broadcast_rule(B::TypeRef, c::_CallSite)::Bool
    _type_contains_gpu(B) && return true
    return !_has_active_function(B) && !_has_struct_elements(B, c.numbers) &&
           !_has_dual_numbers(B) &&
           (c.config.forward || !_has_value_array(B))
end
_has_dual_numbers(B::TypeRef)::Bool = number_types(B.type) !== Union{}
# `sum(f, x)` on a CPU: the reverse mode differentiates a loop
function _follows_reduction_rule(c::_CallSite, fn::FuncRef, at::Int, from::Int)::Bool
    return c.config.forward && all(_is_number_array, c.types[from:end]) &&
           !_is_active_function(c.types[at]) &&
           resolve_forward_rule(c.fn, _tuple_type(c.types), c.config) === :rule
end
_is_number_array(T::TypeRef)::Bool = T.type isa DataType && T.type <: AbstractArray &&
                                     _is_kernel_number(TypeRef(_eltype(T.type)))
# The parts of a tree, or of its arguments. Those that made it, when they are known: the cotangent of a number that is read
# back from a tree is lost
function _parts!(c::_CallSite, v::Operand, types::TypeList)::Vector{Operand}
    made = _made_from(c.block, v)
    length(made) == length(types) && return made
    return Operand[_field!(c, v, k, types[k]) for k in eachindex(types)]
end
# `getindex.(Ref(x), idx)` on a GPU is `x[idx]`: the derivative of a function takes numbers, not an array
function _reads_array(B::TypeRef)::Bool
    ps = _params(B.type)
    ps[3] === typeof(getindex) || return false
    args = _type_params(TypeRef(ps[4]))
    return length(args) >= 2 && args[1].type <: Base.RefValue{<:AbstractArray} &&
           all(A -> A.type <: Union{Integer,AbstractArray{<:Integer}}, args[2:end]) &&
           any(A -> A.type <: AbstractArray, args[2:end])
end
function _read_array!(c::_CallSite, args::Operand, A::TypeRef)::Tuple{Operand,TypeRef}
    types = _params_from(A.type, 1)
    parts = _parts!(c, args, types)
    X = TypeRef(_eltype(types[1].type))
    x = _insert_before!(c, Expr(:call, Core.getfield, _raw(parts[1]), QuoteNode(:x)), X)
    index, I = parts[2], types[2]
    if length(parts) > 2
        I = _inferred_type(
            c, FuncRef(_cartesian_indices), TypeRef(_tuple_type(types[2:end])))
        index = _insert_before!(
            c, Expr(:call, _cartesian_indices, _raws(parts[2:end])...), I)
    end
    R = _inferred_type(c, FuncRef(getindex), TypeRef(Tuple{X.type,I.type}))
    return _insert_before!(c, Expr(:call, getindex, _raw(x), _raw(index)), R), R
end
_cartesian_indices(idx...) = CartesianIndex.(idx...)
function _broadcast_with_kernels!(
        c::_CallSite, v::Operand, B::TypeRef, on_gpu::Bool)::Tuple{Operand,TypeRef}
    ps, types = _params(B.type), _raw_field_types(B.type)
    parts, F = _parts!(c, v, types), types[2]
    on_gpu && _reads_array(B) && return _read_array!(c, parts[3], types[3])
    k = _node_function(B, c.config, on_gpu)
    f = parts[2]
    old_types = _params_from(types[3].type, 1)
    old_args = _parts!(c, parts[3], old_types)
    args, arg_types = Operand[], TypeList()
    for (a, T) in zip(old_args, old_types)
        _is_broadcasted(T) && ((a, T) = _broadcast_with_kernels!(c, a, T, on_gpu))
        push!(args, a)
        push!(arg_types, T.type)
    end
    if k !== nothing
        for (path, T) in zip(k.numbers, k.number_types)
            push!(args, _field_at!(c, f, F, path))
            push!(arg_types, T.type)
        end
        f, F = _make_function!(c, f, F, k), k.type
    end
    A = TypeRef(_tuple_type(arg_types))
    new = TypeRef(Base.Broadcast.Broadcasted{ps[1],ps[2],F.type,A.type})
    fields = Operand[
        parts[1], f,
        _insert_before!(c, Expr(:call, Core.tuple, _raws(args)...), A),
        parts[4]]
    return _insert_before!(c, Expr(:new, new.type, _raws(fields)...), new), new
end

#=
 `sum(f, x)`, `maximum(f, x; dims = 1)`, `map(f, x, y)`...
=#

const _GPU_REDUCTIONS = (Base.sum, Base.prod, Base.maximum, Base.minimum, Base.mapreduce)

# The places of the function and of the first array, and the function called without its keywords; zeros for another call
function _reduction(c::_CallSite)::Tuple{Int,Int,FuncRef}
    other = (0, 0, c.fn)
    fn, at = c.fn, 1
    if fn.f === Core.kwcall && _nargs(c) >= 4
        K = c.types[2]
        K.type isa DataType && isdefined(K.type, :instance) || return other
        fn, at = FuncRef(K.type.instance), 3
        _among(fn.f, (Base.map, Base.map!)) && return other
    end
    _among(fn.f, _GPU_REDUCTIONS) || _among(fn.f, (Base.extrema, Base.map, Base.map!)) ||
        return other
    from = at + (_among(fn.f, (Base.mapreduce, Base.map!)) ? 2 : 1)
    from <= _nargs(c) &&
        all(T -> T.type isa DataType && T.type <: AbstractArray, c.types[(from):end]) ||
        return other
    return at, from, fn
end
# In two steps, the values then their reduction: when the function captures numbers, or without a rule for the whole call
function _rewritten_gpu_reduction(c::_CallSite)::Union{Nothing,Expr}
    any(_type_contains_gpu, c.types) || return nothing
    at, from, fn = _reduction(c)
    at == 0 && return nothing
    F, arrays = c.types[at], c.args[from:end]
    captures = _is_active_function(F) &&
               (k = _uncaptured(F);
    k !== nothing && !isempty(k.numbers))
    if fn.f === Base.map!
        return captures ? _call(_map_broadcast!, c) : nothing
    elseif fn.f === Base.map
        return captures ? _call(_map_broadcast, c) : nothing
    end
    _among(fn.f, _GPU_REDUCTIONS) && F.type !== typeof(identity) || return nothing
    reduction = fn.f === Base.mapreduce ? _named_reduction(c.types[at + 1]) : fn
    reduction.f === nothing && return nothing
    if at == 1
        captures || !c.config.forward && _among(fn.f, (Base.maximum, Base.minimum)) ||
            return nothing
        return Expr(:call, _reduced_values, reduction.f, _raw(c.args[at]), _raws(arrays)...)
    end
    captures || !c.config.forward && c.types[1].type <: _DimsKw || return nothing
    return Expr(:call, _reduced_values_along, _raw(c.args[1]), reduction.f,
        _raw(c.args[at]), _raws(arrays)...)
end
function _named_reduction(Op::TypeRef)::FuncRef
    Op.type in (typeof(+), typeof(Base.add_sum)) && return FuncRef(Base.sum)
    Op.type in (typeof(*), typeof(Base.mul_prod)) && return FuncRef(Base.prod)
    Op.type === typeof(max) && return FuncRef(Base.maximum)
    Op.type === typeof(min) && return FuncRef(Base.minimum)
    return FuncRef(nothing)
end

# A broadcast whose types were not known when the code was differentiated: the derivatives are found at each call
@noinline function _derive_now(bc::Base.Broadcast.Broadcasted{S}) where {S}
    tree, fs = _params(typeof(bc.f))[1], collect(Any, bc.f.fs)
    _derive_node!(fs, tree, Any[_argument_number(TypeRef(typeof(a))).type for a in bc.args])
    return Base.Broadcast.Broadcasted{S}(_Fused{tree}(Tuple(fs)), bc.args, bc.axes)
end
# The type that the node `tree` gives, once its function has its derivative
function _derive_node!(fs::Vector{Any}, @nospecialize(tree), leaves::Vector{Any})::Type
    tree isa Int && return leaves[tree]
    children = Any[_derive_node!(fs, t, leaves) for t in Base.tail(tree)]
    f, with_type = fs[tree[1]], fs[tree[1]] isa _WithType
    if with_type
        children[1] = Type{_params(typeof(f))[1]}
        f = f.f
    end
    R = _promote_op(f, children...)
    f isa _Derived && return R
    k = _kernel_function(
        TypeRef(Core.Typeof(f)), TypeList((children...,)), IRDiffConfig(), false)
    k === nothing && throw(ArgumentError(
        "IRDiff reverse mode cannot differentiate the broadcast of `$f` over elements of types $(join(children, ", ")), \
        when Julia only finds these types at run time"))
    g = f isa Type ? _Constructor{f}() : f
    d = _Derived{Tuple{children...}}(g, _raw(k.closures))
    fs[tree[1]] = with_type ? _WithType{_params(typeof(fs[tree[1]]))[1]}(d) : d
    return R
end
