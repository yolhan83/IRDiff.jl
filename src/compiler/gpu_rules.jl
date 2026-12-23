#=============================================================================
 Functions given to the broadcasts and the reductions of GPU arrays

 The rules for these calls run the function on dual numbers. Before the code is differentiated, in both modes, a function
 that needs more is replaced (see `rules/rule_functions.jl`):
   - one that follows a rule of its own, by a `_RuleFunction`;
   - one that captures numbers, by a `_RuleFunction` that takes them as arguments of the broadcast.
=============================================================================#

# What replaces a function, and the numbers that it captures: their place in its fields, and their types
struct _KernelFunction
    type::TypeRef
    numbers::Vector{Vector{Int}}
    number_types::TypeList
    rest::Vector{Vector{Int}}
end

# The replacement of a function of type `F`, called with elements of these types, or `nothing` if it needs none
function _kernel_function(F::TypeRef, elements::TypeList,
        config::IRDiffConfig)::Union{Nothing,_KernelFunction}
    F.type isa DataType && Base.isconcretetype(F.type) && !(F.type <: Type) &&
        !_holds_rule_function(F) || return nothing
    all(E -> _is_kernel_number(E) || _inactive(E.type), elements) || return nothing
    follows_rule = _follows_own_rule(
        TypeRef(Tuple{F.type,_raw_types(elements)...}), config, get_world_counter())
    if _is_active_function(F)
        k = _uncaptured(F)
        if k !== nothing
            all_elements = TypeList(
                (_raw_types(elements)..., _raw_types(k.number_types)...))
            follows_rule && return _with_type(
                k, _rule_function_type(k.type, all_elements, config))
            T = try
                _rule_function_type(k.type, all_elements, config)
            catch
                _rethrow_interrupt()
                # No rule is lost: the call stays as it is
                return nothing
            end
            return _with_type(k, T)
        end
    end
    follows_rule && any(_is_kernel_number, elements) || return nothing
    return _KernelFunction(
        _rule_function_type(F, elements, config), Vector{Int}[], TypeList(), Vector{Int}[])
end
function _with_type(k::_KernelFunction, T::TypeRef)
    _KernelFunction(
        T, k.numbers, k.number_types, k.rest)
end
_is_kernel_number(E::TypeRef)::Bool = E.type isa DataType && Base.isconcretetype(E.type) &&
                                      E.type <:
                                      Union{AbstractFloat,Complex{<:AbstractFloat}}

# `nothing` if the function captures something else than numbers that may have a derivative, such as an array
function _uncaptured(F::TypeRef)::Union{Nothing,_KernelFunction}
    k = _KernelFunction(F, Vector{Int}[], TypeList(), Vector{Int}[])
    rest = TypeList()
    tree = _capture_tree!(k, rest, F, Int[])
    tree === nothing && return nothing
    return _with_type(k, TypeRef(_Uncaptured{F.type,_raw(tree),_tuple_type(rest)}))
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

# The derivatives that are generated for each function: a further one throws an error
const _KERNEL_DERIVATIVES = 3
function _rule_function_type(F::TypeRef, elements::TypeList, config::IRDiffConfig)::TypeRef
    # In reverse mode, the derivative of the function follows its reverse rules
    once = _derived_config(
        IRDiffConfig(; chainrules_fallback = config.chainrules_fallback,
            forward = true, enzyme_rules = config.enzyme_rules,
            chainrules_warn = config.chainrules_warn, boxes_warn = config.boxes_warn);
        reverse_rules = !config.forward)
    return _derivatives(F, elements, once, 1)
end
function _derivatives(
        F::TypeRef, elements::TypeList, config::IRDiffConfig, level::Int)::TypeRef
    flags = Bool[_is_kernel_number(E) for E in elements]
    P = _static_derivative(
        TypeList((F.type, _raw_types(elements)...)), Bool[false, flags...], config)
    # The derivative of this derivative, in forward mode, for Hessians
    tangents = _map_types(k -> flags[k] ? elements[k].type : Nothing, eachindex(elements))
    arguments = TypeList(
        (F.type, _raw_types(elements)..., Nothing, _raw_types(tangents)..., Bool))
    Q = try
        level == _KERNEL_DERIVATIVES ? TypeRef(Nothing) :
        _derivatives(
            P, arguments, _derived_config(config; reverse_rules = false), level + 1)
    catch
        _rethrow_interrupt()
        # The derivatives before this one do not need it
        TypeRef(Nothing)
    end
    return TypeRef(_RuleFunction{_tuple_type(elements),F.type,P.type,Q.type})
end
# The type of the closure depends on the code that is generated
function _static_derivative(
        types::TypeList, flags::Vector{Bool}, config::IRDiffConfig)::TypeRef
    return _construct(_static_derivative_type, types, flags, config)::TypeRef
end
function _static_derivative_type(types::TypeList, flags::Vector{Bool}, config::IRDiffConfig)
    plan = _forward_plan(_tuple_type(types), Tuple(flags), config)
    return TypeRef(typeof(_to_static_closure(plan.closure.oc)))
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
    parts = _type_params(k.type)[2:4]
    U = parts[1]
    if U.type <: _Uncaptured
        R = TypeRef(_params(U.type)[3])
        rest = Operand[_field_at!(c, f, F, path) for path in k.rest]
        r = _insert_before!(c, Expr(:call, Core.tuple, _raws(rest)...), R)
        f = _insert_before!(c, Expr(:new, U.type, _raw(r)), U)
    end
    return _insert_before!(
        c, Expr(:new, k.type.type, _raw(f), parts[2].type.instance, parts[3].type.instance),
        k.type)
end

# Whether an argument of the call was replaced
function _keep_gpu_rules!(c::_CallSite)::Bool
    changed = false
    if _among(c.fn.f, _BROADCAST_USERS)
        for k in eachindex(c.args)
            B = c.types[k]
            _is_broadcasted(B) && _type_contains_gpu(B) && _needs_kernels(B, c.config) ||
                continue
            c.args[k], c.types[k] = _broadcast_with_kernels!(c, c.args[k], B)
            changed = true
        end
    end
    at, from, fn = _gpu_reduction(c)
    at == 0 && return changed
    k = _kernel_function(c.types[at], _array_elements(c, from), c.config)
    # The numbers that it captures: see `_rewritten_gpu_reduction`
    (k === nothing || !isempty(k.numbers)) && return changed
    c.args[at] = _make_function!(c, c.args[at], c.types[at], k)
    c.types[at] = k.type
    return true
end
_array_elements(c::_CallSite, from::Int)::TypeList = _map_types(
    A -> _eltype(A.type), c.types[from:end])
function _node_function(B::TypeRef, config::IRDiffConfig)::Union{Nothing,_KernelFunction}
    ps = _params(B.type)
    return _kernel_function(TypeRef(ps[3]),
        _map_types(a -> _broadcast_eltype(a).type, _type_params(TypeRef(ps[4]))), config)
end
function _needs_kernels(B::TypeRef, config::IRDiffConfig)::Bool
    _node_function(B, config) === nothing || return true
    return any(a -> _is_broadcasted(a) && _needs_kernels(a, config),
        _type_params(TypeRef(_params(B.type)[4])))
end
# The parts of a tree, or of its arguments. Those that made it, when they are known: the cotangent of a number that is read
# back from a tree is lost
function _parts!(c::_CallSite, v::Operand, types::TypeList)::Vector{Operand}
    made = _made_from(c.block, v)
    length(made) == length(types) && return made
    return Operand[_field!(c, v, k, types[k]) for k in eachindex(types)]
end
function _broadcast_with_kernels!(
        c::_CallSite, v::Operand, B::TypeRef)::Tuple{Operand,TypeRef}
    ps, types = _params(B.type), _raw_field_types(B.type)
    k = _node_function(B, c.config)
    parts, F = _parts!(c, v, types), types[2]
    f = parts[2]
    old_types = _params_from(types[3].type, 1)
    old_args = _parts!(c, parts[3], old_types)
    args, arg_types = Operand[], TypeList()
    for (a, T) in zip(old_args, old_types)
        _is_broadcasted(T) && _needs_kernels(T, c.config) &&
            ((a, T) = _broadcast_with_kernels!(c, a, T))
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
function _gpu_reduction(c::_CallSite)::Tuple{Int,Int,FuncRef}
    other = (0, 0, c.fn)
    any(_type_contains_gpu, c.types) || return other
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
    at, from, fn = _gpu_reduction(c)
    at == 0 && return nothing
    F, arrays = c.types[at], c.args[from:end]
    captures = _is_active_function(F) &&
               (k = _kernel_function(F, _array_elements(c, from), c.config);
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
