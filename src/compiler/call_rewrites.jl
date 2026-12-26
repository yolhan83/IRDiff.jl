#=============================================================================
 Rewriting of the calls of the original code, before it is differentiated

 A call that no rule differentiates well is replaced by a plain loop or by a function that has a rule
 (`src/rules/loops.jl`).
=============================================================================#

# `sum(f, v)` for a vector of arrays, where `f` gives numbers
function _is_sum_over_arrays(F::TypeRef, T::TypeRef)::Bool
    T.type isa DataType && T.type <: Array &&
        _activity(_eltype(T.type)) in (ACT_DUPLICATED, ACT_MIXED) ||
        return false
    F.type isa DataType && isdefined(F.type, :instance) || return false
    R = TypeRef(_promote_op(F.type.instance, _eltype(T.type)))
    return R.type isa DataType && R.type <: Number && Base.isconcretetype(R.type)
end

# `sum(f, x)` where `f` gives arrays: the rules only add numbers
function _adds_arrays(F::TypeRef, T::TypeRef)::Bool
    T.type isa DataType && T.type <: AbstractArray && _is_mapreduce_redirectable(T) &&
        Base.isconcretetype(F.type) || return false
    R = TypeRef(_return_type(Tuple{F.type,_eltype(T.type)}))
    return R.type isa DataType && R.type <: AbstractArray
end

# Ranges indexed from 1; those of other packages may have other axes
const _PlainRange = Union{UnitRange{Int},Base.OneTo{Int}}

# `sum(f, x)` over numbers: the rule of ChainRules prepares one gradient per element, which forward mode cannot
# differentiate. That of `sum(abs2, x)` does not.
function _is_mapped_sum(F::TypeRef, T::TypeRef)::Bool
    F.type <: Union{typeof(abs2),Type} && return false
    Base.isconcretetype(F.type) || return false
    E = TypeRef(_eltype(T.type))
    (T.type <: _PlainRange || _is_number(E, TypeRef(Union{}))) &&
        Base.isconcretetype(E.type) || return false
    R = TypeRef(_return_type(Tuple{F.type,E.type}))
    return _is_number(R, TypeRef(Union{})) && Base.isconcretetype(R.type)
end

function _is_active_function(T::TypeRef)
    T.type isa DataType && !isdefined(T.type, :instance) &&
        !(T.type <: Union{Type,Core.OpaqueClosure,MistyClosure}) &&
        _activity(T.type) != ACT_CONST
end

function _is_active_ref(@nospecialize(T))
    T isa DataType && T <: Base.RefValue && Base.isconcretetype(T) &&
        _activity(_eltype(T)) in (ACT_DUPLICATED, ACT_MIXED)
end

# Whether a broadcast applies a function that has a derivative of its own
#
# `boxes`: the types found for the variables kept in a `Core.Box` (`boxes.jl`)
function _has_active_function(T::TypeRef, boxes::TypeRef = TypeRef(Union{}))::Bool
    T.type isa DataType && T.type <: Base.Broadcast.Broadcasted &&
        length(_params(T.type)) == 4 ||
        return false
    ps = _params(T.type)
    F, A = TypeRef(ps[3]), TypeRef(ps[4])
    _is_active_function(F) && !_has_inactive_boxes(F, boxes) && return true
    # `getindex.(Ref(x), 1:n)`: each call takes a whole array
    A.type isa DataType && any(_is_active_ref, _params(A.type)) && return true
    # The rules for broadcasts only know arrays of numbers
    A.type isa DataType && any(_holds_objects, _type_params(A)) && return true
    return A.type isa DataType && any(
        a -> _has_active_function(a, boxes), _type_params(A))
end

# Whether the elements of a broadcast may differ when they are computed again: its functions write into memory (a counter
# kept in a `Ref`, `rand`), or read memory that is not in their arguments, such as a global array. The rules for broadcasts
# call the functions again in the reverse pass; a loop calls them once.
function _changes_when_repeated(T::TypeRef)::Bool
    T.type isa DataType && T.type <: Base.Broadcast.Broadcasted || return false
    I = if T.type <: Base.Broadcast.Broadcasted{Base.Broadcast.Style{Tuple}}
        TypeRef(Int)
    elseif _is_array_broadcast(T)
        TypeRef(CartesianIndex{_style_dims(T)})
    else
        return false
    end
    return _has_state(
        FuncRef(Base.Broadcast._broadcast_getindex), TypeRef(Tuple{T.type,I.type}))
end
function _has_state(f::FuncRef, tt::TypeRef)::Bool
    effects = try
        Base.infer_effects(f.f, tt.type)::CC.Effects
    catch
        _rethrow_interrupt()
        return true
    end
    return !(CC.is_effect_free(effects) && (CC.is_inaccessiblememonly(effects) ||
              CC.is_inaccessiblemem_or_argmemonly(effects)))
end
# The arrays of other styles are not read one element at a time: only the functions count
_call_element(f::F, xs::Vararg{Any,N}) where {F,N} = f(xs...)
function _elements_change(T::TypeRef)::Bool
    work = TypeList((T.type,))
    while !isempty(work)
        ps = _params(pop!(work).type)
        length(ps) == 4 || return false
        F, A = TypeRef(ps[3]), TypeRef(ps[4])
        A.type isa DataType && A.type <: Tuple || return false
        args = _type_params(A)
        for a in args
            a.type isa DataType && a.type <: Base.Broadcast.Broadcasted &&
                push!(work, a.type)
        end
        elements = _map_types(a -> _broadcast_eltype(a).type, args)
        any(E -> E.type === Any, elements) && return false
        _has_state(
            FuncRef(_call_element), TypeRef(Tuple{F.type,_raw_types(elements)...})) &&
            return true
    end
    return false
end
# A broadcast over arrays that `_broadcast_once` must run, when it gives numbers
function _runs_once(T::TypeRef, boxes::TypeRef = TypeRef(Union{}),
        E::TypeRef = _broadcast_eltype(T))::Bool
    T.type isa DataType &&
        T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle} &&
        !_has_active_function(T, boxes) || return false
    is_dense = _is_array_broadcast(T)
    is_dense && _style_dims(T) == 0 && return false
    return Base.isconcretetype(E.type) &&
           E.type <: Union{AbstractFloat,Complex{<:AbstractFloat}} &&
           (is_dense ? _changes_when_repeated(T) : _elements_change(T))
end
# When Julia does not know the type of the elements, as with a boxed variable, it computes all of them, in the order of a full
# matrix, and gives such a matrix. `Diagonal` has a method of its own.
function _computes_all(B::TypeRef)::Bool
    return B.type <: _StructuredBroadcast &&
           !(B.type <:
             Base.Broadcast.Broadcasted{LinearAlgebra.StructuredMatrixStyle{Diagonal}}) &&
           !Base.isconcretetype(_broadcast_eltype(B).type)
end
# Whether the arrays of a package, or the matrices of LinearAlgebra and SparseArrays, have a loop of their own for this
# broadcast, which may skip elements or compute one more to know whether zero gives zero. When their size is in their type
# (StaticArrays), the loop goes through all the elements.
function _has_own_loop(f::FuncRef, types::TypeList, B::TypeRef)::Bool
    _method_module(
        TypeRef(Tuple{Core.Typeof(f.f),_raw_types(types)...}), Base.Broadcast) ===
    Base.Broadcast &&
        return false
    return !_has_static_axes(B)
end
_has_static_axes(T::TypeRef)::Bool = Base.issingletontype(infer_return_type(
    FuncRef(axes), Tuple{T.type}))
# Module of the method that Julia calls, `default` when there is not a single one
function _method_module(tt::TypeRef, default::Module)::Module
    m = Base._which(tt.type; world = get_world_counter(),
        raise = false)::Union{Nothing,Core.MethodMatch}
    return m === nothing ? default : (m.method::Method).module
end
# Whether a function of the broadcast modifies memory, such as a counter
function _modifies_state(B::TypeRef, config::IRDiffConfig)::Bool
    work = TypeList((B.type,))
    while !isempty(work)
        ps = _params(pop!(work).type)
        length(ps) == 4 || continue
        F, A = TypeRef(ps[3]), TypeRef(ps[4])
        A.type isa DataType && A.type <: Tuple || continue
        args = _type_params(A)
        for a in args
            a.type isa DataType && a.type <: Base.Broadcast.Broadcasted &&
                push!(work, a.type)
        end
        fieldcount(F.type) == 0 && _is_library_type(F) && continue
        elements = _map_types(a -> _broadcast_eltype(a).type, args)
        _modifies_memory(
            TypeRef(Tuple{F.type,_raw_types(elements)...}), config, get_world_counter()) &&
            return true
    end
    return false
end
# A function with a derivative of its own is differentiated by a loop over all the elements. When it also counts its calls,
# the loop must make the same ones as Julia.
function _refuse_own_loop(B::TypeRef, A::TypeRef, config::IRDiffConfig)
    _modifies_state(B, config) && _throw_counted_calls("this broadcast", A, config)
    return nothing
end
function _throw_counted_calls(what::String, A::TypeRef, config::IRDiffConfig)
    mode = config.forward ? "forward" : "reverse"
    name = A.type isa DataType ? "a `$(nameof(A.type::DataType))`" :
           "a matrix with a structure"
    throw(ArgumentError("IRDiff $mode mode cannot differentiate $what over $name: its function modifies memory, such as \
        a counter, and the number of times that Julia calls it depends on the type of the array. Use an `Array`, or a \
        function that modifies nothing."))
end
function _has_inactive_boxes(F::TypeRef, boxes::TypeRef)::Bool
    F.type isa DataType && F.type <: Function || return false
    names, types = _field_symbols(F), _raw_field_types(F.type)
    for i in eachindex(names)
        V = types[i]
        V.type === Core.Box && (V = _box_type(boxes, _box_key(_module_of(F), names[i])))
        _activity(V.type) == ACT_CONST || return false
    end
    return true
end
# Of the argument of a broadcast
function _broadcast_eltype(T::TypeRef)::TypeRef
    E = TypeRef(infer_return_type(
        FuncRef(Base.Broadcast._broadcast_getindex_eltype), Tuple{T.type}))
    return TypeRef(Base.isType(E.type) ? _params(E.type)[1] : Any)
end
_style_dims(T::TypeRef) = _params(_params(T.type)[1])[1]::Int

# Whether a broadcast over tuples, or its result, is made of numbers only, which the rule of broadcast needs. The elements
# of a tuple may be anything, such as arrays: `sum.((x, y))`, `parent.((x',))`.
function _has_only_numbers(T::TypeRef, numbers::TypeRef)::Bool
    T.type isa DataType || return false
    args = if T.type <: Base.Broadcast.Broadcasted
        _type_params(TypeRef(_type_params(T)[4].type))
    elseif T.type <: Tuple
        _type_params(T)
    else
        return _is_number(T, numbers)
    end
    return all(args) do A
        A.type isa Type || return false
        # Integers, and the constants of a power such as `t .^ 2`, have no derivative
        _is_number(A, numbers) || _inactive(A.type) && !(A.type <: AbstractArray) ||
            A.type isa DataType &&
                T.type <: Base.Broadcast.Broadcasted &&
                    A.type <: Union{Tuple,Base.Broadcast.Broadcasted} &&
                    _has_only_numbers(A, numbers)
    end
end

# Whether the elements of a broadcast hold several numbers: tuples, static arrays, dual numbers made from floats...
function _has_struct_elements(T::TypeRef, numbers::TypeRef)::Bool
    T.type isa DataType &&
        T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle} ||
        return false
    _has_struct_values(T, numbers) && return true
    R = TypeRef(infer_return_type(FuncRef(Base.Broadcast.materialize), Tuple{T.type}))
    E = if R.type isa DataType && R.type <: AbstractArray
        TypeRef(_eltype(R.type))
    elseif T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle{0}}
        # A broadcast over scalars returns the element itself, not a zero-dimensional array.
        R
    else
        return false
    end
    return _is_struct_value(E, numbers)
end
_is_struct_value(E::TypeRef, numbers::TypeRef)::Bool = Base.isconcretetype(E.type) &&
                                                       _activity(E.type) != ACT_CONST &&
                                                       !_is_number(E, numbers)
# Whether a function of the broadcast receives such an element from another one: `first.(minmax.(x, y))`. The rules for
# broadcasts only pass numbers between the functions.
function _has_struct_values(T::TypeRef, numbers::TypeRef)::Bool
    ps = _params(T.type)
    length(ps) == 4 && ps[4] isa DataType && ps[4] <: Tuple || return false
    return any(_type_params(TypeRef(ps[4]))) do A
        A.type isa DataType && A.type <: Base.Broadcast.Broadcasted &&
            (_is_struct_value(_broadcast_eltype(A), numbers) ||
             _has_struct_values(A, numbers))
    end
end

function _is_array_broadcast(T::TypeRef)
    T.type isa DataType && !_type_contains_gpu(T) &&
        T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}
end

# A dense CPU array of numbers
function _is_plain_array(T::TypeRef)
    T.type isa DataType && T.type <: DenseArray{<:Number} && !is_gpu_array_type(T)
end

# A dense CPU array of structs holding numbers
function _is_struct_array(T::TypeRef, numbers::TypeRef)
    T.type isa DataType && T.type <: DenseArray &&
        !is_gpu_array_type(T) && _holds_structs(T, numbers)
end

# `F.factors`: the rules of ChainRules for `getproperty` are only about the computed properties (`F.L`...)
function _is_stored_field(T::TypeRef, @nospecialize(name))::Bool
    name isa QuoteNode && (name = name.value)
    return name isa Symbol && T.type isa DataType &&
           T.type <: LinearAlgebra.Factorization &&
           parentmodule(T.type) === LinearAlgebra && hasfield(T.type, name)
end

# Numbers next to ordinary arrays, in a concatenation
function _mixes_numbers(types::TypeList)
    any(T -> T.type <: Number, types) &&
        all(T -> Base.isconcretetype(T.type) && (T.type <: Number || _is_plain_array(T)),
            types)
end

# In `f(a, b, xs...)`, Julia puts `a` and `b` in a `SimpleVector`, whose type says nothing of what it holds
function _rewrite_splats!(sci::StructuredIRCode, arg_types::TypeList)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    return _rewrite_splats!(sci.entry, arg_types, ssa_types)
end
function _rewrite_splats!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _rewrite_splats!(b, arg_types, ssa_types), stmt)
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        f.f === Core._apply_iterate || continue
        new = copy(args)
        for (i, a) in enumerate(args)
            _raw(a) isa SSAValue || continue
            haskey(block.body, _id(a)) || continue
            call = _extract_call(_statement(block.body[_id(a)].stmt))
            g, vals = call.fn, call.args
            g.f === Core.svec || continue
            T = TypeRef(Tuple{_raw_types(_map_types(
                (v) -> widen_type(_orig_type(v, arg_types, ssa_types).type),
                vals))...})
            t = IRStructurizer.insert_before!(
                block, inst, Expr(:call, Core.tuple, _raws(vals)...), T.type)
            ssa_types[t.ssa_idx] = T.type
            new[i] = Operand(SSAValue(t.ssa_idx))
        end
        block.body[inst.ssa_idx] = (;
            stmt = Expr(:call, Core._apply_iterate, _raws(new)...))
    end
    return nothing
end

# `Core._apply_iterate(iterate, f, args...)` applies `f` to the concatenation of the
# iterations of `args`. When the callee is statically known and every applied argument is
# a tuple built in this block from known elements, the call is exactly the direct call
# `f(elements...)`: rewrite it so that the reverse pass differentiates the callee's own
# code instead of refusing the indirect call (an n-ary `+` chain lowers to
# `_apply_iterate(iterate, afoldl, ...)` once Julia's inlining limit is reached, and the
# reverse lost-derivative guard refuses that indirect call even though callee and
# arguments are entirely static). Anything less static is left untouched, so the guard
# keeps refusing genuinely dynamic calls.
function _rewrite_static_apply!(block::Block)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(_rewrite_static_apply!, stmt)
            continue
        end
        stmt isa Expr && stmt.head === :call || continue
        call = _extract_call(stmt)
        call.fn.f === Core._apply_iterate || continue
        args = call.args
        length(args) >= 3 || continue
        _resolve_fn_obj(_raw(args[1])).f === Base.iterate || continue
        _resolve_fn_obj(_raw(args[2])).f === nothing && continue
        flat = Operand[]
        static = true
        for a in args[3:end]
            elems = _static_tuple_elements(block, a)
            if elems === nothing
                static = false
                break
            end
            append!(flat, elems)
        end
        static || continue
        block.body[inst.ssa_idx] = (;
            stmt = Expr(:call, _raw(args[2]), _raws(flat)...))
    end
    return nothing
end

# The elements of a tuple built in this block by a `Core.tuple` call, or `nothing` when
# `a` is not such a tuple (argument, phi, partially unknown, ...): only then is the
# iteration of `a` statically known.
function _static_tuple_elements(block::Block, a::Operand)
    _raw(a) isa SSAValue || return nothing
    haskey(block.body, _id(a)) || return nothing
    st = _statement(block.body[_id(a)].stmt)
    st isa Expr && st.head === :call || return nothing
    call = _extract_call(st)
    call.fn.f === Core.tuple || return nothing
    return call.args
end

function rewrite_calls!(
        sci::StructuredIRCode, arg_types::TypeList, config::IRDiffConfig)
    numbers, verify = TypeRef(config.numbers.type), config.verify_ir
    # Reverse over forward reuses the already differentiated structured body.
    differentiated = !isempty(arg_types) && _is_derivative_code(arg_types[1])
    config.overlay === nothing || _take_memory!(sci, arg_types)
    _rewrite_splats!(sci, arg_types)
    # Turn fully static `_apply_iterate` calls into direct calls (see below).
    _rewrite_static_apply!(sci.entry)
    verify && _verify_structured_ir(sci, differentiated)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    if numbers.type !== Union{}
        _rewrite_number_calls!(sci.entry, arg_types, ssa_types, numbers)
        verify && _verify_structured_ir(sci, differentiated)
    end
    _narrow_results!(sci.entry, arg_types, ssa_types)
    config.forward || _name_launches!(sci.entry, arg_types, ssa_types)
    _branch_on_memory!(sci.entry, arg_types, ssa_types)
    _rewrite_calls!(sci.entry, arg_types, ssa_types, numbers, config)
    verify && _verify_structured_ir(sci, differentiated)
    return sci
end

# `kernel(args...)` becomes a call with keyword arguments, of which there are none: the
# rules are on the calls of named functions.
function _name_launches!(block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _name_launches!(b, arg_types, ssa_types), stmt)
            continue
        end
        call = _extract_call(stmt)
        stmt isa Expr && stmt.head in (:call, :invoke) || continue
        F = call.fn.f === nothing ?
            TypeRef(widen_type(_orig_type(call.callee, arg_types, ssa_types).type)) :
            TypeRef(Core.Typeof(call.fn.f))
        types = _map_types(
            a -> widen_type(_orig_type(a, arg_types, ssa_types).type), call.args)
        _is_launch(F, types) || continue
        _replace_statement!(block, inst.ssa_idx,
            Expr(:call, Core.kwcall, (;), _raw(call.callee), _raws(call.args)...))
    end
    return nothing
end
function _is_launch(F::TypeRef, args::TypeList)::Bool
    F.type isa DataType && Base.isconcretetype(F.type) && isstructtype(F.type) &&
        !(F.type <: Union{Function,Type,Core.OpaqueClosure,_AbstractForwardClosure}) ||
        return false
    all(T -> T.type isa Type, args) || return false
    return _is_opaque(FuncRef(Core.kwcall),
        TypeRef(Tuple{@NamedTuple{},F.type,_raw_types(args)...}))
end

# After `i = c ? (:) : 2`, Julia compiles a call `x[i]` for each type of `i`, and gives to both the type of the two results
# together, a number or an array. Each one has a single type: a number has a cotangent, an array has a shadow.
function _narrow_results!(block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _narrow_results!(b, arg_types, ssa_types), stmt)
            continue
        end
        R = TypeRef(widen_type(_result_type(inst).type))
        R.type isa Union && _holds_memory(R) || continue
        call = _extract_call(stmt)
        call.fn.f isa Union{Function,Type} && !(call.fn.f isa Core.Builtin) || continue
        types = _map_types(
            a -> widen_type(_orig_type(a, arg_types, ssa_types).type), call.args)
        all(T -> Base.isconcretetype(T.type), types) || continue
        N = TypeRef(widen_type(infer_return_type(call.fn, _tuple_type(types))))
        N.type !== Union{} && N.type !== R.type && N.type <: R.type || continue
        block.body[inst.ssa_idx] = NamedTuple{(:type,),Tuple{Any}}((N.type,))
        ssa_types[inst.ssa_idx] = N.type
    end
    return nothing
end

# `ifelse(c, a, b)` returns one of the two objects: its shadow must be the shadow of this object, not a cotangent to
# share between `a` and `b`. When the values refer to memory it becomes `c ? a : b`, whose regions already pass
# shadows on. Both values are computed before the call in either case.
function _branch_on_memory!(block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _branch_on_memory!(b, arg_types, ssa_types), stmt)
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        (f.f === Core.ifelse || f.f === Base.ifelse) && length(args) == 3 || continue
        R = TypeRef(widen_type(_result_type(inst).type))
        any(T -> _activity(widen_type(T.type)) in (ACT_DUPLICATED, ACT_MIXED),
            (R, _orig_type(args[2], arg_types, ssa_types),
                _orig_type(args[3], arg_types, ssa_types))) || continue
        regions = map(args[2:3]) do v
            Block(BlockArgument[], IRStructurizer.SSAMap(), YieldOp(Any[_raw(v)]), block)
        end
        out = IRStructurizer.insert_before!(
            block, inst, IfOp(_raw(args[1]), regions[1], regions[2]), Tuple{R.type})
        ssa_types[out.ssa_idx] = Tuple{R.type}
        _replace_statement!(
            block, inst.ssa_idx, Expr(:call, Core.getfield, SSAValue(out.ssa_idx), 1))
    end
    return nothing
end

# Calls on dual numbers: conversions that do nothing are removed, and the constants are converted to the type of
# the dual numbers, so that the rules see a single type.
function _rewrite_number_calls!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap, numbers::TypeRef)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                _rewrite_number_calls!(b, arg_types, ssa_types, numbers)
            end
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        f.f === nothing && continue
        types = _map_types(
            (a) -> _orig_type(a, arg_types, ssa_types).type, args)
        k = findfirst(T -> T.type isa DataType && T.type <: numbers.type, types)
        k === nothing && continue
        T = types[k]
        R = _result_type(inst)
        new = if R.type === T.type && k == length(args) &&
                 (f.f === convert || f.f === float || f.f === real || f.f === T.type ||
                  (f.f === copy && k == 1 && isbitstype(T.type)))
            args[k]
        elseif f.f === Base.literal_pow && length(args) == 3 && types[3].type <: Val
            Expr(:call, ^, _raw(args[2]), _params(types[3].type)[1])
        elseif has_primitive_rule(f, types) && all(T -> T.type <: Real, types)
            new_args = Operand[a for a in args]
            for (i, a) in enumerate(args)
                (types[i].type === T.type ||
                 (f.f === (^) && i == 2 && types[i].type <: Integer)) &&
                    continue
                if _raw(a) isa Number
                    new_args[i] = Operand(_convert(T.type, _raw(a)))
                    continue
                end
                c = IRStructurizer.insert_before!(
                    block, inst, Expr(:call, convert, T.type, _raw(a)), T.type)
                ssa_types[c.ssa_idx] = T.type
                new_args[i] = Operand(SSAValue(c.ssa_idx))
            end
            Expr(:call, f.f, _raws(new_args)...)
        else
            continue
        end
        _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

# hcat(xs...) and reduce(hcat, xs) differ for empty xs. A new vector
# with a positive literal length stays nonempty if its only other uses
# read fields (notably the memory reference used to fill the literal).
function _nonempty_splat(block::Block, xs::Operand)
    _raw(xs) isa SSAValue && haskey(block.body, _id(xs)) || return false
    st = _statement(block.body[_id(xs)].stmt)
    st isa Expr && st.head === :new || return false
    st.args[end] isa Tuple{Int} || return false
    dims = st.args[end]::Tuple{Int}
    dims[1] > 0 || return false
    key = _ir_key(xs)
    uses = 1
    for b in IRStructurizer.eachblock(block), inst in instructions(b)
        call = _extract_call(_statement(inst))
        if call.fn.f === Core.getfield && _ir_key(call.args[1]) === key
            uses += 1
        end
    end
    return uses == _count_uses(block, key)
end

#=
 One method for each function whose calls are replaced: `_rewritten(f, c)` gives the statement that replaces the call
 `c`, or `nothing` to keep it.
=#

# A call, its block, and what is known of its arguments
struct _CallSite
    block::Block
    inst::Instruction
    fn::FuncRef
    args::Vector{Operand}
    types::TypeList             # of the arguments
    numbers::TypeRef            # type of the dual numbers, `Union{}` without them
    config::IRDiffConfig
    arg_types::TypeList         # of the function being rewritten
    ssa_types::TypeMap
end
_nargs(c::_CallSite) = length(c.args)
# The type that `f` gives, with those of the boxed variables, that Julia does not know
function _inferred_type(c::_CallSite, f::FuncRef, argtypes::TypeRef)::TypeRef
    c.config.boxes.type === Union{} &&
        return TypeRef(widen_type(infer_return_type(f, argtypes.type)))
    world = get_world_counter()
    mi = resolve_method_instance(
        Tuple{Core.Typeof(f.f),_params(argtypes.type)...}, world)
    return TypeRef(widen_type(_infer_ir(IRDiffInterpreter(c.config; world), mi)[2].type))
end
# A broadcast over a matrix with a structure, by a closure that keeps in boxes numbers without derivative, such as a counter.
# Julia does not infer the type of its elements, `E` is the one found with the types of the boxes.
function _runs_once_with_boxes(B::TypeRef, E::TypeRef, c::_CallSite)::Bool
    return c.config.boxes.type !== Union{} && !_is_array_broadcast(B) &&
           _has_active_function(B) &&
           _runs_once(B, c.config.boxes, E)
end
_result_type(c::_CallSite) = _result_type(c.inst)
_call(f::F, c::_CallSite) where {F} = Expr(:call, f, _raws(c.args)...)

# A statement before the call
function _insert_before!(c::_CallSite, stmt::Expr, T::TypeRef)::Operand
    new = IRStructurizer.insert_before!(c.block, c.inst, stmt, T.type)
    c.ssa_types[new.ssa_idx] = T.type
    return Operand(SSAValue(new.ssa_idx))
end
function _set_result_type!(c::_CallSite, T::TypeRef)
    c.block.body[c.inst.ssa_idx] = NamedTuple{(:type,),Tuple{Any}}((T.type,))
    c.ssa_types[c.inst.ssa_idx] = T.type
    return nothing
end

function _full_broadcast(c::_CallSite)::Expr
    _set_result_type!(
        c, _inferred_type(c, FuncRef(_broadcast_loop), TypeRef(Tuple{c.types[1].type})))
    return _call(_broadcast_loop, c)
end

# The other functions that call a function on the elements of such an array
#
# `replaced`: in forward mode, whether the call is replaced by a loop. The rules run it once for each direction.
function _check_counted_calls(c::_CallSite, replaced::Bool)
    fn, n, types = c.fn, _nargs(c), c.types
    over_dims = fn.f === Core.kwcall && n in (4, 5) &&
                types[1].type <: NamedTuple{(:dims,)}
    # Places of the function and of its first array, and whether only arrays with a reduction of their own matter
    at, from, what, own = if over_dims
        3, n, "a reduction over `dims`", replaced
    elseif n >= 3 && fn.f === Base.map!
        1, 3, "`map!`", replaced
    elseif n >= 2 && fn.f === Base.map && !c.config.forward
        1, 2, "`map`", true
    elseif n == 2 && _among(fn.f, (Base.sum, Base.prod, Base.maximum, Base.minimum)) ||
           n == 3 && fn.f === Base.mapreduce
        1, n, "a reduction", true
    else
        return nothing
    end
    F, D = types[at], types[fn.f === Base.map! ? 2 : from]
    D.type isa DataType && D.type <: AbstractArray{<:Number} && !_is_plain_array(D) &&
        !is_gpu_array_type(D) || return nothing
    F.type isa DataType && !(fieldcount(F.type) == 0 && _is_library_type(F)) ||
        return nothing
    arrays = types[from:n]
    all(A -> A.type isa DataType && A.type <: AbstractArray, arrays) || return nothing
    (!own || any(_has_own_reduction, arrays)) &&
        _modifies_memory(TypeRef(Tuple{F.type,map(A -> _eltype(A.type), arrays)...}),
            c.config, get_world_counter()) &&
        _throw_counted_calls(what, D, c.config)
    return nothing
end
# SparseArrays only calls the function on the elements that are stored
function _has_own_reduction(A::TypeRef)::Bool
    A.type isa DataType && A.type <: AbstractArray || return false
    return _method_module(
        TypeRef(Tuple{
            typeof(Base._mapreducedim!),typeof(identity),typeof(+),AbstractArray,A.type}),
        Base) !== Base
end

const _REWRITTEN = (_mapslices_body, Core._apply_iterate, \, /, LinearAlgebra.ldiv!,
    LinearAlgebra.rdiv!, +, *, vcat, hcat, hvcat, Base.getproperty, inv,
    LinearAlgebra.logdet, LinearAlgebra.cholesky, LinearAlgebra.lu,
    Base.Broadcast.materialize!, Base.mapreduce, sizehint!, push!, pop!,
    Threads.threading_run)

function _rewritten(::typeof(_mapslices_body), c::_CallSite)
    _rewrite_mapslices(
        c.block, c.inst, c.ssa_types, c.args, c.types)
end

# `hcat(xs...)`
function _rewritten(::typeof(Core._apply_iterate), c::_CallSite)
    splat = _rewritten_splat(c)
    splat === nothing || return splat
    _nargs(c) == 3 && _resolve_fn_obj(_raw(c.args[1])).f === iterate &&
        _resolve_fn_obj(_raw(c.args[2])).f === hcat || return nothing
    xs, A = c.args[3], TypeRef(_eltype(c.types[3].type))
    c.types[3].type <: Vector{<:VecOrMat{<:Number}} && Base.isconcretetype(A.type) ||
        return nothing
    M = TypeRef(Matrix{_eltype(A.type)})
    if _nonempty_splat(c.block, xs)
        _set_result_type!(c, M)
        return Expr(:call, reduce, hcat, _raw(xs))
    end
    _set_result_type!(c, TypeRef(Union{M.type,Vector{Any}}))
    return Expr(:call, _splat_hcat, _raw(xs))
end

# Linear systems
function _rewritten(::typeof(\), c::_CallSite)
    _nargs(c) == 2 || return nothing
    A, B = c.types[1], c.types[2]
    if A.type <: _RealSolveLHS && B.type <: _RealVecOrMat
        return _call(_solve, c)
    elseif A.type <: _RealSolveLHS && B.type <: AbstractVecOrMat{<:Real}
        # A range or an array of integers: the same solve, with a dense copy of the right-hand side
        return _call(_solve_copy, c)
    end
    return _is_dense_solve(A, B) ? _call(_solve_dense, c) : nothing
end
function _rewritten(::typeof(LinearAlgebra.ldiv!), c::_CallSite)
    return _nargs(c) == 2 && c.types[1].type <: _RealSolveLHS &&
           c.types[2].type <: _RealVecOrMat ? _call(_solve!, c) : nothing
end
function _rewritten(::typeof(/), c::_CallSite)
    _nargs(c) == 2 || return nothing
    _is_dense_rsolve(c.types[1], c.types[2]) && return _call(_rsolve_dense, c)
    return _is_triangular_rsolve(c) ? _call(_rsolve, c) : nothing
end
function _rewritten(::typeof(LinearAlgebra.rdiv!), c::_CallSite)
    return _is_triangular_rsolve(c) ? _call(_rsolve!, c) : nothing
end
function _is_triangular_rsolve(c::_CallSite)::Bool
    return _nargs(c) == 2 && c.types[1].type <: _RealMat && c.types[2].type <: _RealTriMat
end

# `a + b + c`: one operation at a time
_rewritten(::typeof(+), c::_CallSite) = _rewrite_nary(c)
_rewritten(::typeof(*), c::_CallSite) = _rewrite_nary(c)
function _rewrite_nary(c::_CallSite)::Union{Nothing,Expr}
    _is_nary_operation(c.fn, _nargs(c)) && all(T -> T.type <: Real, c.types) ||
        return nothing
    acc = c.args[1]
    for a in c.args[2:(end - 1)]
        acc = _insert_before!(c, Expr(:call, c.fn.f, _raw(acc), _raw(a)), _result_type(c))
    end
    return Expr(:call, c.fn.f, _raw(acc), _raw(c.args[end]))
end

# The rule of ChainRules for numbers catches exceptions, which derivatives of higher order cannot
_rewritten(::typeof(vcat), c::_CallSite) = _rewrite_concatenation(c)
_rewritten(::typeof(hcat), c::_CallSite) = _rewrite_concatenation(c)
function _rewrite_concatenation(c::_CallSite)::Union{Nothing,Expr}
    _mixes_numbers(c.types) || return nothing
    args = copy(c.args)
    for (i, a) in enumerate(c.args)
        N = c.types[i]
        N.type <: Number || continue
        args[i] = _insert_before!(
            c, Expr(:call, Base.fill, _raw(a), 1), TypeRef(Vector{N.type}))
    end
    return Expr(:call, c.fn.f, _raws(args)...)
end
function _rewritten(::typeof(hvcat), c::_CallSite)
    return _nargs(c) >= 2 && c.types[1].type <: Tuple{Vararg{Int}} &&
           all(T -> T.type <: Number, c.types[2:_nargs(c)]) ? _call(_hvcat_loop, c) :
           nothing
end

# Factorizations. ChainRules only has rules for the calls with an explicit pivot.
function _rewritten(::typeof(Base.getproperty), c::_CallSite)
    return _nargs(c) == 2 && _is_stored_field(c.types[1], _raw(c.args[2])) ?
           _call(getfield, c) : nothing
end
function _rewritten(::typeof(inv), c::_CallSite)
    return _nargs(c) == 1 && c.types[1].type <: _RealMat ? _call(_dense_inv, c) : nothing
end
function _rewritten(::typeof(LinearAlgebra.logdet), c::_CallSite)
    return _nargs(c) == 1 && c.types[1].type <: Union{_RealMat,_RealSymmetricMatrix} ?
           _call(_logdet, c) : nothing
end
function _rewritten(::typeof(LinearAlgebra.cholesky), c::_CallSite)
    return _nargs(c) == 1 ?
           Expr(:call, c.fn.f, _raw(c.args[1]), LinearAlgebra.NoPivot()) : nothing
end
function _rewritten(::typeof(LinearAlgebra.lu), c::_CallSite)
    return _nargs(c) == 1 && c.types[1].type <: StridedMatrix ?
           Expr(:call, c.fn.f, _raw(c.args[1]), LinearAlgebra.RowMaximum()) : nothing
end

# Broadcasts: when the rules cannot see through them, compute the values first, then use them
function _rewritten(::typeof(Base.Broadcast.materialize!), c::_CallSite)
    _nargs(c) == 2 || return nothing
    D, B = c.types[1], c.types[2]
    _indexed_destination(D) && B.type <: Base.Broadcast.Broadcasted &&
        return _call(_indexed_broadcast!, c)
    !_is_plain_array(D) && _runs_once_with_boxes(B, TypeRef(_eltype(D.type)), c) &&
        return _rewritten_store(c, _broadcast_once)
    active = _has_active_function(B) ||
             _is_array_broadcast(B) && _has_dual_numbers(B)
    if !active && !_has_struct_elements(B, c.numbers)
        # An immutable array has no shadow, where the rule would accumulate its derivative
        of_values = _has_value_array(B) && !_type_contains_gpu(B)
        !of_values && _runs_once(B) && return _rewritten_store(c, _broadcast_once)
        return of_values || _changes_when_repeated(B) ?
               _rewritten_store(c, _broadcast_loop) :
               nothing
    end
    active && !_is_plain_array(D) && B.type isa DataType &&
        B.type <: Base.Broadcast.Broadcasted &&
        _has_own_loop(FuncRef(copyto!), c.types, B) &&
        _refuse_own_loop(B, D, c.config)
    values = _broadcast_values!(c, 2, FuncRef(_broadcast_loop))
    store = _holds_objects(D) ? _store_loop! : Base.Broadcast.materialize!
    return Expr(:call, store, _raw(c.args[1]), _raw(values))
end
# `dest .= bc` in two steps: `compute(dest, bc)` gives the values, as many as `dest` has elements
function _rewritten_store(c::_CallSite, compute::F) where {F}
    R = _inferred_type(c, FuncRef(compute), TypeRef(Tuple{c.types[1].type,c.types[2].type}))
    values = _insert_before!(c, Expr(:call, compute, _raws(c.args)...), R)
    return Expr(:call, Base.Broadcast.materialize!, _raw(c.args[1]), _raw(values))
end
function _rewritten(::typeof(Base.mapreduce), c::_CallSite)
    _nargs(c) == 3 && _is_array_broadcast(c.types[3]) || return nothing
    B = c.types[3]
    in_loop = _has_struct_elements(B, c.numbers) || _has_active_function(B) ||
              _changes_when_repeated(B)
    values = _broadcast_values!(
        c, 3, FuncRef(in_loop ? _broadcast_loop : Base.Broadcast.materialize))
    return Expr(
        :call, _mapreduce_loop, _raw(c.args[1]), _raw(c.args[2]), _raw(values))
end
# The array of the values of the broadcast in argument `k`
function _broadcast_values!(c::_CallSite, k::Int, fill::FuncRef)::Operand
    R = _inferred_type(c, fill, TypeRef(Tuple{c.types[k].type}))
    return _insert_before!(c, Expr(:call, fill.f, _raw(c.args[k])), R)
end

# Growing vectors
function _rewritten(::typeof(sizehint!), c::_CallSite)
    _nargs(c) == 2 && _result_type(c).type === Any && _is_cpu_vector(c.types[1]) ||
        return nothing
    # The forward rule can leave the result untyped. A capacity
    # hint returns its input and does not change any entries.
    _set_result_type!(c, c.types[1])
    return c.args[1]
end
function _rewritten(::typeof(push!), c::_CallSite)
    _nargs(c) == 2 && _is_cpu_vector(c.types[1]) || return nothing
    v, x = c.args[1], c.args[2]
    E = TypeRef(_eltype(c.types[1].type))
    c.types[2].type <: E.type ||
        (x = _insert_before!(c, Expr(:call, convert, E.type, _raw(x)), E))
    _insert_before!(c, Expr(:call, _push!, _raw(v), _raw(x)), TypeRef(Nothing))
    return v
end
function _rewritten(::typeof(pop!), c::_CallSite)
    return _nargs(c) == 1 && _is_cpu_vector(c.types[1]) ? _call(_pop!, c) : nothing
end

#=
 Calls replaced by a loop, for the functions that no rule above has replaced
=#

const _LOOPED = (Base.Broadcast.materialize, Core.kwcall, Base.map, Base.map!, Base.sum, *,
    LinearAlgebra.dot, Base.mapreduce, Base.prod)

function _looped(::typeof(Base.prod), c::_CallSite)
    _is_plain_prod(c.types) ? _call(_prod, c) :
    nothing
end

function _looped(::typeof(Base.Broadcast.materialize), c::_CallSite)
    _nargs(c) == 1 || return nothing
    B = c.types[1]
    B.type <: Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{1},
            Nothing,<:Any,<:Tuple{AbstractVector,AbstractVector}} &&
        _has_value_array(B) && !_type_contains_gpu(B) &&
        return _in_result_type(c, _value_vector_broadcast)
    R = _result_type(c)
    R.type <: AbstractArray && _runs_once_with_boxes(B, TypeRef(_eltype(R.type)), c) &&
        return Expr(:call, _broadcast_once, nothing, _raw(c.args[1]))
    passes_structs = B.type <: _StructuredBroadcast && _has_struct_values(B, c.numbers)
    passes_structs && R.type <: AbstractArray &&
        Base.isconcretetype(_eltype(R.type)) &&
        return Expr(:call, _structured_broadcast, _eltype(R.type), _raw(c.args[1]))
    active = passes_structs || _has_active_function(B)
    if active && !_is_array_broadcast(B) && !_computes_all(B)
        own = B.type <: _StructuredBroadcast ||
              R.type <: AbstractArray &&
              _has_own_loop(FuncRef(copy), TypeList((B.type,)), B)
        own && _refuse_own_loop(B, R, c.config)
    end
    in_loop = active || _has_struct_elements(B, c.numbers) ||
              _is_array_broadcast(B) && _has_dual_numbers(B) ||
              B.type <: Base.Broadcast.Broadcasted{Base.Broadcast.Style{Tuple}} &&
              !(_has_only_numbers(B, c.numbers) && !_has_struct_values(B, c.numbers) &&
                _has_only_numbers(_result_type(c), c.numbers))
    active && _computes_all(B) && return _full_broadcast(c)
    in_loop && return _in_result_type(c, _broadcast_loop)
    # The code of immutable arrays is differentiated, and calls the functions once
    _runs_once(B) && !_is_immutable_array_call(c.fn, TypeRef(_tuple_type(c.types))) &&
        return Expr(:call, _broadcast_once, nothing, _raw(c.args[1]))
    return _changes_when_repeated(B) ? _in_result_type(c, _broadcast_loop) : nothing
end
# `sum(f, A')` by such a function: Julia follows the order of the parent, the rules that of `A'`
function _counted_reduction_of_parent(c::_CallSite)::Union{Nothing,Expr}
    fn = c.fn
    _nargs(c) == 2 && _among(fn.f, (Base.sum, Base.maximum, Base.minimum)) || return nothing
    F, A = c.types[1], c.types[2]
    A.type isa DataType && A.type <: _Permuted && !is_gpu_array_type(A) &&
        F.type isa DataType && !(fieldcount(F.type) == 0 && _is_library_type(F)) &&
        _modifies_memory(
            TypeRef(Tuple{F.type,_eltype(A.type)}), c.config, get_world_counter()) ||
        return nothing
    op = fn.f === Base.sum ? Base.add_sum : fn.f === Base.maximum ? max : min
    return Expr(:call, _irc_mapreduce, _raw(c.args[1]), op, _raw(c.args[2]))
end
# `sum(f, A; dims)` by a function that modifies memory, such as a counter
function _counted_call(c::_CallSite)::Union{Nothing,Expr}
    n, types = _nargs(c), c.types
    n in (4, 5) && types[1].type <: NamedTuple{(:dims,)} &&
        types[n].type <: AbstractArray{<:Number} || return nothing
    F, A = types[3], types[n]
    fieldcount(F.type) == 0 && _is_library_type(F) && return nothing
    hasmethod(_counted_reduction, _tuple_type(types)) && !is_gpu_array_type(A) &&
        !_has_static_axes(A) && !_has_own_reduction(A) &&
        _modifies_memory(
            TypeRef(Tuple{F.type,_eltype(A.type)}), c.config, get_world_counter()) ||
        return nothing
    return _call(_counted_reduction, c)
end
function _looped(::typeof(Core.kwcall), c::_CallSite)
    n, types = _nargs(c), c.types
    counted = _counted_call(c)
    counted === nothing || return counted
    n in (3, 4, 5) && _is_plain_array(types[n]) &&
        types[1].type <: Union{NamedTuple{(:dims,)},NamedTuple{(:init,)}} &&
        hasmethod(_reduce_loop, _tuple_type(types)) && return _call(_reduce_loop, c)
    return _looped_initial_mapreduce(c.args, types)
end
# `mapreduce(f, op, itr; init=v)`, with Base init semantics (used exactly once, at the start; returned as-is for empty
# collections)
function _looped_initial_mapreduce(
        args::Vector{Operand}, types::TypeList)::Union{Nothing,Expr}
    length(args) == 4 && types[1].type <: NamedTuple{(:init,)} &&
        types[2].type === typeof(Base.sum) && _adds_arrays(types[3], types[4]) &&
        return Expr(:call, _irc_mapreduce_init, _raws(args[[1, 3]])..., +, _raw(args[4]))
    length(args) == 5 && types[1].type <: NamedTuple{(:init,)} &&
        types[2].type === typeof(Base.mapreduce) && _is_mapreduce_redirectable(types[5]) ||
        return nothing
    return Expr(:call, _irc_mapreduce_init, _raws(args[[1, 3, 4, 5]])...)
end
function _looped(::typeof(Base.map), c::_CallSite)
    n = _nargs(c)
    return n in (2, 3) &&
           all(
        T -> _is_plain_array(T) || _is_struct_array(T, c.numbers) ||
                 _has_type(T, TypeRef(_FloatRange)),
        c.types[2:n]) ?
           _call(_map_loop, c) : nothing
end
function _is_gpu_map(c::_CallSite)::Bool
    return _nargs(c) >= 2 && any(_type_contains_gpu, c.types[2:end]) &&
           all(T -> T.type isa DataType && T.type <: AbstractArray, c.types[2:end])
end
function _looped(::typeof(Base.map!), c::_CallSite)
    return _nargs(c) >= 3 && is_gpu_array_type(c.types[2]) ? _call(_map_broadcast!, c) :
           nothing
end
# The rules for a GPU call `f` again in the reverse pass
function _reduces_state(F::TypeRef, T::TypeRef)::Bool
    return is_gpu_array_type(T) && !_is_active_function(F) &&
           _has_state(FuncRef(_call_element), TypeRef(Tuple{F.type,_eltype(T.type)}))
end
function _sequential_sum(c::_CallSite)::Expr
    return Expr(:call, _irc_mapreduce, _raw(c.args[1]), +, _raw(c.args[2]))
end
function _looped(::typeof(Base.sum), c::_CallSite)
    _nargs(c) == 2 || return nothing
    F, T = c.types[1], c.types[2]
    _reduces_state(F, T) && return _call(_sum_of_values, c)
    _adds_arrays(F, T) && return _sequential_sum(c)
    in_loop = _is_struct_array(T, c.numbers) ||
              T.type <: _PlainRange && _is_active_function(F) && _is_mapped_sum(F, T) ||
              _is_sum_over_arrays(F, T) ||
              _is_plain_array(T) && (_is_active_function(F) || _is_mapped_sum(F, T))
    in_loop && return _call(_sum_loop, c)
    # The function may write into what it captures, whatever it returns
    return _is_active_function(F) && _is_mapreduce_redirectable(T) ? _sequential_sum(c) :
           nothing
end
function _looped(::typeof(*), c::_CallSite)
    return _multiplies_structs(c) && c.types[1].type <: AbstractMatrix ?
           _call(_matmul_loop, c) : nothing
end
function _looped(::typeof(LinearAlgebra.dot), c::_CallSite)
    return _multiplies_structs(c) ? _call(_dot_loop, c) : nothing
end
function _multiplies_structs(c::_CallSite)::Bool
    return _nargs(c) == 2 && any(T -> _is_struct_array(T, c.numbers), c.types) &&
           all(T -> T.type isa DataType && T.type <: StridedVecOrMat{<:Real}, c.types)
end
# See the note above `_is_mapreduce_redirectable`
function _looped(::typeof(Base.mapreduce), c::_CallSite)
    _nargs(c) == 3 && _reduces_state(c.types[1], c.types[3]) &&
        return _call(_reduce_of_values, c)
    return _nargs(c) == 3 && _is_mapreduce_redirectable(c.types[3]) ?
           _call(_irc_mapreduce, c) : nothing
end

# The rule of a broadcast gives the cotangent of a number of its tree, as `k` in `k .* x`, to the shadow that is made with the
# tree. A tree that comes from elsewhere, as the argument of a function, has none for its numbers: it is made again here,
# from its fields.
const _BROADCAST_USERS = (
    Base.Broadcast.materialize, Base.Broadcast.materialize!, copy, copyto!,
    sum, Base.mapreduce)
function _rebuild_broadcasts!(c::_CallSite)::Bool
    _among(c.fn.f, _BROADCAST_USERS) || return false
    rebuilt = false
    for (k, T) in enumerate(c.types)
        _holds_active_number(T) && !_is_made_here(c.block, c.args[k], T) || continue
        c.args[k] = _rebuild!(c, c.args[k], T)
        rebuilt = true
    end
    return rebuilt
end
_is_broadcasted(T::TypeRef)::Bool = T.type isa DataType && Base.isconcretetype(T.type) &&
                                    T.type <: Base.Broadcast.Broadcasted
function _holds_active_number(B::TypeRef)::Bool
    _is_broadcasted(B) || return false
    A = TypeRef(fieldtype(B.type, :args))
    A.type isa DataType && A.type <: Tuple || return false
    return any(_params_from(A.type, 1)) do T
        T.type <: Number ? !_inactive(T.type) : _holds_active_number(T)
    end
end
# Whether the tree is made by statements of this block, down to its numbers
function _is_made_here(block::Block, v::Operand, B::TypeRef)::Bool
    fields = _made_from(block, v)
    length(fields) == 4 || return false
    args = _made_from(block, fields[3])
    types = _params_from(fieldtype(B.type, :args), 1)
    length(args) == length(types) || return false
    return all(
        k -> !_holds_active_number(types[k]) || _is_made_here(block, args[k], types[k]),
        eachindex(args))
end
function _made_from(block::Block, v::Operand)::Vector{Operand}
    _raw(v) isa SSAValue && haskey(block.body, _id(v)) || return Operand[]
    stmt = _statement(block.body[_id(v)].stmt)
    stmt isa Expr || return Operand[]
    stmt.head === :new && return _operands(stmt.args[2:end])
    call = _extract_call(stmt)
    return call.fn.f === Core.tuple ? call.args : Operand[]
end
function _rebuild!(c::_CallSite, v::Operand, B::TypeRef)::Operand
    field!(x, k, T) = _insert_before!(c, Expr(:call, Core.getfield, _raw(x), k), T)
    types = _raw_field_types(B.type)
    fields = Operand[field!(v, k, types[k]) for k in 1:length(types)]
    elements = _params_from(types[3].type, 1)
    args = Operand[field!(fields[3], k, elements[k]) for k in 1:length(elements)]
    for (k, T) in enumerate(elements)
        _holds_active_number(T) && (args[k] = _rebuild!(c, args[k], T))
    end
    fields[3] = _insert_before!(c, Expr(:call, Core.tuple, _raws(args)...), types[3])
    return _insert_before!(c, Expr(:new, B.type, _raws(fields)...), B)
end

function _rewritten_call(c::_CallSite)::Union{Nothing,Expr,Operand}
    fn, args = c.fn, c.args
    if fn.f === copy && _nargs(c) == 1 && _is_array_broadcast(c.types[1])
        # What `materialize` does
        fn = FuncRef(Base.Broadcast.materialize)
        new = _rewritten_call(_CallSite(c.block, c.inst, fn, args, c.types, c.numbers,
            c.config, c.arg_types, c.ssa_types))
        return new === nothing ? _call(Base.Broadcast.materialize, c) : new
    end
    reduced = _rewritten_gpu_reduction(c)
    reduced === nothing || return reduced
    replaced = _rewritten_base_call(c, false)
    replaced === nothing && (replaced = _rewritten_pairwise(c))
    replaced === nothing || return replaced
    # Families of functions, with a condition of their own
    types = _map_types(widen_type, c.types)
    new = _rewritten_dict_call(fn, args, types, _result_type(c))
    new === nothing && (new = _rewritten_qr_call(fn, args, types))
    new === nothing && (new = _rewritten_float_part(fn, args, types))
    new === nothing && (new = _rewritten_sparse_write(fn, args, types))
    new === nothing && (new = _rewritten_spectral_call(fn, args, types))
    new === nothing || return new
    _check_counted_calls(c, true)
    counted = _counted_reduction_of_parent(c)
    counted === nothing || return counted
    replaced = _with_function(_rewritten, fn, _REWRITTEN, nothing, c)
    replaced === nothing || return replaced
    if !isempty(args)
        new = _rewritten_random_fill(fn, args, c.types)
        new === nothing || return new
        new = _rewritten_vector_change(fn, args, c.types)
        new === nothing && (new = _rewritten_object_call(fn, args, c.types))
        new === nothing || return new
    end
    _is_gpu_reduction(fn, c.types) && return _call(_gpu_reduce, c)
    _is_new_gpu_array(fn, c.types) &&
        return Expr(:call, _new_gpu_array, fn.f, _raws(args)...)
    _is_sort_call(fn, c.types) && return _call(_sort_loop, c)
    _is_sort_algorithm(fn, c.types) && return _call(_sort_by_places!, c)
    return _with_function(_looped, fn, _LOOPED, nothing, c)
end

function _rewrite_calls!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap, numbers::TypeRef, config::IRDiffConfig)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(
                b -> _rewrite_calls!(b, arg_types, ssa_types, numbers, config), stmt)
            continue
        end
        call = _extract_call(stmt)
        fn, callee, args = call.fn, call.callee, call.args
        _raw(callee) === nothing && continue
        F = _orig_type(callee, arg_types, ssa_types)
        if fn.f === nothing && F.type isa DataType && Base.issingletontype(F.type)
            fn = FuncRef(F.type.instance)
        end
        if fn.f === nothing
            # Its code is only known when it runs
            if !config.forward && F.type isa Type && F.type <: Core.OpaqueClosure
                _replace_statement!(block, inst.ssa_idx,
                    Expr(:call, _run_opaque, _raw(callee), _raws(args)...))
                continue
            end
            # The call of a value
            F.type isa DataType && Base.isconcretetype(F.type) &&
                !(F.type <: Union{Type,Core.OpaqueClosure,MistyClosure}) || continue
            _replace_statement!(block, inst.ssa_idx,
                Expr(:call, _call_value, _raw(callee), _raws(args)...))
            continue
        end
        types = _map_types(a -> _orig_type(a, arg_types, ssa_types).type, args)
        site = _CallSite(
            block, inst, fn, args, types, numbers, config, arg_types, ssa_types)
        rebuilt = _rebuild_broadcasts!(site)
        rebuilt = _derive_gpu_functions!(site) || rebuilt
        new = _with_derivatives!(site, _rewritten_call(site))
        rebuilt && new === nothing && (new = Expr(:call, fn.f, _raws(args)...))
        # An argument whose type is the one of a function
        new === nothing && _resolve_fn_obj(_raw(callee)).f === nothing &&
            (new = Expr(:call, fn.f, _raws(args)...))
        new === nothing || _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

# Broadcasts consumed by anything else than the rules for broadcasts: their `Broadcasted` are ordinary structs
function _collect_plain_broadcasts(block::Block)::Set{Int}
    defs = Dict{Int,Statement}()
    work = Int[]
    _collect_broadcast_defs!(defs, work, block)
    out = Set{Int}()
    while !isempty(work)
        id = pop!(work)
        stmt = pop!(defs, id, nothing)
        stmt === nothing && continue
        if stmt isa Operand
            _raw(stmt) isa SSAValue && push!(work, _id(stmt))
        elseif stmt isa Core.PiNode
            op = Operand(stmt.val)
            _raw(op) isa SSAValue && push!(work, _id(op))
        elseif stmt isa Expr
            stmt.head === :new && push!(out, id)
            for a in _operands(stmt.args[2:end])
                _raw(a) isa SSAValue && push!(work, _id(a))
            end
        end
    end
    return out
end

function _push_ssa_roots!(roots::Vector{Int}, args::Vector{Operand})
    for a in args
        _raw(a) isa SSAValue && push!(roots, _id(a))
    end
    return nothing
end

function _collect_broadcast_defs!(
        defs::Dict{Int,Statement}, roots::Vector{Int}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                _collect_broadcast_defs!(defs, roots, b)
            end
            stmt isa Union{ForOp,LoopOp,WhileOp} &&
                _push_ssa_roots!(roots, _operands(stmt.init_values))
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        if f.f === Core.tuple || stmt isa Operand || stmt isa Core.PiNode
            defs[inst.ssa_idx] = stmt
        elseif stmt isa Expr && stmt.head === :new &&
               widen_type(inst[:type]) <: Base.Broadcast.Broadcasted
            defs[inst.ssa_idx] = stmt
            # `_BCShadow` only mirrors the `args` tuple (`stmt.args[4]`); any other field
            # holding a `Broadcasted` must stay a plain struct.
            for k in 2:length(stmt.args)
                k == 4 && continue
                v = Operand(stmt.args[k])
                _raw(v) isa SSAValue && push!(roots, _id(v))
            end
        elseif !_among(
            f.f, (Base.Broadcast.materialize, Base.Broadcast.materialize!, _broadcast_once))
            if stmt isa Expr && (stmt.head === :call || stmt.head === :invoke)
                _raw(call.callee) isa SSAValue && push!(roots, _id(call.callee))
                _push_ssa_roots!(roots, args)
            elseif stmt isa Expr
                # Non-call expressions (`:new` of another struct such as `TangentBatch`,
                # `:splatnew`, `:new_opaque_closure`, `:foreigncall`, ...) expect ordinary
                # shadows, never `_BCShadow`.
                _push_ssa_roots!(roots, _operands(stmt.args))
            end
        end
    end
    # A value that leaves the block
    term = terminator(block)
    if term isa ReturnNode
        val = isdefined(term, :val) ? Operand(term.val) : Operand(nothing)
        _raw(val) isa SSAValue && push!(roots, _id(val))
    elseif term isa Union{YieldOp,ContinueOp,BreakOp}
        _push_ssa_roots!(roots, _operands(term.values))
    end
    return nothing
end
