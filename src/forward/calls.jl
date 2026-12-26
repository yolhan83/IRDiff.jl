#=============================================================================
 Calls in forward mode: the value and the tangent of the result, from the values and the tangents of the arguments
=============================================================================#

# These functions and the compilation of plans call each other. Without `@constprop :none`, inference tries to specialize
# them for the constant fields of a `_FwdCall`, meets the call that it is working on, and leaves the function unoptimized.

# A call of the original code, with its function and its arguments in the code being emitted
struct _FwdCall
    b::FwdBuilder
    e::FwdEnv
    block::Block
    idx::Int
    typ::TypeRef                  # of the result
    ct::TypeRef                   # of its tangent
    fn::FuncRef
    F::TypeRef                    # type of the function
    callee::Operand
    args::Vector{Operand}
    types::TypeList               # of the arguments
    f::Operand                    # value of the function, and its tangent
    df::Operand
    vals::Vector{Operand}         # values of the arguments, and their tangents
    ds::Vector{Operand}
    mi::Union{Nothing,MethodInstance,Core.CodeInstance}
end
function _FwdCall(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    (; fn, callee, args, mi) = _extract_call(stmt)
    F = _function_type(b, fn, callee)
    return _FwdCall(b, e, block, idx, typ,
        TypeRef(forward_tangent_type(typ.type, b.config.width)), fn, F, callee, args,
        _map_types(a -> _orig_type(b, a).type, args), _val(e, callee), _tangent(e, callee),
        Operand[_val(e, a) for a in args], Operand[_tangent(e, a) for a in args], mi)
end
function _function_type(b::FwdBuilder, fn::FuncRef, callee::Operand)::TypeRef
    return fn.f === nothing ? _orig_type(b, callee) : TypeRef(Core.Typeof(fn.f))
end
# The same call of another function, with some of the arguments
function _with_callee(c::_FwdCall, fn::FuncRef, callee::Operand, f::Operand, df::Operand,
        ks::AbstractVector{Int})::_FwdCall
    return _FwdCall(c.b, c.e, c.block, c.idx, c.typ, c.ct, fn,
        _function_type(c.b, fn, callee), callee, c.args[ks], c.types[ks], f, df, c.vals[ks], c.ds[ks], c.mi)
end
function _with_tangents(c::_FwdCall, df::Operand, ds::Vector{Operand})::_FwdCall
    return _FwdCall(c.b, c.e, c.block, c.idx, c.typ, c.ct, c.fn, c.F, c.callee, c.args,
        c.types, c.f, df, c.vals, ds, c.mi)
end

function _emit!(c::_FwdCall, @nospecialize(stmt::Statement), T::TypeRef)
    _emit!(c.b, c.block, stmt, T)
end
_emit_unsupported!(c::_FwdCall, what::String) = _emit_unsupported!(c.b, c.block, what)
_result(c::_FwdCall) = Operand(SSAValue(c.idx))
function _emit_tuple!(c::_FwdCall, xs::Vector{Operand})
    _emit!(c, Expr(:call, Core.tuple, _raws(xs)...),
        TypeRef(_tuple_type(_map_types(x -> _emitted_type(c.b, x).type, xs))))
end
_any_tangent(c::_FwdCall)::Bool = !_is_nothing(c.df) || !all(_is_nothing, c.ds)

# The call itself
function _primal!(c::_FwdCall)::Operand
    y = Operand(_emit!(c, Expr(:call, _raw(c.f), _raws(c.vals)...), c.typ))
    c.e.vals[SSAValue(c.idx)] = y
    return y
end
_set_tangent!(c::_FwdCall, d::SSAValue) = _set_tangent!(c.b, c.e, _result(c), Operand(d))
# `f(args...)`, or `f_batch(Val(width), args...)` for several directions
function _helper!(
        c::_FwdCall, @nospecialize(f), @nospecialize(f_batch), args::Vector{Operand})
    return _is_batched(c.b) ?
           _emit_helper!(c.b, c.block, f_batch, Operand[_width_val(c.b), args...]) :
           _emit_helper!(c.b, c.block, f, args)
end

function _forward_call!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    c = _FwdCall(b, e, idx, stmt, typ, block)
    # The statement is copied as it is, to keep the method of an `invoke`
    primal!() = (e.vals[SSAValue(idx)] = Operand(_emit!(c, _remap_expr(e, stmt), typ)))
    if idx in b.index.dead
        primal!()
    elseif _is_region_output(c)
        primal!()
        _forward_region_output!(c)
    elseif !_any_tangent(c)
        y = primal!()
        # The array of a kernel is made of bits, but refers to memory
        c.ct.type !== Nothing && !isbitstype(typ.type) &&
            _returns_new_memory(c) &&
            _zero_result!(b, e, block, idx, y)
    elseif is_inactive_call(stmt)
        y = primal!()
        c.ct.type !== Nothing && !isbitstype(typ.type) &&
            _among(c.fn.f, (zero_tangent, zero_component, zero_tangent_batch)) &&
            _zero_result!(b, e, block, idx, y)
    elseif c.fn.f isa Core.IntrinsicFunction
        _forward_intrinsic!(c)
    elseif c.fn.f isa Core.Builtin
        _forward_builtin!(c)
    elseif c.ct.type === Nothing && _is_nothing(c.df) && !_writes_derivative(c)
        primal!()
    else
        _forward_function!(c)
    end
    return nothing
end

# Outputs of structured control flow
function _is_region_output(c::_FwdCall)::Bool
    return c.fn.f === Core.getfield && length(c.args) >= 2 &&
           _raw(c.args[1]) isa SSAValue && _raw(c.args[2]) isa Int &&
           haskey(c.e.cf_positions, _id(c.args[1]))
end
function _forward_region_output!(c::_FwdCall)
    op, k = _id(c.args[1]), _int(c.args[2])
    field!(pos, T) = _emit!(c, Expr(:call, Core.getfield, _raw(c.vals[1]), pos), T)
    pos = c.e.cf_positions[op][k]
    if pos > 0
        d = field!(pos, TypeRef(_params(_emitted_type(c.b, c.vals[1]).type)[pos]))
        _mark_materialized!(c.b, d)
        _set_tangent!(c, d)
    end
    if haskey(c.e.cf_def_positions, op)
        pos = c.e.cf_def_positions[op][k]
        pos > 0 && (c.e.defined[SSAValue(c.idx)] = field!(pos, TypeRef(Bool)))
    end
    return nothing
end

# Functions that give access to memory which existed before the call
const _ACCESSES = (Core.getfield, Core.tuple, Base.getindex, Core.memoryrefget,
    Core.typeassert, Core.ifelse, Core.setfield!, Core.memoryrefset!)

# Whether a call without tangents may return memory that it has just allocated, which then needs a zero tangent
Base.@constprop :none function _returns_new_memory(c::_FwdCall)::Bool
    fn = c.fn
    _is_alias_call(fn, c.args) && return false
    _among(fn.f, _ACCESSES) && return false
    _among(fn.f,
        (_getindex_inbounds, get_stack, _return_shadow, pop_tape!, peek_tape, _tape_data,
            _load_entry, _acquire_shadow!, _buffered_broadcast, zero_shadow!, _BCShadow)) &&
        return false
    return !_has_known_targets(fn) && !(c.idx in c.b.read_only) && !_may_return_shared(c)
end
# Whether a call without active arguments may return memory that it did not allocate, such as a global buffer. A new zero
# tangent would hide that this memory has none: what is written there would then be lost when it is read another way.
Base.@constprop :none function _may_return_shared(c::_FwdCall)::Bool
    fn = c.fn
    (fn.f isa Core.Builtin || _is_alloc_fn(fn)) && return false
    FT = c.F
    # What a constant dictionary holds
    _among(fn.f,
        (_dict_get, _dict_getindex, _dict_get_call, _dict_get!,
            _dict_get!_call, _dict_pop!, _dict_iterate)) &&
        return true
    # The functions of IRDiff in the code of a reverse pass manage their memory themselves
    FT.type isa DataType && (FT.type.name::Core.TypeName).module === IRDiff && return false
    types = vcat(TypeList[FT.type], c.types)
    all(T -> _is_library_type(T) && !_holds_memory(T), types.refs) && return false
    tt = TypeRef(_tuple_type(types))
    Base.isdispatchtuple(tt.type) || return false
    summary = _memory_summary(tt, c.b.config, c.b.world)
    return !isempty(summary.returned) || any(!isempty, values(summary.fields))
end
# Whether a derivative can leave the call through memory: that of an argument which has a tangent, or constant memory,
# where writing an active value must throw. A lock is modified, but holds no derivative.
Base.@constprop :none function _writes_derivative(c::_FwdCall)::Bool
    c.F.type <: Core.OpaqueClosure && return true
    types = vcat(TypeList[c.F.type], c.types)
    tt = TypeRef(_tuple_type(types))
    Base.isdispatchtuple(tt.type) || return true
    if c.fn.f !== nothing
        argt = TypeRef(_tuple_type(c.types))
        rule = resolve_forward_rule(c.fn, argt.type, c.b.config, c.b.world)
        rule === :inactive && return false
        rule !== :recurse && return true
    end
    active = BitSet(k + 1 for k in eachindex(c.ds) if !_is_nothing(c.ds[k]))
    filter!(k -> _activity(types[k].type) != ACT_CONST, active)
    summary = _memory_summary(tt, c.b.config, c.b.world)
    summary.known || return true
    return any(summary.accesses) do a
        _loses_derivative(a, active) ||
            a.write && a.site.kind == _SITE_ARG && Int(a.site.id) in active
    end
end

#=
 Intrinsics
=#

const _INTRINSIC_RULES = IdDict{Any,Any}(
    Core.Intrinsics.add_float => +, Core.Intrinsics.sub_float => -,
    Core.Intrinsics.mul_float => *, Core.Intrinsics.div_float => /,
    Core.Intrinsics.add_float_fast => +, Core.Intrinsics.sub_float_fast => -,
    Core.Intrinsics.mul_float_fast => *, Core.Intrinsics.div_float_fast => /,
    Core.Intrinsics.neg_float => -, Core.Intrinsics.neg_float_fast => -,
    Core.Intrinsics.abs_float => abs, Core.Intrinsics.copysign_float => copysign,
    Core.Intrinsics.sqrt_llvm => sqrt, Core.Intrinsics.sqrt_llvm_fast => sqrt,
    Core.Intrinsics.max_float => max, Core.Intrinsics.min_float => min,
    Core.Intrinsics.max_float_fast => max, Core.Intrinsics.min_float_fast => min,
    Core.Intrinsics.fma_float => fma, Core.Intrinsics.muladd_float => muladd
)

# Piecewise constant, or converting from an integer: no derivative
const _ZERO_INTRINSICS = _functions([
    Core.Intrinsics.floor_llvm, Core.Intrinsics.ceil_llvm, Core.Intrinsics.trunc_llvm,
    Core.Intrinsics.rint_llvm, Core.Intrinsics.sitofp, Core.Intrinsics.uitofp
])

# Linear in the arguments that carry a tangent: the same call applies to the tangents
const _LINEAR_INTRINSICS = _functions([
    Core.Intrinsics.fpext, Core.Intrinsics.fptrunc, Core.Intrinsics.bitcast,
    Core.Intrinsics.add_ptr, Core.Intrinsics.sub_ptr, Core.Intrinsics.pointerref
])

function _forward_intrinsic!(c::_FwdCall)
    rule = FuncRef(get(_INTRINSIC_RULES, c.fn.f, nothing))
    if c.fn.f === Core.Intrinsics.pointerset
        _forward_pointerset!(c)
    elseif c.ct.type === Nothing || c.fn in _ZERO_INTRINSICS
        _primal!(c)
    elseif c.idx in c.b.sums && !any(_is_nothing, c.ds)
        _primal!(c)
        d = _emit!(c, Expr(:call, c.fn.f, _raws(c.ds)...), c.typ)
        push!(c.b.tangent_sums, _id(Operand(d)))
        _set_tangent!(c, d)
    elseif rule.f !== nothing
        _emit_rule!(c, forward_rule, forward_rule, Operand[], Operand[Operand(rule.f)])
    elseif c.fn in _LINEAR_INTRINSICS
        _primal!(c)
        if _is_batched(c.b)
            xs, dxs = _emit_tuple!(c, c.vals), _emit_tuple!(c, c.ds)
            _set_tangent!(c,
                _emit_helper!(c.b, c.block, tangent_linear_intrinsic_batch,
                    Operand[_width_val(c.b), Operand(c.fn.f), Operand(xs), Operand(dxs)]))
        else
            ds = Operand[_is_nothing(d) ? x : d for (x, d) in zip(c.vals, c.ds)]
            _set_tangent!(c, _emit!(c, Expr(:call, c.fn.f, _raws(ds)...), c.typ))
        end
    else
        _primal!(c)
        _emit_unsupported!(c, "the intrinsic `$(c.fn.f)`")
    end
    return nothing
end
function _forward_pointerset!(c::_FwdCall)
    (; b, e, block, vals, ds) = c
    constant = _is_nothing(ds[1])
    constant && _emit_unsupported!(c, "a write through a pointer to constant memory")
    _primal!(c)
    constant && return nothing
    if _is_batched(b)
        _set_tangent!(c,
            _emit_helper!(b, block, tangent_pointerset_batch!,
                Operand[_width_val(b), ds[1], vals[2], ds[2], vals[3:end]...]))
    else
        v = _emit_helper!(b, block, to_component, Operand[vals[2], ds[2]])
        _emit!(c, Expr(:call, c.fn.f, _raw(ds[1]), v, _raws(vals[3:end])...),
            _emitted_type(b, ds[1]))
        _set_tangent!(b, e, _result(c), ds[1])
    end
    return nothing
end

#=
 Builtins: a method for each. Those of `_WRITES` have an effect on tangents even without a tangent of their own.
=#

const _WRITES = (Core.setfield!, Core.memoryrefset!, Core._apply_iterate)
const _FORWARD_BUILTINS = (_WRITES..., Core.getfield, Core.tuple, Core.memoryrefget,
    Core.memoryrefnew, Core.typeassert, Core.ifelse)

Base.@constprop :none function _forward_builtin!(c::_FwdCall)
    # `setglobalonce!` returns a `Bool`, but what it writes may have a derivative. The first argument is what is modified:
    # it may have a tangent when only integers are written, as a counter.
    writes = _among(c.fn.f, _WRITES) ||
             c.fn in _ATOMIC_WRITES && !all(_is_nothing, c.ds[2:end])
    if c.ct.type === Nothing && !writes
        _primal!(c)
    elseif !_with_function(_forward_builtin!, c.fn, _FORWARD_BUILTINS, false, c)
        _primal!(c)
        _emit_unsupported!(c, "the builtin `$(c.fn.f)`")
    end
    return nothing
end

function _forward_builtin!(::typeof(Core.setfield!), c::_FwdCall)::Bool
    (; vals, ds) = c
    return _forward_store!(c, 3, tangent_setfield!, tangent_setfield_batch!,
        Operand[ds[1], vals[2], vals[3], ds[3], vals[4:end]...])
end
function _forward_builtin!(::typeof(Core.memoryrefset!), c::_FwdCall)::Bool
    (; vals, ds) = c
    return _forward_store!(c, 2, tangent_memoryrefset!, tangent_memoryrefset_batch!,
        Operand[ds[1], vals[2], ds[2], vals[3:end]...])
end
# With no destination tangent, the helper only validates the write. Otherwise Base
# must check the primal's bounds and type before the tangent is modified.
function _forward_store!(c::_FwdCall, k::Int, @nospecialize(f), @nospecialize(batch),
        args::Vector{Operand})::Bool
    _check_stored_memory!(c, k)
    constant = _is_nothing(c.ds[1])
    constant || _primal!(c)
    d = _helper!(c, f, batch, args)
    constant && _primal!(c)
    _set_tangent!(c, d)
    return true
end
# The argument `k`, an array, stored in memory without tangent, and written afterwards: the tangent written is not seen
# from there
function _check_stored_memory!(c::_FwdCall, k::Int)
    b = c.b
    _is_nothing(c.ds[1]) && !_is_nothing(c.ds[k]) && _is_memory_arg(c.types[k]) ||
        return nothing
    if b.loses_stored === nothing
        b.loses_stored = _loses_stored_memory(
            b.source, b.active, b.orig_arg_types, b.config, b.world, b.index)
    end
    b.loses_stored === true && _emit_unsupported!(c,
        "a function that stores an array in a global or in constant memory, when this array may receive derivatives \
        afterwards. Give this buffer to the function as an argument and pass it as `DI.Cache`, or")
    return nothing
end

function _forward_builtin!(::typeof(Core._apply_iterate), c::_FwdCall)::Bool
    xs, dxs = _emit_tuple!(c, c.vals[3:end]), _emit_tuple!(c, c.ds[3:end])
    _unpack_result!(c,
        _emit!(c,
            Expr(:call, forward_apply, c.b.config, _raw(c.vals[2]), _raw(c.ds[2]), xs, dxs),
            TypeRef(Any)))
    return true
end

function _forward_builtin!(::typeof(Core.getfield), c::_FwdCall)::Bool
    (; b, e, block, args, vals, ds, ct, typ) = c
    y = _primal!(c)
    fld = Operand(_unwrap_quote(_raw(args[2])))
    T = _orig_type(b, args[1])
    if !(_raw(fld) isa Symbol || _raw(fld) isa Int)
        d = _emit_materialized!(b, block, e, args[1], T, ds[1])
        _set_tangent!(c,
            _helper!(c, tangent_getfield, tangent_getfield_batch,
                Operand[y, d, vals[2:end]...]))
        return true
    end
    # A variable kept in a `Core.Box`: its type is only known by the assertion that follows the read. Without it here, each
    # read makes dynamic calls for the tangent.
    S = T.type === _BOX ? _asserted_type(b, c.idx) : nothing
    if S !== nothing
        y = Operand(_emit!(c, Expr(:call, Core.typeassert, _raw(y), S.type), S))
        e.vals[SSAValue(c.idx)] = y
    end
    # A dynamic call can return a tuple with a known array field
    # alongside an abstract field. Preserve its type across reinference.
    narrow = _is_batched(b) && _emitted_type(b, ds[1]).type === Any &&
             Base.isconcretetype(typ.type) && typ.type <: Array &&
             _ir_key(ds[1]) in b.materialized
    if narrow
        y = Operand(_emit!(c, Expr(:call, Core.typeassert, _raw(y), typ.type), typ))
        e.vals[SSAValue(c.idx)] = y
    end
    d = _static_getfield!(c, y, T, fld)
    narrow && (d = _emit!(c, Expr(:call, Core.typeassert, d, ct.type), ct))
    _set_tangent!(c, d)
    return true
end
# The concrete type that the next statement asserts for the value of the statement `idx`: asserting it right after the
# value throws at the same place
function _asserted_type(b::FwdBuilder, idx::Int)::Union{Nothing,TypeRef}
    idx + 1 in get(b.index.users, _ir_key(SSAValue(idx)), ()) || return nothing
    inst = IRStructurizer.def(b.index.defs, SSAValue(idx + 1))
    inst === nothing && return nothing
    call = _extract_call(_statement(inst))
    (call.fn.f === Core.typeassert && length(call.args) == 2) || return nothing
    _raw(call.args[1]) === SSAValue(idx) || return nothing
    S = Constant(_unwrap_quote(_raw(call.args[2])))
    return S.value isa DataType && Base.isconcretetype(S.value) ? TypeRef(S.value) :
           nothing
end
# The field `fld`, known at compile time, of the tangent of an object of type `T`
function _static_getfield!(c::_FwdCall, y::Operand, T::TypeRef, fld::Operand)::SSAValue
    (; b, block, vals, ct) = c
    obj = c.ds[1]
    D = _emitted_type(b, obj)
    if !_is_batched(b) && Base.isconcretetype(D.type) && D.type === T.type &&
       Base.isconcretetype(ct.type)
        return _emit!(c, Expr(:call, Core.getfield, _raw(obj), _raws(vals[2:end])...), ct)
    end
    named = _raw(fld) isa Symbol
    is_known(S) = D.type isa DataType && D.type <: S && Base.isconcretetype(D.type)
    if is_known(StructTangent)
        i = named ? Base.fieldindex(T.type, _raw(fld)::Symbol) : _int(fld)
        F = TypeRef(fieldtype(D.type, :fields))
        flds = _emit!(c, Expr(:call, Core.getfield, _raw(obj), QuoteNode(:fields)), F)
        return _emit!(
            c, Expr(:call, Core.getfield, flds, i), TypeRef(fieldtype(F.type, i)))
    elseif is_known(Tuple) && !named
        return _emit!(c, Expr(:call, Core.getfield, _raw(obj), _int(fld)),
            TypeRef(fieldtype(D.type, _int(fld))))
    end
    name = _is_batched(b) ? Operand(_construct(Val, _raw(fld))) :
           named ? Operand(QuoteNode(_raw(fld))) : fld
    rest = D.type isa DataType && D.type <: Tuple ? Operand[] : vals[3:end]
    return _helper!(
        c, tangent_getfield, tangent_getfield_batch, Operand[y, obj, name, rest...])
end

function _forward_builtin!(::typeof(Core.tuple), c::_FwdCall)::Bool
    _primal!(c)
    _set_tangent!(c, _emit_tuple!(c, c.ds))
    return true
end
function _forward_builtin!(::typeof(Core.memoryrefget), c::_FwdCall)::Bool
    y = _primal!(c)
    _set_tangent!(c,
        _helper!(c, tangent_memoryrefget, tangent_memoryrefget_batch,
            Operand[y, c.ds[1], c.vals[2:end]...]))
    return true
end
function _forward_builtin!(::typeof(Core.memoryrefnew), c::_FwdCall)::Bool
    _primal!(c)
    args = Operand[c.ds[1], c.vals[2:end]...]
    _set_tangent!(c,
        _is_batched(c.b) ?
        _emit_helper!(c.b, c.block, tangent_memoryrefnew_batch,
            Operand[_width_val(c.b), args...]) :
        _emit!(c, Expr(:call, c.fn.f, _raws(args)...), c.typ))
    return true
end
function _forward_builtin!(::typeof(Core.typeassert), c::_FwdCall)::Bool
    y = _primal!(c)
    d = _helper!(c, to_tangent, to_tangent_batch, Operand[y, c.ds[1]])
    # Narrow the materialized tangent as well as the primal.
    _is_batched(c.b) && Base.isconcretetype(c.ct.type) &&
        (d = _emit!(c, Expr(:call, Core.typeassert, d, c.ct.type), c.ct))
    _mark_materialized!(c.b, d)
    _set_tangent!(c, d)
    return true
end
function _forward_builtin!(::typeof(Core.ifelse), c::_FwdCall)::Bool
    _unpack_result!(c,
        _helper!(c, jvp_ifelse, jvp_ifelse_batch,
            Operand[c.vals[1:3]..., c.ds[2], c.ds[3]]))
    return true
end

#=
 Functions with a rule, or differentiated by a plan of their own
=#

# `rule(head..., (args...,), (tangents...,))`, returning `(y, dy)`. For several directions, `rule_batch` also takes the
# width, after `config`.
function _emit_rule!(c::_FwdCall, @nospecialize(rule), @nospecialize(rule_batch),
        config::Vector{Operand}, head::Vector{Operand})
    xs, dxs = Operand(_emit_tuple!(c, c.vals)), Operand(_emit_tuple!(c, c.ds))
    r = _helper!(c, rule, rule_batch, Operand[config..., head..., xs, dxs])
    _unpack_result!(c, r)
    return nothing
end

# The result of a rule or of a plan: `(y, dy)`
function _unpack_result!(c::_FwdCall, r::SSAValue)
    (; b, ct) = c
    y = _emit!(c, Expr(:call, Core.getfield, r, 1), c.typ)
    c.e.vals[SSAValue(c.idx)] = Operand(y)
    ct.type === Nothing && return nothing
    D = TypeRef(_tuple_element_type(TypeRef(b.ssa_types[r.id]), 2))
    D.type === Nothing && return nothing
    d = _emit!(c, Expr(:call, Core.getfield, r, 2), D)
    if !Base.isconcretetype(D.type)
        d = _emit!(c, _to_tangent_expr(b, Operand(y), Operand(d)), ct)
        _mark_materialized!(b, d)
    elseif D.type === ct.type
        _mark_materialized!(b, d)
    end
    _set_tangent!(c, d)
    return nothing
end

# The tangents in the form that a plan expects
function _materialize_tangents!(c::_FwdCall)::Vector{Operand}
    return Operand[_is_nothing(d) ? d : _emit_materialized!(c.b, c.block, c.e, a, T, d)
                   for (a, T, d) in zip(c.args, c.types, c.ds)]
end

function _is_unit_triangular_tangent(T::TypeRef)::Bool
    T.type isa DataType || return false
    T.type <: _UnitTriangular && return true
    return T.type <: TangentBatch && length(_params(T.type)) == 2 &&
           _params(T.type)[2] isa Type && _params(T.type)[2] <: _UnitTriangular
end

Base.@constprop :none function _forward_function!(c::_FwdCall)
    b = c.b
    # The precision of the `BigFloat`s, or `nothing` outside of `setprecision`
    precision = Operand(nothing)
    if c.fn.f === _with_precision
        precision = c.vals[1]
        c = _with_callee(
            c, _resolve_fn_obj(_raw(c.args[2])), c.args[2], c.vals[2], c.ds[2],
            3:length(c.args))
    end
    c = _known_function(c)
    rounding = _rounding_call(c.fn, c.types)
    if rounding !== nothing
        fn, rest = rounding
        c = _with_callee(c, fn, Operand(fn.f), Operand(fn.f), c.df, rest)
    end
    c = _without_wrapper!(c)
    c.fn.f === Threads.threading_run && Base.isdispatchelem(c.types[1].type) &&
        return _forward_threads!(c)
    c.fn.f in (_record_tasks!, _replay_tasks!) && return _forward_tasks!(c)
    # Precision scopes and forward wrappers reveal their callee after IR normalization.
    # Give a known closure the same code identity as a direct opaque call.
    if c.fn.f isa Core.OpaqueClosure
        named = _opaque_function(c.fn)
        op = Operand(named.f)
        c = _with_callee(c, named, op, op, c.df, eachindex(c.args))
    end
    FT = c.F
    FT.type isa DataType && FT.type <: Core.OpaqueClosure &&
        return _forward_opaque!(c, precision)

    if !_among(
        c.fn.f, (Base.Broadcast.materialize, Base.Broadcast.materialize!, _broadcast_once)) &&
       !(c.fn.f !== nothing && _is_opaque(c.fn, TypeRef(_tuple_type(c.types))))
        c = _with_tangents(c, c.df,
            Operand[!_is_nothing(d) && _is_lazy_tangent(_emitted_type(b, d)) ?
                    _emit_materialized!(b, c.block, c.e, a, T, d) : d
                    for (a, T, d) in zip(c.args, c.types, c.ds)])
    end
    b.config.overlay === nothing || _check_kernel_write(c)
    argts = TypeRef(_tuple_type(c.types))
    is_concrete = Base.isdispatchtuple(Tuple{FT.type,_raw_types(c.types)...})
    rule = c.fn.f === nothing ? :recurse :
           resolve_forward_rule(c.fn, argts.type, b.config, b.world)
    # A rule of ChainRules for abstract types may hide a better one for the types met at run time
    rule in (:chainrule, :transposed_chainrule) && !is_concrete && (rule = :recurse)
    if !_is_nothing(precision)
        is_concrete ||
            _throw_unsupported_forward("`setprecision` of a function whose type is not inferred")
        rule = :recurse
    end
    _note_call!(c.fn, argts, rule)
    if rule === :inactive
        _primal!(c)
    elseif rule === :rule
        _forward_by_rule!(c, argts)
    elseif rule === :enzyme
        _forward_enzyme!(c, argts)
    elseif rule === :chainrule
        _warn_chainrule(b.config, c.fn, argts)
        rcfg = Operand(IRDiffForwardRuleConfig(b.config))
        modified = _modified_arguments(c.fn, argts, b.config, b.world)
        if isempty(modified)
            _emit_rule!(c, chainrule_forward, chainrule_forward_batch, Operand[],
                Operand[rcfg, c.f, c.df])
        else
            _emit_rule!(c, chainrule_forward_modifying, chainrule_forward_restored,
                Operand[], Operand[rcfg, Operand(Tuple(modified)), c.f, c.df])
        end
    elseif rule === :transposed_chainrule
        _warn_chainrule(b.config, c.fn, argts)
        _emit_rule!(c, transposed_chainrule,
            Operand[Operand(IRDiffRuleConfig(b.config)), c.f, c.df])
    elseif rule === :transposed_enzyme
        _emit_rule!(c, transposed_enzyme,
            Operand[
                Operand(_rule_config(
                    length(c.args), TypeRef(EnzymeCore.Active{c.typ.type}))),
                Operand(c.typ.type), c.f, c.df])
    elseif is_concrete
        _forward_plan!(c, precision)
    elseif _is_nothing(precision) && _is_split_call(FT, c.types, b.world)
        _forward_split!(c)
    else
        # Argument types are not concrete: resolve the rule at run time
        _emit_rule!(c, forward_call, Operand[Operand(b.config), c.f, c.df])
    end
    return nothing
end
# A device cannot tell that a derivative is lost: the kernel is refused here, before its launch
function _check_kernel_write(c::_FwdCall)
    length(c.args) >= 2 && _is_nothing(c.ds[1]) && !all(_is_nothing, c.ds) &&
        (c.fn.f === setindex! || c.fn.f !== nothing && _declares_first_written(c)) ||
        return nothing
    _throw_lost_in_kernel()
end
@noinline function _throw_lost_in_kernel()
    throw(ArgumentError("IRDiff cannot differentiate a kernel that writes a value which depends on the differentiated arguments into an \
        array without derivative: this derivative would be lost. If this array is a buffer, pass it to the differentiated \
        function as `DI.Cache` instead of a global or a `DI.Constant`."))
end
function _declares_first_written(c::_FwdCall)::Bool
    argtypes = TypeRef(_tuple_type(c.types))
    return has_forward_rule(c.fn, argtypes) && 2 in _declared_positions(c.fn, argtypes)
end
# The same rule for any width
function _emit_rule!(c::_FwdCall, @nospecialize(rule), head::Vector{Operand})
    xs, dxs = Operand(_emit_tuple!(c, c.vals)), Operand(_emit_tuple!(c, c.ds))
    _unpack_result!(c, _emit_helper!(c.b, c.block, rule, Operand[head..., xs, dxs]))
    return nothing
end

# The function that the type of a variable gives
function _known_function(c::_FwdCall)::_FwdCall
    c.fn.f === nothing || return c
    FT = c.F
    fn = Base.issingletontype(FT.type) ? FuncRef(FT.type.instance) :
         Base.isType(FT.type) ? FuncRef(_params(FT.type)[1]) : c.fn
    return _with_callee(c, fn, c.callee, c.f, c.df, eachindex(c.args))
end
# The first argument of a differentiated opaque call is the original
# closure. Its type alone cannot identify its source. Use the actual
# generated closure and preserve the trailing flag of _ForwardClosure.
function _without_wrapper!(c::_FwdCall)::_FwdCall
    FT = c.F
    FT.type isa DataType && FT.type <: _ForwardClosure && !isempty(c.types) &&
        c.types[1].type <: Core.OpaqueClosure || return c
    OC = TypeRef(_params(FT.type)[1])
    fn, f = c.fn, c.f
    if fn.f isa _ForwardClosure
        fn = FuncRef(getfield(fn.f::_ForwardClosure, :oc))
        f = Operand(fn.f)
    else
        f = Operand(_emit!(c, Expr(:call, Core.getfield, _raw(f), 1), OC))
    end
    return _FwdCall(c.b, c.e, c.block, c.idx, c.typ, c.ct, fn, OC, c.callee,
        Operand[c.args..., Operand(true)], vcat(c.types, TypeList[Bool]), f, c.df,
        Operand[c.vals..., Operand(true)], Operand[c.ds..., Operand(nothing)], c.mi)
end

function _forward_by_rule!(c::_FwdCall, argts::TypeRef)
    if _forward_rule_takes_config(c.fn, argts)
        _emit_rule!(c, forward_rule, Operand[Operand(c.b.config), c.f])
        return nothing
    end
    unit = any(
        d -> !_is_nothing(d) && _is_unit_triangular_tangent(_emitted_type(c.b, d)), c.ds)
    if unit
        _emit_rule!(c, _entry_rule, _entry_rule_batch, Operand[], Operand[c.f])
    else
        _emit_rule!(c, forward_rule, forward_rule, Operand[], Operand[c.f])
    end
    return nothing
end
function _forward_enzyme!(c::_FwdCall, argts::TypeRef)
    b = c.b
    active = Bool[!_is_nothing(d) for d in vcat(c.df, c.ds)]
    rule = _enzyme_forward_dispatch(c.fn, argts, c.typ, active, b.config.width, b.world)
    head = Operand[c.f, c.df, Operand(c.typ.type)]
    if rule === :enzyme_scalar
        _emit_rule!(c, enzyme_forward, _enzyme_forward_lanes, Operand[], head)
    else
        _emit_rule!(c, enzyme_forward, enzyme_forward_batch, Operand[], head)
    end
    return nothing
end

# By the plan of the function, for arguments of known types
function _forward_plan!(c::_FwdCall, precision::Operand)
    (; b, types) = c
    m = _method_instance(c.mi)
    tt = TypeRef(Tuple{c.F.type,_raw_types(types)...})
    if m isa MethodInstance
        m.def !== resolve_method_instance(tt.type, b.world).def &&
            _emit_unsupported!(c, "`invoke` of `$(_show_string(m.def))`")
        any(T -> T.type === BigFloat, types) && m.def.module === Base.MPFR &&
            _calls_foreign_code(m.def) &&
            _emit_unsupported!(c, "`$(m.def.name)` of a `BigFloat`")
    end
    df = _is_nothing(c.df) ? c.df :
         _emit_materialized!(b, c.block, c.e, c.callee, c.F, c.df)
    ds = _materialize_tangents!(c)
    callee = _child_closure(b, tt.type, _active_mask(df, ds))
    _call_plan!(c, FuncRef(callee), precision, df, ds)
    return nothing
end
_method_instance(::Nothing) = nothing
_method_instance(mi::MethodInstance) = mi
_method_instance(ci::Core.CodeInstance)::MethodInstance = CC.get_ci_mi(ci)
function _active_mask(df::Operand, ds::Vector{Operand})
    (
        !_is_nothing(df), (!_is_nothing(d) for d in ds)...)
end

# Julia does not inline the call of a closure that is a constant of the code. A short derivative without branches nor
# loops, like that of the reverse rule of `sin`, is copied into the caller: a call per number costs more than its work,
# and hides from the compiler what the caller could share or drop.
const _MAX_SPLICED = 16
function _splice_plan!(
        c::_FwdCall, plan::FuncRef, args::Vector{Operand})::Union{Nothing,SSAValue}
    b = c.b
    # `@inbounds` around the call must not reach the code of the function
    inst = IRStructurizer.def(b.index.defs, SSAValue(c.idx))
    inst isa Instruction && _inbounds_flag(inst) == 0 || return nothing
    entry = closure_source(getfield(plan.f::_ForwardClosure, :oc)::Core.OpaqueClosure).entry
    t = terminator(entry)
    t isa ReturnNode && isdefined(t, :val) && t.val isa SSAValue || return nothing
    length(entry.body) <= _MAX_SPLICED || return nothing
    all(i -> _statement(i) isa Expr, instructions(entry)) || return nothing
    e = FwdEnv()
    # The first argument of the closure is its environment, which is empty
    for (k, v) in enumerate(args)
        e.vals[Argument(k + 1)] = v
    end
    for i in instructions(entry)
        y = _emit!(b, c.block, _remap_expr(e, _statement(i)::Expr), _result_type(i))
        c.block.body.flags[end] |= i[:flag]::UInt32
        e.vals[SSAValue(i.ssa_idx)] = Operand(y)
    end
    return _raw(_val(e, Operand(t.val)))::SSAValue
end

function _call_plan!(c::_FwdCall, plan::FuncRef, precision::Operand, df::Operand,
        ds::Vector{Operand})
    if _is_nothing(precision) && plan.f isa _ForwardClosure
        y = _splice_plan!(c, plan, Operand[c.f, c.vals..., df, ds...])
        y === nothing || return _unpack_result!(c, y)
    end
    call = _child_call(
        _is_nothing(precision) ? nothing : _with_precision, _raw(precision),
        plan.f, _raw(c.f), _raws(c.vals)..., _raw(df), _raws(ds)...)
    R = TypeRef(_closure_result_type(TypeRef(typeof(plan.f))))
    _unpack_result!(c, _emit!(c, call, R))
    return nothing
end

# Argument types are a small `Union` of concrete types: one plan for each signature, chosen with `isa`
function _forward_split!(c::_FwdCall)
    b = c.b
    sigs = _split_signatures(c.F, c.types)
    active = Bool[!_is_nothing(d) for d in vcat(c.df, c.ds)]
    closures = Operand[Operand(_child_closure(b, sig.type, _active_mask(c.df, c.ds)))
                       for sig in sigs]
    plans = Operand(_construct(_split_plans, sigs, active, closures))
    # The two tuples can contain more combinations of unions than Julia
    # splits. Select the dispatcher explicitly before it checks each signature.
    _emit_rule!(c, invoke,
        Operand[
            Operand(forward_split), Operand(_SPLIT_ARGS), plans, _width_val(b), c.f, c.df])
    return nothing
end

# Is every type of the call concrete or a `Union` of concrete types, with at most 4 signatures as in the union splitting
# of Julia? Not for closures of Julia and `BigFloat`, nor if a signature has no method (or rejects the arguments of an
# `_OpaqueFunction` wrapper): `forward_call` only fails if a dead branch is actually met at run time.
function _has_call_target(sig::TypeRef, world::UInt)::Bool
    ps = _params(sig.type)
    if !isempty(ps)
        F = TypeRef(ps[1])
        if _is_opaque_function(F)
            O = _opaque_type_of(F)
            O.type isa DataType || return false
            A = TypeRef(_params(O.type)[1])
            return TypeRef(_tuple_type(_params_from(sig.type, 2))).type <: A.type
        end
    end
    return Base._which(sig.type; world, raise = false) !== nothing
end

function _is_split_call(FT::TypeRef, argts::TypeList, world::UInt)::Bool
    FT.type <: Core.OpaqueClosure && return false
    n = 1
    for U in TypeList((FT.type, _raw_types(argts)...))
        members = _union_members(U)
        for m in members
            (Base.isdispatchelem(m.type) && !(m.type <: Core.OpaqueClosure) &&
             m.type !== BigFloat) || return false
        end
        n *= length(members)
        n <= 4 || return false
    end
    for sig in _split_signatures(FT, argts)
        _has_call_target(sig, world) || return false
    end
    return true
end
function _split_signatures(FT::TypeRef, argts::TypeList)::Vector{TypeRef}
    sigs = TypeRef[]
    for m in _union_members(FT)
        push!(sigs, TypeRef(Tuple{m.type}))
    end
    for U in argts
        next = TypeRef[]
        for s in sigs, m in _union_members(U)
            push!(next, TypeRef(Tuple{_params(s.type)...,m.type}))
        end
        sigs = next
    end
    return sigs
end

# Call of a closure generated by IRDiff (derivative of higher order)
function _forward_opaque!(c::_FwdCall, precision::Operand)
    b = c.b
    ds = _materialize_tangents!(c)
    mask = _active_mask(Operand(nothing), ds)
    _is_nothing(precision) ||
        _throw_unsupported_forward("`setprecision` of a function only known when it runs")
    discard = c.typ.type <: Base.IEEEFloat &&
              _count_uses(b.source, _ssa_key(c.idx)) == 0
    cfg = _with_discarded_result(b.config, discard)
    _unpack_result!(c,
        _emit_helper!(b, c.block, _call_opaque,
            Operand[Operand(cfg), Operand(Val(mask)), _width_val(b),
                c.f, c.vals..., Operand(nothing), ds...]))
    return nothing
end
