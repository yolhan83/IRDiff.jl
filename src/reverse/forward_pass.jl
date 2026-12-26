#=============================================================================
 Forward pass of reverse mode: runs the primal, creates the shadows and records on the tape what the reverse pass reads
=============================================================================#

function _differentiate_block_fwd!(r::_FwdRegion, source::Block)
    (; ctx, b, am, block) = r
    for inst in collect(instructions(source))
        idx = inst.ssa_idx
        stmt = _statement(inst)
        typ = _result_type(inst)
        if idx in ctx.analysis.dead_throw_ssas
            thrown = _throw_stmt!(b, block, am, stmt)
            am.val_map[SSAValue(idx)] = Operand(emit!(b, block, thrown, typ))
        elseif stmt isa IfOp
            _augment_control_flow!(r, idx, stmt, typ)
        elseif stmt isa ForOp
            _augment_control_flow!(r, idx, stmt, typ)
        elseif stmt isa WhileOp
            _augment_control_flow!(r, idx, stmt, typ)
        elseif stmt isa LoopOp
            _augment_control_flow!(r, idx, stmt, typ)
        else
            act = _orig_activity(Operand(SSAValue(idx)), ctx.analysis)
            s = _FwdStmt(ctx, b, am, source, block, idx, typ, act,
                _inbounds_flag(inst), r.record, r.extra_tbr)
            stmt isa PiNode ? _augment_pi!(s, stmt) : _augment_statement!(s, stmt)
        end
    end
    _augment_terminator!(r, terminator(source))
    return nothing
end

function _augment_terminator!(r::_FwdRegion, @nospecialize(term))
    (; ctx, b, am, block, outs) = r
    with_shadows!(vals, shadows) = _raws(_with_shadows!(b, block, am, vals, shadows))
    if term isa ReturnNode
        if isdefined(term, :val)
            _push_return_shadow!(ctx, b, block, am, Operand(term.val))
            block.terminator = ReturnNode(_raw(resolve_val(am, Operand(term.val))))
        else
            block.terminator = ReturnNode()
        end
    elseif term isa YieldOp
        block.terminator = YieldOp(with_shadows!(_operands(term.values), outs.yield))
    elseif term isa ContinueOp
        _record_end!(r, _TAG_CONTINUE)
        block.terminator = ContinueOp(with_shadows!(_operands(term.values), outs.cont))
    elseif term isa BreakOp
        _record_end!(r, _TAG_BREAK)
        vals = _operands(term.values[1:min(end, outs.n_brk)])
        block.terminator = BreakOp(with_shadows!(vals, outs.brk))
    elseif term isa ConditionOp
        cond = resolve_val(am, Operand(term.condition))
        block.terminator = ConditionOp(
            _raw(cond), with_shadows!(_operands(term.args), outs.yield))
    end
    return nothing
end

# How an iteration of a loop with exits ended
const _TAG_CONTINUE = UInt8(1)
const _TAG_BREAK = UInt8(2)
function _record_end!(r::_FwdRegion, tag::UInt8)
    r.tag_slot > 0 &&
        emit_push!(r.b, r.block, r.tag_slot, TypeRef(UInt8), Operand(tag))
    return nothing
end

#=
 What a statement leaves: its value, its shadow, and their record on the tape
=#

function _set_value!(s::_FwdStmt, x::SSAValue)
    (s.am.val_map[SSAValue(s.idx)] = Operand(x); nothing)
end
_set_shadow!(s::_FwdStmt, sh::Operand) = (s.am.shadows[SSAValue(s.idx)] = sh; nothing)

_needs_shadow_push(s::_FwdStmt) = s.record && _needs_shadow_push(s.ctx, s.idx, s.extra_tbr)
_needs_tbr_push(s::_FwdStmt) = s.record && _needs_tbr_push(s.ctx, s.idx, s.typ, s.extra_tbr)

# On the tape if the reverse pass reads it
function _record_value!(s::_FwdStmt)
    _needs_tbr_push(s) && !(s.idx in s.ctx.recomputed) || return nothing
    _is_known!(s.ctx, Operand(SSAValue(s.idx))) && return nothing
    slot, et = _ensure_tbr_slot!(s.ctx, s.b, s.idx, s.typ)
    emit_push!(s, slot, et, s.am.val_map[SSAValue(s.idx)])
    return nothing
end
function _record_shadow!(s::_FwdStmt, sh::Operand, T::TypeRef, kind::Symbol = :shadow_alias)
    s.record && !_is_known_shadow!(s.ctx, s.idx, T) || return nothing
    slot, _ = _ensure_shadow_tbr_slot!(s.ctx, s.b, s.idx, T; kind)
    emit_push!(s, slot, T, sh)
    return nothing
end
# The old content of memory that the statement overwrites, put back by the reverse pass
function _record_overwritten!(
        s::_FwdStmt, slots::Dict{Int,TypedIndex}, old::SSAValue, T::TypeRef)
    s.b.has_overwrites = true
    slot = add_slot!(s.b.tape_layout, T, :overwrite)
    slots[s.idx] = TypedIndex(slot, T.type)
    emit_push!(s, slot, T, Operand(old))
    return nothing
end
_is_overwrite(s::_FwdStmt) = s.idx in s.ctx.analysis.overwritten_stmts

#=
 Statements
=#

function _augment_pi!(s::_FwdStmt, stmt::PiNode)
    x = Operand(stmt.val)
    _set_value!(s, emit!(s, PiNode(_raw(resolve_val(s, x)), stmt.typ), s.typ))
    sh = _has_shadow(s.act) ? get_shadow(s, x) : Operand(nothing)
    if _raw(sh) !== nothing
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        _builder_val_type(s, sh).type <: T.type ||
            (sh = Operand(emit!(s, Expr(:call, Core.typeassert, _raw(sh), T.type), T)))
        _set_shadow!(s, sh)
        _needs_shadow_push(s) && _record_shadow!(s, sh, T)
    end
    _record_value!(s)
    return nothing
end

function _augment_statement!(s::_FwdStmt, @nospecialize(stmt::Statement))
    haskey(s.ctx.analysis.constant_overwrites, s.idx) &&
        _save_constants!(s.ctx, s.b, s.am, s.idx, stmt, s.block)
    call = _extract_call(stmt)
    if stmt isa Expr && stmt.head === :new
        _augment_new!(s, stmt)
    elseif call.fn.f === nothing &&
           !(stmt isa Expr && (stmt.head === :call || stmt.head === :invoke))
        _augment_copy!(s, stmt)
    elseif _with_function(_augment_call!, call.fn, _AUGMENTED, false, s, call)
        nothing
    elseif _is_shadow_view(s.ctx, call.fn, call.args)
        _augment_view!(s, call)
    else
        _augment_general!(s, call)
    end
    return nothing
end

# Literal, `QuoteNode`, `GlobalRef` or copy of another value
function _augment_copy!(s::_FwdStmt, @nospecialize(stmt::Statement))
    val = _remap_stmt_fwd(s.am, stmt)
    if val isa SSAValue || val isa Argument || val isa BlockArgument
        s.am.val_map[SSAValue(s.idx)] = Operand(val)
        sh = get_shadow(s, Operand(stmt))
        _raw(sh) !== nothing && _set_shadow!(s, sh)
        _raw(stmt) isa SSAValue && haskey(s.am.cf_shadows, _id(stmt)) &&
            (s.am.cf_shadows[s.idx] = s.am.cf_shadows[_id(stmt)])
    else
        _set_value!(s, emit!(s, val, s.typ))
        # A global that is not constant may have another value when the reverse pass runs
        _record_value!(s)
    end
    return nothing
end

function _augment_new!(s::_FwdStmt, stmt::Expr)
    fields = _operands(stmt.args[2:end])
    val = emit!(s, Expr(:new, _raws(_resolve_all(s, _operands(stmt.args)))...), s.typ)
    _set_value!(s, val)
    if _is_new_broadcasted(s.ctx.plain_broadcasts, s.idx, stmt, s.typ)
        # The shadows of the arguments, with a concrete type for the fused broadcast
        args = get_shadow(s, Operand(stmt.args[4]))
        if _raw(args) !== nothing
            A = _builder_val_type(s, args)
            T = TypeRef(A.type <: Tuple ? _BCShadow{A.type} : Any)
            sh = Operand(emit!(s, Expr(:call, _BCShadow, _raw(args)), T))
            _set_shadow!(s, sh)
            _needs_shadow_push(s) && _record_shadow!(s, sh, T)
        end
    elseif _has_shadow(s.act)
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        # The shadow holds those of the fields: they must stay the same objects
        parts = _shadows_of(s, fields)
        tup = emit!(
            s, Expr(:call, Core.tuple, _raws(parts)...), _builder_tuple_type(s, parts))
        sh = Operand(emit!(s,
            Expr(:call, GlobalRef(IRDiff, :shadow_of_new), val, tup, Val(s.act)), T))
        _set_shadow!(s, sh)
        kind = all(_is_nothing, parts) ? :shadow_alloc :
               ismutabletype(s.typ.type) ? :shadow_struct : :shadow_alias
        # The reverse of the statement takes there the cotangents of the numbers, even when only the caller uses the object
        holds_numbers = s.act == ACT_DUPLICATED &&
                        any(a -> _orig_activity(s, a) == ACT_ACTIVE, fields)
        (holds_numbers || _needs_shadow_push(s)) && _record_shadow!(s, sh, T, kind)
    end
    _record_value!(s)
    return nothing
end

#=
 Functions with a transformation of their own. A method returns `false` for the calls that it leaves to the general case.
=#

const _AUGMENTED = (Core.getfield, Core.setfield!, Base.getindex, Core.memoryrefget,
    Base.setindex!, Core.memoryrefset!, Core.tuple)

function _augment_call!(::typeof(Core.getfield), s::_FwdStmt, call::CallParts)::Bool
    args = call.args
    length(args) >= 2 || return false
    obj, fld = args[1], resolve_val(s, args[2])
    if _raw(obj) isa SSAValue && _raw(fld) isa Int &&
       haskey(s.ctx.index.regions[s.source].projections, _id(obj))
        _augment_region_output!(s, obj, _int(fld))
    else
        _augment_getfield!(s, obj, args[2], fld, _resolve_all(s, args[3:end]))
    end
    return true
end

# One of the results of an `if` or of a loop
function _augment_region_output!(s::_FwdStmt, op::Operand, k::Int)
    _set_value!(s, emit_getfield!(s, resolve_val(s, op), k, s.typ))
    shadows = get(s.am.cf_shadows, _id(op), nothing)
    if shadows !== nothing && haskey(shadows, k)
        sh = shadows[k]
        _set_shadow!(s, sh)
        _record_shadow!(s, sh, _builder_val_type(s, sh))
    end
    _needs_tbr_push(s) && !(s.typ.type === Int && _index_select!(s.ctx, s.idx, op, k)) &&
        _record_value!(s)
    return nothing
end

function _augment_getfield!(
        s::_FwdStmt, obj::Operand, orig_fld::Operand, fld::Operand, rest::Vector{Operand})
    function read(x::Operand, T::TypeRef)
        emit!(
            s, Expr(:call, Core.getfield, _raw(x), _raw(fld), _raws(rest)...), T)
    end
    val = read(resolve_val(s, obj), s.typ)
    _set_value!(s, val)
    obj_sh = get_shadow(s, obj)
    has_sh = _raw(obj_sh) !== nothing && _has_shadow(s.act)
    # The shadow of an array of tuples holds tuples of numbers, also where they carry no derivative
    reshape_sh = has_sh && s.typ.type <: Union{Tuple,NamedTuple} &&
                 _orig_activity(s, obj) == ACT_DUPLICATED
    # Read again from the argument by the reverse pass, instead of recorded
    again = s.record &&
            _is_remat_getfield(s.ctx, obj, orig_fld, _orig_type(s, obj), s.typ, reshape_sh)
    T = has_sh ? TypeRef(shadow_type_for_arg(s.typ, s.act)) : nothing
    if T !== nothing
        sh = read(obj_sh,
            reshape_sh ? _stored_field_type(_builder_val_type(s, obj_sh), orig_fld) : T)
        reshape_sh &&
            (sh = emit!(s, Expr(:call, GlobalRef(IRDiff, :_as_shadow), sh, Val(s.act)), T))
        _set_shadow!(s, Operand(sh))
        again || _record_shadow!(s, Operand(sh), T)
    elseif _has_shadow(s.act) && _orig_activity(s, obj) == ACT_CONST
        # Activity may have promoted this field (e.g. stored into an active container) even when `obj` is constant.
        _new_result_shadow!(s, val)
    end
    again && (s.ctx.remat_getfield[s.idx] = _RematGetfield(obj, orig_fld, s.typ, T))
    haskey(s.ctx.remat_getfield, s.idx) || _record_value!(s)
    return nothing
end

function _augment_call!(::typeof(Core.setfield!), s::_FwdStmt, call::CallParts)::Bool
    length(call.args) in (3, 4) || return false
    obj, fld, v = call.args
    _is_dynamic_field(fld) && (fld = resolve_val(s, fld))
    x, val = resolve_val(s, obj), resolve_val(s, v)
    S, V = _orig_type(s, obj), _orig_type(s, v)
    # The order of the store in an atomic field
    order = call.args[4:end]
    if _is_memory_field(S, V)
        isempty(order) || return false
        _augment_memory_field!(s, obj, x, fld, v, val)
    elseif isempty(order) && _is_open_field(S, fld) && _raw(get_shadow(s, obj)) !== nothing
        _augment_open_field!(s, x, get_shadow(s, obj), fld, val, _stored_field_type(S, fld))
    elseif _is_overwrite(s)
        F = _stored_field_type(S, fld)
        F.type === Any && (F = V)
        old = emit!(s,
            isempty(order) ? Expr(:call, Core.getfield, _raw(x), _raw(fld)) :
            Expr(:call, GlobalRef(IRDiff, :_read_field), _raw(x), _raw(fld)),
            F)
        _record_overwritten!(s, s.ctx.ow_slots, old, F)
    end
    _set_value!(
        s, emit!(s,
            Expr(:call, Core.setfield!, _raw(x), _raw(fld), _raw(val), _raws(order)...),
            s.typ))
    return true
end

# The field holds memory: its shadow is stored next to it
function _augment_memory_field!(
        s::_FwdStmt, obj::Operand, x::Operand, fld::Operand, v::Operand, val::Operand)
    V = _orig_type(s, v)
    dx, dv = get_shadow(s, obj), get_shadow(s, v)
    if _raw(dx) !== nothing
        s.b.has_overwrites = true
        dv = _shadow_to_store!(s, val, dv, V)
        s.act == ACT_CONST || _set_shadow!(s, dv)
        dv = _full_shadow!(s, val, dv, V)
    end
    F = _stored_field_type(_orig_type(s, obj), fld)
    T = TypeRef(Union{Nothing,Some{F.type}})
    function save!(slots, o)
        _record_overwritten!(s, slots,
            emit!(s,
                Expr(:call, GlobalRef(IRDiff, :_saved_field), _raw(o), _raw(fld), F.type),
                T),
            T)
    end
    _is_overwrite(s) && save!(s.ctx.ow_slots, x)
    if _raw(dx) !== nothing
        # The shadow is always restored: its cleanup must only reach the memory that it was created with
        save!(s.ctx.ow_shadow_slots, dx)
        emit!(s, Expr(:call, Core.setfield!, _raw(dx), _raw(fld), _raw(dv)), V)
    end
    return nothing
end
# The field may be undefined, or hold a value of another type: its shadow takes the type of the number stored
function _augment_open_field!(
        s::_FwdStmt, x::Operand, dx::Operand, fld::Operand, val::Operand, F::TypeRef)
    s.b.has_overwrites = true
    T = TypeRef(Union{Nothing,Some{F.type}})
    function read(o)
        emit!(
            s, Expr(:call, GlobalRef(IRDiff, :_saved_field), _raw(o), _raw(fld), F.type), T)
    end
    _is_overwrite(s) && _record_overwritten!(s, s.ctx.ow_slots, read(x), T)
    _record_overwritten!(s, s.ctx.ow_shadow_slots, read(dx), T)
    emit!(
        s, Expr(:call, GlobalRef(IRDiff, :_define_field!), _raw(dx), _raw(fld), _raw(val)),
        TypeRef(Nothing))
    return nothing
end
function _shadow_to_store!(s::_FwdStmt, val::Operand, dv::Operand, V::TypeRef)::Operand
    _raw(dv) === nothing || return dv
    return Operand(emit!(s, Expr(:call, make_shadow, _raw(val)),
        TypeRef(shadow_type_for_arg(V, ACT_DUPLICATED))))
end

function _augment_call!(::typeof(Base.getindex), s::_FwdStmt, call::CallParts)::Bool
    args = call.args
    _is_memory_element_access(s.ctx, call.fn, args, s.typ, s.act) &&
        return _augment_memory_element!(s, call)
    length(args) >= 2 && _is_primitive_getindex(s, args[1]) || return false
    val = emit!(s, _primal_call(s, call), s.typ, s.flag)
    _set_value!(s, val)
    if _has_shadow(s.act)
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        f = s.act == ACT_DUPLICATED ? make_shadow : extract_fshadow
        sh = Operand(emit!(s, Expr(:call, f, val), T))
        _set_shadow!(s, sh)
        _record_shadow!(s, sh, T, :shadow_alloc)
    end
    if s.record && _is_remat_getindex(s.ctx, call.fn, args, s.typ, s.act)
        s.ctx.remat_getindex[s.idx] = _RematGetindex(args[1], args[2:end], s.typ)
    else
        _record_value!(s)
    end
    return true
end
function _augment_call!(::typeof(Core.memoryrefget), s::_FwdStmt, call::CallParts)::Bool
    return _is_memory_element_access(s.ctx, call.fn, call.args, s.typ, s.act) &&
           _augment_memory_element!(s, call)
end
function _is_memory_array(s::_PassStmt, a::Operand)::Bool
    return _is_memory_array_type(TypeRef(widen_type(_orig_type(s, a).type)))
end
function _is_primitive_getindex(s::_PassStmt, a::Operand)::Bool
    return _is_memory_array(s, a) && _is_writable_array(_orig_type(s, a), s.ctx.world)
end
function _is_array(s::_PassStmt, a::Operand)::Bool
    return _is_array_type(TypeRef(widen_type(_orig_type(s, a).type)))
end

# The element is itself memory: its shadow is in the shadow of the array
function _augment_memory_element!(s::_FwdStmt, call::CallParts)::Bool
    fargs = _resolve_all(s, call.args)
    val = emit!(s, Expr(:call, call.fn.f, _raws(fargs)...), s.typ)
    _set_value!(s, val)
    parent = get_shadow(s, call.args[1])
    if _raw(parent) !== nothing
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        elem = emit!(
            s, Expr(:call, call.fn.f, _raw(parent), _raws(fargs[2:end])...), s.typ)
        # Reuse the stored array shadows without allocating fresh ones
        sh = s.act == ACT_DUPLICATED ? _partial_shadow!(s, Operand(elem), s.typ) :
             Operand(emit!(
            s, Expr(:call, GlobalRef(IRDiff, :_fshadow_part), elem, elem), T))
        _set_shadow!(s, sh)
        _needs_shadow_push(s) && _record_shadow!(s, sh, T)
    elseif _has_shadow(s.act) && _orig_activity(s, call.args[1]) == ACT_CONST
        _new_result_shadow!(s, val)
    end
    _record_value!(s)
    return true
end

function _stores_memory_element(s::_PassStmt, args::Vector{Operand})::Bool
    A, V = _orig_type(s, args[1]), _orig_type(s, args[2])
    _is_memory_element(A, V) && return true
    # Storing an inactive value (e.g. `nothing`) into an array of memory elements
    # (e.g. `Vector{Union{Nothing, Vector{Float64}}}`) must still save/restore both
    # primal and shadow elements via `_saved_element`, never raw `getindex` on `#undef`.
    return _inactive(V.type) && A.type isa DataType &&
           A.type <: Union{AbstractArray,Core.MemoryRef} &&
           !_has_nonscalar_index(s.ctx, args[3:end]) &&
           _is_memory_element(A, TypeRef(_eltype(A.type)))
end
function _augment_memory_store!(s::_FwdStmt, call::CallParts)::Bool
    args = call.args
    A, val = resolve_val(s, args[1]), resolve_val(s, args[2])
    idxs = _resolve_all(s, args[3:end])
    dA, dv = get_shadow(s, args[1]), get_shadow(s, args[2])
    AT, V = _orig_type(s, args[1]), _orig_type(s, args[2])
    if _raw(dA) !== nothing
        dv = _inactive(V.type) ? val :
             _full_shadow!(s, val, _shadow_to_store!(s, val, dv, V), V)
    end
    E = AT.type isa DataType && AT.type <: Union{AbstractArray,Core.MemoryRef} ?
        TypeRef(_eltype(AT.type)) : V
    T = TypeRef(Union{_Unassigned,E.type})
    function save!(slots, x)
        _record_overwritten!(s, slots,
            emit!(
                s, Expr(:call, GlobalRef(IRDiff, :_saved_element), _raw(x), _raws(idxs)...),
                T),
            T)
    end
    # Always restored: the cleanup of a shadow must only reach the elements that it was created with
    _raw(A) === nothing || save!(s.ctx.ow_slots, A)
    _raw(dA) === nothing || save!(s.ctx.ow_shadow_slots, dA)
    store!(x, y) = emit!(
        s, Expr(:call, call.fn.f, _raw(x), _raw(y), _raws(idxs)...), s.typ)
    _set_value!(s, store!(A, val))
    if _raw(dA) !== nothing
        sh = store!(dA, dv)
        s.act == ACT_CONST || _set_shadow!(s, Operand(sh))
    end
    return true
end

# Records the element that a store overwrites, read by `read`
function _record_old_element!(s::_FwdStmt, args::Vector{Operand}, ref::Operand,
        rest::Vector{Operand}, @nospecialize(read), flag::UInt32)
    _is_overwrite(s) || return nothing
    T = _overwritten_type(s.ctx, args)
    A = _orig_type(s, args[1])
    # The old element of a `Vector{Any}` may have another type than the new one
    if Base.isconcretetype(T.type) && A.type isa DataType &&
       A.type <: Union{AbstractArray,Core.GenericMemoryRef} &&
       !_has_nonscalar_index(s.ctx, args[3:end])
        E = TypeRef(_eltype(A.type))
        Base.isconcretetype(E.type) || (T = E)
    end
    f = _is_boxed_element(T) ? GlobalRef(IRDiff, :_saved_number) : read
    old = emit!(s, Expr(:call, f, _raw(ref), _raws(rest)...), T, flag)
    _record_overwritten!(s, s.ctx.ow_slots, old, T)
    return nothing
end

function _augment_call!(::typeof(Base.setindex!), s::_FwdStmt, call::CallParts)::Bool
    args = call.args
    length(args) >= 3 || return false
    _stores_memory_element(s, args) && return _augment_memory_store!(s, call)
    _is_array(s, args[1]) || return false
    s.ctx.config.overlay !== nothing && _raw(get_shadow(s, args[1])) === nothing &&
        _orig_activity(s, args[2]) != ACT_CONST && _throw_lost_in_kernel()
    A, val = resolve_val(s, args[1]), resolve_val(s, args[2])
    idxs = _resolve_all(s, args[3:end])
    _record_old_element!(s, args, A, idxs, GlobalRef(Base, :getindex), s.flag)
    _set_value!(s,
        emit!(s,
            Expr(:call, GlobalRef(Base, :setindex!), _raw(A), _raw(val), _raws(idxs)...),
            s.typ, s.flag))
    _has_nonscalar_index(s.ctx, args[3:end]) || _define_shadow_element!(s, args, val, idxs)
    _share_destination_shadow!(s, args[1])
    return true
end
# The call returns its destination
function _share_destination_shadow!(s::_FwdStmt, dest::Operand)
    sh = get_shadow(s, dest)
    _raw(sh) === nothing && return nothing
    _set_shadow!(s, sh)
    _needs_shadow_push(s) && _record_shadow!(s, sh, _builder_val_type(s, sh))
    return nothing
end

function _augment_call!(::typeof(Core.memoryrefset!), s::_FwdStmt, call::CallParts)::Bool
    args = call.args
    length(args) >= 2 || return false
    _stores_memory_element(s, args) && return _augment_memory_store!(s, call)
    ref, val = resolve_val(s, args[1]), resolve_val(s, args[2])
    rest = _resolve_all(s, args[3:end])
    _record_old_element!(s, args, ref, rest, Core.memoryrefget, UInt32(0))
    _set_value!(s,
        emit!(s,
            Expr(:call, Core.memoryrefset!, _raw(ref), _raw(val), _raws(rest)...), s.typ))
    _define_shadow_element!(s, args, val, rest)
    return true
end
# In an array of abstract type such as a `Vector{Any}`, the elements of the shadow are undefined at first: the
# number stored tells which zero they start from
function _define_shadow_element!(
        s::_FwdStmt, args::Vector{Operand}, val::Operand, rest::Vector{Operand})
    dA = get_shadow(s, args[1])
    A = _orig_type(s, args[1])
    A.type isa DataType && A.type <: Union{AbstractArray,Core.GenericMemoryRef} ||
        return nothing
    E = TypeRef(_eltype(A.type))
    (_raw(dA) === nothing || Base.isconcretetype(E.type) ||
     E.type <: Number || !_may_be_active(_orig_type(s, args[2]))) && return nothing
    emit!(s,
        Expr(:call, GlobalRef(IRDiff, :_define_element!),
            _raw(dA), _raw(val), _raws(rest)...),
        TypeRef(Nothing))
    return nothing
end

function _augment_call!(::typeof(Core.tuple), s::_FwdStmt, call::CallParts)::Bool
    args = call.args
    _set_value!(
        s, emit!(s, Expr(:call, Core.tuple, _raws(_resolve_all(s, args))...), s.typ))
    # The numbers of a broadcast accumulate their cotangent in a reference
    of_broadcast = s.idx in s.ctx.bc_arg_tuples
    scalars = of_broadcast && any(a -> _is_active_scalar(s.ctx, a), args)
    if scalars || any(a -> _raw(get_shadow(s, a)) !== nothing, args) ||
       !of_broadcast && _has_shadow(s.act)
        parts, types = Operand[], TypeList()
        for a in args
            sh, T = _tuple_part_shadow!(s, a, of_broadcast, scalars)
            push!(parts, sh)
            push!(types, T.type)
        end
        T = TypeRef(Tuple{_raw_types(types)...})
        sh = Operand(emit!(s, Expr(:call, Core.tuple, _raws(parts)...), T))
        _set_shadow!(s, sh)
        (scalars || _needs_shadow_push(s)) && _record_shadow!(s, sh, T)
    end
    _record_value!(s)
    return true
end
function _tuple_part_shadow!(
        s::_FwdStmt, a::Operand, of_broadcast::Bool, scalars::Bool)::Tuple{Operand,TypeRef}
    sh = get_shadow(s, a)
    _raw(sh) === nothing || return sh, _builder_val_type(s, sh)
    A = _orig_type(s, a)
    if scalars && _is_active_scalar(s.ctx, a)
        T = TypeRef(Base.RefValue{cotangent_type(A.type)})
        new = Expr(:call, GlobalRef(IRDiff, :_scalar_accumulator), _raw(resolve_val(s, a)))
        return Operand(emit!(s, new, T)), T
    end
    # An array without derivative next to one that has some: the type of the tuple asks for a shadow
    act = of_broadcast ? ACT_CONST : _activity(A.type)
    T = TypeRef(shadow_type_for_arg(A, act))
    T.type === Nothing && return Operand(nothing), T
    f = act == ACT_MIXED ? extract_fshadow : make_shadow
    return Operand(emit!(s, Expr(:call, f, _raw(resolve_val(s, a))), T)), T
end

# A view of an array: its shadow is the same view of the shadow
function _augment_view!(s::_FwdStmt, call::CallParts)
    fargs = _resolve_all(s, call.args)
    f, rest = call.callee, fargs[2:end]
    val = emit!(s, Expr(:call, _raw(f), _raws(fargs)...), s.typ)
    _set_value!(s, val)
    parent = get_shadow(s, call.args[1])
    if !_is_nothing(parent)
        T = TypeRef(_duplicated_shadow_type(s.typ))
        view_call = if call.fn.f === Core.memoryrefnew ||
                       call.fn.f === Base.memoryref || call.fn.f === memory_slice
            Expr(:call, _raw(f), _raw(parent), _raws(rest)...)
        elseif call.fn.f === Base.view
            Expr(:call, _view_shadow, _raw(parent), val, _raws(rest)...)
        else
            Expr(:call, make_shadow_for_view, _raw(parent), val)
        end
        sh = Operand(emit!(s, view_call, T))
        _set_shadow!(s, sh)
        _record_shadow!(s, sh, T)
    end
    _record_value!(s)
    return nothing
end

#=
 Every other call: by a rule, by the plan of the function called, or as it is
=#

function _primal_call(s::_FwdStmt, call::CallParts)::Expr
    f, args = resolve_val(s, call.callee), _resolve_all(s, call.args)
    return call.is_invoke ? Expr(:invoke, call.mi, _raw(f), _raws(args)...) :
           Expr(:call, _raw(f), _raws(args)...)
end

function _augment_general!(s::_FwdStmt, call::CallParts)
    ctx, fn, args = s.ctx, call.fn, call.args
    types = _call_types(s, args)
    mutates = s.idx in ctx.analysis.mutating_calls
    # A loop has no result, whatever the type that Julia finds for `threading_run`
    fn.f === _run_loop || _check_result_type(ctx, fn, args, s.typ, s.act)
    # `K .= K .* 0.5` on constants runs as it is: `_save_constants!` records what the reverse of other statements reads
    only_constants = fn.f === Base.Broadcast.materialize! && !_is_overwrite(s) &&
                     all(a -> _orig_activity(s, a) == ACT_CONST, args)
    is_const = s.act == ACT_CONST && !mutates && !_is_mutating_builtin(fn) &&
               fn.f !== _push! && fn.f !== _pop! && !_is_dict_write(fn) &&
               !(fn.f === _run_opaque && length(args) >= 2 &&
                 any(a -> _orig_activity(s, a) != ACT_CONST, @view args[2:end])) &&
               (only_constants || !has_gpu_rule(fn, types))
    fn.f === Threads.threading_run && _throw_unknown_loop(types)
    if fn.f === _run_loop && (mutates || s.act != ACT_CONST)
        _augment_threads!(s, call)
        return nothing
    end
    kind = is_const ? :const : _safe_resolve_call_rule(fn, types, ctx.config)
    _note_call!(fn, types, kind)

    recorded = false
    if kind === :enzyme
        _augment_enzyme!(s, call)
    elseif kind === :chainrule
        _augment_chainrule!(s, call, types)
    elseif kind === :rule
        _augment_rule!(s, call, types)
    elseif kind === :recurse && fn.f !== nothing &&
           !(fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction) &&
           (s.act != ACT_CONST || mutates) && !_is_alloc_fn(fn)
        _augment_child!(s, call, types)
    else
        recorded = _augment_primal!(s, call, types, kind)
    end
    recorded ||
        s.record && _record_remat_op!(
            ctx, s.idx, fn, args, s.typ, ctx.index.regions[s.source].depth) ||
        _record_value!(s)
    # The code writes in the result of an `rrule`: the rule would not see it if this result is a view of an
    # argument, nor would IRDiff, which takes it for new memory
    if s.typ.type <: AbstractArray && _ssa_key(s.idx) in ctx.analysis.written_roots &&
       (kind === :chainrule || kind === :const) &&
       _safe_resolve_call_rule(fn, types, ctx.config) === :chainrule
        # Nothing else uses the arguments that the function modifies (`_without_unsafe_rules`)
        modified = _modified_by_rule(fn, types, ctx.config, ctx.world)
        kept = Operand[args[k] for k in eachindex(args) if !(k in modified)]
        emit!(s,
            Expr(:call, _check_rule_alias, _raw(s.am.val_map[SSAValue(s.idx)]),
                _raw(resolve_val(s, call.callee)), _raws(_resolve_all(s, kept))...),
            TypeRef(Nothing))
    end
    return nothing
end

# What the rule gives to its reverse
function _record_rule_tape!(s::_FwdStmt, result::SSAValue, k::Int, T::TypeRef, kind::Symbol)
    if T.type === Nothing
        s.ctx.rule_tape_slots[s.idx] = TypedIndex(0, Nothing)
        return nothing
    end
    tape = emit_getfield!(s, Operand(result), k, T)
    slot = add_slot!(s.b.tape_layout, T, kind)
    s.ctx.rule_tape_slots[s.idx] = TypedIndex(slot, T.type)
    emit_push!(s, slot, T, Operand(tape))
    return nothing
end

_exact_annotation(@nospecialize(A), T::TypeRef)::TypeRef = TypeRef(A{T.type})
function _augment_enzyme!(s::_FwdStmt, call::CallParts)
    ctx, fn, args = s.ctx, call.fn, call.args
    _is_overwrite(s) && _save_rule_arrays!(ctx, s.b, s.block, s.am, s.idx, args)
    rule_args, types = Operand[], TypeList()
    for a in args
        x = _annotated_argument!(_exact_annotation, s, a)
        push!(rule_args, x.value)
        push!(types, x.type.type)
    end
    R = TypeRef(_return_annotation(ctx, s.act, fn, args, s.typ))
    er_cfg = _rule_config(length(args), R)
    F = TypeRef(EnzymeCore.Const{Core.Typeof(fn.f)})
    f = emit!(s, Expr(:call, EnzymeCore.Const, _raw(resolve_val(s, call.callee))), F)
    tt = TypeRef(Tuple{typeof(er_cfg),Type{R.type},F.type,_raw_types(types)...})
    inferred = TypeRef(infer_return_type(
        FuncRef(enzyme_augmented_primal), tt.type, ctx.world))
    res = emit!(s,
        Expr(:call, enzyme_augmented_primal, er_cfg, R.type, f, _raws(rule_args)...),
        inferred.type isa DataType && isconcretetype(inferred.type) ? inferred :
        TypeRef(Any))
    _set_value!(s, emit_getfield!(s, Operand(res), 1, s.typ))
    _record_rule_tape!(
        s, res, 3, TypeRef(_tuple_element_type(inferred, 3)), :single_use_tape)
    if s.act == ACT_DUPLICATED
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        given = emit_getfield!(
            s, Operand(res), 2, T.type === s.typ.type ? T : TypeRef(Any))
        sh = _partial_shadow!(s, Operand(given), s.typ)
        _set_shadow!(s, sh)
        _record_shadow!(s, sh, T)
    end
    return nothing
end

function _augment_chainrule!(s::_FwdStmt, call::CallParts, types::TypeRef)
    ctx, fn = s.ctx, call.fn
    # An `rrule` whose result has another type than that of the call, as that of NNlib for `broadcasted(relu, x)`
    # which gives an array and not a `Broadcasted`: it cannot replace the call
    _check_rrule_type(ctx, fn, types, s.typ)
    _warn_chainrule(ctx.config, fn, types)
    # The code before the call may need, in reverse, what the function overwrites
    _is_overwrite(s) && _save_rule_arrays!(ctx, s.b, s.block, s.am, s.idx, call.args)
    tt = TypeRef(Tuple{IRDiffRuleConfig,Core.Typeof(fn.f),_params(types.type)...})
    inferred = TypeRef(infer_return_type(FuncRef(chainrule_fwd), tt.type, ctx.world))
    R, P = TypeRef(_tuple_element_type(inferred, 1)),
    TypeRef(_tuple_element_type(inferred, 2))
    Y = s.typ.type === Any && R.type !== Any ? R : s.typ
    res = emit!(s,
        Expr(:call, chainrule_fwd, IRDiffRuleConfig(ctx.config),
            _raw(resolve_val(s, call.callee)), _raws(_resolve_all(s, call.args))...),
        TypeRef(Tuple{Y.type,P.type}))
    val = emit_getfield!(s, Operand(res), 1, Y)
    _set_value!(s, val)
    pullback = emit_getfield!(s, Operand(res), 2, P)
    slot = add_slot!(s.b.tape_layout, P, :rule_tape)
    ctx.rule_tape_slots[s.idx] = TypedIndex(slot, P.type)
    emit_push!(s, slot, P, Operand(pullback))
    if s.act == ACT_DUPLICATED
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        sh = Operand(emit!(s, Expr(:call, make_shadow, val), T))
        _set_shadow!(s, sh)
        _record_shadow!(s, sh, T, :shadow_alloc)
    end
    return nothing
end

# By a rule of IRDiff (`rules/rule_system.jl`)
function _augment_rule!(s::_FwdStmt, call::CallParts, types::TypeRef)
    ctx, fn = s.ctx, call.fn
    config = _rule_config(s, call)
    isempty(_declared_writes(
        fn, types, _similar_call(fn, types), ctx.config, ctx.world).mutated) ||
        (s.b.has_overwrites = true)
    _has_augmented_rule(fn, types) && return _augment_by_rule!(s, call, config)
    f, args = resolve_val(s, call.callee), _resolve_all(s, call.args)
    Y = s.typ
    if fn.f === Base.Broadcast.materialize && _needs_tbr_push(s) &&
       _reduced_broadcast(s.source, s.idx, types, s.typ)
        slot, et = _ensure_tbr_slot!(ctx, s.b, s.idx, s.typ)
        stack = emit_get_stack!(s, slot, et)
        T = TypeRef(Nothing)
        rule_call = Expr(:call, _buffered_broadcast, stack, _raw(args[1]))
    else
        inferred = TypeRef(infer_return_type(FuncRef(_call_and_keep),
            Tuple{_constant_type(config).type,Core.Typeof(fn.f),_params(types.type)...}, ctx.world))
        R = TypeRef(_tuple_element_type(inferred, 1))
        s.typ.type === Any && R.type !== Any && (Y = R)
        T = TypeRef(_tuple_element_type(inferred, 2))
        rule_call = Expr(:call, _call_and_keep, _raw(config), _raw(f), _raws(args)...)
    end
    res = emit!(s, rule_call, TypeRef(Tuple{Y.type,T.type}))
    val = emit_getfield!(s, Operand(res), 1, Y)
    _set_value!(s, val)
    _record_rule_tape!(s, res, 2, T, :rule_tape)
    _has_shadow(s.act) && _new_result_shadow!(s, val)
    return nothing
end
# The rule makes the call, and the shadow of its result. What it records serves one reverse pass: it may undo a write
function _augment_by_rule!(s::_FwdStmt, call::CallParts, config::Operand)
    fn = call.fn
    xs, dxs, _ = _rule_arguments!(s, call.args)
    tt = TypeRef(Tuple{_constant_type(config).type,Core.Typeof(fn.f),
        _builder_val_type(s, xs).type,_builder_val_type(s, dxs).type})
    inferred = _rule_return_type(FuncRef(augmented_rule), tt, s.ctx.config, s.ctx.world)
    R, D, K = TypeRef(_tuple_element_type(inferred, 1)),
    TypeRef(_tuple_element_type(inferred, 2)),
    TypeRef(_tuple_element_type(inferred, 3))
    Y = s.typ.type === Any && R.type !== Any ? R : s.typ
    res = emit!(s,
        Expr(:call, augmented_rule, _raw(config),
            _raw(resolve_val(s, call.callee)), _raw(xs),
            _raw(dxs)),
        TypeRef(Tuple{Y.type,D.type,K.type}))
    _set_value!(s, emit_getfield!(s, Operand(res), 1, Y))
    _record_rule_tape!(s, res, 3, K, :single_use_tape)
    # The result may be an argument, which the program modifies: its shadow is needed even if nothing reads the result
    if D.type !== Nothing && s.act != ACT_CONST && s.act != ACT_ACTIVE
        T = TypeRef(shadow_type_for_arg(s.typ, s.act))
        # The type of the result is known better than that of the rule, which receives the types of its arguments as values
        (T.type === s.typ.type || s.act == ACT_MIXED) && D.type === Any && (D = T)
        sh = Operand(emit_getfield!(s, Operand(res), 2, D))
        s.act == ACT_MIXED || (sh = _partial_shadow!(s, sh, s.typ))
        _set_shadow!(s, sh)
        _record_shadow!(s, sh, T)
    end
    return nothing
end
function _new_result_shadow!(s::_FwdStmt, val::SSAValue)
    T = TypeRef(shadow_type_for_arg(s.typ, s.act))
    _set_shadow!(s,
        Operand(_emit_alloc_shadow!(
            s.ctx, s.b, s.block, s.idx, val, s.typ, T, s.act, s.record)))
    return nothing
end

# By the plan of the function called, whose tape is recorded in this one
function _augment_child!(s::_FwdStmt, call::CallParts, types::TypeRef)
    ctx, fn = s.ctx, call.fn
    callees = _called_values(fn, call.callee, call.args)
    if _calls_number_method(call, types, TypeRef(ctx.config.numbers.type), ctx.world)
        throw(ArgumentError("IRDiff reverse mode has no rule for `$(fn.f)` with arguments \
            $(types.type). Define a `ChainRulesCore.rrule` for it."))
    end
    callee_types = _call_types(s, callees)
    # The plan is that of the method found by dispatch
    if call.is_invoke && _invokes_other_method(call.mi, callee_types, ctx.world)
        throw(ArgumentError("IRDiff reverse mode cannot differentiate `invoke` of `$(call.mi)`: another method of \
            `$(fn.f)` is more specific. Define a `ChainRulesCore.rrule` for the function that contains it."))
    end
    plan = get_or_compile_plan_by_type(callee_types.type,
        Tuple(_orig_activity(s, a) for a in callees),
        _child_config(ctx.config, s.idx in ctx.analysis.aliased_calls,
            s.idx in ctx.analysis.restore_calls); world = ctx.world)
    _put!(ctx.sub_plan_cache, s.idx, plan)
    T = plan.tape_type
    slot = add_slot!(s.b.tape_layout, T, :sub_tape)
    ctx.rule_tape_slots[s.idx] = TypedIndex(slot, T.type)
    stack = emit_get_stack!(s, slot, T)
    tape = emit!(s, Expr(:call, _acquire_subtape!, stack, plan.tape_layout), T)
    val = emit!(s,
        _child_call(
            fn.f, fn.f === _with_precision ? _raw(resolve_val(s, call.args[1])) : 0,
            _closure(plan.fwds_mc), tape,
            _raws(_resolve_all(s, callees))..., _raws(_shadows_of(s, callees))...),
        s.typ)
    _set_value!(s, val)
    _has_shadow(s.act) && _child_result_shadow!(s, plan.tape_layout, tape, val)
    plan.has_overwrites && (s.b.has_overwrites = true)
    return nothing
end
function _child_result_shadow!(
        s::_FwdStmt, layout::TapeLayout, tape::SSAValue, val::SSAValue)
    T = TypeRef(shadow_type_for_arg(s.typ, s.act))
    slot = _return_shadow_slot(layout)
    shadow_call = if slot === nothing
        Expr(:call, s.act == ACT_DUPLICATED ? make_shadow : extract_fshadow, val)
    else
        Expr(:call, GlobalRef(IRDiff, :_return_shadow), tape, Val(slot))
    end
    sh = Operand(emit!(s, shadow_call, T))
    _set_shadow!(s, sh)
    _record_shadow!(s, sh, T, slot === nothing ? :shadow_alloc : :shadow_alias)
    return nothing
end

#=
 Calls that run as they are: primitives, allocations, calls without derivative
=#

const _MUTATING_PRIMITIVES = (LinearAlgebra.mul!, Base.copyto!, Base.fill!,
    LinearAlgebra.axpy!, LinearAlgebra.axpby!, LinearAlgebra.lmul!, LinearAlgebra.rmul!)

# Position of the array that a primitive modifies, among `n` arguments
_destination(::Function, n::Int) = 1
_destination(::typeof(LinearAlgebra.axpy!), n::Int) = n == 3 ? 3 : 1
_destination(::typeof(LinearAlgebra.axpby!), n::Int) = n == 4 ? 4 : 1
_destination(::typeof(LinearAlgebra.lmul!), n::Int) = n == 2 ? 2 : 1

# Position of the number that multiplies the old content of this array, 0 without one. When this number is active, its
# derivative reads the old content.
_destination_factor(::Function, n::Int) = 0
_destination_factor(::typeof(LinearAlgebra.mul!), n::Int) = n == 5 ? 5 : 0
_destination_factor(::typeof(LinearAlgebra.axpby!), n::Int) = n == 4 ? 3 : 0
_destination_factor(::typeof(LinearAlgebra.lmul!), n::Int) = n == 2 ? 1 : 0
_destination_factor(::typeof(LinearAlgebra.rmul!), n::Int) = n == 2 ? 2 : 0

# Whether the value is already recorded
function _augment_primal!(s::_FwdStmt, call::CallParts, types::TypeRef, kind::Symbol)::Bool
    ctx, fn, args = s.ctx, call.fn, call.args
    n = length(args)
    fargs = _resolve_all(s, args)
    dest = _with_function(_destination, fn, _MUTATING_PRIMITIVES, 0, n)
    dest <= n || (dest = 0)
    factor = _with_function(_destination_factor, fn, _MUTATING_PRIMITIVES, 0, n)
    if dest > 0 && (_is_overwrite(s) ||
        factor > 0 && _orig_activity(s, args[factor]) == ACT_ACTIVE)
        _save_destination!(s, call, fargs, dest)
    end
    if fn.f === Base.copyto! && n == 2
        # The source may be shorter than the destination
        n_copied = emit!(
            s, Expr(:call, GlobalRef(Base, :length), _raw(fargs[2])), TypeRef(Int))
        slot = add_slot!(s.b.tape_layout, TypeRef(Int), :counter)
        ctx.copy_slots[s.idx] = slot
        emit_push!(s, slot, TypeRef(Int), Operand(n_copied))
    end
    # The tape owns the array until reverse consumes it. Acquisition already
    # pushes the entry, including each tangent when differentiated in batch.
    buffered = fn.f === similar && types.type === Tuple{s.typ.type} &&
               s.typ.type <: _NormArray && _needs_tbr_push(s) &&
               _local_result_buffer(s.source, s.idx)
    primal = if buffered
        slot, et = _ensure_tbr_slot!(ctx, s.b, s.idx, s.typ)
        Expr(:call, _acquire_shadow!, emit_get_stack!(s, slot, et), _raw(fargs[1]))
    else
        _primal_call(s, call)
    end
    # A sum of numbers never fails: a gradient that does not need its value can skip it
    total = fn.f === Base.sum && _is_float_sum(types)
    val = emit!(s, primal, s.typ, total ? _IR_FLAGS_DISCARDABLE : UInt32(0))
    _set_value!(s, val)
    if dest > 0
        _share_destination_shadow!(s, args[dest])
    elseif (_is_alloc_fn(fn) || kind === :primitive || kind === :inactive) &&
           _has_shadow(s.act)
        _new_result_shadow!(s, val)
    end
    return buffered
end

# Records the array that a primitive is about to modify, or the part of it that it modifies
function _save_destination!(
        s::_FwdStmt, call::CallParts, fargs::Vector{Operand}, dest::Int)
    A = TypeRef(widen_type(_orig_type(s, call.args[dest]).type))
    if call.fn.f === Base.copyto! && length(fargs) == 5
        T = TypeRef(widen_type(infer_return_type(
            FuncRef(_save_copyto5), Tuple{A.type,Int,Int}, s.ctx.world)))
        copy_call = Expr(
            :call, _save_copyto5, _raw(fargs[1]), _raw(fargs[2]), _raw(fargs[5]))
    else
        T = TypeRef(widen_type(infer_return_type(
            FuncRef(Base.copy), Tuple{A.type}, s.ctx.world)))
        copy_call = Expr(:call, Base.copy, _raw(fargs[dest]))
    end
    (T.type === Any || T.type === Union{}) && (T = A)
    _record_overwritten!(s, s.ctx.ow_slots, emit!(s, copy_call, T), T)
    return nothing
end
