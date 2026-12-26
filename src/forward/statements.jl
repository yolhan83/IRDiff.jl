#=============================================================================
 Statements
=============================================================================#

function _remap_expr(e::FwdEnv, ex::Expr)
    Expr(ex.head, Any[_raw(_val(e, a)) for a in _operands(ex.args)]...)
end

function _forward_stmt!(
        b::FwdBuilder, e::FwdEnv, idx::Int, @nospecialize(stmt::Statement), typ::TypeRef,
        block::Block, loop::Union{Nothing,LoopTerms})
    # `_forward_foreigncall!` handles the foreign calls whose arguments have tangents
    if haskey(b.lost, idx)
        call = stmt::Expr
        (call.head !== :foreigncall ||
         all(a -> _is_nothing(_tangent(e, a)), _operands(call.args))) &&
            _emit_unsupported!(b, block, b.lost[idx])
    end
    ssa = SSAValue(idx)
    if stmt isa ControlFlowOp
        _forward_control_flow!(b, e, idx, stmt, typ, block, loop)
    elseif stmt isa PiNode
        _forward_pi!(b, e, idx, stmt, typ, block)
    elseif stmt isa Expr
        _forward_expr!(b, e, idx, stmt, typ, block)
    elseif stmt isa Operand && _is_ref(stmt)
        e.vals[ssa] = _val(e, stmt)
        _set_tangent!(b, e, Operand(ssa), _tangent(e, stmt))
        isdef = _is_defined(e, stmt)
        isdef === true || (e.defined[ssa] = isdef)
    else
        e.vals[ssa] = Operand(_emit!(b, block, stmt, typ))
        stmt isa Operand && _is_undef(stmt) && (e.defined[ssa] = false)
    end
    return nothing
end

function _forward_control_flow!(b::FwdBuilder, e::FwdEnv, idx::Int, op::ControlFlowOp,
        typ::TypeRef, block::Block, loop::Union{Nothing,LoopTerms})
    if op isa IfOp
        _forward_if!(b, e, idx, op, typ, block, loop)
    elseif op isa ForOp
        _forward_for!(b, e, idx, op, typ, block)
    elseif op isa WhileOp
        _forward_while!(b, e, idx, op, typ, block)
    elseif op isa LoopOp
        _forward_loop!(b, e, idx, op, typ, block)
    else
        throw(ArgumentError("IRDiff forward mode does not support `try`/`catch`"))
    end
    return nothing
end

# Reinference strips PiNodes. Preserve the scalar type selected from a
# mixed tuple, without asserting a type on possibly undefined values.
function _forward_pi!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::PiNode, typ::TypeRef, block::Block)
    ssa, x = SSAValue(idx), Operand(stmt.val)
    isdef, val = _is_defined(e, x), _val(e, x)
    refined = isdef === true && typ.type <: Number ?
              Expr(:call, Core.typeassert, _raw(val), typ.type) :
              PiNode(_raw(val), stmt.typ)
    e.vals[ssa] = Operand(_emit!(b, block, refined, typ))
    isdef === true || (e.defined[ssa] = isdef)
    d = _tangent(e, x)
    ct = TypeRef(forward_tangent_type(typ.type, b.config.width))
    (_is_nothing(d) || ct.type === Nothing) && return nothing
    # The tangent must be narrowed along with the value
    dt = _emitted_type(b, d)
    Base.isconcretetype(dt.type) || dt.type === ct.type ||
        (d = _emit_materialized!(b, block, e, Operand(ssa), typ, d))
    _set_tangent!(b, e, Operand(ssa), d)
    return nothing
end

function _forward_expr!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    ssa = SSAValue(idx)
    if stmt.head === :call || stmt.head === :invoke
        _forward_call!(b, e, idx, stmt, typ, block)
    elseif stmt.head === :new || stmt.head === :splatnew
        _forward_new!(b, e, idx, stmt, typ, block)
    elseif stmt.head === :new_opaque_closure
        for a in _operands(stmt.args[6:end])
            _is_nothing(_tangent(e, a)) || _emit_unsupported!(b, block,
                "an `OpaqueClosure` created inside the function that captures an active value")
        end
        e.vals[ssa] = Operand(_emit!(b, block, _remap_expr(e, stmt), typ))
    elseif stmt.head === :foreigncall
        _forward_foreigncall!(b, e, idx, stmt, typ, block)
    elseif stmt.head === :gc_preserve_begin
        # Tangents may be accessed through pointers too
        shadows = filter!(d -> !_is_nothing(d),
            Operand[_tangent(e, a) for a in _operands(stmt.args)])
        args = Operand[_val(e, a) for a in _operands(stmt.args)]
        e.vals[ssa] = Operand(_emit!(
            b, block, Expr(stmt.head, _raws(args)..., _raws(shadows)...), typ))
    elseif _assigned_global(stmt) !== nothing &&
           !_is_nothing(_tangent(e, Operand(stmt.args[2])))
        # The global has no tangent, and the program may read it afterwards
        _emit_unsupported!(b, block,
            "the assignment to a global variable of a value that depends on the differentiated arguments")
        e.vals[ssa] = _val(e, Operand(stmt.args[2]))
    else
        e.vals[ssa] = Operand(_emit!(b, block, _remap_expr(e, stmt), typ))
    end
    return nothing
end

@inline function _splatnew_tangent_batch(w::Val{B}, y::T, d::TangentBatch{B}) where {B,T}
    return TangentBatch(ntuple(i -> to_tangent(y, new_tangent(y, d[i])), w))
end
@inline function _splatnew_tangent_batch(w::Val{B}, y::T, d::Tuple) where {B,T}
    return new_tangent_batch(w, y, d)
end

function _forward_new!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    result = Operand(SSAValue(idx))
    y = Operand(_emit!(b, block, _remap_expr(e, stmt), typ))
    e.vals[SSAValue(idx)] = y
    idx in b.index.dead && return nothing
    forward_tangent_type(typ.type) === Nothing && return nothing
    fields = _operands(stmt.args[2:end])
    ds = Operand[_tangent(e, a) for a in fields]
    if all(_is_nothing, ds)
        typ.type isa DataType && !ismutabletype(typ.type) ||
            _zero_result!(b, e, block, idx, y)
        return nothing
    end
    if stmt.head === :splatnew
        d = _emit_materialized!(b, block, e, fields[1], _orig_type(b, fields[1]), ds[1])
        f = _splatnew_tangent_batch
    else
        d = Operand(_emit!(b, block, Expr(:call, Core.tuple, _raws(ds)...),
            TypeRef(_tuple_type(_map_types(d -> _emitted_type(b, d).type, ds)))))
        f = new_tangent_batch
    end
    dy = _is_batched(b) ? _emit_helper!(b, block, f, Operand[_width_val(b), y, d]) :
         _emit_helper!(b, block, new_tangent, Operand[y, d])
    _set_tangent!(b, e, result, Operand(dy))
    return nothing
end

# They only read and return an integer, which has no derivative: `objectid` in `Base.mightalias`, or `memcmp`, a
# comparison, whose result is constant between two jumps
const _INTEGER_FOREIGN_CALLS = (:jl_object_id, :jl_type_hash, :memcmp)

const _MEMORY_COPY_CALLS = (
    :memmove, :memcpy, :jl_genericmemory_copyto, :jl_genericmemory_copy_slice,
    :jl_genericmemory_copy)

# `:name`, `(:name, library)` or the same as an `Expr`, quoted or not
function _symbol_name(@nospecialize(t))::Symbol
    t isa Symbol && return t
    t isa String && return Symbol(t)
    t isa QuoteNode && return _symbol_name(t.value)
    t isa Tuple && !isempty(t) && return _symbol_name(getfield(t, 1))
    t isa Expr && t.head === :tuple && !isempty(t.args) && return _symbol_name(t.args[1])
    return :unknown
end
function _foreigncall_name(stmt::Expr)
    return _symbol_name(stmt.args[1])
end

function _emit_batch_lane!(
        b::FwdBuilder, block::Block, d::Operand, T::TypeRef, j::Int)::Operand
    dt = _emitted_type(b, d)
    if dt.type isa DataType && dt.type <: TangentBatch && Base.isconcretetype(dt.type)
        vals = _emit!(b, block, Expr(:call, Core.getfield, _raw(d), QuoteNode(:vals)),
            TypeRef(fieldtype(dt.type, :vals)))
        return Operand(_emit!(b, block, Expr(:call, Core.getfield, vals, j),
            TypeRef(_params(dt.type)[2])))
    end
    return Operand(_emit!(b, block, Expr(:call, Base.getindex, _raw(d), j), T))
end

function _emit_foreigncall_batch!(
        b::FwdBuilder, e::FwdEnv, ssa::SSAValue, stmt::Expr, typ::TypeRef, block::Block)
    B = b.config.width
    orig_args = _operands(stmt.args)
    lane_results = Operand[]
    for j in 1:B
        lane_args = Operand[]
        for a in orig_args
            d = _tangent(e, a)
            if _raw(d) === nothing
                push!(lane_args, _val(e, a))
            else
                push!(lane_args, _emit_batch_lane!(b, block, d, _orig_type(b, a), j))
            end
        end
        push!(lane_results,
            Operand(_emit!(b, block, Expr(stmt.head, _raws(lane_args)...), typ)))
    end
    if forward_tangent_type(typ.type, B) !== Nothing
        ct = TypeRef(forward_tangent_type(typ.type, B))
        tup_t = TypeRef(_tuple_type(_map_types(_ -> typ.type, 1:B)))
        tup = _emit!(b, block, Expr(:call, Core.tuple, _raws(lane_results)...), tup_t)
        tb = _emit!(b, block, Expr(:call, TangentBatch, tup), ct)
        _mark_materialized!(b, tb)
        _set_tangent!(b, e, Operand(ssa), Operand(tb))
    end
    return nothing
end

function _forward_foreigncall!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    name = _foreigncall_name(stmt)
    is_dead = idx in b.index.dead
    is_active = any(a -> !_is_nothing(_tangent(e, a)), _operands(stmt.args))
    if is_active && !is_dead && !(name in _MEMORY_COPY_CALLS) &&
       !(name in _INTEGER_FOREIGN_CALLS)
        haskey(b.lost, idx) && _check_foreigncall(e, stmt, typ)
        _emit_unsupported!(b, block, "the foreign call `$name`")
    end
    y = Operand(_emit!(b, block, _remap_expr(e, stmt), typ))
    e.vals[SSAValue(idx)] = y
    is_dead && return nothing
    if !is_active
        forward_tangent_type(typ.type) !== Nothing && !isbitstype(typ.type) &&
            _zero_result!(b, e, block, idx, y)
    elseif name in _MEMORY_COPY_CALLS
        _forward_memory_copy!(b, e, idx, stmt, typ, block)
    end
    return nothing
end
# `_lost_derivatives` found that the result depends on the differentiated arguments: an error at compile
# time, even if the call is on a branch that this input does not take, where the derivative would
# otherwise depend on the input. The exceptions are the exact intrinsics that
# `_active_foreigncall_decision` knows; `:lazy` keeps the error at run time that the caller emits.
function _check_foreigncall(e::FwdEnv, stmt::Expr, typ::TypeRef)
    flags = Bool[!_is_nothing(_tangent(e, a)) for a in _operands(stmt.args[6:end])]
    # The field `argtypes` of a foreign call may be any value of the IR: it is checked here, so that only
    # concrete types reach the handler (test/static.jl). An unknown signature gives `:error`.
    sig_ok = stmt.args[3] isa Core.SimpleVector && _svec_sig_ok(stmt.args[3])
    _active_foreigncall_decision(_foreigncall_name(stmt), typ, flags, sig_ok) === :error &&
        throw(ArgumentError(
            "IRDiff forward mode cannot differentiate the foreign call \`$(_foreigncall_name(stmt))\`. \\
                    Define an `EnzymeRules.forward` or `ChainRulesCore.frule` rule for the function that contains it."))
    return nothing
end
@inline function _zero_bytes!(p::Ptr, n::Integer)
    ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), p, 0, n)
    return nothing
end
# A raw memory copy applies unchanged to the tangent memory, provided both sides have one. The bytes of a constant source,
# such as those of a file, have a derivative of zero.
function _forward_memory_copy!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    operands = _operands(stmt.args)
    if _foreigncall_name(stmt) in (:memmove, :memcpy) && length(operands) >= 8 &&
       !_is_nothing(_tangent(e, operands[6])) && _is_nothing(_tangent(e, operands[7]))
        d, n = _tangent(e, operands[6]), _val(e, operands[8])
        for j in 1:(b.config.width)
            p = _is_batched(b) ?
                _emit_batch_lane!(b, block, d, _orig_type(b, operands[6]), j) : d
            _emit!(b, block, Expr(:call, _zero_bytes!, _raw(p), _raw(n)), TypeRef(Nothing))
        end
        forward_tangent_type(typ.type) === Nothing ||
            _set_tangent!(b, e, Operand(SSAValue(idx)), d)
        return nothing
    end
    n_ptr = count(a -> !_is_nothing(_tangent(e, a)), operands)
    needed = count(
        a -> forward_tangent_type(_orig_type(b, a).type) !== Nothing, operands[6:end])
    if n_ptr < min(needed, 2)
        _emit_unsupported!(b, block, "a raw memory copy between active and constant memory")
    elseif _is_batched(b)
        _emit_foreigncall_batch!(b, e, SSAValue(idx), stmt, typ, block)
    else
        args = Operand[]
        for a in operands
            d = _tangent(e, a)
            push!(args, _is_nothing(d) ? _val(e, a) : d)
        end
        d = Operand(_emit!(b, block, Expr(stmt.head, _raws(args)...), typ))
        forward_tangent_type(typ.type) === Nothing ||
            _set_tangent!(b, e, Operand(SSAValue(idx)), d)
    end
    return nothing
end

# New memory without tangent: active values may be written into it later
function _zero_result!(
        b::FwdBuilder, e::FwdEnv, block::Block, idx::Int, y::Operand)
    idx in b.read_only && return nothing
    d = _emit_zero_tangent!(b, block, y)
    _mark_materialized!(b, d)
    _set_tangent!(b, e, Operand(SSAValue(idx)), Operand(d))
    return nothing
end

function _emit_unsupported!(b::FwdBuilder, block::Block, what::String)
    _emit!(
        b, block, Expr(:call, _throw_unsupported_forward, what), TypeRef(Union{}))
end
