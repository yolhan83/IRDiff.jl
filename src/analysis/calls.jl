#=============================================================================
 What the analyses know of the functions called
=============================================================================#

@inline function _resolve_callee(@nospecialize(f))::FuncRef
    if f isa GlobalRef
        return isdefined(f.mod, f.name) ? FuncRef(getfield(f.mod, f.name)) :
               FuncRef(f)
    elseif f isa QuoteNode
        return FuncRef(f.value)
    end
    return FuncRef(f)
end

@inline _unwrap_quote(@nospecialize(x)) = x isa QuoteNode ? x.value : x

"""
    extract_call_target(stmt) -> (callee, args)

Resolve `:call` and `:invoke` expressions cleanly to `(callee, args_view)`.
Returns `(nothing, Operand[])` for non-call statements.
"""
@inline function extract_call_target(
        @nospecialize(stmt::Statement))::Tuple{FuncRef,Vector{Operand}}
    if stmt isa Expr
        h = stmt.head
        if h === :call && !isempty(stmt.args)
            return _resolve_callee(stmt.args[1]),
            _operands(stmt.args[2:length(stmt.args)])
        elseif h === :invoke && length(stmt.args) >= 2
            return _resolve_callee(stmt.args[2]),
            _operands(stmt.args[3:length(stmt.args)])
        end
    end
    return FuncRef(nothing), Operand[]
end

"""
    find_for_ops(sci::StructuredIRCode)::Vector{ForOp}

Walk all blocks in `sci` recursively and return every `ForOp`.
"""
function find_for_ops(sci::StructuredIRCode)::Vector{ForOp}
    ops = ForOp[]
    IRStructurizer.walk(sci) do inst, _
        stmt = _statement(inst)
        stmt isa ForOp && push!(ops, stmt)
    end
    return ops
end

_carry_inits(cs::IRStructurizer.LoopCarries) = Operand[Operand(init_value(c)) for c in cs]

#=============================================================================
 Inactive / Alias / Mutation Classification Tables
=============================================================================#

@inline function _add_if_defined!(s::IdSet{FuncRef}, mod::Module, sym::Symbol)
    isdefined(mod, sym) && push!(s, FuncRef(getfield(mod, sym)))
    return s
end

const _INACTIVE_CALLS = let s = _functions([
        Base.size, Base.length, Base.axes, Base.eachindex, Base.ndims, Base.eltype,
        Base.typeof, Base.sizeof, Base.stride, Base.strides, Base.firstindex, Base.lastindex,
        Base.keys, Base.IndexStyle,
        Core.nfields, Core.fieldtype, Core.isa, Core.:(===), Core.typeof,
        Base.:(<), Base.:(<=), Base.:(>), Base.:(>=), Base.:(==), Base.:(!=),
        Base.isless, Base.isequal, Base.isnan, Base.isinf, Base.isfinite,
        Base.iszero, Base.isone, Base.signbit, Base.isodd, Base.iseven,
        Base.maxintfloat, Base.precision, Base.eps, Base.exponent,
        Base.floatmax, Base.floatmin, Base.isinteger, Base.issubnormal,
        Base.checkbounds, Base.throw_boundserror, Base.throw, Core.throw, Base.error,
        Base.promote_shape, Base.Broadcast.check_broadcast_shape, Base.Broadcast.combine_axes,
        Core.Intrinsics.slt_int, Core.Intrinsics.sle_int,
        Core.Intrinsics.ult_int, Core.Intrinsics.ule_int,
        Core.Intrinsics.add_int, Core.Intrinsics.sub_int, Core.Intrinsics.mul_int,
        Core.Intrinsics.sdiv_int, Core.Intrinsics.udiv_int,
        Core.Intrinsics.srem_int, Core.Intrinsics.urem_int,
        Core.Intrinsics.shl_int, Core.Intrinsics.lshr_int, Core.Intrinsics.ashr_int,
        Core.Intrinsics.not_int, Core.Intrinsics.and_int, Core.Intrinsics.or_int,
        Core.Intrinsics.xor_int,
        Core.Intrinsics.sext_int, Core.Intrinsics.zext_int, Core.Intrinsics.trunc_int,
        Core.Intrinsics.checked_sadd_int, Core.Intrinsics.checked_ssub_int,
        Core.Intrinsics.checked_smul_int,
        Core.Intrinsics.lt_float, Core.Intrinsics.le_float, Core.Intrinsics.eq_float,
        Core.Intrinsics.ne_float,
        Core.Intrinsics.fpiseq, Core.Intrinsics.fptosi, Core.Intrinsics.fptoui,
        Core.Intrinsics.rint_llvm, Core.Intrinsics.floor_llvm, Core.Intrinsics.ceil_llvm,
        Core.Intrinsics.trunc_llvm,
        Core.Intrinsics.add_ptr, Core.Intrinsics.sub_ptr
    ])
    _add_if_defined!(s, Base.MPFR, :_precision_with_base_2)
    # `@info`, `@warn`, `@debug`, `@error`: a message has no derivative
    for name in (:current_logger_for_env, :shouldlog, :handle_message,
        :handle_message_nothrow, :logging_error)
        _add_if_defined!(s, Base.CoreLogging, name)
    end
    s
end

const _THROW_CALLEES = let s = _functions([
        Core.throw, Base.throw, Base.error, Base.throw_boundserror
    ])
    for sym in (
        :throw_eachindex_mismatch_indices, :throw_domerr_powbysq,
        :throw_inexacterror, :throw_overflowerr_binaryop,
        :throw_overflowerr_negation, :throw_undef_if_not,
        :throw_checksize_error
    )
        _add_if_defined!(s, Base, sym)
    end
    for sym in (:throw_complex_domainerror, :throw_exp_domainerror)
        _add_if_defined!(s, Base.Math, sym)
    end
    s
end

@inline function _is_throw_callee(callee::FuncRef)::Bool
    callee in _THROW_CALLEES && return true
    g = _known_global(callee)
    return g !== nothing && FuncRef(getfield(g.mod, g.name)) in _THROW_CALLEES
end

"""
    is_inactive_call(stmt)::Bool

Return `true` if `stmt` is a known inactive call or non-differentiable compiler expression.
"""
function is_inactive_call(@nospecialize(stmt::Statement))::Bool
    if stmt isa Expr
        h = stmt.head
        if h === :boundscheck || h === :inbounds || h === :isdefined ||
           h === :gc_preserve_begin || h === :gc_preserve_end ||
           h === :meta || h === :loopinfo || h === :throw_undef_if_not ||
           h === :code_coverage_effect
            return true
        end
    end
    callee, args = extract_call_target(stmt)
    callee.f === nothing && return false
    # The function called by `f(args...)`, by `f(x; keywords...)`, or through `invokelatest`
    k = _among(callee.f, (Core._apply_iterate, Core.kwcall)) ? 2 :
        callee.f === Core.invokelatest ? 1 : 0
    0 < k <= length(args) && (callee = _resolve_callee(_raw(args[k])))
    (callee in _INACTIVE_CALLS || _is_throw_callee(callee)) && return true
    if callee.f === EnzymeRules.inactive
        return true
    end
    if isdefined(EnzymeRules, :is_inactive) &&
       _has_inactive_rule(callee.f)
        return true
    end
    return false
end

const _ALIAS_CALLS = let s = _functions([
        Base.view, Base.maybeview, Base.reshape, Base.vec,
        Base.transpose, LinearAlgebra.transpose,
        Base.adjoint, LinearAlgebra.adjoint,
        Base.pointer, Base.unsafe_wrap, Base.reinterpret,
        Base.PermutedDimsArray, memory_slice,
        LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular,
        LinearAlgebra.Symmetric, LinearAlgebra.Diagonal
    ])
    _add_if_defined!(s, Core, :memoryrefnew)
    _add_if_defined!(s, Core, :memoryref)
    s
end

@inline function _is_alias_call(callee::FuncRef, args::Vector{Operand})::Bool
    callee in _ALIAS_CALLS && return true
    if (callee.f === Core.getfield || callee.f === Base.getfield) && length(args) >= 2
        f = FuncRef(_unwrap_quote(_raw(args[2])))
        return f.f === :ref || f.f === :parent || f.f === :data || f.f === :mem
    end
    return false
end

@inline function _is_mutating_call(callee::FuncRef)::Tuple{Bool,Symbol}
    if callee.f === Base.setindex!
        return true, :setindex!
    elseif callee.f === Core.setfield! || callee.f === Base.setfield!
        return true, :setfield!
    elseif isdefined(Core, :memoryrefset!) && callee.f === Core.memoryrefset!
        return true, :memoryrefset!
    elseif callee.f === Base.copyto!
        return true, :copyto!
    elseif callee.f === Base.fill!
        return true, :fill!
    elseif callee.f === LinearAlgebra.mul!
        return true, :mul!
    elseif callee.f === Base.Broadcast.materialize!
        return true, :materialize!
    elseif callee.f === LinearAlgebra.lmul!
        return true, :lmul!
    elseif callee.f === LinearAlgebra.rmul!
        return true, :rmul!
    elseif callee.f === LinearAlgebra.axpy!
        return true, :axpy!
    elseif callee.f === LinearAlgebra.axpby!
        return true, :axpby!
    elseif _has_known_targets(callee)
        return true, :generic_mut!
    end
    return false, :none
end

# Arguments that the call `idx` modifies, and those that it reads
function _mutation(
        callee::FuncRef, args::Vector{Operand}, idx::Int, mutated_args::Dict{
            Int,Vector{Operand}})
    if haskey(mutated_args, idx)
        return true, :generic_mut!, mutated_args[idx], Operand[args...]
    end
    is_mut, kind = _is_mutating_call(callee)
    is_mut || return false, :none, Operand[], Operand[]
    target, sources = _mutating_target_and_sources(kind, args)
    return true, kind, (_raw(target) === nothing ? Operand[] : Operand[target]),
    Operand[sources...]
end

# The argument that a call of a known function modifies: not always the first one, as in `lmul!(a, x)`
function _known_target(callee::FuncRef, args::Vector{Operand})::Vector{Operand}
    _, kind = _is_mutating_call(callee)
    target, _ = _mutating_target_and_sources(kind, args)
    return _raw(target) === nothing ? Operand[] : Operand[target]
end

@inline function _mutating_target_and_sources(kind::Symbol, args::Vector{Operand})
    isempty(args) && return Operand(nothing), Operand[]
    if kind === :setindex!
        target = args[1]
        sources = length(args) >= 2 ? args[2:2] : Operand[]
        return target, sources
    elseif kind === :setfield!
        target = args[1]
        sources = length(args) >= 3 ? args[3:3] : Operand[]
        return target, sources
    elseif kind === :memoryrefset!
        target = args[1]
        sources = length(args) >= 2 ? args[2:2] : Operand[]
        return target, sources
    elseif kind === :fill!
        target = args[1]
        sources = length(args) >= 2 ? args[2:2] : Operand[]
        return target, sources
    elseif kind === :lmul!
        target = length(args) >= 2 ? args[2] : args[1]
        return target, args[1:length(args)]
    elseif kind === :rmul!
        target = args[1]
        return target, args[1:length(args)]
    elseif kind === :axpy!
        target = length(args) >= 5 ? args[4] : (length(args) >= 3 ? args[3] : args[1])
        return target, args[1:length(args)]
    elseif kind === :axpby!
        target = length(args) >= 4 ? args[4] : args[1]
        return target, args[1:length(args)]
    elseif kind === :copyto! || kind === :mul! || kind === :materialize! ||
           kind === :generic_mut!
        target = args[1]
        sources = length(args) >= 2 ? args[2:length(args)] : Operand[]
        return target, sources
    end
    return Operand(nothing), Operand[]
end
