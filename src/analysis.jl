# Module 3: Static Analyses on StructuredIRCode
#   Pass 1 — Dead throw detection
#   Pass 2 — Forward + Backward Activity Analysis
#   Pass 3 — TBR (To-Be-Recorded) Analysis
#   Pass 4 — Overwrite / Aliasing Analysis

#=============================================================================
 Activity Lattice & Value Query Helpers
=============================================================================#

# `join_activity` is defined in shadows.jl; keep bitmask identity verified there.

# Whether the numbers stored in a `T` are all `AbstractFloat`
function _has_only_floats(T::TypeRef)::Bool
    Base.isconcretetype(T.type) || return false
    (_inactive(T.type) || T.type <: Union{AbstractFloat,Complex{<:AbstractFloat}}) &&
        return true
    T.type <: Real && return false
    T.type <: Union{AbstractArray,Base.RefValue} &&
        !_has_only_floats(TypeRef(_eltype(T.type))) && return false
    T.type <: Union{Array,Core.GenericMemory,Core.GenericMemoryRef} &&
        return _has_only_floats(TypeRef(_eltype(T.type)))
    return isstructtype(T.type) && fieldcount(T.type) > 0 &&
           all(_has_only_floats, _field_types(T.type))
end

# Activity allowed by the type of a value. When the derivative is taken with respect to dual `numbers`, the plain
# floats do not depend on them.
function _type_activity(T::TypeRef, numbers::TypeRef)::ActivityKind
    numbers.type === Union{} && return _activity(T.type)
    return _has_only_floats(TypeRef(widen_type(T.type))) ? ACT_CONST : _activity(T.type)
end

@inline function _constrain_by_type(a::ActivityKind, type_act::ActivityKind)::ActivityKind
    (type_act == ACT_CONST || a == ACT_CONST) && return ACT_CONST
    type_act == ACT_ACTIVE && return ACT_ACTIVE
    return type_act
end

@inline function _val_activity(
        val::Operand,
        arg_activities::Vector{ActivityKind},
        ssa_activities::Dict{Int,ActivityKind},
        blockarg_activities::Dict{Int,ActivityKind}
)::ActivityKind
    if _raw(val) isa SSAValue
        return get(ssa_activities, _id(val), ACT_CONST)
    elseif _raw(val) isa BlockArgument
        return get(blockarg_activities, _id(val), ACT_CONST)
    elseif _raw(val) isa Argument
        n = _id(val)
        return (1 <= n <= length(arg_activities)) ? arg_activities[n] : ACT_CONST
    elseif _raw(val) isa PiNode
        return _val_activity(
            _pi_val(val), arg_activities, ssa_activities, blockarg_activities)
    end
    return ACT_CONST
end

"""
    value_activity(val, res::AnalysisResult)::ActivityKind

Return the inferred `ActivityKind` of an IR value (`SSAValue`, `BlockArgument`, `Argument`, `PiNode`, or constant).
"""
@inline function value_activity(@nospecialize(val), res::AnalysisResult)::ActivityKind
    return _val_activity(
        Operand(val), res.arg_activities, res.ssa_activities, res.blockarg_activities)
end

"""
    is_tbr(val, res::AnalysisResult)::Bool

Return `true` if `val` must be recorded on the forward tape for use in the reverse pass.
"""
@inline function is_tbr(@nospecialize(val), res::AnalysisResult)::Bool
    if val isa SSAValue
        return val.id in res.tbr_ssas
    elseif val isa BlockArgument
        return val.id in res.tbr_blockargs
    elseif val isa PiNode
        return is_tbr(val.val, res)
    end
    return false
end

#=============================================================================
 Call Target Extraction & Structural Traversal Helpers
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
    _collect_for_ops!(ops, sci.entry)
    return ops
end

function _collect_for_ops!(ops::Vector{ForOp}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        stmt isa ForOp && push!(ops, stmt)
        stmt isa ControlFlowOp && _walk_child_blocks(b -> _collect_for_ops!(ops, b), stmt)
    end
    return ops
end

function _collect_for_iv_args!(iv_ids::Set{Int}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        stmt isa ForOp && push!(iv_ids, stmt.iv_arg.id)
        stmt isa ControlFlowOp &&
            _walk_child_blocks(b -> _collect_for_iv_args!(iv_ids, b), stmt)
    end
    return iv_ids
end

function _collect_loop_terminators!(
        continues::Vector{ContinueOp},
        breaks::Vector{BreakOp},
        block::Block
)
    term = block.terminator
    if term isa ContinueOp
        push!(continues, term)
    elseif term isa BreakOp
        push!(breaks, term)
    end
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa IfOp
            _collect_loop_terminators!(continues, breaks, stmt.then_region)
            _collect_loop_terminators!(continues, breaks, stmt.else_region)
        end
    end
    return nothing
end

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
    if callee.f === Core._apply_iterate && length(args) >= 2
        callee = _resolve_callee(_raw(args[2]))
    end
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
        Base.PermutedDimsArray,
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

#=============================================================================
 Root / Alias Resolution Helpers
=============================================================================#

@inline function _get_roots(
        val::Operand, ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{
            Int,Vector{IRKey}})::Union{Tuple{},Tuple{IRKey},Vector{IRKey}}
    if _raw(val) isa SSAValue
        haskey(ssa_roots, _id(val)) && return ssa_roots[_id(val)]
        return (_ssa_key(_id(val)),)
    elseif _raw(val) isa BlockArgument
        haskey(ba_roots, _id(val)) && return ba_roots[_id(val)]
        return (_barg_key(_id(val)),)
    elseif _raw(val) isa Argument
        return (_arg_key(_id(val)),)
    elseif _raw(val) isa PiNode
        return _get_roots(_pi_val(val), ssa_roots, ba_roots)
    end
    return ()
end

# What is known of the `n` outputs of the control-flow operation `idx`. Functions of their own: a closure written in
# the passes would box their counters, whose type would be lost everywhere.
function _outputs!(d::Dict{Int,Vector{Vector{IRKey}}}, idx::Int, n::Int)
    return get!(() -> Vector{IRKey}[IRKey[] for _ in 1:n], d, idx)
end
function _outputs!(d::Dict{Int,Vector{ActivityKind}}, idx::Int, n::Int)
    return get!(() -> fill(ACT_CONST, n), d, idx)
end

@inline _roots_vec(rs::Vector{IRKey}) = copy(rs)
@inline _roots_vec(rs::Tuple{IRKey}) = IRKey[rs[1]]
@inline _roots_vec(::Tuple{}) = IRKey[]

function _merge_roots!(
        dst::Vector{IRKey}, src::Union{Tuple{},Tuple{IRKey},Vector{IRKey}})::Bool
    changed = false
    for r in src
        if !(r in dst)
            push!(dst, r)
            changed = true
        end
    end
    return changed
end

function _set_ssa_roots!(
        ssa_roots::Dict{Int,Vector{IRKey}}, idx::Int,
        roots::Union{Tuple{},Tuple{IRKey},Vector{IRKey}})::Bool
    isempty(roots) && return false
    cur = get!(Vector{IRKey}, ssa_roots, idx)
    return _merge_roots!(cur, roots)
end

function _set_ba_roots!(
        ba_roots::Dict{Int,Vector{IRKey}}, id::Int,
        roots::Union{Tuple{},Tuple{IRKey},Vector{IRKey}})::Bool
    isempty(roots) && return false
    cur = get!(Vector{IRKey}, ba_roots, id)
    return _merge_roots!(cur, roots)
end

# A struct or tuple gives access to the memory of its fields
function _container_roots(
        idx::Int, fields::Vector{Operand}, ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}}, memory_ssas::Set{Int},
        memory_args::Set{Int})::Vector{IRKey}
    roots = IRKey[_ssa_key(idx)]
    for a in fields
        _may_hold_memory(a, memory_ssas, memory_args) &&
            _merge_roots!(roots, _get_roots(a, ssa_roots, ba_roots))
    end
    return roots
end

# SSA values and arguments which are, or contain, arrays or mutable structs
function _collect_memory_ssas(block::Block)::Set{Int}
    types = TypeMap()
    _collect_ssa_types!(types, block)
    return Set{Int}(id for id in keys(types) if _holds_memory(TypeRef(types[id])))
end
function _collect_memory_args(argtypes::Vector{Any})::Set{Int}
    return Set{Int}(k
    for k in eachindex(argtypes) if _holds_memory(TypeRef(widen_type(argtypes[k]))))
end
function _may_hold_memory(v::Operand, memory_ssas::Set{Int}, memory_args::Set{Int})
    _raw(v) isa SSAValue ? _id(v) in memory_ssas :
    _raw(v) isa BlockArgument ? _holds_memory(TypeRef(widen_type(_barg_type(v).type))) :
    _raw(v) isa Argument ? _id(v) in memory_args :
    _raw(v) isa PiNode ? _may_hold_memory(_pi_val(v), memory_ssas, memory_args) :
    false
end

function _build_root_map!(
        block::Block,
        dead_throw_ssas::Set{Int},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        cf_output_roots::Dict{Int,Vector{Vector{IRKey}}},
        memory_ssas::Set{Int},
        memory_args::Set{Int},
        returned_args::Dict{Int,Vector{Operand}}
)::Bool
    changed = false
    for inst in instructions(block)
        idx = inst.ssa_idx
        idx in dead_throw_ssas && continue
        stmt = _statement(inst)
        if stmt isa IfOp
            changed |= _build_root_map!(
                stmt.then_region, dead_throw_ssas, ssa_roots, ba_roots,
                cf_output_roots, memory_ssas, memory_args, returned_args)
            changed |= _build_root_map!(
                stmt.else_region, dead_throw_ssas, ssa_roots, ba_roots,
                cf_output_roots, memory_ssas, memory_args, returned_args)
            then_yield = YieldOp[]
            else_yield = YieldOp[]
            _collect_yields!(then_yield, stmt.then_region)
            _collect_yields!(else_yield, stmt.else_region)
            n_out = max(
                isempty(then_yield) ? 0 : length(then_yield[1].values),
                isempty(else_yield) ? 0 : length(else_yield[1].values)
            )
            outs = _outputs!(cf_output_roots, idx, n_out)
            while length(outs) < n_out
                push!(outs, IRKey[])
            end
            for y in then_yield
                for k in 1:min(n_out, length(y.values))
                    y.values[k] isa Undef && continue
                    changed |= _merge_roots!(
                        outs[k], _get_roots(Operand(y.values[k]), ssa_roots, ba_roots))
                end
            end
            for y in else_yield
                for k in 1:min(n_out, length(y.values))
                    y.values[k] isa Undef && continue
                    changed |= _merge_roots!(
                        outs[k], _get_roots(Operand(y.values[k]), ssa_roots, ba_roots))
                end
            end
        elseif stmt isa ForOp
            n_carries = length(stmt.init_values)
            for k in 1:n_carries
                changed |= _set_ba_roots!(ba_roots, stmt.body.args[k].id,
                    _get_roots(Operand(stmt.init_values[k]), ssa_roots, ba_roots))
            end
            changed |= _build_root_map!(
                stmt.body, dead_throw_ssas, ssa_roots, ba_roots,
                cf_output_roots, memory_ssas, memory_args, returned_args)
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.body)
            for c in continues
                for k in 1:min(n_carries, length(c.values))
                    changed |= _set_ba_roots!(ba_roots, stmt.body.args[k].id,
                        _get_roots(Operand(c.values[k]), ssa_roots, ba_roots))
                end
            end
            outs = _outputs!(cf_output_roots, idx, n_carries)
            for k in 1:n_carries
                changed |= _merge_roots!(
                    outs[k], _get_roots(Operand(stmt.body.args[k]), ssa_roots, ba_roots))
            end
        elseif stmt isa WhileOp
            n_carries = length(stmt.init_values)
            for k in 1:n_carries
                changed |= _set_ba_roots!(ba_roots, stmt.before.args[k].id,
                    _get_roots(Operand(stmt.init_values[k]), ssa_roots, ba_roots))
            end
            changed |= _build_root_map!(
                stmt.before, dead_throw_ssas, ssa_roots, ba_roots,
                cf_output_roots, memory_ssas, memory_args, returned_args)
            cond_term = stmt.before.terminator
            if cond_term isa ConditionOp
                for k in 1:min(length(stmt.after.args), length(cond_term.args))
                    changed |= _set_ba_roots!(ba_roots, stmt.after.args[k].id,
                        _get_roots(Operand(cond_term.args[k]), ssa_roots, ba_roots))
                end
            end
            changed |= _build_root_map!(
                stmt.after, dead_throw_ssas, ssa_roots, ba_roots,
                cf_output_roots, memory_ssas, memory_args, returned_args)
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.after)
            yields_after = YieldOp[]
            _collect_yields!(yields_after, stmt.after)
            for c in Iterators.flatten((continues, yields_after))
                for k in 1:min(n_carries, length(c.values))
                    changed |= _set_ba_roots!(ba_roots, stmt.before.args[k].id,
                        _get_roots(Operand(c.values[k]), ssa_roots, ba_roots))
                end
            end
            n_out = cond_term isa ConditionOp ? length(cond_term.args) : n_carries
            outs = _outputs!(cf_output_roots, idx, n_out)
            if cond_term isa ConditionOp
                for k in 1:n_out
                    changed |= _merge_roots!(
                        outs[k], _get_roots(
                            Operand(cond_term.args[k]), ssa_roots, ba_roots))
                end
            end
        elseif stmt isa LoopOp
            n_carries = length(stmt.init_values)
            for k in 1:n_carries
                changed |= _set_ba_roots!(ba_roots, stmt.body.args[k].id,
                    _get_roots(Operand(stmt.init_values[k]), ssa_roots, ba_roots))
            end
            changed |= _build_root_map!(
                stmt.body, dead_throw_ssas, ssa_roots, ba_roots,
                cf_output_roots, memory_ssas, memory_args, returned_args)
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.body)
            for c in continues
                for k in 1:min(n_carries, length(c.values))
                    changed |= _set_ba_roots!(ba_roots, stmt.body.args[k].id,
                        _get_roots(Operand(c.values[k]), ssa_roots, ba_roots))
                end
            end
            n_out = isempty(breaks) ? 0 : length(breaks[1].values)
            outs = _outputs!(cf_output_roots, idx, n_out)
            while length(outs) < n_out
                push!(outs, IRKey[])
            end
            for b in breaks
                for k in 1:min(n_out, length(b.values))
                    changed |= _merge_roots!(
                        outs[k], _get_roots(Operand(b.values[k]), ssa_roots, ba_roots))
                end
            end
        elseif stmt isa PiNode
            changed |= _set_ssa_roots!(
                ssa_roots, idx, _get_roots(Operand(stmt.val), ssa_roots, ba_roots))
        elseif stmt isa Operand && _is_ref(stmt)
            changed |= _set_ssa_roots!(
                ssa_roots, idx, _get_roots(stmt, ssa_roots, ba_roots))
        else
            if stmt isa Expr && stmt.head === :new && idx in memory_ssas
                changed |= _set_ssa_roots!(
                    ssa_roots, idx,
                    _container_roots(
                        idx, _operands(stmt.args[2:length(stmt.args)]),
                        ssa_roots, ba_roots, memory_ssas, memory_args))
                continue
            end
            if haskey(returned_args, idx)
                # The result may be the memory of some arguments
                changed |= _set_ssa_roots!(ssa_roots,
                    idx,
                    _container_roots(
                        idx, returned_args[idx], ssa_roots, ba_roots,
                        memory_ssas, memory_args))
                continue
            end
            callee, args = extract_call_target(stmt)
            if callee.f !== nothing
                if (callee.f === Base.getindex || callee.f === Core.memoryrefget ||
                    _is_dict_read(callee)) &&
                   idx in memory_ssas
                    # Element of an array of arrays
                    changed |= _set_ssa_roots!(
                        ssa_roots, idx, _get_roots(args[1], ssa_roots, ba_roots))
                elseif (callee.f === Base.setindex! || callee.f === Core.memoryrefset! ||
                        callee.f === _push! || callee.f === _dict_set! ||
                        callee.f === _assign!) &&
                       length(args) >= 2 &&
                       _may_hold_memory(args[2], memory_ssas, memory_args)
                    # The array and the value that it now holds are active together
                    stored = _get_roots(args[2], ssa_roots, ba_roots)
                    target_roots = _roots_vec(_get_roots(args[1], ssa_roots, ba_roots))
                    for r in target_roots
                        if _is_ssa_key(r)
                            changed |= _set_ssa_roots!(ssa_roots, r.id, (r,))
                            changed |= _set_ssa_roots!(ssa_roots, r.id, stored)
                        end
                    end
                    callee.f === Base.setindex! && (changed |= _set_ssa_roots!(
                        ssa_roots, idx, _get_roots(args[1], ssa_roots, ba_roots)))
                elseif (callee.f === Core.getfield || callee.f === Base.getfield) &&
                       length(args) >= 2
                    obj = args[1]
                    fld = Operand(_unwrap_quote(_raw(args[2])))
                    if _raw(obj) isa SSAValue && haskey(cf_output_roots, _id(obj)) &&
                       _raw(fld) isa Int
                        outs = cf_output_roots[_id(obj)]
                        if 1 <= _int(fld) <= length(outs)
                            changed |= _set_ssa_roots!(ssa_roots, idx, outs[_int(fld)])
                        end
                    elseif _is_alias_call(callee, args) ||
                           (idx in memory_ssas &&
                            _may_hold_memory(obj, memory_ssas, memory_args))
                        changed |= _set_ssa_roots!(
                            ssa_roots, idx, _get_roots(obj, ssa_roots, ba_roots))
                    end
                elseif callee.f === Core.tuple && idx in memory_ssas
                    changed |= _set_ssa_roots!(
                        ssa_roots, idx,
                        _container_roots(
                            idx, args, ssa_roots, ba_roots, memory_ssas, memory_args))
                elseif _is_alias_call(callee, args) && !isempty(args)
                    changed |= _set_ssa_roots!(
                        ssa_roots, idx, _get_roots(args[1], ssa_roots, ba_roots))
                elseif (let (is_m, kind) = _is_mutating_call(callee)
                    is_m && !isempty(args)
                end)
                    # Mutating calls return their modified target array
                    _, kind = _is_mutating_call(callee)
                    if kind in (:setindex!, :copyto!, :fill!, :mul!, :materialize!,
                        :lmul!, :rmul!, :axpy!, :axpby!)
                        target, _ = _mutating_target_and_sources(kind, args)
                        _raw(target) !== nothing && (changed |= _set_ssa_roots!(
                            ssa_roots, idx, _get_roots(target, ssa_roots, ba_roots)))
                    end
                end
            end
        end
    end
    return changed
end

function _collect_yields!(out::Vector{YieldOp}, block::Block)
    term = block.terminator
    if term isa YieldOp
        push!(out, term)
    end
    return out
end

#=============================================================================
 Pass 1: Dead Throw Detection
=============================================================================#

function _mark_all_ssas_dead!(dead_ssas::Set{Int}, block::Block)
    for inst in instructions(block)
        idx = inst.ssa_idx
        push!(dead_ssas, idx)
        stmt = _statement(inst)
        stmt isa ControlFlowOp &&
            _walk_child_blocks(b -> _mark_all_ssas_dead!(dead_ssas, b), stmt)
    end
    return nothing
end

function _detect_dead_throws!(dead_ssas::Set{Int}, block::Block)
    term = block.terminator
    if term isa ReturnNode && !isdefined(term, :val)
        _mark_all_ssas_dead!(dead_ssas, block)
        return nothing
    end
    seen_throw = false
    for inst in instructions(block)
        idx = inst.ssa_idx
        stmt = _statement(inst)
        if seen_throw
            push!(dead_ssas, idx)
        end
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _detect_dead_throws!(dead_ssas, b), stmt)
        else
            callee, _ = extract_call_target(stmt)
            is_throw = (inst[:type] === Union{}) ||
                       (callee.f !== nothing && _is_throw_callee(callee))
            if is_throw
                push!(dead_ssas, idx)
                seen_throw = true
            elseif stmt isa Expr && stmt.head === :throw_undef_if_not
                push!(dead_ssas, idx)
            end
        end
    end
    return nothing
end

#=============================================================================
 Pass 2: Forward + Backward Activity Analysis
=============================================================================#

function _set_ssa_act!(ssa_acts::Dict{Int,ActivityKind}, idx::Int, act::ActivityKind)::Bool
    old = get(ssa_acts, idx, ACT_CONST)
    nxt = join_activity(old, act)
    if nxt != old
        ssa_acts[idx] = nxt
        return true
    elseif !haskey(ssa_acts, idx)
        ssa_acts[idx] = nxt
    end
    return false
end

function _set_ba_act!(ba_acts::Dict{Int,ActivityKind}, id::Int, act::ActivityKind)::Bool
    old = get(ba_acts, id, ACT_CONST)
    nxt = join_activity(old, act)
    if nxt != old
        ba_acts[id] = nxt
        return true
    elseif !haskey(ba_acts, id)
        ba_acts[id] = nxt
    end
    return false
end

function _set_root_act!(
        root_acts::Dict{IRKey,ActivityKind}, r::IRKey, act::ActivityKind)::Bool
    old = get(root_acts, r, ACT_CONST)
    nxt = join_activity(old, act)
    if nxt != old
        root_acts[r] = nxt
        return true
    end
    return false
end

function _any_root_active(
        val::Operand, ssa_roots::Dict{Int,Vector{IRKey}}, ba_roots::Dict{
            Int,Vector{IRKey}},
        root_acts::Dict{IRKey,ActivityKind})::ActivityKind
    act = ACT_CONST
    for r in _get_roots(val, ssa_roots, ba_roots)
        act = join_activity(act, get(root_acts, r, ACT_CONST))
    end
    return act
end

function _forward_block!(
        block::Block,
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        root_acts::Dict{IRKey,ActivityKind},
        cf_output_acts::Dict{Int,Vector{ActivityKind}},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        dead_throw_ssas::Set{Int},
        numbers::TypeRef,
        mutated_args::Dict{Int,Vector{Operand}}
)::Bool
    changed = false
    for inst in instructions(block)
        idx = inst.ssa_idx
        if idx in dead_throw_ssas
            if !haskey(ssa_acts, idx)
                ssa_acts[idx] = ACT_CONST
            end
            continue
        end
        stmt = _statement(inst)
        typ = _result_type(inst)
        type_act = _type_activity(typ, numbers)

        if stmt isa IfOp
            changed |= _forward_block!(
                stmt.then_region, arg_acts, ssa_acts, ba_acts, root_acts,
                cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, numbers, mutated_args)
            changed |= _forward_block!(
                stmt.else_region, arg_acts, ssa_acts, ba_acts, root_acts,
                cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, numbers, mutated_args)
            then_yield = YieldOp[]
            else_yield = YieldOp[]
            _collect_yields!(then_yield, stmt.then_region)
            _collect_yields!(else_yield, stmt.else_region)
            n_out = max(
                isempty(then_yield) ? 0 : length(then_yield[1].values),
                isempty(else_yield) ? 0 : length(else_yield[1].values)
            )
            outs = _outputs!(cf_output_acts, idx, n_out)
            while length(outs) < n_out
                push!(outs, ACT_CONST)
            end
            for y in then_yield
                for k in 1:min(n_out, length(y.values))
                    y.values[k] isa Undef && continue
                    a = _val_activity(Operand(y.values[k]), arg_acts, ssa_acts, ba_acts)
                    if a != outs[k]
                        outs[k] = join_activity(outs[k], a)
                        changed = true
                    end
                end
            end
            for y in else_yield
                for k in 1:min(n_out, length(y.values))
                    y.values[k] isa Undef && continue
                    a = _val_activity(Operand(y.values[k]), arg_acts, ssa_acts, ba_acts)
                    if a != outs[k]
                        outs[k] = join_activity(outs[k], a)
                        changed = true
                    end
                end
            end
            joined = isempty(outs) ? ACT_CONST : reduce(join_activity, outs)
            changed |= _set_ssa_act!(ssa_acts, idx, _constrain_by_type(joined, type_act))

        elseif stmt isa ForOp
            changed |= _set_ba_act!(ba_acts, stmt.iv_arg.id, ACT_CONST)
            n_carries = length(stmt.init_values)
            for k in 1:n_carries
                init_a = _val_activity(
                    Operand(stmt.init_values[k]), arg_acts, ssa_acts, ba_acts)
                changed |= _set_ba_act!(ba_acts, stmt.body.args[k].id, init_a)
            end
            changed |= _forward_block!(stmt.body, arg_acts, ssa_acts, ba_acts, root_acts,
                cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, numbers, mutated_args)
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.body)
            for c in continues
                for k in 1:min(n_carries, length(c.values))
                    ca = _val_activity(Operand(c.values[k]), arg_acts, ssa_acts, ba_acts)
                    changed |= _set_ba_act!(ba_acts, stmt.body.args[k].id, ca)
                end
            end
            outs = _outputs!(cf_output_acts, idx, n_carries)
            for k in 1:n_carries
                ba = get(ba_acts, stmt.body.args[k].id, ACT_CONST)
                if ba != outs[k]
                    outs[k] = join_activity(outs[k], ba)
                    changed = true
                end
            end
            joined = isempty(outs) ? ACT_CONST : reduce(join_activity, outs)
            changed |= _set_ssa_act!(ssa_acts, idx, _constrain_by_type(joined, type_act))

        elseif stmt isa WhileOp
            n_carries = length(stmt.init_values)
            for k in 1:n_carries
                init_a = _val_activity(
                    Operand(stmt.init_values[k]), arg_acts, ssa_acts, ba_acts)
                changed |= _set_ba_act!(ba_acts, stmt.before.args[k].id, init_a)
            end
            changed |= _forward_block!(stmt.before, arg_acts, ssa_acts, ba_acts, root_acts,
                cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, numbers, mutated_args)
            cond_term = stmt.before.terminator
            if cond_term isa ConditionOp
                for k in 1:min(length(stmt.after.args), length(cond_term.args))
                    ca = _val_activity(
                        Operand(cond_term.args[k]), arg_acts, ssa_acts, ba_acts)
                    changed |= _set_ba_act!(ba_acts, stmt.after.args[k].id, ca)
                end
            end
            changed |= _forward_block!(stmt.after, arg_acts, ssa_acts, ba_acts, root_acts,
                cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, numbers, mutated_args)
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.after)
            yields_after = YieldOp[]
            _collect_yields!(yields_after, stmt.after)
            for c in Iterators.flatten((continues, yields_after))
                for k in 1:min(n_carries, length(c.values))
                    ca = _val_activity(Operand(c.values[k]), arg_acts, ssa_acts, ba_acts)
                    changed |= _set_ba_act!(ba_acts, stmt.before.args[k].id, ca)
                end
            end
            n_out = cond_term isa ConditionOp ? length(cond_term.args) : n_carries
            outs = _outputs!(cf_output_acts, idx, n_out)
            if cond_term isa ConditionOp
                for k in 1:n_out
                    ca = _val_activity(
                        Operand(cond_term.args[k]), arg_acts, ssa_acts, ba_acts)
                    if ca != outs[k]
                        outs[k] = join_activity(outs[k], ca)
                        changed = true
                    end
                end
            end
            joined = isempty(outs) ? ACT_CONST : reduce(join_activity, outs)
            changed |= _set_ssa_act!(ssa_acts, idx, _constrain_by_type(joined, type_act))

        elseif stmt isa LoopOp
            n_carries = length(stmt.init_values)
            for k in 1:n_carries
                init_a = _val_activity(
                    Operand(stmt.init_values[k]), arg_acts, ssa_acts, ba_acts)
                changed |= _set_ba_act!(ba_acts, stmt.body.args[k].id, init_a)
            end
            changed |= _forward_block!(stmt.body, arg_acts, ssa_acts, ba_acts, root_acts,
                cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, numbers, mutated_args)
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.body)
            for c in continues
                for k in 1:min(n_carries, length(c.values))
                    ca = _val_activity(Operand(c.values[k]), arg_acts, ssa_acts, ba_acts)
                    changed |= _set_ba_act!(ba_acts, stmt.body.args[k].id, ca)
                end
            end
            n_out = isempty(breaks) ? 0 : length(breaks[1].values)
            outs = _outputs!(cf_output_acts, idx, n_out)
            while length(outs) < n_out
                push!(outs, ACT_CONST)
            end
            for b in breaks
                for k in 1:min(n_out, length(b.values))
                    ba = _val_activity(Operand(b.values[k]), arg_acts, ssa_acts, ba_acts)
                    if ba != outs[k]
                        outs[k] = join_activity(outs[k], ba)
                        changed = true
                    end
                end
            end
            joined = isempty(outs) ? ACT_CONST : reduce(join_activity, outs)
            changed |= _set_ssa_act!(ssa_acts, idx, _constrain_by_type(joined, type_act))

        elseif stmt isa PiNode
            a = _val_activity(Operand(stmt.val), arg_acts, ssa_acts, ba_acts)
            ra = _any_root_active(Operand(stmt.val), ssa_roots, ba_roots, root_acts)
            changed |= _set_ssa_act!(
                ssa_acts, idx, _constrain_by_type(join_activity(a, ra), type_act))

        elseif stmt isa Operand && _is_ref(stmt)
            a = _val_activity(stmt, arg_acts, ssa_acts, ba_acts)
            ra = _any_root_active(stmt, ssa_roots, ba_roots, root_acts)
            changed |= _set_ssa_act!(
                ssa_acts, idx, _constrain_by_type(join_activity(a, ra), type_act))

        elseif stmt isa Expr
            h = stmt.head
            if h === :call || h === :invoke
                callee, args = extract_call_target(stmt)
                is_mut, mut_kind, targets, sources = _mutation(
                    callee, args, idx, mutated_args)
                if is_mut
                    src_active = false
                    for s in sources
                        if _val_activity(s, arg_acts, ssa_acts, ba_acts) != ACT_CONST ||
                           _any_root_active(s, ssa_roots, ba_roots, root_acts) != ACT_CONST
                            src_active = true
                            break
                        end
                    end
                    if src_active
                        for target in targets, r in _get_roots(target, ssa_roots, ba_roots)
                            changed |= _set_root_act!(root_acts, r, ACT_DUPLICATED)
                        end
                    end
                    # Result of mutating call
                    res_act = ACT_CONST
                    if type_act != ACT_CONST
                        if mut_kind === :memoryrefset! || mut_kind === :setfield!
                            val_arg = mut_kind === :memoryrefset! ?
                                      (length(args) >= 2 ? args[2] : Operand(nothing)) :
                                      (length(args) >= 3 ? args[3] : Operand(nothing))
                            if _raw(val_arg) !== nothing
                                res_act = _constrain_by_type(
                                    _val_activity(val_arg, arg_acts, ssa_acts, ba_acts),
                                    type_act)
                            end
                        else
                            for a in (mut_kind === :generic_mut! ?
                                      vcat(targets, sources) : targets)
                                res_act = join_activity(res_act,
                                    join_activity(
                                        _val_activity(
                                            a, arg_acts, ssa_acts, ba_acts),
                                        _any_root_active(
                                            a, ssa_roots, ba_roots, root_acts)))
                            end
                            res_act = _constrain_by_type(res_act, type_act)
                        end
                    end
                    changed |= _set_ssa_act!(ssa_acts, idx, res_act)
                elseif (callee.f === Core.getfield || callee.f === Base.getfield) &&
                       length(args) >= 2
                    obj = args[1]
                    fld = Operand(_unwrap_quote(_raw(args[2])))
                    if _raw(obj) isa SSAValue && haskey(cf_output_acts, _id(obj)) &&
                       _raw(fld) isa Int
                        outs = cf_output_acts[_id(obj)]
                        raw = (1 <= _int(fld) <= length(outs)) ? outs[_int(fld)] : ACT_CONST
                        changed |= _set_ssa_act!(
                            ssa_acts, idx, _constrain_by_type(raw, type_act))
                    else
                        obj_act = join_activity(
                            _val_activity(obj, arg_acts, ssa_acts, ba_acts),
                            _any_root_active(obj, ssa_roots, ba_roots, root_acts)
                        )
                        res_act = obj_act == ACT_CONST ? ACT_CONST : type_act
                        changed |= _set_ssa_act!(ssa_acts, idx, res_act)
                    end
                elseif callee.f === Core.tuple
                    joined = ACT_CONST
                    for a in args
                        joined = join_activity(
                            joined, _val_activity(a, arg_acts, ssa_acts, ba_acts))
                        joined = join_activity(
                            joined, _any_root_active(a, ssa_roots, ba_roots, root_acts))
                    end
                    changed |= _set_ssa_act!(
                        ssa_acts, idx, _constrain_by_type(joined, type_act))
                elseif (callee.f === Core.ifelse || callee.f === Base.ifelse) &&
                       length(args) >= 3
                    joined = join_activity(
                        _val_activity(args[2], arg_acts, ssa_acts, ba_acts),
                        _val_activity(args[3], arg_acts, ssa_acts, ba_acts)
                    )
                    changed |= _set_ssa_act!(
                        ssa_acts, idx, _constrain_by_type(joined, type_act))
                elseif is_inactive_call(stmt)
                    # New memory, such as a copy without derivative, may receive differentiated values later
                    self = get(root_acts, _ssa_key(idx), ACT_CONST)
                    changed |= _set_ssa_act!(
                        ssa_acts, idx, _constrain_by_type(self, type_act))
                elseif _is_alias_call(callee, args) && !isempty(args)
                    base = args[1]
                    base_act = join_activity(
                        _val_activity(base, arg_acts, ssa_acts, ba_acts),
                        _any_root_active(base, ssa_roots, ba_roots, root_acts)
                    )
                    res_act = (base_act == ACT_DUPLICATED || base_act == ACT_MIXED) &&
                              type_act != ACT_CONST ?
                              ACT_DUPLICATED : _constrain_by_type(base_act, type_act)
                    changed |= _set_ssa_act!(ssa_acts, idx, res_act)
                else
                    # General call: active if any arg or arg-root is active, or this SSA's root was mutated actively
                    self_root_act = get(root_acts, _ssa_key(idx), ACT_CONST)
                    if type_act == ACT_CONST
                        changed |= _set_ssa_act!(ssa_acts, idx, ACT_CONST)
                    else
                        joined = self_root_act
                        for a in args
                            joined = join_activity(
                                joined, _val_activity(a, arg_acts, ssa_acts, ba_acts))
                            joined = join_activity(
                                joined, _any_root_active(a, ssa_roots, ba_roots, root_acts))
                        end
                        changed |= _set_ssa_act!(
                            ssa_acts, idx, _constrain_by_type(joined, type_act))
                    end
                end
            elseif h === :new || h === :splatnew
                if type_act == ACT_CONST
                    changed |= _set_ssa_act!(ssa_acts, idx, ACT_CONST)
                else
                    joined = get(root_acts, _ssa_key(idx), ACT_CONST)
                    for k in 2:length(stmt.args)
                        a = Operand(stmt.args[k])
                        joined = join_activity(
                            joined, _val_activity(a, arg_acts, ssa_acts, ba_acts))
                        joined = join_activity(
                            joined, _any_root_active(a, ssa_roots, ba_roots, root_acts))
                    end
                    changed |= _set_ssa_act!(
                        ssa_acts, idx, _constrain_by_type(joined, type_act))
                end
            elseif h === :tuple
                if type_act == ACT_CONST
                    changed |= _set_ssa_act!(ssa_acts, idx, ACT_CONST)
                else
                    joined = ACT_CONST
                    for a in _operands(stmt.args)
                        joined = join_activity(
                            joined, _val_activity(a, arg_acts, ssa_acts, ba_acts))
                        joined = join_activity(
                            joined, _any_root_active(
                                a, ssa_roots, ba_roots, root_acts))
                    end
                    changed |= _set_ssa_act!(
                        ssa_acts, idx, _constrain_by_type(joined, type_act))
                end
            else
                if type_act == ACT_CONST
                    changed |= _set_ssa_act!(ssa_acts, idx, ACT_CONST)
                else
                    joined = get(root_acts, _ssa_key(idx), ACT_CONST)
                    for a in _operands(stmt.args)
                        joined = join_activity(
                            joined, _val_activity(a, arg_acts, ssa_acts, ba_acts))
                    end
                    changed |= _set_ssa_act!(
                        ssa_acts, idx, _constrain_by_type(joined, type_act))
                end
            end
        else
            changed |= _set_ssa_act!(ssa_acts, idx, ACT_CONST)
        end
    end
    return changed
end

# --- Backward usefulness pass ---

function _mark_val_useful!(
        val::Operand,
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        useful_ssas::Set{Int},
        useful_bas::Set{Int},
        useful_roots::Set{IRKey}
)::Bool
    changed = false
    if _raw(val) isa PiNode
        return _mark_val_useful!(_pi_val(val), arg_acts, ssa_acts, ba_acts, ssa_roots,
            ba_roots, useful_ssas, useful_bas, useful_roots)
    end
    act = _val_activity(val, arg_acts, ssa_acts, ba_acts)
    act == ACT_CONST && return false
    if _raw(val) isa SSAValue
        if !(_id(val) in useful_ssas)
            push!(useful_ssas, _id(val))
            changed = true
        end
        if act == ACT_DUPLICATED || act == ACT_MIXED
            for r in _get_roots(val, ssa_roots, ba_roots)
                if !(r in useful_roots)
                    push!(useful_roots, r)
                    changed = true
                end
            end
        end
    elseif _raw(val) isa BlockArgument
        if !(_id(val) in useful_bas)
            push!(useful_bas, _id(val))
            changed = true
        end
        if act == ACT_DUPLICATED || act == ACT_MIXED
            for r in _get_roots(val, ssa_roots, ba_roots)
                if !(r in useful_roots)
                    push!(useful_roots, r)
                    changed = true
                end
            end
        end
    elseif _raw(val) isa Argument
        if act == ACT_DUPLICATED || act == ACT_MIXED
            rk = _arg_key(_id(val))
            if !(rk in useful_roots)
                push!(useful_roots, rk)
                changed = true
            end
        end
    end
    return changed
end

function _seed_backward_returns!(
        block::Block,
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        useful_ssas::Set{Int},
        useful_bas::Set{Int},
        useful_roots::Set{IRKey}
)::ActivityKind
    ret_act = ACT_CONST
    term = block.terminator
    if term isa ReturnNode && isdefined(term, :val)
        a = _val_activity(Operand(term.val), arg_acts, ssa_acts, ba_acts)
        ret_act = join_activity(ret_act, a)
        if a != ACT_CONST
            _mark_val_useful!(Operand(term.val), arg_acts, ssa_acts, ba_acts, ssa_roots,
                ba_roots, useful_ssas, useful_bas, useful_roots)
        end
    end
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                ret_act = join_activity(ret_act,
                    _seed_backward_returns!(b, arg_acts, ssa_acts, ba_acts, ssa_roots,
                        ba_roots, useful_ssas, useful_bas, useful_roots))
            end
        end
    end
    return ret_act
end

function _backward_block!(
        block::Block,
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        useful_ssas::Set{Int},
        useful_bas::Set{Int},
        useful_roots::Set{IRKey},
        useful_cf_fields::Dict{Int,Set{Int}},
        dead_throw_ssas::Set{Int},
        mutated_args::Dict{Int,Vector{Operand}}
)::Bool
    changed = false
    insts = collect(instructions(block))

    for inst in Iterators.reverse(insts)
        idx, stmt = inst.ssa_idx, _statement(inst)
        idx in dead_throw_ssas && continue

        if stmt isa IfOp
            if_useful = idx in useful_ssas
            ufields = get(useful_cf_fields, idx, Set{Int}())
            if if_useful || !isempty(ufields)
                yields = YieldOp[]
                _collect_yields!(yields, stmt.then_region)
                _collect_yields!(yields, stmt.else_region)
                for y in yields
                    for k in 1:length(y.values)
                        if (if_useful && isempty(ufields)) || (k in ufields)
                            y.values[k] isa Undef && continue
                            changed |= _mark_val_useful!(
                                Operand(y.values[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                                ba_roots, useful_ssas, useful_bas, useful_roots)
                        end
                    end
                end
            end
            changed |= _backward_block!(
                stmt.then_region, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots,
                useful_ssas, useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args)
            changed |= _backward_block!(
                stmt.else_region, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots,
                useful_ssas, useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args)

        elseif stmt isa ForOp
            n_carries = length(stmt.init_values)
            if_useful = idx in useful_ssas
            ufields = get(useful_cf_fields, idx, Set{Int}())
            for k in 1:n_carries
                if (if_useful && isempty(ufields)) || (k in ufields)
                    if get(ba_acts, stmt.body.args[k].id, ACT_CONST) != ACT_CONST &&
                       !(stmt.body.args[k].id in useful_bas)
                        push!(useful_bas, stmt.body.args[k].id)
                        changed = true
                    end
                end
            end
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.body)
            for c in continues
                for k in 1:min(n_carries, length(c.values))
                    if stmt.body.args[k].id in useful_bas
                        changed |= _mark_val_useful!(
                            Operand(c.values[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                            ba_roots, useful_ssas, useful_bas, useful_roots)
                    end
                end
            end
            changed |= _backward_block!(
                stmt.body, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots, useful_ssas,
                useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args)
            for k in 1:n_carries
                if stmt.body.args[k].id in useful_bas
                    changed |= _mark_val_useful!(
                        Operand(stmt.init_values[k]), arg_acts, ssa_acts, ba_acts,
                        ssa_roots, ba_roots, useful_ssas, useful_bas, useful_roots)
                end
            end

        elseif stmt isa WhileOp
            n_carries = length(stmt.init_values)
            if_useful = idx in useful_ssas
            ufields = get(useful_cf_fields, idx, Set{Int}())
            cond_term = stmt.before.terminator
            if cond_term isa ConditionOp
                for k in 1:length(cond_term.args)
                    out_needed = (if_useful && isempty(ufields)) || (k in ufields)
                    after_needed = k <= length(stmt.after.args) &&
                                   (stmt.after.args[k].id in useful_bas)
                    if out_needed || after_needed
                        changed |= _mark_val_useful!(
                            Operand(cond_term.args[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                            ba_roots, useful_ssas, useful_bas, useful_roots)
                    end
                end
            end
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.after)
            yields_after = YieldOp[]
            _collect_yields!(yields_after, stmt.after)
            for c in Iterators.flatten((continues, yields_after))
                for k in 1:min(n_carries, length(c.values))
                    if stmt.before.args[k].id in useful_bas
                        changed |= _mark_val_useful!(
                            Operand(c.values[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                            ba_roots, useful_ssas, useful_bas, useful_roots)
                    end
                end
            end
            changed |= _backward_block!(
                stmt.after, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots,
                useful_ssas, useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args)
            changed |= _backward_block!(
                stmt.before, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots,
                useful_ssas, useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args)
            for k in 1:n_carries
                if stmt.before.args[k].id in useful_bas
                    changed |= _mark_val_useful!(
                        Operand(stmt.init_values[k]), arg_acts, ssa_acts, ba_acts,
                        ssa_roots, ba_roots, useful_ssas, useful_bas, useful_roots)
                end
            end

        elseif stmt isa LoopOp
            n_carries = length(stmt.init_values)
            if_useful = idx in useful_ssas
            ufields = get(useful_cf_fields, idx, Set{Int}())
            continues = ContinueOp[]
            breaks = BreakOp[]
            _collect_loop_terminators!(continues, breaks, stmt.body)
            for b in breaks
                for k in 1:length(b.values)
                    if (if_useful && isempty(ufields)) || (k in ufields)
                        changed |= _mark_val_useful!(
                            Operand(b.values[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                            ba_roots, useful_ssas, useful_bas, useful_roots)
                    end
                end
            end
            for c in continues
                for k in 1:min(n_carries, length(c.values))
                    if stmt.body.args[k].id in useful_bas
                        changed |= _mark_val_useful!(
                            Operand(c.values[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                            ba_roots, useful_ssas, useful_bas, useful_roots)
                    end
                end
            end
            changed |= _backward_block!(
                stmt.body, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots, useful_ssas,
                useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args)
            for k in 1:n_carries
                if stmt.body.args[k].id in useful_bas
                    changed |= _mark_val_useful!(
                        Operand(stmt.init_values[k]), arg_acts, ssa_acts, ba_acts,
                        ssa_roots, ba_roots, useful_ssas, useful_bas, useful_roots)
                end
            end

        else
            callee, args = extract_call_target(stmt)
            is_mut, mut_kind, targets, sources = callee.f !== nothing ?
                                                 _mutation(
                callee, args, idx, mutated_args) :
                                                 (false, :none, Operand[], Operand[])
            if is_mut
                target_useful = false
                for target in targets
                    for r in _get_roots(target, ssa_roots, ba_roots)
                        if r in useful_roots
                            target_useful = true
                            break
                        end
                    end
                    if !target_useful &&
                       (_raw(target) isa SSAValue && _id(target) in useful_ssas ||
                        _raw(target) isa BlockArgument && _id(target) in useful_bas)
                        target_useful = true
                    end
                end
                if target_useful
                    if !(idx in useful_ssas)
                        push!(useful_ssas, idx)
                        changed = true
                    end
                    for s in vcat(targets, sources)
                        changed |= _mark_val_useful!(
                            s, arg_acts, ssa_acts, ba_acts, ssa_roots,
                            ba_roots, useful_ssas, useful_bas, useful_roots)
                    end
                end
            end

            if idx in useful_ssas
                if stmt isa PiNode
                    changed |= _mark_val_useful!(
                        Operand(stmt.val), arg_acts, ssa_acts, ba_acts, ssa_roots,
                        ba_roots, useful_ssas, useful_bas, useful_roots)
                elseif stmt isa Operand && _is_ref(stmt)
                    changed |= _mark_val_useful!(
                        stmt, arg_acts, ssa_acts, ba_acts, ssa_roots,
                        ba_roots, useful_ssas, useful_bas, useful_roots)
                elseif stmt isa Expr
                    if callee.f !== nothing
                        if (callee.f === Core.getfield || callee.f === Base.getfield) &&
                           length(args) >= 2
                            obj = args[1]
                            fld = Operand(_unwrap_quote(_raw(args[2])))
                            if _raw(obj) isa SSAValue && _raw(fld) isa Int &&
                               get(ssa_acts, _id(obj), ACT_CONST) != ACT_CONST
                                if !(_id(obj) in useful_ssas)
                                    push!(useful_ssas, _id(obj))
                                    changed = true
                                end
                                fields = get!(Set{Int}, useful_cf_fields, _id(obj))
                                if !(_int(fld) in fields)
                                    push!(fields, _int(fld))
                                    changed = true
                                end
                            else
                                changed |= _mark_val_useful!(
                                    obj, arg_acts, ssa_acts, ba_acts, ssa_roots,
                                    ba_roots, useful_ssas, useful_bas, useful_roots)
                            end
                        else
                            for a in args
                                changed |= _mark_val_useful!(
                                    a, arg_acts, ssa_acts, ba_acts, ssa_roots,
                                    ba_roots, useful_ssas, useful_bas, useful_roots)
                            end
                        end
                    elseif stmt.head === :new || stmt.head === :splatnew
                        for k in 2:length(stmt.args)
                            changed |= _mark_val_useful!(
                                Operand(stmt.args[k]), arg_acts, ssa_acts, ba_acts, ssa_roots,
                                ba_roots, useful_ssas, useful_bas, useful_roots)
                        end
                    else
                        for a in _operands(stmt.args)
                            changed |= _mark_val_useful!(
                                a, arg_acts, ssa_acts, ba_acts, ssa_roots,
                                ba_roots, useful_ssas, useful_bas, useful_roots)
                        end
                    end
                end
            end
        end
    end
    return changed
end

function _downgrade_unuseful!(
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        useful_ssas::Set{Int},
        useful_bas::Set{Int},
        useful_roots::Set{IRKey}
)
    for (idx, act) in ssa_acts
        act == ACT_CONST && continue
        if !(idx in useful_ssas)
            is_useful_alias = false
            if act == ACT_DUPLICATED || act == ACT_MIXED
                for r in _get_roots(Operand(SSAValue(idx)), ssa_roots, ba_roots)
                    if r in useful_roots
                        is_useful_alias = true
                        break
                    end
                end
            end
            if !is_useful_alias
                ssa_acts[idx] = ACT_CONST
            end
        end
    end
    for (id, act) in ba_acts
        act == ACT_CONST && continue
        if !(id in useful_bas)
            is_useful_alias = false
            if act == ACT_DUPLICATED || act == ACT_MIXED
                for r in get(ba_roots, id, IRKey[_barg_key(id)])
                    if r in useful_roots
                        is_useful_alias = true
                        break
                    end
                end
            end
            if !is_useful_alias
                ba_acts[id] = ACT_CONST
            end
        end
    end
    return nothing
end

#=============================================================================
 Pass 3: TBR (To-Be-Recorded) Analysis
=============================================================================#

const _LINEAR_OPS = let s = _functions([
        Base.:+, Base.:-, Base.sum, Base.copy, Base.deepcopy,
        Base.transpose, LinearAlgebra.transpose,
        Base.adjoint, LinearAlgebra.adjoint,
        Base.view, Base.maybeview, Base.reshape, Base.vec,
        Core.tuple, Core.getfield, Base.getfield,
        Base.real, Base.imag, Base.conj, Base.complex, Base.float,
        Base.convert, Base.promote, Base.identity,
        Core.Intrinsics.add_float, Core.Intrinsics.sub_float, Core.Intrinsics.neg_float,
        Core.Intrinsics.fptrunc, Core.Intrinsics.fpext,
        Core.Intrinsics.sitofp, Core.Intrinsics.uitofp
    ])
    _add_if_defined!(s, Core.Intrinsics, :add_float_fast)
    _add_if_defined!(s, Core.Intrinsics, :sub_float_fast)
    _add_if_defined!(s, Core.Intrinsics, :neg_float_fast)
    s
end

const _BILINEAR_OPS = let s = _functions([
        Base.:*, LinearAlgebra.dot,
        Core.Intrinsics.mul_float
    ])
    _add_if_defined!(s, Core.Intrinsics, :mul_float_fast)
    s
end

const _DIV_OPS = let s = _functions([
        Base.:/, Core.Intrinsics.div_float
    ])
    _add_if_defined!(s, Core.Intrinsics, :div_float_fast)
    s
end

const _NONLINEAR_UNARY_OPS = let s = _functions([
        Base.sin, Base.cos, Base.tan, Base.sec, Base.csc, Base.cot,
        Base.sinpi, Base.cospi, Base.tanpi,
        Base.sinh, Base.cosh, Base.tanh, Base.asin, Base.acos, Base.atan,
        Base.asinh, Base.acosh, Base.atanh,
        Base.exp, Base.exp2, Base.exp10, Base.expm1,
        Base.log, Base.log2, Base.log10, Base.log1p,
        Base.sqrt, Base.cbrt, Base.abs, Base.abs2, Base.inv, Base.sign,
        Base.rad2deg, Base.deg2rad,
        Core.Intrinsics.sqrt_llvm, Core.Intrinsics.abs_float
    ])
    for sym in (:sin_fast, :cos_fast, :tan_fast, :exp_fast, :exp2_fast, :exp10_fast,
        :log_fast, :log2_fast, :log10_fast)
        _add_if_defined!(s, Base.Math, sym)
    end
    s
end

@inline function _mark_tbr!(
        val::Operand,
        tbr_ssas::Set{Int},
        tbr_bas::Set{Int},
        for_iv_ids::Set{Int},
        dead_throw_ssas::Set{Int}
)
    if _raw(val) isa PiNode
        _mark_tbr!(_pi_val(val), tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
    elseif _raw(val) isa SSAValue
        if !(_id(val) in dead_throw_ssas)
            push!(tbr_ssas, _id(val))
        end
    elseif _raw(val) isa BlockArgument
        if !(_id(val) in for_iv_ids)
            push!(tbr_bas, _id(val))
        end
    end
    return nothing
end

function _tbr_block!(
        block::Block,
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        for_iv_ids::Set{Int},
        dead_throw_ssas::Set{Int},
        tbr_ssas::Set{Int},
        tbr_bas::Set{Int}
)
    for inst in instructions(block)
        idx = inst.ssa_idx
        idx in dead_throw_ssas && continue
        stmt = _statement(inst)

        if stmt isa ControlFlowOp
            _walk_child_blocks(
                b -> _tbr_block!(b, arg_acts, ssa_acts, ba_acts, for_iv_ids,
                    dead_throw_ssas, tbr_ssas, tbr_bas),
                stmt)
            continue
        end

        stmt_act = get(ssa_acts, idx, ACT_CONST)
        callee, args = extract_call_target(stmt)
        callee.f === nothing && continue
        is_inactive_call(stmt) && continue

        if (callee.f === Core.ifelse || callee.f === Base.ifelse) && length(args) >= 3
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            a3 = _val_activity(args[3], arg_acts, ssa_acts, ba_acts)
            if a2 != ACT_CONST || a3 != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif callee.f === Core.getfield && length(args) >= 2 &&
               !(_raw(args[2]) isa Union{Int,QuoteNode})
            # Tuple indexed at run time
            stmt_act != ACT_CONST &&
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)

        elseif callee in _LINEAR_OPS
            # Linear ops do NOT require active value operands to be recorded
            continue

        elseif callee in _BILINEAR_OPS
            if length(args) == 2
                a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
                a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
                a2 != ACT_CONST &&
                    _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                a1 != ACT_CONST &&
                    _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            elseif length(args) > 2 && stmt_act != ACT_CONST
                # N-ary * (e.g. a * b * c): mark operands whose partners are active
                n_act = count(
                    (a) -> _val_activity(a, arg_acts, ssa_acts, ba_acts) !=
                           ACT_CONST, args)
                for a in args
                    aa = _val_activity(a, arg_acts, ssa_acts, ba_acts)
                    if (aa == ACT_CONST && n_act >= 1) || (aa != ACT_CONST && n_act >= 2)
                        _mark_tbr!(a, tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                    end
                end
            end

        elseif (callee.f === Base.fma || callee.f === Base.muladd ||
                callee.f === Core.Intrinsics.fma_float) && length(args) >= 3
            a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            a2 != ACT_CONST &&
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            a1 != ACT_CONST &&
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            # args[3] is additive (linear), not TBR

        elseif callee.f === LinearAlgebra.mul! && length(args) >= 3
            c_act = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            if c_act != ACT_CONST
                a_act = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
                b_act = _val_activity(args[3], arg_acts, ssa_acts, ba_acts)
                b_act != ACT_CONST &&
                    _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                a_act != ACT_CONST &&
                    _mark_tbr!(args[3], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                if length(args) >= 4
                    _mark_tbr!(args[4], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
                if length(args) >= 5
                    _mark_tbr!(args[5], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
            end

        elseif callee in _DIV_OPS && length(args) >= 2
            a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            if a1 != ACT_CONST || a2 != ACT_CONST
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end
            if a2 != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif callee.f === Base.:(\) && length(args) >= 2
            a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            if a1 != ACT_CONST || a2 != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end
            if a1 != ACT_CONST
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif callee in _NONLINEAR_UNARY_OPS && length(args) == 1
            if _val_activity(args[1], arg_acts, ssa_acts, ba_acts) != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif (callee.f === Base.:(^) ||
                (isdefined(Base.Math, :pow_llvm) && callee.f === Base.Math.pow_llvm)) &&
               length(args) >= 2
            a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            if a1 != ACT_CONST || a2 != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end
            if a1 != ACT_CONST
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif (callee.f === Base.atan || callee.f === Base.hypot ||
                callee.f === Base.max ||
                callee.f === Base.min || callee.f === Base.log ||
                callee.f === Core.Intrinsics.max_float ||
                callee.f === Core.Intrinsics.min_float ||
                callee.f === Core.Intrinsics.copysign_float ||
                callee.f === Base.copysign || callee.f === Base.flipsign) &&
               length(args) >= 2
            a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            if a1 != ACT_CONST || a2 != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif callee.f === Base.clamp && length(args) >= 3
            a1 = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            a2 = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            a3 = _val_activity(args[3], arg_acts, ssa_acts, ba_acts)
            if a1 != ACT_CONST || a2 != ACT_CONST || a3 != ACT_CONST
                _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                _mark_tbr!(args[3], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif callee.f === Base.getindex && length(args) >= 2
            arr_act = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            if arr_act != ACT_CONST || stmt_act != ACT_CONST
                for k in 2:length(args)
                    _mark_tbr!(args[k], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
                if _raw(args[1]) isa BlockArgument
                    _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
            end

        elseif callee.f === Base.setindex! && length(args) >= 3
            arr_act = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            val_act = _val_activity(args[2], arg_acts, ssa_acts, ba_acts)
            if arr_act != ACT_CONST || val_act != ACT_CONST
                for k in 3:length(args)
                    _mark_tbr!(args[k], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
                if _raw(args[1]) isa BlockArgument
                    _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
            end

        elseif isdefined(Core, :memoryrefnew) && callee.f === Core.memoryrefnew &&
               length(args) >= 2
            ref_act = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            if ref_act != ACT_CONST || stmt_act != ACT_CONST
                _mark_tbr!(args[2], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
            end

        elseif ((isdefined(Core, :memoryrefget) && callee.f === Core.memoryrefget) ||
                (isdefined(Core, :memoryrefset!) && callee.f === Core.memoryrefset!)) &&
               !isempty(args)
            ref_act = _val_activity(args[1], arg_acts, ssa_acts, ba_acts)
            val_act = (isdefined(Core, :memoryrefset!) && callee.f === Core.memoryrefset! &&
                       length(args) >= 2) ?
                      _val_activity(args[2], arg_acts, ssa_acts, ba_acts) : ACT_CONST
            if ref_act != ACT_CONST || val_act != ACT_CONST || stmt_act != ACT_CONST
                if _raw(args[1]) isa BlockArgument
                    _mark_tbr!(args[1], tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
            end

        elseif (callee.f === Base.maximum || callee.f === Base.minimum ||
                callee.f === LinearAlgebra.det) && length(args) == 1
            if stmt_act != ACT_CONST
                push!(tbr_ssas, idx)
            end

        elseif callee.f === Base.fill! || callee.f === Base.copyto!
            # Adjoint only needs indices/sizes, not overwritten contents (handled by overwrite pass)
            continue

        else
            # Non-primitive call / EnzymeRules / ChainRules / GPU rules:
            # conservatively mark the local operands if statement or any operand is active
            any_act = stmt_act != ACT_CONST
            if !any_act
                for a in args
                    if _val_activity(a, arg_acts, ssa_acts, ba_acts) != ACT_CONST
                        any_act = true
                        break
                    end
                end
            end
            if any_act
                # The constant operands too: the derivative of the others depends on them
                for a in args
                    _val_activity(a, arg_acts, ssa_acts, ba_acts) == ACT_DUPLICATED &&
                        !(_raw(a) isa BlockArgument) && continue
                    _mark_tbr!(a, tbr_ssas, tbr_bas, for_iv_ids, dead_throw_ssas)
                end
            end
        end
    end
    return nothing
end

#=============================================================================
 Pass 4: Overwrite & Aliasing Analysis
=============================================================================#

struct _MutRecord
    idx::Int
    order::Int
    loop_ids::Vector{Int}
    roots::Vector{IRKey}
end

struct _ReadRecord
    idx::Int
    order::Int
    loop_ids::Vector{Int}
    roots::Vector{IRKey}
    needs_primal::Bool
end

function _is_load(f::FuncRef)
    f.f === Base.getindex || f.f === Core.memoryrefget ||
        f.f === Core.getfield || f.f === Base.getfield
end

function _is_primal_needed_read(
        idx::Int,
        @nospecialize(stmt::Statement),
        callee::FuncRef,
        args::Vector{Operand},
        tbr_ssas::Set{Int}
)::Bool
    # A scalar load needs its primal if the loaded value itself is TBR
    _is_load(callee) && return idx in tbr_ssas
    # Linear array ops (sum, copy, view, reshape, transpose, adjoint) do not need primal array values
    callee in _LINEAR_OPS && return false
    callee in _ALIAS_CALLS && return false
    # Bilinear / division / nonlinear / mutating-source / general calls need primal
    return true
end

# The same for the memory that carries no derivative. The reverse of an operation may need the value of a constant array,
# as that of `y = x .* c` does, and the program may overwrite it afterwards.
struct _ConstantRecords
    muts::Vector{_MutRecord}
    reads::Vector{_ReadRecord}
    loads::Vector{_ReadRecord}      # of one element: its value is recorded, but a loop that is replayed reads it again
    targets::Dict{Int,Vector{Operand}}
    loops::Dict{Int,Vector{Int}}    # loops that contain each statement
    written::Set{IRKey}             # roots of all the memory written, active or not
end
function _ConstantRecords()
    _ConstantRecords(_MutRecord[], _ReadRecord[], _ReadRecord[],
        Dict{Int,Vector{Operand}}(), Dict{Int,Vector{Int}}(), Set{IRKey}())
end

function _record_constant_reads!(
        reads::Vector{_ReadRecord}, idx::Int, order::Int, loop_stack::Vector{Int},
        args::Vector{Operand}, ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}}, root_acts::Dict{IRKey,ActivityKind})
    for a in args
        # An active value, such as a `Broadcasted`, may hold constant arrays
        roots = filter(r -> get(root_acts, r, ACT_CONST) == ACT_CONST,
            _roots_vec(_get_roots(a, ssa_roots, ba_roots)))
        isempty(roots) ||
            push!(reads, _ReadRecord(idx, order, copy(loop_stack), roots, true))
    end
    return nothing
end

function _collect_reads_and_muts!(
        block::Block,
        loop_stack::Vector{Int},
        next_loop_id::Base.RefValue{Int},
        order_ref::Base.RefValue{Int},
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        root_acts::Dict{IRKey,ActivityKind},
        dead_throw_ssas::Set{Int},
        tbr_ssas::Set{Int},
        muts::Vector{_MutRecord},
        reads::Vector{_ReadRecord},
        mutated_roots::Set{IRKey},
        mutated_args::Dict{Int,Vector{Operand}},
        constants::_ConstantRecords
)
    for inst in instructions(block)
        idx = inst.ssa_idx
        idx in dead_throw_ssas && continue
        stmt = _statement(inst)

        if stmt isa ControlFlowOp
            is_loop = stmt isa Union{ForOp,WhileOp,LoopOp}
            if is_loop
                next_loop_id[] += 1
                push!(loop_stack, next_loop_id[])
            end
            _walk_child_blocks(
                b -> _collect_reads_and_muts!(b, loop_stack, next_loop_id, order_ref,
                    arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots, root_acts,
                    dead_throw_ssas, tbr_ssas, muts, reads, mutated_roots, mutated_args,
                    constants),
                stmt)
            is_loop && pop!(loop_stack)
            continue
        end

        order_ref[] += 1
        ord = order_ref[]
        isempty(loop_stack) || (constants.loops[idx] = copy(loop_stack))
        callee, args = extract_call_target(stmt)
        callee.f === nothing && continue
        is_inactive_call(stmt) && continue

        is_mut, mut_kind, targets, sources = _mutation(callee, args, idx, mutated_args)
        if is_mut
            for t in targets
                union!(constants.written, _get_roots(t, ssa_roots, ba_roots))
            end
            # Record reads of source operands (e.g. mul!(C, A, C) reads A and C!)
            stmt_active = get(ssa_acts, idx, ACT_CONST) != ACT_CONST ||
                          any(
                (t) -> _val_activity(t, arg_acts, ssa_acts, ba_acts) !=
                       ACT_CONST ||
                    _any_root_active(t, ssa_roots, ba_roots, root_acts) != ACT_CONST, targets)
            if stmt_active
                _record_constant_reads!(constants.reads, idx, ord, loop_stack,
                    haskey(mutated_args, idx) ? args : Operand[args; targets], ssa_roots, ba_roots, root_acts)
                for s in sources
                    sa = _val_activity(s, arg_acts, ssa_acts, ba_acts)
                    sra = _any_root_active(s, ssa_roots, ba_roots, root_acts)
                    if sa == ACT_DUPLICATED || sa == ACT_MIXED || sra != ACT_CONST
                        sroots = _get_roots(s, ssa_roots, ba_roots)
                        !isempty(sroots) && push!(reads,
                            _ReadRecord(idx, ord, copy(loop_stack), _roots_vec(sroots),
                                mut_kind !== :copyto! && mut_kind !== :fill!))
                    end
                end
            end
            for target in targets
                ta = join_activity(
                    _val_activity(target, arg_acts, ssa_acts, ba_acts),
                    _any_root_active(target, ssa_roots, ba_roots, root_acts)
                )
                if ta != ACT_CONST
                    troots = _get_roots(target, ssa_roots, ba_roots)
                    for r in troots
                        push!(mutated_roots, r)
                    end
                    if !isempty(troots)
                        push!(muts,
                            _MutRecord(idx, ord, copy(loop_stack), _roots_vec(troots)))
                    end
                else
                    troots = _roots_vec(_get_roots(target, ssa_roots, ba_roots))
                    if !isempty(troots)
                        push!(constants.muts,
                            _MutRecord(idx, ord, copy(loop_stack), troots))
                        push!(get!(() -> Operand[], constants.targets, idx), target)
                    end
                end
            end
        else
            # Non-mutating call: check if any duplicated/mixed operand is read with primal needed
            primal_needed = _is_primal_needed_read(idx, stmt, callee, args, tbr_ssas)
            is_load = _is_load(callee) && !isempty(args)
            is_load && _record_constant_reads!(constants.loads, idx, ord, loop_stack,
                args[1:1], ssa_roots, ba_roots, root_acts)
            # The positions of the elements too, as in `x[p]`
            get(ssa_acts, idx, ACT_CONST) == ACT_CONST ||
                _record_constant_reads!(constants.reads, idx, ord, loop_stack,
                    is_load ? args[2:end] : args, ssa_roots, ba_roots, root_acts)
            if primal_needed
                for a in args
                    aa = join_activity(
                        _val_activity(a, arg_acts, ssa_acts, ba_acts),
                        _any_root_active(a, ssa_roots, ba_roots, root_acts)
                    )
                    if aa == ACT_DUPLICATED || aa == ACT_MIXED
                        ar = _get_roots(a, ssa_roots, ba_roots)
                        !isempty(ar) &&
                            push!(reads,
                                _ReadRecord(
                                    idx, ord, copy(loop_stack), _roots_vec(ar), true))
                    end
                end
            end
        end
    end
    return nothing
end

function _collect_aliased_calls!(
        out::Set{Int}, block::Block, mutated_args, aliased::Bool,
        ssa_roots::Dict{Int,Vector{IRKey}}, ba_roots::Dict{Int,Vector{IRKey}})
    for inst in instructions(block)
        idx = inst.ssa_idx
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(
                b -> _collect_aliased_calls!(
                    out, b, mutated_args, aliased, ssa_roots, ba_roots),
                stmt)
        elseif haskey(mutated_args, idx)
            args = extract_call_target(stmt)[2]
            seen = Set{IRKey}()
            seen_arg = false
            for a in args
                roots = _get_roots(a, ssa_roots, ba_roots)
                # Within a function whose arguments may share memory, they all do
                arg_hit = aliased && any(_is_arg_key, roots)
                if (arg_hit && seen_arg) || any(r -> r in seen, roots)
                    push!(out, idx)
                end
                seen_arg |= arg_hit
                for r in roots
                    push!(seen, r)
                end
            end
        end
    end
    return nothing
end

function _compute_overwrites(
        sci::StructuredIRCode,
        arg_acts::Vector{ActivityKind},
        ssa_acts::Dict{Int,ActivityKind},
        ba_acts::Dict{Int,ActivityKind},
        ssa_roots::Dict{Int,Vector{IRKey}},
        ba_roots::Dict{Int,Vector{IRKey}},
        root_acts::Dict{IRKey,ActivityKind},
        dead_throw_ssas::Set{Int},
        tbr_ssas::Set{Int},
        mutated_args::Dict{Int,Vector{Operand}},
        aliased::Bool
)::Tuple{Set{Int},Dict{Int,Vector{Operand}},Set{IRKey},Set{IRKey}}
    muts = _MutRecord[]
    reads = _ReadRecord[]
    mutated_roots = Set{IRKey}()
    constants = _ConstantRecords()
    next_loop_id = Ref(0)
    order_ref = Ref(0)
    loop_stack = Int[]

    _collect_reads_and_muts!(
        sci.entry, loop_stack, next_loop_id, order_ref,
        arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots, root_acts,
        dead_throw_ssas, tbr_ssas, muts, reads, mutated_roots, mutated_args, constants)

    overwritten_stmts = _overwritten_before_reverse(muts, reads, aliased)
    constant_overwrites = Dict{Int,Vector{Operand}}()
    for idx in _overwritten_before_reverse(
        constants.muts, constants.reads, aliased, constants.loops)
        constant_overwrites[idx] = constants.targets[idx]
    end
    reloaded = _overwritten_before_reverse(
        constants.muts, constants.loads, aliased, constants.loops)
    for m in constants.muts, r in m.roots
        (_is_arg_key(r) || haskey(constant_overwrites, m.idx) || m.idx in reloaded) &&
            push!(mutated_roots, r)
    end
    return overwritten_stmts, constant_overwrites, mutated_roots, constants.written
end

function _overwritten_before_reverse(
        muts::Vector{_MutRecord}, reads::Vector{_ReadRecord}, aliased::Bool,
        loops::Dict{Int,Vector{Int}} = Dict{Int,Vector{Int}}())::Set{Int}
    overwritten_stmts = Set{Int}()
    for m in muts
        is_overwritten = false
        for rd in reads
            !rd.needs_primal && continue
            # Check if rd shares any root with m
            shares_root = aliased && any(_is_arg_key, m.roots) &&
                          any(_is_arg_key, rd.roots)
            for mr in m.roots
                if mr in rd.roots
                    shares_root = true
                    break
                end
            end
            shares_root || continue

            # Case 1: read occurs before mutation (reverse runs read_rev after mut_rev)
            # Case 2: both read and mutation share an enclosing loop (iteration t writes, t+1 reads)
            same_loop = false
            for lid in m.loop_ids
                # An array created by the loop is another one at each iteration
                if lid in rd.loop_ids &&
                   !all(
                    r -> _is_ssa_key(r) && lid in get(loops, r.id, Int[]), m.roots)
                    same_loop = true
                    break
                end
            end
            if rd.order < m.order || same_loop || (rd.idx == m.idx)
                is_overwritten = true
                break
            end
        end
        if is_overwritten
            push!(overwritten_stmts, m.idx)
        end
    end
    return overwritten_stmts
end

#=============================================================================
 Main Entry Point: analyze_structured_ir
=============================================================================#

"""
    analyze_structured_ir(sci::StructuredIRCode, arg_activities::Vector{ActivityKind})::AnalysisResult

Run all 4 static analyses (dead throw detection, forward+backward activity analysis,
TBR analysis, and overwrite/aliasing analysis) on a `StructuredIRCode`.
"""
function analyze_structured_ir(
        sci::StructuredIRCode,
        arg_activities::Vector{ActivityKind},
        @nospecialize(numbers::Type) = Union{};
        mutated_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        returned_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        aliased::Bool = false
)::AnalysisResult
    n_args = max(length(arg_activities), length(sci.argtypes))
    arg_acts = Vector{ActivityKind}(undef, n_args)
    for k in 1:n_args
        arg_acts[k] = k <= length(arg_activities) ? arg_activities[k] : ACT_CONST
    end

    # Pass 1: Dead throw detection
    dead_throw_ssas = Set{Int}()
    _detect_dead_throws!(dead_throw_ssas, sci.entry)

    # Alias / root map fixpoint (resolves view/reshape/transpose/adjoint/:ref/memoryrefnew chains)
    ssa_roots = Dict{Int,Vector{IRKey}}()
    ba_roots = Dict{Int,Vector{IRKey}}()
    cf_output_roots = Dict{Int,Vector{Vector{IRKey}}}()
    memory_ssas = _collect_memory_ssas(sci.entry)
    memory_args = _collect_memory_args(sci.argtypes)
    for _ in 1:32
        _build_root_map!(
            sci.entry, dead_throw_ssas, ssa_roots, ba_roots,
            cf_output_roots, memory_ssas, memory_args, returned_args) ||
            break
    end

    # Pass 2a: Forward activity fixpoint
    ssa_acts = Dict{Int,ActivityKind}()
    ba_acts = Dict{Int,ActivityKind}()
    root_acts = Dict{IRKey,ActivityKind}()
    cf_output_acts = Dict{Int,Vector{ActivityKind}}()
    for k in 1:n_args
        if arg_acts[k] == ACT_DUPLICATED || arg_acts[k] == ACT_MIXED
            root_acts[_arg_key(k)] = arg_acts[k]
        end
    end
    for _ in 1:64
        _forward_block!(
            sci.entry, arg_acts, ssa_acts, ba_acts, root_acts,
            cf_output_acts, ssa_roots, ba_roots, dead_throw_ssas, TypeRef(numbers), mutated_args) ||
            break
    end

    # Pass 2b: Backward usefulness fixpoint
    useful_ssas = Set{Int}()
    useful_bas = Set{Int}()
    useful_roots = Set{IRKey}()
    useful_cf_fields = Dict{Int,Set{Int}}()
    for k in 1:n_args
        if arg_acts[k] == ACT_DUPLICATED || arg_acts[k] == ACT_MIXED
            push!(useful_roots, _arg_key(k))
        end
    end
    ret_activity = _seed_backward_returns!(
        sci.entry, arg_acts, ssa_acts, ba_acts,
        ssa_roots, ba_roots, useful_ssas, useful_bas, useful_roots
    )
    for _ in 1:64
        _backward_block!(
            sci.entry, arg_acts, ssa_acts, ba_acts, ssa_roots, ba_roots,
            useful_ssas, useful_bas, useful_roots, useful_cf_fields, dead_throw_ssas, mutated_args) ||
            break
    end
    _downgrade_unuseful!(
        ssa_acts, ba_acts, ssa_roots, ba_roots, useful_ssas, useful_bas, useful_roots)

    # Pass 3: TBR (To-Be-Recorded) analysis
    for_iv_ids = Set{Int}()
    _collect_for_iv_args!(for_iv_ids, sci.entry)
    tbr_ssas = Set{Int}()
    tbr_bas = Set{Int}()
    _tbr_block!(
        sci.entry, arg_acts, ssa_acts, ba_acts,
        for_iv_ids, dead_throw_ssas, tbr_ssas, tbr_bas
    )

    # Pass 4: Overwrite & aliasing analysis
    overwritten_stmts, constant_overwrites, mutated_roots, written_roots = _compute_overwrites(
        sci, arg_acts, ssa_acts, ba_acts,
        ssa_roots, ba_roots, root_acts, dead_throw_ssas, tbr_ssas, mutated_args, aliased
    )
    aliased_calls = Set{Int}()
    mutating_calls = Set{Int}(idx
    for (idx, targets) in mutated_args
    if any(
        (@nospecialize(t)) -> _val_activity(Operand(t), arg_acts, ssa_acts, ba_acts) !=
                              ACT_CONST,
        targets))
    _collect_aliased_calls!(
        aliased_calls, sci.entry, mutated_args, aliased, ssa_roots, ba_roots)

    return AnalysisResult(
        arg_acts,
        ssa_acts,
        ba_acts,
        ret_activity,
        tbr_ssas,
        tbr_bas,
        overwritten_stmts,
        mutated_roots,
        dead_throw_ssas,
        mutating_calls,
        constant_overwrites,
        aliased_calls,
        written_roots
    )
end
