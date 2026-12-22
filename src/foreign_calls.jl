#=============================================================================
 Derivatives that would be lost silently

 The code behind a `ccall` is unknown: when it may read or write a value that depends on the differentiated arguments,
 the derivative would be lost silently. This is checked before the code is differentiated. The activities are not
 enough: a value that is only used by a foreign call is constant for them, and so is a pointer. The same goes for the
 bits of a number read as an integer.
=============================================================================#

# These return an address, or an integer that changes by jumps with the values inside (`memcmp`, like any comparison):
# there is no derivative to lose
const _HARMLESS_FOREIGN_CALLS = (
    :jl_value_ptr, :jl_object_id, :jl_type_hash, :memcmp, :jl_string_ptr, :jl_array_ptr)

_carries_derivative(T::TypeRef) = (T = TypeRef(widen_type(T.type));
T.type <: Ptr || !_inactive(T.type))

"""
    _lost_derivatives(sci, active_args, seeds, dead, arg_types, ssa_types) -> Dict{Int,String}

The statements that lose a derivative, with their description: foreign calls on values that depend on the active
arguments, numbers rebuilt from the bits of such values and, in `reverse` mode, accesses through a pointer and calls of functions that are only known when the program runs. `seeds` are statements already known to be active.
"""
function _lost_derivatives(sci::StructuredIRCode, active_args, seeds, dead::Set{Int},
        arg_types::TypeList, ssa_types::TypeMap; reverse::Bool = false)
    lost = Dict{Int,String}()
    defs = _collect_defs!(Dict{Int,Statement}(), sci.entry)
    suspects = [idx
                for (idx, stmt) in defs
                if !(idx in dead) &&
                   (_is_unknown_foreign_call(stmt) || _is_llvmcall(stmt) ||
                    (reverse && _is_pointer_access(stmt)) ||
                    (reverse && _is_pointer_passing_call(stmt, arg_types, ssa_types)) ||
                    (reverse && _is_hidden_call(stmt, arg_types, ssa_types)) ||
                    (reverse && _reads_hidden(
                        stmt, TypeRef(get(ssa_types, idx, Any)), arg_types, ssa_types)) ||
                    _rebuilds_number(stmt, get(ssa_types, idx, Any)))]
    isempty(suspects) && return lost
    depends = Set{Int}(seeds)   # values that depend on the active arguments
    type_of(o::Operand) = _orig_type(o, arg_types, ssa_types).type
    function is_active(o::Operand)
        v = unwrap(o)
        v isa Argument && return active_args[v.n]
        v isa SSAValue && return v.id in depends
        return v isa BlockArgument && !isempty(depends) &&
               _carries_derivative(TypeRef(v.type))
    end
    n = -1
    while n != length(depends)
        n = length(depends)
        for (idx, stmt) in defs
            idx in dead && continue
            if stmt isa ControlFlowOp
                inner = _collect_defs!(
                    Dict{Int,Statement}(), _child_blocks(stmt))
                any(in(depends), keys(inner)) && push!(depends, idx)
                continue
            end
            call = _extract_call(stmt)
            f, args = call.fn, call.args
            vals = stmt isa Expr ? _operands(stmt.args) :
                   stmt isa PiNode ? Operand[Operand(stmt.val)] : Operand[stmt::Operand]
            any(is_active, vals) || continue
            T = TypeRef(widen_type(get(ssa_types, idx, Any)))
            if _carries_derivative(T) || f.f === Core.Intrinsics.bitcast ||
               (_holds_digits(T) && any(args) do a
                   is_active(a) &&
                       (_is_boxed_number(TypeRef(type_of(a))) ||
                        _holds_digits(TypeRef(type_of(a))))
               end) ||
               (f.f isa Core.IntrinsicFunction && T.type !== Bool &&
                any(a -> is_active(a) && type_of(a) <: Union{Integer,Ptr}, args))
                push!(depends, idx)
            end
            # Writing an active value in an array makes it active, and what it is a part of
            if f.f !== nothing && !isempty(args) &&
               _has_known_targets(f)
                _mark_memory!(depends, args[1], defs, ssa_types)
            end
        end
    end
    for idx in suspects
        if reverse && _reads_hidden(
            defs[idx], TypeRef(get(ssa_types, idx, Any)), arg_types, ssa_types)
            for a in _statement_operands(defs[idx])
                is_active(a) && _hides_activity(TypeRef(type_of(a))) || continue
                lost[idx] = _hidden_message(TypeRef(type_of(a)))
                break
            end
            haskey(lost, idx) && continue
        end
        defs[idx] isa Expr || continue
        stmt = defs[idx]::Expr
        llvm = _is_llvmcall(stmt)
        if llvm || stmt.head === :foreigncall
            active = filter(is_active, _operands(stmt.args[(llvm ? 5 : 6):end]))
            isempty(active) && continue
            # Numbers passed by value to a call that returns no number: no derivative
            _carries_derivative(TypeRef(get(ssa_types, idx, Any))) ||
                any(a -> !isbitstype(type_of(a)) || type_of(a) <: Ptr, active) || continue
            lost[idx] = llvm ? "a `llvmcall`" :
                        "the foreign call `$(_foreigncall_name(stmt))`"
        elseif _is_hidden_call(stmt, arg_types, ssa_types)
            any(a -> is_active(a) && _carries_derivative(TypeRef(type_of(a))),
                _operands(stmt.args)) &&
                (lost[idx] = "a call that is only known when the program runs (a function or \
                    arguments whose types are not inferred: a variable that is assigned again after \
                    being captured, a global that is not `const`, a `Vector{Any}`...)")
        elseif _is_pointer_access(stmt)
            any(is_active, _operands(stmt.args[2:end])) &&
                (lost[idx] = "a memory access through a pointer")
        elseif _is_pointer_passing_call(stmt, arg_types, ssa_types)
            cargs = _extract_call(stmt).args
            any(a -> is_active(a) && type_of(a) <: Ptr, cargs) &&
                (lost[idx] = "a call that operates on a raw pointer")
        elseif any(a -> is_active(a) && type_of(a) <: Integer, _operands(stmt.args[2:end]))
            lost[idx] = "a number rebuilt from the bits of another one (`reinterpret`)"
        end
    end
    return lost
end

# Types that may hold the digits of a `BigFloat`, which are integers
function _holds_digits(T::TypeRef)
    T.type isa DataType &&
        T.type <: Union{
            Core.GenericMemory,Core.GenericMemoryRef,Base.MPFR.BigFloatData}
end

function _is_unknown_foreign_call(@nospecialize(stmt::Statement))
    stmt isa Expr && stmt.head === :foreigncall &&
        !(_foreigncall_name(stmt) in _HARMLESS_FOREIGN_CALLS)
end
function _is_llvmcall(@nospecialize(stmt::Statement))
    _extract_call(stmt).fn.f === Core.Intrinsics.llvmcall
end
function _is_pointer_access(@nospecialize(stmt::Statement))
    f = _extract_call(stmt).fn
    return f.f === Core.Intrinsics.pointerref || f.f === Core.Intrinsics.pointerset
end
function _is_pointer_passing_call(
        @nospecialize(stmt::Statement), arg_types::TypeList, ssa_types::TypeMap)
    call = _extract_call(stmt)
    f, args = call.fn, call.args
    (f.f === nothing || f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction) &&
        return false
    (f.f === Base.unsafe_convert || f.f === Base.cconvert || f.f === Base.convert ||
     f.f === Base.pointer || f.f === Base.unsafe_wrap || is_inactive_call(stmt)) &&
        return false
    return any(a -> widen_type(_orig_type(a, arg_types, ssa_types).type) <: Ptr, args)
end
function _is_hidden_call(
        @nospecialize(stmt::Statement), arg_types::TypeList, ssa_types::TypeMap)
    call = _extract_call(stmt)
    f, callee = call.fn, call.callee
    return _hides_callee(f, callee, arg_types, ssa_types) && !is_inactive_call(stmt)
end
# Reverse mode deduces the activity of a value from its type. It takes the values of an abstract type of the user for
# constants, and those of a struct that has no other field, although they may hold numbers.
function _hides_activity(T::TypeRef)::Bool
    T = TypeRef(widen_type(T.type))
    (T.type === Union{} || _inactive(T.type) || _activity(T.type) != ACT_CONST) &&
        return false
    Base.isconcretetype(T.type) || return true
    # A type that contains itself is never `ACT_CONST`: this ends
    return isstructtype(T.type) && any(_hides_activity, _field_types(T.type))
end
function _hidden_message(T::TypeRef)
    "a value of type `$(T.type)` that depends on the differentiated arguments: reverse mode \
finds the numbers of a value from its type, and this one is abstract or has fields of an abstract type"
end

function _statement_operands(@nospecialize(stmt::Statement))
    stmt isa PiNode ? Operand[Operand(stmt.val)] :
    stmt isa Expr ? _extract_call(stmt).args : Operand[]
end
# Whether `stmt` may use the numbers of such a value: a call, or an access that finds a type with a derivative in it.
# Storing it or comparing it does not lose anything by itself.
function _reads_hidden(@nospecialize(stmt::Statement), T::TypeRef,
        arg_types::TypeList, ssa_types::TypeMap)
    any(a -> _hides_activity(_orig_type(a, arg_types, ssa_types)),
        _statement_operands(stmt)) || return false
    if stmt isa Expr
        fn = _extract_call(stmt).fn
        (stmt.head === :new || is_inactive_call(stmt)) && return false
        fn.f === nothing || fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction ||
            return true
    end
    T = TypeRef(widen_type(T.type))
    return T.type !== Union{} && _activity(T.type) != ACT_CONST
end
function _rebuilds_number(@nospecialize(stmt::Statement), @nospecialize(T))
    f = _extract_call(stmt).fn.f
    return f === Core.Intrinsics.bitcast && widen_type(T) <: AbstractFloat
end

function _check_lost_derivatives(sci::StructuredIRCode, analysis::AnalysisResult,
        arg_activities, arg_types::TypeList, ssa_types::TypeMap)
    seeds = Int[idx for (idx, act) in analysis.ssa_activities if act != ACT_CONST]
    lost = _lost_derivatives(sci, Bool[act != ACT_CONST for act in arg_activities], seeds,
        analysis.dead_throw_ssas, arg_types, ssa_types; reverse = true)
    isempty(lost) && return nothing
    # The first one of the code: the others may be its consequences
    throw(ArgumentError("IRDiff reverse mode cannot differentiate $(lost[minimum(keys(lost))]). Define an \
        `EnzymeRules.reverse` or `ChainRulesCore.rrule` rule for the function that contains it."))
end

function _collect_defs!(defs::Dict{Int,Statement}, blocks::Vector{Block})
    foreach(b -> _collect_defs!(defs, b), blocks)
    return defs
end
function _mark_memory!(
        depends::Set{Int}, o::Operand, defs::Dict{Int,Statement}, ssa_types::TypeMap)
    v = unwrap(o)
    v isa SSAValue || return nothing
    v.id in depends && return nothing
    _carries_derivative(TypeRef(get(ssa_types, v.id, Any))) || return nothing
    push!(depends, v.id)
    stmt = get(defs, v.id, nothing)
    stmt isa PiNode && return _mark_memory!(depends, Operand(stmt.val), defs, ssa_types)
    stmt isa Expr || return nothing
    call = _extract_call(stmt)
    f, args = call.fn, call.args
    if stmt.head === :new || f.f isa Core.Builtin ||
       (f.f !== nothing && _is_alias_call(f, args))
        foreach(a -> _mark_memory!(depends, a, defs, ssa_types), _operands(stmt.args))
    end
    return nothing
end

#=============================================================================
 Semantic handlers for specific runtime intrinsics

 Default, aligned on Enzyme: an active foreign call whose semantics are not
 known is an explicit error — including `jl_*` internals. No exemption is
 based on a name prefix alone: each handler below names ONE exact intrinsic,
 documents its semantics and the Julia signature it matches (version-
 sensitive signatures are isolated here), and reasons on the REAL activity of
 its arguments and result. Anything not listed here, or whose signature does
 not match, keeps the default error — never a silently wrong derivative.

 Decisions returned to the caller:
   :error — compile-time `ArgumentError` (the default);
   :lazy  — the result is provably inactive, so no derivative can flow through
            it, but the call still reads opaque memory: the caller keeps the
            pre-existing runtime-lazy throw, which fires if the path is
            executed with active operands.

 This table serves the forward-mode compile-time guard
 (`_forward_foreigncall!`, src/forward.jl). The reverse mode keeps its
 pre-existing compile-time check `_check_lost_derivatives` above, which
 already enforces the same default; no existing test reaches these intrinsics
 on an active reverse path, so the reverse side needs no handler today.
=============================================================================#

"""
    _active_foreigncall_decision(name, typ, operand_has_tangent, sig_ok) -> Symbol

Decision for an active foreign call flagged by the dependency analysis
(`_lost_derivatives`): `:error` (compile-time error, the default) or `:lazy`
(keep the runtime-lazy throw). `typ` is the `TypeRef` of the result,
`operand_has_tangent` one Bool per VALUE operand (the `foreigncall` metadata
fields are excluded), and `sig_ok` whether the declared signature field matched
the version-pinned signature (checked at the call site, see `_svec_sig_ok`).
All parameters are concretely typed on purpose: the compiler part must stay
statically analysable (test/static.jl), so open IR values are inspected at the
call site and only concrete data crosses this boundary.
"""
function _active_foreigncall_decision(name::Symbol, typ::TypeRef,
        operand_has_tangent::Vector{Bool}, sig_ok::Bool)::Symbol
    # --- jl_eqtable_nextind(table, i) ----------------------------------------
    # Base `iddict.jl`, `_oidd_nextind` — signature matched against Julia 1.13:
    #     ccall(:jl_eqtable_nextind, Csize_t, (Any, Csize_t), a, i)
    # Semantics: returns the index of the next occupied slot of an `IdDict`
    # table, or -1 when the iteration is over. It reads only the table's slot
    # OCCUPANCY — never the bits of the stored keys or values — and its result
    # is an integer index, an inactive type: no derivative can flow through
    # the result. The stored values are fetched afterwards by separate
    # `getindex` calls on the table memory (`d.ht[idx + 1]` in
    # `Base.iterate(::IdDict)`), which the AD analyzes independently.
    # Needed because second-order differentiation compiles the `IdDict` shadow
    # machinery with the outer forward pass (test/dict_bigfloat.jl "IdDict:
    # arrays as keys and values"), where the call sits in paths that are not
    # executed for the tested inputs.
    # Activity reasoning: the result must be an inactive integer and only the
    # table operand (the first value operand) may carry a tangent — the slot
    # index is an integer, which never carries one. The table itself may be
    # active: the intrinsic reads occupancy only, and because the call still
    # reads opaque memory the runtime-lazy throw is kept (`:lazy`), so an
    # executed active call still errors explicitly. Any other signature
    # (unknown declared argtypes, non-integer result or active index) → :error.
    if name === :jl_eqtable_nextind
        activity_ok = typ.type isa DataType && typ.type <: Integer &&
                      !isempty(operand_has_tangent) &&
                      _only_first_tangent(operand_has_tangent)
        return sig_ok && activity_ok ? :lazy : :error
    end
    # Default, aligned on Enzyme: unknown semantics → explicit error.
    return :error
end

# Only the first value operand (the table) may carry a tangent: the slot index
# is an integer, which never carries one. Concrete signature on purpose (see
# `_active_foreigncall_decision`).
function _only_first_tangent(flags::Vector{Bool})::Bool
    for i in 2:length(flags)
        flags[i] && return false
    end
    return true
end

# Declared argtypes of `jl_eqtable_nextind`, matched against Julia 1.13
# (`ccall(:jl_eqtable_nextind, Csize_t, (Any, Csize_t), a, i)` in Base iddict.jl;
# `Csize_t` is the portable alias). Called at the call site only after an
# `isa Core.SimpleVector` check, so dispatch always sees a concrete
# `SimpleVector`; any other signature field is unknown → the call site passes
# `sig_ok = false` → `:error` (never a silently wrong derivative).
function _svec_sig_ok(sv::Core.SimpleVector)::Bool
    return length(sv) == 2 && sv[1] === Any && sv[2] === Csize_t
end
