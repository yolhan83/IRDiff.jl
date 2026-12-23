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

# Functions of BLAS and LAPACK (solves with a factorization) that only write into the last array of numbers that they
# receive, and those that write into none
const _BLAS_WRITES_LAST = r"^(cblas_)?[sdcz]((ge|sy|he|tr)mm|trsm|(sy|he)r2?k|(ge|gb|sy|sb|sp|he|hb|hp|tr|tb|tp)mv|(tr|tb|tp)sv|ger[cu]?|(sy|sp|he|hp)r2?|axpb?y|copy|lacpy|d?scal|(ge|gb|gt|po|pt|sy|he|tr|tb)trs)_?(64_)?$"
const _BLAS_READS = r"^(cblas_)?(i?[sdcz]|dz|sc)(dot|dotc|dotu|dotc_sub|dotu_sub|nrm2|asum|amax)_?(64_)?$"
# The arrays that a function of BLAS or LAPACK writes into. Those of another library are unknown.
function _blas_outputs(stmt::Expr)::Vector{Operand}
    occursin("blastrampoline", _show_string(stmt.args[1])) || return Operand[]
    name = String(_foreigncall_name(stmt)::Symbol)
    occursin(_BLAS_READS, name) && return Operand[]
    types, last_only = stmt.args[3]::Core.SimpleVector, occursin(_BLAS_WRITES_LAST, name)
    pointers = Operand[]
    for k in 1:length(types)
        T = TypeRef(types[k])
        T.type isa Type &&
            T.type <: (last_only ? Ptr{<:Union{AbstractFloat,Complex}} : Ptr) &&
            push!(pointers, Operand(stmt.args[5 + k]))
    end
    return last_only && !isempty(pointers) ? pointers[end:end] : pointers
end

_carries_derivative(T::TypeRef) = (T = TypeRef(widen_type(T.type));
T.type <: Ptr || !_inactive(T.type))

"""
    _lost_derivatives(sci, active_args, seeds, dead, arg_types, ssa_types) -> Dict{Int,String}

The statements that lose a derivative, with their description: foreign calls on values that depend on the active
arguments, numbers rebuilt from the bits of such values and, in `reverse` mode, accesses through a pointer and calls of functions that are only known when the program runs. `seeds` are statements already known to be active.
"""
function _lost_derivatives(sci::StructuredIRCode, active_args, seeds, dead::Set{Int},
        arg_types::TypeList, ssa_types::TypeMap; reverse::Bool = false,
        mutated_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        closed_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}())
    lost = Dict{Int,String}()
    s = _LossSearch(Bool[a for a in active_args], Set{Int}(seeds),
        _collect_defs!(Dict{Int,Statement}(), sci.entry), arg_types, ssa_types, reverse,
        mutated_args, closed_args)
    suspects = Int[id for (id, stmt) in s.defs
                   if !(id in dead) && _may_lose(s, id, stmt)]
    isempty(suspects) && return lost
    _find_dependents!(s, dead)
    for id in suspects
        message = _loss_message(s, id, s.defs[id])
        message === nothing || (lost[id] = message)
    end
    return lost
end

struct _LossSearch
    active_args::Vector{Bool}
    depends::Set{Int}               # values that depend on the active arguments
    defs::Dict{Int,Statement}
    arg_types::TypeList
    ssa_types::TypeMap
    reverse::Bool
    mutated_args::Dict{Int,Vector{Operand}}     # see `collect_call_effects`
    closed_args::Dict{Int,Vector{Operand}}
end
_orig_type(s::_LossSearch, a::Operand) = _orig_type(a, s.arg_types, s.ssa_types)
_type_of_result(s::_LossSearch, id::Int) = TypeRef(get(s.ssa_types, id, Any))
function _is_active(s::_LossSearch, a::Operand)::Bool
    v = unwrap(a)
    v isa Argument && return s.active_args[v.n]
    v isa SSAValue && return v.id in s.depends
    return v isa BlockArgument && !isempty(s.depends) &&
           _carries_derivative(TypeRef(v.type))
end

function _may_lose(s::_LossSearch, id::Int, @nospecialize(stmt::Statement))::Bool
    T = _type_of_result(s, id)
    (_is_unknown_foreign_call(stmt) || _is_llvmcall(stmt) || _is_atomic_update(stmt) ||
     _makes_task(stmt) || _gives_tasks(stmt, T) || _sets_task_value(stmt) ||
     _written_bits(s, id, stmt) !== nothing) &&
        return true
    s.reverse &&
        (_is_pointer_access(stmt) ||
         _is_pointer_passing_call(stmt, s.arg_types, s.ssa_types) ||
         _is_hidden_call(stmt, s.arg_types, s.ssa_types) ||
         _reads_hidden(stmt, T, s.arg_types, s.ssa_types)) && return true
    return _rebuilds_number(stmt, T.type)
end

function _find_dependents!(s::_LossSearch, dead::Set{Int})
    n = -1
    while n != length(s.depends)
        n = length(s.depends)
        for (id, stmt) in s.defs
            id in dead && continue
            if stmt isa ControlFlowOp
                inner = _collect_defs!(Dict{Int,Statement}(), _child_blocks(stmt))
                any(in(s.depends), keys(inner)) && push!(s.depends, id)
                continue
            end
            (; fn, args) = _extract_call(stmt)
            vals = stmt isa Expr ? _operands(stmt.args) :
                   stmt isa PiNode ? Operand[Operand(stmt.val)] : Operand[stmt::Operand]
            any(a -> _is_active(s, a), vals) || continue
            _passes_on(s, id, fn, args) && push!(s.depends, id)
            # Writing an active value in an array makes it active, and what it is a part of
            targets = haskey(s.mutated_args, id) ?
                      _open_targets(s.closed_args, id, s.mutated_args[id]) :
                      fn.f !== nothing && _has_known_targets(fn) ? _known_target(fn, args) :
                      continue
            for t in targets
                _mark_memory!(s.depends, t, s.defs, s.ssa_types)
            end
        end
    end
    return nothing
end
# Whether the result of the call depends on its active arguments
function _passes_on(s::_LossSearch, id::Int, fn::FuncRef, args::Vector{Operand})::Bool
    T = TypeRef(widen_type(_type_of_result(s, id).type))
    (_carries_derivative(T) || _views_bits(T) || fn.f === Core.Intrinsics.bitcast) &&
        return true
    active = _map_types(a -> _orig_type(s, a).type, filter(a -> _is_active(s, a), args))
    _holds_digits(T) && any(A -> _is_boxed_number(A) || _holds_digits(A), active) &&
        return true
    return fn.f isa Core.IntrinsicFunction && T.type !== Bool &&
           any(A -> A.type <: Union{Integer,Ptr}, active)
end

# What the statement loses, `nothing` when it does not receive a value that depends on the active arguments
function _loss_message(
        s::_LossSearch, id::Int, @nospecialize(stmt::Statement))::Union{Nothing,String}
    R = _type_of_result(s, id)
    if s.reverse && _reads_hidden(stmt, R, s.arg_types, s.ssa_types)
        for a in _statement_operands(stmt)
            _is_active(s, a) && _hides_activity(_orig_type(s, a)) &&
                return _hidden_message(_orig_type(s, a))
        end
    end
    stmt isa Expr || return nothing
    function active_types(args)
        _map_types(
            a -> _orig_type(s, a).type, filter(a -> _is_active(s, a), args))
    end
    if _is_atomic_update(stmt)
        args = _extract_call(stmt).args
        number = any(a -> _carries_derivative(_orig_type(s, a)), args[2:end])
        return number && any(a -> _is_active(s, a), args) ?
               "an atomic update (`$(_extract_call(stmt).fn.f)`)" : nothing
    end
    if _makes_task(stmt) || _gives_tasks(stmt, R)
        return any(a -> _is_active(s, a), _operands(stmt.args)) ?
               "a task (`Threads.@spawn`, `@async`)" : nothing
    end
    if _sets_task_value(stmt)
        value = _extract_call(stmt).args[3]
        return _is_active(s, value) && _carries_derivative(_orig_type(s, value)) ?
               "`task_local_storage(f, key, value)` with a value that depends on the differentiated arguments" :
               nothing
    end
    bits = _written_bits(s, id, stmt)
    bits === nothing || return _is_active(s, bits) ?
           "a write into an array of numbers through their bits, in a `$(_wrapper_name(_orig_type(s, bits)))` that \
`reinterpret` gives" : nothing
    llvm = _is_llvmcall(stmt)
    if llvm || stmt.head === :foreigncall
        values = _operands(stmt.args[(llvm ? 5 : 6):end])
        active = active_types(values)
        # Numbers passed by value to a call that returns no number and receives no memory where it could write one: no
        # derivative
        !isempty(active) &&
            (_carries_derivative(R) ||
             any(a -> _reaches_memory(_orig_type(s, a)), values) ||
             any(A -> !isbitstype(A.type), active)) || return nothing
        return llvm ? "a `llvmcall`" : "the foreign call `$(_foreigncall_name(stmt))`"
    elseif _is_hidden_call(stmt, s.arg_types, s.ssa_types)
        return any(_carries_derivative, active_types(_operands(stmt.args))) ?
               "a call that is only known when the program runs (a function or \
               arguments whose types are not inferred: a variable that is assigned again after \
               being captured, a global that is not `const`, a `Vector{Any}`...)" : nothing
    elseif _is_pointer_access(stmt)
        return any(a -> _is_active(s, a), _operands(stmt.args[2:end])) ?
               "a memory access through a pointer" : nothing
    elseif _is_pointer_passing_call(stmt, s.arg_types, s.ssa_types)
        return any(A -> A.type <: Ptr, active_types(_extract_call(stmt).args)) ?
               "a call that operates on a raw pointer" : nothing
    end
    return any(A -> A.type <: Integer, active_types(_operands(stmt.args[2:end]))) ?
           "a number rebuilt from the bits of another one (`reinterpret`)" : nothing
end

# An array of integers in the memory of numbers with a derivative, as `reinterpret(Int64, y)`: it has no shadow, and what is
# written through it would leave that of `y` as it was
function _views_bits(T::TypeRef)::Bool
    # Through the views of such an array too
    while T.type isa DataType && _inactive(T.type) &&
              T.type <: Union{Base.ReinterpretArray,SubArray,Base.ReshapedArray}
        T = TypeRef(_params(T.type)[T.type <: Base.ReinterpretArray ? 4 : 3])
        T.type isa DataType && !_inactive(T.type) && return true
    end
    return false
end
_wrapper_name(T::TypeRef)::Symbol = nameof(T.type::DataType)
# The array of this kind that the statement modifies
function _written_bits(
        s::_LossSearch, id::Int, @nospecialize(stmt::Statement))::Union{Nothing,Operand}
    stmt isa Expr && stmt.head in (:call, :invoke) || return nothing
    (; fn, args) = _extract_call(stmt)
    targets = haskey(s.mutated_args, id) ? s.mutated_args[id] :
              fn.f !== nothing && _has_known_targets(fn) ? _known_target(fn, args) :
              return nothing
    k = findfirst(t -> _views_bits(_orig_type(s, t)), targets)
    return k === nothing ? nothing : targets[k]
end

# What the calls of the code modify, for the forward mode, which only needs it for such an array
function _written_through_bits(sci::StructuredIRCode, arg_types::TypeList,
        ssa_types::TypeMap, config::IRDiffConfig, world::UInt)::Dict{Int,Vector{Operand}}
    any(id -> _views_bits(TypeRef(ssa_types[id])), keys(ssa_types)) ||
        return Dict{Int,Vector{Operand}}()
    return collect_call_effects(sci, arg_types, config, world, ssa_types).mutated_args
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
# `atomic_add!`, `@atomic a.v += x`, `@atomicswap`, `@atomicreplace`... of a field or an element
function _is_atomic_update(@nospecialize(stmt::Statement))
    f = _extract_call(stmt).fn
    return f in _ATOMIC_WRITES && !(f in _GLOBAL_WRITES)
end
# Julia 1.14 makes a task with a builtin, 1.13 with a foreign call
function _makes_task(@nospecialize(stmt::Statement))
    isdefined(Core, :_task) && _extract_call(stmt).fn.f === getfield(Core, :_task) &&
        return true
    return stmt isa Expr && stmt.head === :foreigncall &&
           _foreigncall_name(stmt) === :jl_new_task
end
# A call that gives tasks, as `[Threads.@spawn f(x[i]) for i in 1:n]`: its result has no derivative by its type, so that its
# code would not be looked at
function _gives_tasks(@nospecialize(stmt::Statement), T::TypeRef)::Bool
    stmt isa Expr && stmt.head in (:call, :invoke) || return false
    T = TypeRef(widen_type(T.type))
    T.type === Task && return !(_extract_call(stmt).fn.f isa Core.Builtin)
    T.type isa DataType || return false
    return T.type <: AbstractArray{Task} || T.type <: Tuple{Task,Vararg{Task}}
end
# `task_local_storage(f, key, value)`: `f` would read the value without its derivative
function _sets_task_value(@nospecialize(stmt::Statement))
    call = _extract_call(stmt)
    return call.fn.f === task_local_storage && length(call.args) == 3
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
    T.type <: Channel &&
        return "a `Channel` used with the differentiated arguments, as in a \
`Threads.@threads :greedy` loop. `:dynamic` and `:static` loops are supported"
    T.type <: Base.AbstractLock &&
        return "a `$(T.type)` used with the differentiated arguments: the derivative \
depends on the order in which the tasks take the lock, which is not recorded"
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
        arg_activities, arg_types::TypeList, ssa_types::TypeMap,
        mutated_args::Dict{Int,Vector{Operand}}, closed_args::Dict{Int,Vector{Operand}})
    seeds = Int[idx for (idx, act) in analysis.ssa_activities if act != ACT_CONST]
    lost = _lost_derivatives(sci, Bool[act != ACT_CONST for act in arg_activities], seeds,
        analysis.dead_throw_ssas, arg_types, ssa_types; reverse = true, mutated_args,
        closed_args)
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
 (`_forward_foreigncall!`, `src/forward/statements.jl`). The reverse mode keeps its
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
