#=============================================================================
 Rules of ChainRules for functions that modify their arguments

 The format of ChainRules has no place for a modified argument. Packages write such rules all the same (`bias_act!` of
 NNlib, `tensorcontract!` of TensorOperations): they are right for `y = f!(x)` when the code only uses `y`, as if `x` had
 been given away. In reverse mode, IRDiff keeps such a rule for the calls where this holds, and differentiates the code
 of the function for the others. In forward mode, the rule runs once for each direction, and the arguments get their
 first values back in between (`chainrule_forward_restored`).
=============================================================================#

# Positions of the arguments that a function is proven to write into, 0 for the function itself: by its code, or by the
# functions of LAPACK and BLAS that it calls. What another foreign library does is unknown.
function _modified_arguments(
        f::FuncRef, argtypes::TypeRef, config::IRDiffConfig, world::UInt)::Vector{Int}
    types = _type_list(argtypes.type)
    F = TypeRef(Core.Typeof(f.f))
    _is_memory_arg(F) || any(_is_memory_arg, types) || return Int[]
    tt = TypeRef(Tuple{F.type,_raw_types(types)...})
    Base.isdispatchtuple(tt.type) || return Int[]
    found = Int[]
    for a in _memory_summary(tt, config, world).accesses
        a.proven && a.site.kind == _SITE_ARG && push!(found, Int(a.site.id) - 1)
    end
    return sort!(unique!(found))
end

# Same for a call that takes a rule of ChainRules in reverse mode. ChainRules.jl itself only has such rules for `rand!`,
# `randn!` and `randexp!`, which IRDiff replaces before (`_random_fill!`), and for arrays without derivative.
function _modified_by_rule(
        f::FuncRef, argtypes::TypeRef, config::IRDiffConfig, world::UInt)::Vector{Int}
    is_imported_chainrule(f, argtypes) ||
        has_chainrule(f, argtypes, config; user_only = true) || return Int[]
    return _modified_arguments(f, argtypes, config, world)
end

function _call_signature(f::FuncRef, argtypes::TypeRef)
    TypeRef(Tuple{
        Core.Typeof(f.f),_raw_types(_type_list(argtypes.type))...})
end

# The configuration in which the calls of `f` with these arguments do not take their rule
function _without_rule(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig)
    config.chainrules_warn && _warn_rule(f, argtypes, config.forward, false)
    return _derived_config(config;
        ignored_rules = TypeRef(Union{
            config.ignored_rules.type,_call_signature(f, argtypes).type}))
end

# The function differentiated belongs to nobody that could give its arguments away
function _without_own_rule(
        f::FuncRef, argtypes::TypeRef, config::IRDiffConfig, world::UInt)::IRDiffConfig
    (f.f === nothing || f.f isa Core.Builtin) && return config
    resolve_call_rule(f, argtypes, config) === :chainrule || return config
    isempty(_modified_by_rule(f, argtypes, config, world)) && return config
    return _without_rule(f, argtypes, config)
end

# The configuration in which the rules that the calls of `sci` cannot take are ignored
function _without_unsafe_rules(sci::StructuredIRCode, arg_types::TypeList,
        ssa_types::TypeMap, config::IRDiffConfig, world::UInt)::IRDiffConfig
    return _without_unsafe_rules(sci.entry, sci.entry, arg_types, ssa_types, config, world)
end
function _without_unsafe_rules(block::Block, entry::Block, arg_types::TypeList,
        ssa_types::TypeMap, config::IRDiffConfig, world::UInt)::IRDiffConfig
    for (at, inst) in enumerate(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                config = _without_unsafe_rules(
                    b, entry, arg_types, ssa_types, config, world)
            end
            continue
        end
        (; fn, args) = _extract_call(stmt)
        (fn.f === nothing || fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction ||
         isempty(args)) && continue
        types = _map_types(a -> _orig_type(a, arg_types, ssa_types).type, args)
        (all(T -> T.type isa Type, types) && any(_is_memory_arg, types)) || continue
        argtypes = TypeRef(_tuple_type(types))
        resolve_call_rule(fn, argtypes, config) === :chainrule || continue
        is_safe = true
        for k in _modified_by_rule(fn, argtypes, config, world)
            is_safe = is_safe && k != 0 &&
                      _is_given_away(
                          block, at, entry, args[k], arg_types, ssa_types, config, world)
        end
        is_safe && continue
        config = _without_rule(fn, argtypes, config)
    end
    return config
end

# Number of statements that only write into the array `key` (`fill!(y, 0)`, `y[i] = v`), among the first of the block
function _count_fills(block::Block, before::Int, key::IRKey, entry::Block)::Int
    n = 0
    for (k, inst) in enumerate(instructions(block))
        k < before || break
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                n += _count_fills(b, typemax(Int), key, entry)
            end
            continue
        end
        (; fn, args) = _extract_call(stmt)
        _among(fn.f, (fill!, setindex!, copyto!, Base.Broadcast.materialize!)) || continue
        !isempty(args) && _ir_key(args[1]) === key &&
            _count_uses(entry, _ssa_key(inst.ssa_idx)) == 0 && (n += 1)
    end
    return n
end

# Whether `a`, used by the statement `at` of the block, is a new object, made in this block, that nothing else uses. It may
# have been filled before: IRDiff saves what the call overwrites.
function _is_given_away(
        block::Block, at::Int, entry::Block, a::Operand, arg_types::TypeList,
        ssa_types::TypeMap, config::IRDiffConfig, world::UInt)::Bool
    _is_memory_arg(_orig_type(a, arg_types, ssa_types)) || return true
    key = _ir_key(a)
    key !== nothing && _is_ssa_key(key) || return false
    uses = _count_uses(entry, key)
    uses == 1 || uses == 1 + _count_fills(block, at, key, entry) || return false
    k = findfirst(==(key.id), block.body.ssa_idxes)
    k === nothing && return false
    stmt = _statement(block.body.stmts[k])
    given(x) = _is_given_away(block, k, entry, x, arg_types, ssa_types, config, world)
    stmt isa PiNode && return given(Operand(stmt.val))
    stmt isa Expr || return false
    stmt.head === :new && return all(given, _operands(stmt.args[2:end]))
    (; fn, callee, args) = _extract_call(stmt)
    fn.f === nothing && return false
    (fn.f === Core.memorynew || _is_alloc_fn(fn) && fn.f !== Core.tuple) && return true
    (fn.f === Core.tuple || _is_alias_call(fn, args)) && return all(given, args)
    (fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction ||
     _has_known_targets(fn)) && return false
    types = _map_types(x -> _orig_type(x, arg_types, ssa_types).type, args)
    all(T -> T.type isa Type, types) || return false
    argtypes = TypeRef(_tuple_type(types))
    # What an array of arrays or a dictionary holds, or an array that is only converted, is not new
    (_is_dict_read(fn) || fn.f === convert ||
     fn.f === getindex && !isempty(types) &&
                          _is_memory_arg(TypeRef(_eltype(types[1].type)))) && return false
    # The rules of IRDiff return new arrays
    resolve_call_rule(fn, argtypes, config) === :primitive && return true
    callees = _called_values(fn, callee, args)
    returned = _call_params(_call_signature(fn, argtypes), config, world).returned
    return checkbounds(Bool, callees, returned) && all(given, callees[returned])
end
