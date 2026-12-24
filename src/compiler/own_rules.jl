#=============================================================================
 Functions with a rule of their own

 The rules for broadcasts and reductions run the function on numbers that carry their derivative, which is fast, but
 follows none of the rules that the function, or one that it calls, may have: a function of the user that has a rule of
 `EnzymeRules` or ChainRules, or that is declared without derivative, as `ignore_derivatives`. Such a function is
 looked for in the code, only where these rules would be used, and the call then takes the general way.
=============================================================================#

const _OWN_RULES = Dict{_Key,Bool}()
_clear_own_rules!() = (empty!(_OWN_RULES); nothing)

# Whether the call `tt`, a `Tuple` type that starts with that of the function, follows such a rule
function _follows_own_rule(tt::TypeRef, config::IRDiffConfig, world::UInt)::Bool
    types = _params_from(tt.type, 1)
    # A union of types, or a type that is not inferred: nothing is known of the function
    Base.isdispatchtuple(tt.type) && !all(_is_library_type, types) || return false
    # Its rules are already followed, on a GPU
    any(_holds_rule_function, types) && return false
    key = _Key((tt.type, world, config))
    known = lock(
        () -> get(_OWN_RULES, key, nothing), _PLAN_CACHE_LOCK)::Union{Nothing,Bool}
    known === nothing || return known
    # While it is read: a function that calls itself
    lock(() -> (_OWN_RULES[key] = false), _PLAN_CACHE_LOCK)
    found = try
        _finds_own_rule(types, tt, config, world)
    catch
        lock(() -> delete!(_OWN_RULES, key), _PLAN_CACHE_LOCK)
        _rethrow_interrupt()
        return false
    end
    lock(() -> (_OWN_RULES[key] = found), _PLAN_CACHE_LOCK)
    return found
end
function _holds_rule_function(T::TypeRef)::Bool
    T.type isa DataType || return false
    return T.type <: _RuleFunction || any(_holds_rule_function, _type_params(T))
end
function _finds_own_rule(
        types::TypeList, tt::TypeRef, config::IRDiffConfig, world::UInt)::Bool
    F = types[1].type::DataType
    if isdefined(F, :instance)
        f = FuncRef(F.instance)
        (f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction) && return false
        args = TypeRef(_tuple_type(types[2:end]))
        rule = config.forward ? resolve_forward_rule(f, args.type, config, world) :
               resolve_call_rule(f, args, config)
        rule === :enzyme && return true
        rule === :rule && return !config.forward && !_is_supported_gpu_op(f)
        rule === :chainrule && return config.forward ?
               has_frule(f, args, config; user_only = true) :
               has_chainrule(f, args, config; user_only = true)
        rule === :inactive && return _matches_inactive(
            TypeRef(typeof(EnzymeRules.inactive)), types[1], types[2:end], true)
        rule === :recurse || return false
    end
    # The functions with a rule are not inlined in this code (`_should_block_inlining`)
    ir, _ = _infer_ir(
        IRDiffInterpreter(config; world), resolve_method_instance(tt.type, world))
    ir === nothing && return false
    for i in 1:length(ir.stmts)
        called = _called_types(ir, _statement(ir[SSAValue(i)][:stmt]))
        called === nothing || _follows_own_rule(called, config, world) && return true
    end
    return false
end
function _called_types(ir::IRCode, @nospecialize(stmt::Statement))::Union{Nothing,TypeRef}
    stmt isa Expr && (stmt.head === :invoke || stmt.head === :call) || return nothing
    types = TypeList()
    for a in _operands(stmt.args[(stmt.head === :invoke ? 2 : 1):end])
        T = _argument_type(ir, a)
        T.type isa Type || return nothing
        push!(types, T.type)
    end
    return TypeRef(_tuple_type(types))
end
_argument_type(ir::IRCode, a::Operand)::TypeRef = TypeRef(widen_type(CC.argextype(
    _raw(a), ir)))

# Whether a function of the broadcast `B` follows such a rule. The code of immutable arrays is differentiated as it is, and a GPU
# can only run the fast way.
function _broadcast_follows_rule(B::TypeRef, config::IRDiffConfig)::Bool
    B.type isa DataType && B.type <: Base.Broadcast.Broadcasted &&
        length(_params(B.type)) == 4 && !_type_contains_gpu(B) && !_has_value_array(B) ||
        return false
    ps = _params(B.type)
    F, A = TypeRef(ps[3]), TypeRef(ps[4])
    A.type isa DataType && A.type <: Tuple || return false
    args = _type_params(A)
    any(a -> _broadcast_follows_rule(a, config), args) && return true
    F.type isa DataType && !(F.type <: Type) || return false
    elements = _map_types(a -> _broadcast_eltype(a).type, args)
    return _follows_own_rule(
        TypeRef(Tuple{F.type,_raw_types(elements)...}), config, get_world_counter())
end
