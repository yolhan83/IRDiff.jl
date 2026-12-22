#=============================================================================
 Rule resolution
=============================================================================#

"""
    resolve_forward_rule(f, argtypes, config)::Symbol

Select the forward strategy for `f(::argtypes...)` in strict priority: `:inactive`, `:jvp` (built-in rule),
`:enzyme` (`EnzymeRules.forward`), `:chainrule` (`frule`), `:recurse` (differentiate its body).
"""
function resolve_forward_rule(
        f::FuncRef, @nospecialize(argtypes), config::IRDiffConfig,
        world::UInt = get_world_counter())::Symbol
    (f in _INACTIVE_CALLS || is_enzyme_inactive(f, TypeRef(argtypes))) && return :inactive
    kw_rule = _kw_enzyme_rule(f, TypeRef(argtypes), config, true)
    kw_rule === :recurse || return kw_rule
    # A specialized map may return a lazy array, and its broadcasted
    # counterpart need not return a Broadcasted object at all.
    if f.f === map && argtypes <: Tuple{Any,AbstractArray} &&
       !(argtypes <: Tuple{Any,Array})
        match = Base._which(Tuple{typeof(map),argtypes.parameters...}; world,
            raise = false)::Union{Nothing,Core.MethodMatch}
        if match !== nothing && match.method.module !== Base
            ignores_rules(f, TypeRef(argtypes)) && return :recurse
            _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
            return :recurse
        end
    end
    (f.f !== convert || argtypes <: Tuple{Type{<:Number},Number}) &&
        hasmethod(jvp, Tuple{Core.Typeof(f.f),Tuple{argtypes.parameters...},Tuple}) &&
        return :jvp
    ignores_rules(f, TypeRef(argtypes)) && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    is_imported_chainrule(f, TypeRef(argtypes)) &&
        has_frule(f, TypeRef(argtypes), config) &&
        return :chainrule
    _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
    has_frule(f, TypeRef(argtypes), config) && return :chainrule
    return :recurse
end
