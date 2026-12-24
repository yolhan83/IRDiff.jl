#=============================================================================
 Rule resolution
=============================================================================#

# `mapreduce(f, op, x; init)`... where `init` holds numbers in another object, such as a vector or a struct. The rules only
# know those that are numbers: the code of Base is differentiated. A GPU has no such code.
function _starts_from_object(f::FuncRef, argtypes::TypeRef)::Bool
    f.f === Core.kwcall || return false
    ts = _type_list(argtypes.type)
    length(ts) >= 3 && ts[1].type isa DataType && ts[1].type <: NamedTuple &&
        Base.isconcretetype(ts[1].type) && hasfield(ts[1].type, :init) || return false
    I = TypeRef(fieldtype(ts[1].type, :init))
    F = ts[2]
    is_reduction = F.type <: Union{_Reduction,typeof(mapreduce)}
    is_reduction || F.type === typeof(extrema) || return false
    known = F.type === typeof(extrema) ? Tuple{Number,Number} : Number
    return !(I.type <: known) && !_is_fwd_inactive(I.type) &&
           !any(_type_contains_gpu, ts)
end

"""
    resolve_forward_rule(f, argtypes, config)::Symbol

Select the forward strategy for `f(::argtypes...)` in strict priority: `:inactive`, `:rule` (those of IRDiff),
`:enzyme` (`EnzymeRules.forward`), `:chainrule` (`frule`), `:recurse` (differentiate its body). With
`config.reverse_rules`, the rules of the reverse mode: `:transposed_enzyme`, `:transposed_chainrule`.
"""
function resolve_forward_rule(
        f::FuncRef, @nospecialize(argtypes), config::IRDiffConfig,
        world::UInt = get_world_counter())::Symbol
    (f in _INACTIVE_CALLS || is_enzyme_inactive(f, TypeRef(argtypes))) && return :inactive
    own = (f.f !== convert || argtypes <: Tuple{Type{<:Number},Number}) &&
          has_forward_rule(f, TypeRef(Tuple{argtypes.parameters...}))
    # The rules of IRDiff come first, with keywords too: `sum(x; dims = 1)`
    if !config.reverse_rules && !own
        kw_rule = _kw_enzyme_rule(f, TypeRef(argtypes), config, true)
        kw_rule === :recurse || return kw_rule
    end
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
    _starts_from_object(f, TypeRef(argtypes)) && return :recurse
    own && return :rule
    if config.reverse_rules
        rule = resolve_call_rule(f, TypeRef(argtypes), config)
        return rule === :enzyme ? :transposed_enzyme :
               rule === :chainrule ? :transposed_chainrule : :recurse
    end
    ignores_rules(f, TypeRef(argtypes)) && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    is_imported_chainrule(f, TypeRef(argtypes)) &&
        has_frule(f, TypeRef(argtypes), config) &&
        return :chainrule
    _uses_enzyme_forward(f, TypeRef(argtypes), config) && return :enzyme
    has_frule(f, TypeRef(argtypes), config) && return :chainrule
    return :recurse
end
