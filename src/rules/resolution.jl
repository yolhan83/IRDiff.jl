#=============================================================================
 Rule resolution hierarchy
=============================================================================#

# Numbers made of several ones (dual numbers seen as structs) and arrays of structs: the cotangent of a struct is
# not a number, so that the rules written for numbers (`dot`, `*`, ...) are wrong for them.
const _STRUCTURAL_FUNCTIONS = _functions([getindex, setindex!, copy, copyto!, fill!, sum])
function _is_struct_number_call(
        f::FuncRef, argtypes::TypeRef, numbers::TypeRef)::Bool
    types = _type_list(argtypes.type)
    f in _STRUCTURAL_FUNCTIONS && !(f.f === sum && length(types) > 1) && return false
    return any(T -> _holds_structs(T, numbers), types)
end
function _holds_structs(T::TypeRef, numbers::TypeRef)::Bool
    T.type isa DataType || return false
    if T.type <: AbstractArray
        E = TypeRef(_eltype(T.type))
        return Base.isconcretetype(E.type) &&
               !(E.type <: AbstractArray && !_is_value_array(E.type)) &&
               !ismutabletype(E.type) &&
               !_is_number(E, numbers) && _activity(E.type) == ACT_ACTIVE
    end
    return T.type <: Real && Base.isconcretetype(T.type) && !_is_number(T, numbers) &&
           !_inactive(T.type)
end
function _is_number(T::TypeRef, numbers::TypeRef)
    T.type <:
    Union{AbstractFloat,Complex{<:AbstractFloat},numbers.type,Complex{<:numbers.type}}
end

function _is_readonly_active_array(T::TypeRef, world::UInt)::Bool
    T = _unwrap_type(T)
    T.type isa DataType && T.type <: AbstractArray || return false
    # Value arrays (including ranges) have no mutable backing store to scatter into.
    return !(T.type <: AbstractRange) && !_is_value_array(T.type) &&
           _activity(T.type) != ACT_CONST &&
           !_is_writable_array(T, world)
end
function _has_readonly_array(T::TypeRef, world::UInt)::Bool
    T = _unwrap_type(T)
    T.type isa DataType || return false
    return _is_readonly_active_array(T, world) ||
           (T.type <: Union{Base.Broadcast.Broadcasted,Tuple} &&
            any(P -> _has_readonly_array(P, world), _type_params(T)))
end

function _is_immutable_array_call(f::FuncRef, argtypes::TypeRef)::Bool
    types = _type_list(argtypes.type)
    world = get_world_counter()
    # Elements of an array of immutable arrays, or indexing a read-only `AbstractArray` (no `setindex!`)
    if f.f === getindex || f.f === setindex!
        isempty(types) && return false
        return _has_value_array(types[1]) ||
               (f.f === getindex && _has_readonly_array(types[1], world))
    end
    return (any(_has_value_array, types) ||
            any(T -> _has_readonly_array(T, world), types)) &&
           !any(_type_contains_gpu, types)
end

"""
    resolve_call_rule(f, argtypes, config::IRDiffConfig)::Symbol

Select the AD rule strategy for calling `f` with `argtypes` in strict priority:
1. `:inactive`
2. `:rule`, those of IRDiff (`rules/rule_system.jl`)
3. `:primitive`
4. `:enzyme`
5. `:chainrule`
6. `:recurse`

Exceptions to this order:
- a rule named with [`@import_chainrule`](@ref) comes before those of IRDiff for functions of packages, and before those of
  `EnzymeRules`;
- [`@ignore_rules`](@ref) skips the rules of other packages, not the primitives;
- calls on immutable arrays and on dual numbers of another package only take an imported or an `EnzymeRules` rule.
"""
function resolve_call_rule(
        f::FuncRef, argtypes::TypeRef, config::IRDiffConfig)::Symbol
    is_enzyme_inactive(f, argtypes) && return :inactive
    if has_rule(f, argtypes)
        return !_is_supported_gpu_op(f) && is_imported_chainrule(f, argtypes) ? :chainrule :
               :rule
    end
    _kw_enzyme_rule(f, argtypes, config, false) === :enzyme && return :enzyme
    ignored = ignores_rules(f, argtypes)
    # A rule that this call cannot take, because its function modifies an argument used elsewhere
    chainrules = config.ignored_rules.type === Union{} ||
                 !(_call_signature(f, argtypes).type <: config.ignored_rules.type)
    if _is_immutable_array_call(f, argtypes) ||
       _is_struct_number_call(f, argtypes, TypeRef(config.numbers.type))
        ignored && return :recurse
        chainrules && is_imported_chainrule(f, argtypes) && return :chainrule
        return config.enzyme_rules && has_enzyme_rule(f, argtypes) ? :enzyme : :recurse
    end
    has_primitive_rule(f, argtypes.type) && return :primitive
    ignored && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    chainrules && is_imported_chainrule(f, argtypes) && return :chainrule
    config.enzyme_rules && has_enzyme_rule(f, argtypes) && return :enzyme
    chainrules && has_chainrule(f, argtypes, config) && return :chainrule
    return :recurse
end
