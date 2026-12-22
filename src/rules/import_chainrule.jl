# Choice, by the user, of the rules of ChainRules.jl that replace the differentiation of a function

const _ER = EnzymeCore.EnzymeRules

struct _IRDiffDummyCallable end

#=============================================================================
 @import_chainrule macro & registry
=============================================================================#

@inline _is_imported_chainrule(@nospecialize(f), @nospecialize(argtypes))::Bool = false

"""
    register_chainrule!(sig)

Register a function type or `(func_type, argtypes_tuple_type)` in the
`@import_chainrule` method-dispatch predicate (advancing the world age).
"""
function register_chainrule!(sig)
    if sig isa Type
        Core.eval(@__MODULE__,
            :(_is_imported_chainrule(::$sig, @nospecialize(argtypes))::Bool = true))
    elseif sig isa Tuple{Any,Any}
        ft, sigt = sig
        Core.eval(
            @__MODULE__, :(_is_imported_chainrule(::$ft, ::Type{<:$sigt})::Bool = true))
    else
        throw(ArgumentError("Invalid chainrule signature: $sig"))
    end
    return sig
end

@inline function _to_tuple_type(argtypes::TypeRef)
    return Tuple{_raw_types(_type_list(argtypes.type))...}
end

"""
    is_imported_chainrule(f, argtypes)::Bool

Return `true` if `(f, argtypes)` matches an entry explicitly registered via
`@import_chainrule`.
"""
function is_imported_chainrule(f::FuncRef, argtypes::TypeRef)::Bool
    arg_tup = TypeRef(_to_tuple_type(argtypes))
    return _is_registered_chainrule(f.f, arg_tup.type)
end

function _parse_import_chainrule_arg(arg)
    if arg isa Expr && arg.head === :(::)
        return length(arg.args) == 1 ? arg.args[1] : arg.args[2]
    end
    return arg
end

"""
    @import_chainrule expr

Explicitly import a `ChainRulesCore.rrule` into `IRDiff`'s rule registry.
Supports:
- `@import_chainrule foo`
- `@import_chainrule MyPkg.foo`
- `@import_chainrule MyPkg.foo(::AbstractArray, ::Real)`
- `@import_chainrule foo(Float64)`
"""
macro import_chainrule(expr)
    return _rule_predicate(:_is_imported_chainrule, expr, "@import_chainrule")
end

"""
    @ignore_rules expr

IRDiff ignores the rules of `EnzymeRules` and of `ChainRulesCore` for these calls, and differentiates their code. For a
package that defines rules for other backends, in its extension for IRDiff. `EnzymeRules.inactive` is still respected.
Same syntax as [`@import_chainrule`](@ref):
- `@ignore_rules MyPkg.foo`
- `@ignore_rules MyPkg.foo(::AbstractArray, ::Real)`
"""
macro ignore_rules(expr)
    return _rule_predicate(:_is_ignored_rule, expr, "@ignore_rules")
end
@inline _is_ignored_rule(@nospecialize(f), @nospecialize(argtypes))::Bool = false

"""
    ignores_rules(f, argtypes)::Bool

Whether `(f, argtypes)` is named with [`@ignore_rules`](@ref).
"""
function ignores_rules(f::FuncRef, argtypes::TypeRef)::Bool
    return _has_ignored_rules(f.f, TypeRef(_to_tuple_type(argtypes)).type)
end

# The method `name(::typeof(f), argtypes) = true`, defined in the module that calls the macro
function _rule_predicate(name::Symbol, expr, macro_name::String)
    pred = GlobalRef(@__MODULE__, name)
    typeof_ref = GlobalRef(Core, :Typeof)
    if expr isa Symbol || (expr isa Expr && expr.head === :(.))
        f_esc = esc(expr)
        return :(function $pred(::$typeof_ref($f_esc), @nospecialize(argtypes))::Bool
            return true
        end)
    elseif expr isa Expr && expr.head === :call
        f_esc = esc(expr.args[1])
        arg_types = map(a -> esc(_parse_import_chainrule_arg(a)), expr.args[2:end])
        return :(function $pred(
                ::$typeof_ref($f_esc), ::Type{<:Tuple{$(arg_types...)}})::Bool
            return true
        end)
    else
        error("Invalid ", macro_name,
            " syntax: expected `f` or `f(T1, T2, ...)`, got `", expr, "`")
    end
end
