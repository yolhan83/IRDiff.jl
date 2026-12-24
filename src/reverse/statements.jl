#=
 The statement being differentiated, as both passes of reverse mode see it. Its transformation is chosen by dispatch on
 the function that is called: one method per function, in `forward_pass.jl` and `reverse_pass.jl`.
=#

# A statement of the original code, and the block of the forward pass where the code that replaces it is emitted
struct _FwdStmt
    ctx::DiffContext
    b::SCIBuilder
    am::AdjointMap
    source::Block             # block of the original code
    block::Block
    idx::Int
    typ::TypeRef
    act::ActivityKind
    flag::UInt32              # `@inbounds`
    record::Bool              # whether the reverse pass runs through this block
    extra_tbr::Set{Int}       # values that the caller asks to record
end

# The same statement in the reverse pass
struct _RevStmt
    ctx::DiffContext
    b::SCIBuilder
    am::AdjointMap
    block::Block
    idx::Int
    typ::TypeRef
    act::ActivityKind
    dy::Operand               # cotangent of the result, `nothing` without one
end

const _PassStmt = Union{_FwdStmt,_RevStmt}

@inline function emit!(
        s::_PassStmt, @nospecialize(stmt::Statement), typ::TypeRef, flag::UInt32 = UInt32(0))
    return emit!(s.b, s.block, stmt, typ, flag)
end
function emit_getfield!(s::_PassStmt, x::Operand, k::Int, T::TypeRef)
    emit_getfield!(s.b, s.block, x, k, T)
end
function emit_get_stack!(s::_PassStmt, slot::Int, T::TypeRef)
    emit_get_stack!(s.b, s.block, slot, T)
end
function emit_push!(s::_PassStmt, slot::Int, T::TypeRef, x::Operand)
    emit_push!(s.b, s.block, slot, T, x)
end
emit_pop!(s::_PassStmt, slot::Int, T::TypeRef) = emit_pop!(s.b, s.block, slot, T)

# The value and the shadow of an operand of the original code, in the code being emitted
function resolve_val(s::_PassStmt, a::Operand)::Operand
    x = resolve_val(s.am, a)
    _raw(x) === nothing && _is_ref(a) || return x
    # The tape does not record a value that its type gives, such as `:`
    T = _orig_type(s, a)
    return Base.issingletontype(T.type) ? Operand(QuoteNode((T.type::DataType).instance)) :
           x
end
get_shadow(s::_PassStmt, a::Operand) = get_shadow(s.am, a)
function _resolve_all(s::_PassStmt, args::Vector{Operand})::Vector{Operand}
    return Operand[resolve_val(s, a) for a in args]
end
function _shadows_of(s::_PassStmt, args::Vector{Operand})::Vector{Operand}
    return Operand[get_shadow(s, a) for a in args]
end
_result(s::_PassStmt) = Operand(SSAValue(s.idx))

_orig_type(s::_PassStmt, a::Operand)::TypeRef = _orig_type(
    a, s.ctx.arg_types, s.ctx.ssa_types)
_orig_activity(s::_PassStmt, a::Operand)::ActivityKind = _orig_activity(a, s.ctx.analysis)
_builder_val_type(s::_PassStmt, a::Operand) = _builder_val_type(s.b, s.ctx, a)
_builder_tuple_type(s::_PassStmt, xs::Vector{Operand}) = _builder_tuple_type(s.b, s.ctx, xs)
function _call_types(s::_PassStmt, args::Vector{Operand})::TypeRef
    return TypeRef(Tuple{_raw_types(_map_types((a) -> _orig_type(s, a).type, args))...})
end
function _full_shadow!(s::_PassStmt, x::Operand, sh::Operand, T::TypeRef)
    _full_shadow!(s.b, s.block, x, sh, T)
end
function _partial_shadow!(s::_PassStmt, sh::Operand, T::TypeRef)
    _partial_shadow!(s.b, s.block, sh, T)
end

# An argument with the annotation that a rule of `EnzymeRules` expects. `annotate` gives the type of the annotation. For
# an argument that holds both numbers and memory, `ref` is the reference where the rule accumulates.
struct _Annotated
    value::Operand
    type::TypeRef
    ref::Operand
end
function _annotated_argument!(annotate::A, s::_PassStmt, a::Operand)::_Annotated where {A}
    x, sh, act = resolve_val(s, a), get_shadow(s, a), _orig_activity(s, a)
    T = TypeRef(widen_type(_orig_type(s, a).type))
    if act == ACT_DUPLICATED && _raw(sh) !== nothing
        sh = _full_shadow!(s, x, sh, T)
        D = annotate(EnzymeCore.Duplicated, T)
        call = Expr(:call, EnzymeCore.Duplicated, _raw(x), _raw(sh))
        return _Annotated(Operand(emit!(s, call, D)), D, Operand(nothing))
    elseif act == ACT_MIXED && _raw(sh) !== nothing
        ref = emit!(s, Expr(:call, GlobalRef(IRDiff, :_to_mixed_ref), _raw(x), _raw(sh)),
            TypeRef(Base.RefValue{T.type}))
        D = annotate(EnzymeCore.MixedDuplicated, T)
        call = Expr(:call, EnzymeCore.MixedDuplicated, _raw(x), ref)
        return _Annotated(Operand(emit!(s, call, D)), D, Operand(ref))
    elseif act == ACT_ACTIVE
        D = annotate(EnzymeCore.Active, T)
        return _Annotated(
            Operand(emit!(s, Expr(:call, EnzymeCore.Active, _raw(x)), D)), D, Operand(nothing))
    end
    D = annotate(EnzymeCore.Const, T)
    return _Annotated(
        Operand(emit!(s, Expr(:call, EnzymeCore.Const, _raw(x)), D)), D, Operand(nothing))
end

# What a rule of IRDiff receives (`rules/rule_system.jl`), the same in both passes
function _rule_config(s::_PassStmt, call::CallParts)::Operand
    result = _return_annotation(s.ctx, s.act, call.fn, call.args, s.typ) <:
             EnzymeCore.Active
    values = Bool[_orig_activity(s, a) == ACT_ACTIVE for a in call.args]
    types = _map_types(a -> widen_type(_orig_type(s, a).type), call.args)
    analysis = s.ctx.analysis
    _reads_back(call.fn, TypeRef(_tuple_type(types))) && return Operand(_reverse_config(
        result, values, s.idx in analysis.overwritten_stmts, s.ctx.config))
    # Only the arguments that the rest of the program reads
    targets = get(analysis.restored_targets, s.idx, Operand[])
    is_restored(a) = any(t -> _raw(t) === _raw(a), targets)
    restores = all(t -> any(a -> _raw(t) === _raw(a), call.args), targets) ?
               Bool[is_restored(a) for a in call.args] : fill(true, length(call.args))
    return Operand(_reverse_config(result, values, restores, s.ctx.config))
end
# The values and the shadows, as two tuples, and the references where the rule accumulates the derivative of the arguments
# that hold both numbers and memory
function _rule_arguments!(
        s::_PassStmt, args::Vector{Operand})::Tuple{Operand,Operand,Vector{Operand}}
    xs, dxs = _resolve_all(s, args), Operand[]
    refs = fill(Operand(nothing), length(args))
    for (k, a) in enumerate(args)
        sh, act, T = get_shadow(s, a), _orig_activity(s, a),
        TypeRef(widen_type(_orig_type(s, a).type))
        if _raw(sh) === nothing || act == ACT_CONST || act == ACT_ACTIVE
            # Those of a broadcast go to its `_BCShadow`, whatever its activity
            T.type <: Base.Broadcast.Broadcasted || (sh = Operand(nothing))
        elseif act == ACT_MIXED && !(T.type <: Base.Broadcast.Broadcasted)
            sh = Operand(emit!(s,
                Expr(:call, GlobalRef(IRDiff, :_to_mixed_ref), _raw(xs[k]), _raw(sh)),
                TypeRef(Base.RefValue{T.type})))
            refs[k] = sh
        elseif !(T.type <: Union{Base.Broadcast.Broadcasted,AbstractRange})
            # The shadow of a range is an array
            sh = _full_shadow!(s, xs[k], sh, T)
        end
        push!(dxs, sh)
    end
    function tuple!(vs)
        Operand(emit!(
            s, Expr(:call, Core.tuple, _raws(vs)...), _builder_tuple_type(s, vs)))
    end
    return tuple!(xs), tuple!(dxs), refs
end
