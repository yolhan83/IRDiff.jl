#=============================================================================
 Rule / Primitive Dispatch Helpers
=============================================================================#

function _safe_resolve_call_rule(
        fn::FuncRef, argtypes::TypeRef, config::IRDiffConfig)::Symbol
    if fn.f === nothing
        return :recurse
    end
    return resolve_call_rule(fn, argtypes, config)
end

function _emit_prim_unary_rev!(
        rev_b::SCIBuilder,
        rev_block::Block,
        fn::FuncRef,
        rx::Operand,
        ry::Operand,
        dy::Operand,
        x_typ::TypeRef
)
    # A conversion does not need the number itself, which may not be recorded
    C = TypeRef(cotangent_type(x_typ.type))
    fn.f isa Type && C.type !== Nothing &&
        return emit!(rev_b, rev_block, Expr(:call, convert, C.type, _raw(dy)), C)
    pur = getfield(@__MODULE__, :prim_unary_rev)
    sample = Operand(_zero_or_sample(TypeRef(widen_type(x_typ.type))))
    if applicable(pur, fn.f, _raw(_is_ref(rx) ? sample : rx),
        _raw(_is_ref(dy) ? sample : dy))
        return emit!(
            rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :prim_unary_rev), fn.f, _raw(rx), _raw(dy)),
            TypeRef(cotangent_type(x_typ.type)))
    end
    return emit!(
        rev_b, rev_block,
        Expr(:call, GlobalRef(IRDiff, :prim_unary_rev), fn.f, _raw(rx), _raw(ry), _raw(dy)),
        TypeRef(cotangent_type(x_typ.type)))
end

function _emit_prim_binary_rev!(
        rev_b::SCIBuilder,
        rev_block::Block,
        fn::FuncRef,
        rx1::Operand,
        rx2::Operand,
        ry::Operand,
        dy::Operand,
        t1::TypeRef,
        t2::TypeRef
)
    out_t = TypeRef(Tuple{cotangent_type(t1.type),cotangent_type(t2.type)})
    pbr = getfield(@__MODULE__, :prim_binary_rev)
    if _is_boxed_number(t1) || _is_boxed_number(t2)
        # The operands may have different types (`BigFloat` and `Float64`)
        return emit!(rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :_mixed_binary_rev),
                out_t.type, fn.f, _raw(rx1), _raw(rx2), _raw(dy)), out_t)
    end
    if (t1.type <: Real && t2.type <: Complex || t1.type <: Complex && t2.type <: Real) &&
       hasmethod(pbr, Tuple{Core.Typeof(fn.f),widen_type(t1.type),widen_type(t2.type),Any})
        return emit!(rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :_real_and_complex_rev),
                out_t.type, fn.f, _raw(rx1), _raw(rx2), _raw(dy)), out_t)
    end
    # Prefer 4-arg (fn, x1, x2, dy) if method matches
    if hasmethod(pbr, Tuple{Core.Typeof(fn.f),widen_type(t1.type),widen_type(t2.type),Any})
        return emit!(rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :prim_binary_rev),
                fn.f, _raw(rx1), _raw(rx2), _raw(dy)), out_t)
    end
    return emit!(rev_b, rev_block,
        Expr(:call, GlobalRef(IRDiff, :prim_binary_rev),
            fn.f, _raw(rx1), _raw(rx2), _raw(ry), _raw(dy)), out_t)
end

function _zero_or_sample(T::TypeRef)
    return T.type <: Number ? _zero_of(T.type) : nothing
end
