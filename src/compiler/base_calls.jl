# The calls replaced by the functions of `rules/base_functions.jl`, in both modes

_named_dims(kw::NamedTuple) = kw.dims
_ER.inactive(::typeof(_named_dims), args...) = nothing

function _cumulative_of(F::TypeRef)
    return F.type === typeof(cumsum) || F.type === typeof(cumsum!) ? cumsum : cumprod
end
function _rewritten_base_call(c::_CallSite, forward::Bool)::Union{Nothing,Expr}
    fn, args, types = c.fn, c.args, c.types
    kind = _base_call(fn, types, forward)
    kind === :none && return nothing
    kind === :range && return Expr(:call, _float_range, fn.f, _raws(args)...)
    kind === :range_element && return _call(getindex, c)
    kind === :range_first && return Expr(:call, getindex, _raw(args[1]), 1)
    if kind === :range_last
        n = _insert_before!(c, Expr(:call, length, _raw(args[1])), TypeRef(Int))
        return Expr(:call, getindex, _raw(args[1]), _raw(n))
    end
    kind === :range_step && return _call(_range_step, c)
    kind === :range_operation &&
        return Expr(:call, _range_operation, _raws(args[2:4])...)
    kind === :range_product &&
        return Expr(:call, _range_operation, fn.f, _raws(args)...)
    with_keywords = fn.f === Core.kwcall
    F = with_keywords ? types[2] : TypeRef(Core.Typeof(fn.f))
    from = with_keywords ? 3 : 1
    if kind === :cumulate || kind === :cumulate!
        dims = with_keywords ? _raw(_keyword_dims!(c)) : 1
        call = kind === :cumulate ? _cumulate : _cumulate_into!
        return Expr(:call, call, dims, _cumulative_of(F), _raws(args[from:end])...)
    elseif kind === :cat
        # The compiler found the number of dimensions of the result, or not
        R = _result_type(c)
        _is_float_array(R) || return nothing
        return Expr(
            :call, _cat_along, R.type, _raw(_keyword_dims!(c)), _raws(args[from:end])...)
    elseif kind === :sortslices
        return Expr(:call, _sorted_slices, _raw(args[1]), _raw(args[3]))
    end
    kind === :solve_pivoted && return _call(_solve_pivoted, c)
    call = kind === :unique ? _unique_numbers :
           kind === :sqrt ? _dense_sqrt :
           kind === :cholesky_pivoted ? _cholesky_pivoted :
           kind === :lu! ? _lu_in_place! : _cholesky_in_place!
    return Expr(:call, call, _raw(args[1]))
end
_keyword_dims!(c::_CallSite)::Operand = _insert_before!(
    c, Expr(:call, _named_dims, _raw(c.args[1])), TypeRef(Int))

# The type of `hcat(xs...)` and `vcat(xs...)` for a vector that is not empty, `Union{}` for another call. Julia gives them no
# precise type, since the number of arrays is not known, nor to what is computed with them.
function _joined_type(f::FuncRef, X::TypeRef)::TypeRef
    none = TypeRef(Union{})
    f.f === hcat || f.f === vcat || return none
    _has_type(X, TypeRef(Vector)) && Base.isconcretetype(X.type) || return none
    E = TypeRef(_eltype(X.type))
    E.type <: _FloatNumber && return TypeRef(f.f === hcat ? Matrix{E.type} : X.type)
    _is_float_array(E) || return none
    T = TypeRef(_eltype(E.type))
    _has_type(E, TypeRef(Vector)) &&
        return TypeRef(f.f === hcat ? Matrix{T.type} : Vector{T.type})
    return f.f === hcat && _has_type(E, TypeRef(Matrix)) ? E : none
end
# Whether the code has such a call
function _joins_splats(sci::StructuredIRCode)::Bool
    arg_types, ssa_types = _map_types(widen_type, sci.argtypes), TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    for b in IRStructurizer.eachblock(sci.entry), inst in instructions(b)
        call = _extract_call(_statement(inst))
        call.fn.f === Core._apply_iterate && length(call.args) == 3 || continue
        X = TypeRef(widen_type(_orig_type(call.args[3], arg_types, ssa_types).type))
        _joined_type(_resolve_fn_obj(_raw(call.args[2])), X).type === Union{} || return true
    end
    return false
end

# `f(x...)` for a vector `x`
function _rewritten_splat(c::_CallSite)::Union{Nothing,Expr}
    n = _nargs(c)
    n in (3, 4) && _resolve_fn_obj(_raw(c.args[1])).f === iterate || return nothing
    f, X = _resolve_fn_obj(_raw(c.args[2])), c.types[n]
    f.f === nothing && return nothing
    is_vector = _has_type(X, TypeRef(Vector)) && Base.isconcretetype(X.type)
    is_vector || return nothing
    E = TypeRef(_eltype(X.type))
    if _among(f.f, _FOLDED_SPLATS)
        E.type <: Union{Base.IEEEFloat,Base.BitInteger} || return nothing
        n == 3 || _has_type(c.types[3], TypeRef(Tuple{E.type,Vararg{E.type}})) ||
            return nothing
        return _typed_splat(c, _splat_fold, Operand[Operand(f.f), c.args[3:n]...],
            TypeRef(Tuple{typeof(f.f),_raw_types(c.types[3:n])...}))
    end
    n == 3 || return nothing
    X = TypeRef(Tuple{X.type})
    f.f === hypot && E.type <: Base.IEEEFloat &&
        return _typed_splat(c, _splat_hypot, c.args[3:3], X)
    R = c.config.nonempty_splats ? _joined_type(f, c.types[n]) : TypeRef(Union{})
    if R.type !== Union{}
        is_number = E.type <: Number
        call = f.f === hcat ? (is_number ? _joined_row : _joined_hcat) :
               (is_number ? _joined_numbers : _joined_vcat)
        _set_result_type!(c, R)
        return Expr(:call, call, _raw(c.args[3]))
    end
    if f.f === vcat
        E.type <: _FloatNumber && return _typed_splat(c, _splat_numbers, c.args[3:3], X)
        E.type <: Vector{<:_FloatNumber} && Base.isconcretetype(E.type) &&
            return _typed_splat(c, _splat_vcat, c.args[3:3], X)
    end
    return nothing
end
function _typed_splat(
        c::_CallSite, call::F, args::Vector{Operand}, types::TypeRef) where {F}
    _set_result_type!(c, _inferred_type(c, FuncRef(call), types))
    return Expr(:call, call, _raws(args)...)
end

# The reductions of Base that call themselves, in reverse mode. Julia 1.14 has a function of its own for `skipmissing`.
const _PAIRWISE_REDUCTIONS = let s = _functions([Base.mapreduce_impl])
    _add_if_defined!(s, Base, :_mapreduce_impl_skipmissing)
    s
end
function _rewritten_pairwise(c::_CallSite)::Union{Nothing,Expr}
    _nargs(c) in (5, 6) || return nothing
    c.fn in _PAIRWISE_REDUCTIONS || return nothing
    call = _has_type(c.types[3], TypeRef(Base.SkipMissing)) ? _reduce_present :
           _reduce_range
    return Expr(:call, call, _raws(c.args[1:5])...)
end

# A loop gives an `Array`: the array of another type that Base makes is built from it
function _in_result_type(c::_CallSite, loop::F)::Expr where {F}
    R = _result_type(c)
    if Base.isconcretetype(R.type) && R.type <: AbstractArray && !(R.type <: Array)
        A = TypeRef(Array{_eltype(R.type),_construct(ndims, R.type)::Int})
        hasmethod(R.type, Tuple{A.type}) &&
            return Expr(:call, _loop_in, R.type, loop, _raw(c.args[1]))
    end
    return _call(loop, c)
end
