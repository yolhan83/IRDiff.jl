#=
 Sums of tangents in loops

 `s += f(x[i])` gives a second sum, that of the tangents. Its order is not part of the contract: the compiler may add the
 terms in any order, hence several at a time. Only the rounding of the derivative changes. That of the primal keeps its
 order, and nothing is assumed about `NaN` or infinite values.

 The code that is kept for higher derivatives has ordinary additions. They are replaced when it is compiled.
=#

for (T, name) in ((Float64, "double"), (Float32, "float"), (Float16, "half"))
    code = "%3 = fadd reassoc $name %0, %1\nret $name %3"
    @eval Base.@assume_effects :total @inline _add_any_order(a::$T, b::$T) = Base.llvmcall(
        $code, $T, Tuple{$T,$T}, a, b)
end
@inline _sub_any_order(a::T, b::T) where {T} = _add_any_order(a, -b)

# The derivative of a function given to a broadcast is differentiated again from its compiled code
@inline forward_rule(::typeof(_add_any_order), xs::Tuple{T,T}, dxs::Tuple) where {T<:Base.IEEEFloat} = (
    _add_any_order(xs...), last(forward_rule(+, xs, dxs)))
@inline forward_rule(w::Val, ::typeof(_add_any_order), xs::Tuple{T,T}, dxs::Tuple) where {T<:Base.IEEEFloat} = (
    _add_any_order(xs...), last(forward_rule(w, +, xs, dxs)))

# Statements of the body of a loop that add a term to one of its variables, between its value at the start of the
# iteration and the one that it passes on
function _loop_sums(index::_AnalysisIndex)::Set{Int}
    sums = Set{Int}()
    for loop in values(index.loops)
        op = loop.op
        op isa ForOp && _collect_loop_sums!(sums, op)
    end
    return sums
end
function _collect_loop_sums!(sums::Set{Int}, op::ForOp)
    t = terminator(op.body)
    t isa ContinueOp || return nothing
    for (k, arg) in enumerate(op.body.args)
        widen_type(arg.type) <: Base.IEEEFloat || continue
        # Partial sum => the previous one
        previous = Dict{IRKey,IRKey}()
        start = _ir_key(Operand(arg))::IRKey
        for inst in instructions(op.body)
            call = _extract_call(_statement(inst))
            length(call.args) == 2 || continue
            n = call.fn.f === Core.Intrinsics.add_float ? 2 :
                call.fn.f === Core.Intrinsics.sub_float ? 1 : 0
            for a in call.args[1:n]
                key = _ir_key(a)
                (key == start || key !== nothing && haskey(previous, key)) || continue
                previous[_ssa_key(inst.ssa_idx)] = key
                break
            end
        end
        key = _ir_key(Operand(t.values[k]))
        while key !== nothing && haskey(previous, key)
            push!(sums, key.id)
            key = previous[key]
        end
    end
    return nothing
end

# The code to compile, where the additions `ids` can be done in any order
function _reorder_sums(sci::StructuredIRCode, ids::Vector{Int})::StructuredIRCode
    isempty(ids) && return sci
    sci = copy(sci)
    left = Set{Int}(ids)
    for block in IRStructurizer.eachblock(sci.entry), inst in instructions(block)
        inst.ssa_idx in left || continue
        ex = _statement(inst)::Expr
        f = ex.args[1] === Core.Intrinsics.add_float ? _add_any_order : _sub_any_order
        _replace_statement!(block, inst.ssa_idx, Expr(:call, f, ex.args[2:end]...))
    end
    return sci
end
