#=============================================================================
 Memory: the arrays and the mutable structs that a value may be, or give access to. Each is named by the value that
 introduces it, its root: an argument, or the statement that allocates it.
=============================================================================#

const _RootList = Union{Tuple{},Tuple{IRKey},Vector{IRKey}}

struct _MemoryRoots <: _ForwardFact
    work::_AnalysisWork
    ssas::Dict{Int,Vector{IRKey}}
    variables::Dict{Int,Vector{IRKey}}           # block arguments
    outputs::Dict{Int,Vector{Vector{IRKey}}}     # of branches and loops
    memory_ssas::Set{Int}                        # values that are, or contain, arrays or mutable structs
    memory_args::Set{Int}
    returned_args::Dict{Int,Vector{Operand}}     # arguments that the result of a call may be
end
function _MemoryRoots(work::_AnalysisWork, memory_ssas::Set{Int}, memory_args::Set{Int},
        returned_args::Dict{Int,Vector{Operand}})
    return _MemoryRoots(work, Dict{Int,Vector{IRKey}}(), Dict{Int,Vector{IRKey}}(),
        Dict{Int,Vector{Vector{IRKey}}}(), memory_ssas, memory_args, returned_args)
end

function _known(p::_MemoryRoots, v::Operand)::_RootList
    if _raw(v) isa SSAValue
        haskey(p.ssas, _id(v)) && return p.ssas[_id(v)]
        return (_ssa_key(_id(v)),)
    elseif _raw(v) isa BlockArgument
        haskey(p.variables, _id(v)) && return p.variables[_id(v)]
        return (_barg_key(_id(v)),)
    elseif _raw(v) isa Argument
        return (_arg_key(_id(v)),)
    elseif _raw(v) isa PiNode
        return _known(p, _pi_val(v))
    end
    return ()
end

@inline _roots_vec(rs::Vector{IRKey}) = copy(rs)
@inline _roots_vec(rs::Tuple{IRKey}) = IRKey[rs[1]]
@inline _roots_vec(::Tuple{}) = IRKey[]

function _merge_roots!(dst::Vector{IRKey}, src::_RootList)::Bool
    changed = false
    for r in src
        if !(r in dst)
            push!(dst, r)
            changed = true
        end
    end
    return changed
end

# The value `idx` may be the memory `roots`
function _join_value!(p::_MemoryRoots, idx::Int, roots::_RootList)::Bool
    isempty(roots) && return false
    return _merge_roots!(get!(Vector{IRKey}, p.ssas, idx), roots)
end
function _join_variable!(p::_MemoryRoots, a::BlockArgument, roots::_RootList)
    isempty(roots) || !_merge_roots!(get!(Vector{IRKey}, p.variables, a.id), roots) ||
        _notify!(p.work, p.work.users, _barg_key(a.id))
    return nothing
end
_unknown(::_MemoryRoots) = IRKey[]
_join_output!(p::_MemoryRoots, idx::Int, k::Int, roots::_RootList)::Bool = _merge_roots!(
    p.outputs[idx][k], roots)
_region_result!(::_MemoryRoots, ::Int, ::TypeRef)::Bool = false
_unreachable!(::_MemoryRoots, ::Int) = nothing

# SSA values and arguments which are, or contain, arrays or mutable structs
function _collect_memory_ssas(types::TypeMap)::Set{Int}
    return Set{Int}(id for id in keys(types) if _holds_memory(TypeRef(types[id])))
end
function _collect_memory_args(argtypes::Vector{Any})::Set{Int}
    return Set{Int}(k
    for k in eachindex(argtypes) if _holds_memory(TypeRef(widen_type(argtypes[k]))))
end
function _may_hold_memory(v::Operand, memory_ssas::Set{Int}, memory_args::Set{Int})
    _raw(v) isa SSAValue ? _id(v) in memory_ssas :
    _raw(v) isa BlockArgument ? _holds_memory(TypeRef(widen_type(_barg_type(v).type))) :
    _raw(v) isa Argument ? _id(v) in memory_args :
    _raw(v) isa PiNode ? _may_hold_memory(_pi_val(v), memory_ssas, memory_args) :
    false
end

function _may_hold_memory(p::_MemoryRoots, v::Operand)
    _may_hold_memory(v, p.memory_ssas, p.memory_args)
end

# A struct or tuple gives access to the memory of its fields
function _container_roots(p::_MemoryRoots, idx::Int, fields::Vector{Operand})::Vector{IRKey}
    roots = IRKey[_ssa_key(idx)]
    for a in fields
        _may_hold_memory(p, a) && _merge_roots!(roots, _known(p, a))
    end
    return roots
end

function _transfer!(p::_MemoryRoots, inst::Instruction)::Bool
    idx, stmt = inst.ssa_idx, _statement(inst)
    if stmt isa PiNode
        # A number read from a `Vector{Any}` gives access to no memory
        isbitstype(_result_type(inst).type) && return false
        return _join_value!(p, idx, _known(p, Operand(stmt.val)))
    elseif stmt isa Operand
        return _is_ref(stmt) && _join_value!(p, idx, _known(p, stmt))
    elseif stmt isa Expr && stmt.head === :new && idx in p.memory_ssas
        return _join_value!(p, idx, _container_roots(p, idx, _operands(stmt.args[2:end])))
    elseif haskey(p.returned_args, idx)
        # The result may be the memory of some arguments
        return _join_value!(p, idx, _container_roots(p, idx, p.returned_args[idx]))
    end
    callee, args = extract_call_target(stmt)
    return callee.f !== nothing && _transfer_call!(p, idx, callee, args)
end

const _READS_ELEMENT = (Base.getindex, Core.memoryrefget)
const _STORES_ELEMENT = (Base.setindex!, Core.memoryrefset!)

function _transfer_call!(
        p::_MemoryRoots, idx::Int, callee::FuncRef, args::Vector{Operand})::Bool
    first_roots() = _join_value!(p, idx, _known(p, args[1]))
    if (_among(callee.f, _READS_ELEMENT) || _is_dict_read(callee)) && idx in p.memory_ssas
        # Element of an array of arrays
        return first_roots()
    elseif (_among(callee.f, _STORES_ELEMENT) ||
            _among(callee.f, (_push!, _dict_set!, _assign!))) &&
           length(args) >= 2 && _may_hold_memory(p, args[2])
        _share_roots!(p, args[1], args[2])
        return callee.f === Base.setindex! && first_roots()
    elseif _among(callee.f, (Core.setfield!, Base.setfield!)) &&
           length(args) >= 3 && _may_hold_memory(p, args[3])
        _share_roots!(p, args[1], args[3])
        return _join_value!(p, idx, _known(p, args[3]))
    elseif _among(callee.f, (Core.getfield, Base.getfield)) && length(args) >= 2
        obj, fld = args[1], Operand(_unwrap_quote(_raw(args[2])))
        if _raw(obj) isa SSAValue && haskey(p.outputs, _id(obj)) && _raw(fld) isa Int
            outs = p.outputs[_id(obj)]
            return 1 <= _int(fld) <= length(outs) && _join_value!(p, idx, outs[_int(fld)])
        end
        return (_is_alias_call(callee, args) ||
                idx in p.memory_ssas && _may_hold_memory(p, obj)) && first_roots()
    elseif callee.f === Core.tuple && idx in p.memory_ssas
        return _join_value!(p, idx, _container_roots(p, idx, args))
    elseif isempty(args)
        return false
    elseif _is_alias_call(callee, args)
        return first_roots()
    end
    # Mutating calls return their modified target array
    _, kind = _is_mutating_call(callee)
    kind in (:setindex!, :copyto!, :fill!, :mul!, :materialize!, :lmul!, :rmul!, :axpy!,
        :axpby!) || return false
    target, _ = _mutating_target_and_sources(kind, args)
    return _raw(target) !== nothing && _join_value!(p, idx, _known(p, target))
end

# The array and the value that it now holds are active together
function _share_roots!(p::_MemoryRoots, array::Operand, value::Operand)
    stored = _known(p, value)
    for r in _roots_vec(_known(p, array))
        _is_ssa_key(r) || continue
        changed = _join_value!(p, r.id, (r,))
        changed |= _join_value!(p, r.id, stored)
        changed && _notify!(p.work, p.work.users, r)
    end
    return nothing
end

# Alias sets are stable by the time activity starts. A store can activate
# earlier reads through any alias. Conversely a useful root needs its writers.
function _memory_dependencies!(roots::_MemoryRoots, mutated_args::Dict{Int,Vector{Operand}})
    w = roots.work
    for inst in w.index.expressions
        id = inst.ssa_idx
        stmt = _statement(inst)::Expr
        callee, args = extract_call_target(stmt)
        callee.f === nothing && !haskey(mutated_args, id) && continue
        mut, _, targets, _ = _mutation(callee, args, id, mutated_args)
        mut || continue
        for target in targets
            _depend!(w.writers, target, id)
            for r in _known(roots, target)
                ids = get!(Vector{Int}, w.writers, r)
                (isempty(ids) || last(ids) != id) && push!(ids, id)
                get!(Vector{Int}, w.readers, r)
            end
        end
    end
    isempty(w.readers) && return nothing
    for (key, ids) in w.users
        memory = _is_ssa_key(key) ? get(roots.ssas, key.id, nothing) :
                 _is_barg_key(key) ? get(roots.variables, key.id, nothing) : nothing
        for r in (memory === nothing ? (key,) : memory)
            readers = get(w.readers, r, nothing)
            readers === nothing || append!(readers, ids)
        end
    end
    return nothing
end
