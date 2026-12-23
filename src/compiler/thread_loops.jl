# `Threads.@threads` loops before reverse-mode differentiation (see `reverse/threads.jl`)

# The parts of the closure that are closures themselves, as in Julia 1.13
function _is_loop_part(T::TypeRef)::Bool
    return T.type isa DataType && T.type <: Function && Base.isconcretetype(T.type) &&
           !ismutabletype(T.type) && fieldcount(T.type) > 0
end

# `threading_run(body, static)` as `_run_loop(Val(typeof(body)), static, captured...)`
function _rewritten(::typeof(Threads.threading_run), c::_CallSite)
    T = c.types[1]
    _nargs(c) == 2 && T.type <: Function && Base.isconcretetype(T.type) || return nothing
    captured = Operand[]
    _captured_values!(captured, c, c.args[1], T)
    return Expr(
        :call, _run_loop, _construct(Val{T.type}), _raw(c.args[2]), _raws(captured)...)
end
function _captured_values!(out::Vector{Operand}, c::_CallSite, x::Operand, T::TypeRef)
    if !_is_loop_part(T)
        Base.issingletontype(T.type) || push!(out, x)
        return nothing
    end
    for i in 1:fieldcount(T.type)
        F = TypeRef(fieldtype(T.type, i))
        Base.issingletontype(F.type) && continue
        _captured_values!(
            out, c, _insert_before!(c, Expr(:call, Core.getfield, _raw(x), i), F), F)
    end
    return nothing
end

function _loop_expression(
        @nospecialize(T), captured::Vector{Symbol}, next::Base.RefValue{Int})
    Base.issingletontype(T) && return T.instance
    _is_loop_part(TypeRef(T)) || return captured[next[] += 1]
    return Expr(:new, T,
        Any[_loop_expression(fieldtype(T, i), captured, next) for i in 1:fieldcount(T)]...)
end
@inline @generated function _loop_body(::Val{T}, captured...) where {T}
    names = Symbol[Symbol(:x, i) for i in eachindex(captured)]
    return Expr(:block, Expr(:(=), Expr(:tuple, names...), :captured),
        _loop_expression(T, names, Ref(0)))
end
# The usual numbers of captured variables have a method of their own: a tuple of arguments would be recorded on the tapes,
# with its shadow
for n in 0:16
    names = Symbol[Symbol(:x, i) for i in 1:n]
    @eval @generated function _loop_task(::Val{T}, tid::Int, $(names...)) where {T}
        body = _loop_expression(T, $names, Ref(0))
        return Expr(:block, Expr(:meta, :inline), :(@inline $body(tid)), :(return nothing))
    end
end
@inline function _loop_task(body::Val, tid::Int, captured::Vararg{Any,N}) where {N}
    @inline _loop_body(body, captured...)(tid)
    return nothing
end

function _run_loop(body::Val, static::Bool, captured::Vararg{Any,N}) where {N}
    return Threads.threading_run(_loop_body(body, captured...), static)
end
# What the analyses see instead of `_run_loop` and `threading_run`: see `capture_structured_ir_by_type`
function _serial_loop(body::Val, ::Bool, captured::Vararg{Any,N}) where {N}
    for tid in 1:Threads.threadpoolsize()
        @noinline _loop_task(body, tid, captured...)
    end
    return nothing
end
function _serial_threading_run(body::F, ::Bool) where {F}
    for tid in 1:Threads.threadpoolsize()
        body(tid)
    end
    return nothing
end
