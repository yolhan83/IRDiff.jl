# The contracts of IRDiff at the limits of the language and of its caches: the value of the function is that of Julia, and
# the derivative is right or the call throws.
using Test
using IRDiff
using LinearAlgebra
using JLArrays
using ChainRulesCore
import DifferentiationInterface as DI

const _CT_R = AutoIRDiff(chainrules_warn = false)
const _CT_F = AutoIRDiffForward(chainrules_warn = false)
const _CT_BOTH = (_CT_R, _CT_F)

function _ct_fd(f, x)
    map(eachindex(x)) do i
        a, b = copy(x), copy(x)
        a[i] += 1e-6
        b[i] -= 1e-6
        (f(a) - f(b)) / 2e-6
    end
end
_ct_same(a, b) = a === b || (isnan(a) && isnan(b))

_ct_mut!(x) = (x[1] += 1; x[1]^2)

mutable struct _CtBox{T}
    v::T
end
_ct_set!(b, v) = (b.v = v; nothing)
@noinline _ct_set_call!(b, v) = (b.v = v; nothing)

@noinline _ct_real(x::Real) = x^2
@noinline _ct_real(x::Float64) = 5x
@noinline _ct_int(x::Integer) = x + 1
@noinline _ct_int(x::Int) = x + 100

@noinline _ct_arrays(x, c::Bool) = (m = c ? sum(x; dims = 1) : nothing; (x .^ 2, m, 2x))
@noinline _ct_number_and_array(x, c::Bool) = (m = c ? 3 .* x : nothing; (sum(x), m))
@noinline _ct_array_and_number(x, c::Bool) = (s = c ? sum(x) : nothing; (x .^ 2, s))
@noinline _ct_two_kinds(x, c::Bool) = (m = c ? x[:, 1] : x .^ 2; (2x, m))
@noinline _ct_receives(t::Tuple) = sum(t[1]) + (t[2] === nothing ? 0.0 : t[2]^2)
@noinline function _ct_in_place(x, c::Bool)
    y = similar(x)
    y .= x .^ 2
    m = c ? similar(x, size(x, 2)) : nothing
    m === nothing || (m .= x[1, :])
    return y, m
end

abstract type _CtShape end
for n in 1:6
    T = Symbol(:_CtShape, n)
    @eval struct $T <: _CtShape
        a::Float64
    end
    @eval @noinline _ct_area(s::$T) = $n * s.a^2
end
const _CT_SHAPES = Any[_CtShape1, _CtShape2]
@noinline _ct_make(x, i)::_CtShape = _CT_SHAPES[i](x)
@noinline _ct_any_area(s::_CtShape) = _ct_area(s)::Float64
struct _CtHolder
    s::_CtShape
end
mutable struct _CtMutableHolder
    s::_CtShape
end
@noinline _ct_held(h) = _ct_any_area(h.s)
@noinline _ct_held_field(h) = (s = h.s; s isa _CtShape2 ? 2 * s.a^2 : 0.0)
@noinline _ct_get(h) = h.s

const _CT_BUF, _CT_TABLE, _CT_REF = [0.0, 0.0], [3.0, 4.0], Ref(0.0)
const _CT_HELD, _CT_LOG = Ref([0.0]), _CtBox(0.0)
global _ct_global::Float64 = 0.0
@noinline _ct_put(x) = (_CT_BUF[1] = x; x)
@noinline _ct_take() = _CT_BUF[1]
@noinline _ct_buffer() = _CT_BUF
@noinline _ct_put_in(b, x) = (b[1] = x; x)
@noinline _ct_take_from(b) = b[1]
@noinline _ct_two(b, c, x) = (c[1] = x; (b, c))
@noinline _ct_ruled(x) = (_CT_BUF[1] = x; _CT_BUF[1]^2)
ChainRulesCore.rrule(::typeof(_ct_ruled), x) = _ct_ruled(x), d -> (NoTangent(), 2x * d)
_ct_throws(f) =
    try
        f()
        false
    catch
        true
    end
const _CT_DICT = Dict(:a => [0.0])
@noinline _ct_pair() = (_CT_BUF, [0.0])
@noinline _ct_new(n) = zeros(n)
@noinline _ct_hold(v) = (_CT_HELD[] = v; nothing)
@noinline _ct_hold_and_write(x) = (v = [0.0]; _CT_HELD[] = v; v[1] = x; nothing)
@noinline _ct_held_result() = (v = [0.0]; _CT_HELD[] = v; v)
_ct_captured(b) = x -> (b[1] = x; b[1]^2)
_ct_through(x, b) = (b .= x; sum(abs2, b))

# `try`: differentiated as if no error happened in it. One that happens leaves the function, instead of being caught.
@noinline _ct_risky(x) = x[1] < 0 ? throw(DomainError(x[1])) : x[1]^2
@noinline _ct_risky_array(x) = x[1] < 0 ? throw(DomainError(x[1])) : x .^ 2
_try_catch(x) =
    try
        _ct_risky(x) * x[2]
    catch
        5x[2]
    end
function _try_finally(x)
    y = 0.0
    try
        y = _ct_risky(x) * x[2]
    finally
        y += x[1]
    end
    return y
end
function _try_rethrow(x)
    try
        return _ct_risky(x) * x[2]
    catch
        x[1] = 0
        rethrow()
    end
end
function _try_in_loop(x)
    s = 0.0
    for i in 1:3
        try
            s += _ct_risky(x) * i
        catch
            break
        end
    end
    return s * x[2]
end
function _try_restores(x)
    old = x[1]
    try
        x[1] = 2x[1]
        return _ct_risky(x) * x[2]
    finally
        x[1] = old
    end
end
# The `catch` gives another type: a copy of the value remains, with the type of both
function _try_integer(x)
    y = try
        _ct_risky(x)
    catch
        0
    end
    return y * x[2]
end
function _try_array(x)
    y = try
        _ct_risky_array(x)
    catch
        nothing
    end
    return y === nothing ? 0.0 : sum(y)
end
const _CT_LOCK = ReentrantLock()
_try_lock(x) = lock(() -> _ct_risky(x) * x[2], _CT_LOCK)
const _CT_SCOPED = Base.ScopedValues.ScopedValue(1.0)
_read_scoped(x) = _CT_SCOPED[] * x[1]
_with_scoped(x) = Base.ScopedValues.with(() -> _read_scoped(x), _CT_SCOPED => 3.0)

# The functions of `Core` that access a global by its name: refused as `global x = v` when what they write is read back
global _ct_global::Float64 = 0.0
global _ct_once_reverse::Float64
global _ct_once_forward::Float64
_ct_swap(x) = (swapglobal!(@__MODULE__, :_ct_global, x[1]^2); _ct_global * x[2])
_ct_modify(x) = (modifyglobal!(@__MODULE__, :_ct_global, +, x[1]^2); _ct_global * x[2])
function _ct_replace(x)
    replaceglobal!(@__MODULE__, :_ct_global, _ct_global, x[1]^2)
    return _ct_global * x[2]
end
function _ct_read_ordered(x)
    global _ct_global = x[1]^2
    return getglobal(@__MODULE__, :_ct_global, :acquire) * x[2]
end
# They write once: one global for each mode
function _ct_set_once_reverse(x)
    setglobalonce!(@__MODULE__, :_ct_once_reverse, x[1]^2)
    return _ct_once_reverse * x[2]
end
function _ct_set_once_forward(x)
    setglobalonce!(@__MODULE__, :_ct_once_forward, x[1]^2)
    return _ct_once_forward * x[2]
end
# An integer has no derivative to lose
global _ct_count::Int = 0
function _ct_swap_integer(x)
    (swapglobal!(@__MODULE__, :_ct_count, length(x)); _ct_count * sum(abs2, x))
end
_ct_swap_only(x) = (swapglobal!(@__MODULE__, :_ct_global, x[1]^2); sum(abs2, x))
_ct_read_only(x) = 0 * getglobal(@__MODULE__, :_ct_global, :acquire) + sum(abs2, x)

# Messages: displayed once by a derivative, as by the function. Their code holds the module where they are written.
_ct_informs(x) = (@info "called"; sum(abs2, x))
_ct_informs_value(x) = (@info "called" x[1]; sum(abs2, x))
function _ct_informs_branch(x)
    if x[1] > 0
        @info "called" branch="positive"
        return sum(abs2, x)
    end
    @info "called" branch="negative"
    return -sum(abs2, x)
end
_ct_warns_hidden(x) = (x[1] < 0 && @warn("negative", x[1]); sum(abs2, x))
_ct_debugs(x) = (@debug "hidden" x[1]; sum(abs2, x))
_ct_informs_cube(t) = (@info "called" t; t^3)

# Rules of ChainRules that return `nothing`: the code of the function is differentiated. The factor 100 of the others shows
# which rule is used.
_ct_declined(x::AbstractVector) = sum(abs2, x)
function ChainRulesCore.rrule(::typeof(_ct_declined), x::AbstractVector)
    return _ct_declined(x), d -> (NoTangent(), 100 .* x .* d)
end
function ChainRulesCore.frule((_, dx), ::typeof(_ct_declined), x::AbstractVector)
    return _ct_declined(x), 100 * sum(x .* dx)
end
ChainRulesCore.@opt_out ChainRulesCore.rrule(::typeof(_ct_declined), x::Vector{Float64})
ChainRulesCore.@opt_out ChainRulesCore.frule(
    ::Any, ::typeof(_ct_declined), x::Vector{Float64})
_ct_declined_config(x) = sum(abs2, x)
function ChainRulesCore.rrule(
        ::RuleConfig, ::typeof(_ct_declined_config), x::Vector{Float64})
    nothing
end
function ChainRulesCore.frule(
        ::RuleConfig, ::Any, ::typeof(_ct_declined_config), x::Vector{Float64})
    return nothing
end
_ct_declined_value(x) = sum(abs2, x)
function ChainRulesCore.rrule(::typeof(_ct_declined_value), x::Vector{Float64})
    x[1] > 0 || return nothing
    return _ct_declined_value(x), d -> (NoTangent(), 100 .* x .* d)
end

# A constant array that a call writes with its own numbers, in an object made again with an active one (as Turing does with
# the data of a model). The tuple of the arguments keeps the array from being seen as an argument itself.
struct _Remade{A,C}
    data::A
    context::C
end
@noinline function _write_back!(m, a, x)
    acc = zero(a)
    for i in eachindex(x)
        acc += (x[i] - a)^2
        x = setindex!(x, x[i], i)
    end
    return acc
end
@noinline function _double!(m, a, x)
    acc = zero(a)
    for i in eachindex(x)
        acc += (x[i] - a)^2
        x[i] = 2x[i]
    end
    return acc + sum(x) * a
end
@noinline function _scale_by_active!(m, a, x)
    for i in eachindex(x)
        x[i] = x[i] * a
    end
    return sum(x)
end
@noinline function _write_back_column!(m, a, x)
    acc = sum(abs2, view(x, :, 1) .- a)
    x[:, 1] = view(x, :, 1)
    return acc
end
function _with_remade(p, args...)
    f, data = args
    m = _Remade(data, (p,))
    return f(m, p[1], m.data[1])
end
# The parts of one argument exchange derivatives
struct _TwoParts{V,A}
    v::V
    a::A
end
@noinline _own_part!(s) = (s.v[1] = s.a; nothing)
@noinline _own_product!(s) = (s.v[1] *= s.a; nothing)
@noinline _own_arrays!(t) = (t[1][1] = t[2][1]; nothing)
_struct_part(p) = (v = zeros(2); _own_part!(_TwoParts(v, p[1])); 3v[1])
_struct_product(p) = (v = ones(2); _own_product!(_TwoParts(v, p[1])); 3v[1])
_struct_view(p) = (v = zeros(2); _own_part!(_TwoParts(view(v, 1:2), p[1])); 3v[1])
_tuple_arrays(p) = (v = zeros(2); _own_arrays!((v, p)); 3v[1])

@testset "Contracts" begin
    @testset "Active values in constant memory" begin
        read_back = (
            "element" => x -> (_CT_BUF[1] = x; _CT_BUF[1]^2),
            "Ref" => x -> (_CT_REF[] = x; _CT_REF[]^2),
            "mutable struct" => x -> (_CT_LOG.v = x; _CT_LOG.v^2),
            "array in a Ref" => x -> (_CT_HELD[] = [x]; _CT_HELD[][1]^2),
            "array stored, then written" => x -> (v = [0.0];
            _CT_HELD[] = v;
            v[1] = x;
            _CT_HELD[][1]^2),
            "global that is not constant" => x -> (global _ct_global = x; _ct_global^2),
            "view" => x -> (v = view(_CT_BUF, 1:1); v[1] = x; _CT_BUF[1]^2),
            "broadcast" => x -> (_CT_BUF .= x; sum(abs2, _CT_BUF)),
            "copy" => x -> (_CT_BUF[1] = x; c = copy(_CT_BUF); c[1]^2),
            "chosen by a branch" => x -> (b = x > 0 ? _CT_BUF : _CT_TABLE; b[1] = x; b[1]^2),
            "write in a call" => x -> (y = _ct_put(x); _CT_BUF[1] * y),
            "read in a call" => x -> (_CT_BUF[1] = x; _ct_take()^2),
            "write and read in calls" => x -> (y = _ct_put(x); _ct_take() * y),
            "buffer returned by a call" => x -> (_ct_buffer()[1] = x; _ct_buffer()[1]^2),
            "loop" => x -> (_CT_BUF[1] = 1.0;
            for _ in 1:3
                _CT_BUF[1] *= x
            end;
            _CT_BUF[1]),
            "read by the next iteration" => x -> (s = 0.0;
            for _ in 1:3
                s += _CT_BUF[1] * x
                _CT_BUF[1] = x
            end;
            s),
            "captured" => _ct_captured([0.0]),
            "in a tuple returned by a call" => x -> (_ct_pair()[1][1] = x; _CT_BUF[1]^2),
            "in a dictionary" => x -> (b = get(_CT_DICT, :a, nothing); b[1] = x; _CT_DICT[:a][1]^2),
            "stored by a call, then written" => x -> (v = [0.0];
            _ct_hold(v);
            v[1] = x;
            _CT_HELD[][1]^2),
            "stored and written by a call" => x -> (_ct_hold_and_write(x); _CT_HELD[][1]^2),
            "stored and returned by a call" => x -> (v = _ct_held_result();
            v[1] = x;
            _CT_HELD[][1]^2))
        for (name, f) in read_back
            @testset "$name" begin
                @test_throws "may be read afterwards" DI.derivative(f, _CT_R, 2.0)
                @test_throws ArgumentError DI.derivative(f, _CT_F, 2.0)
            end
        end
        # New arrays, and constant memory that is only read or that receives constants
        for f in (x -> (b = _ct_new(1); b[1] = x; b[1]^2),
                x -> (b = copy(_CT_BUF); b[1] = x; b[1]^2),
                x -> (b = map(t -> 2t, _CT_BUF); b[1] = x; b[1]^2),
                x -> (d = Dict(:a => [0.0]); d[:a][1] = x; d[:a][1]^2),
                x -> (v = [0.0]; v[1] = 3.0; _CT_HELD[] = v; x^2 + 0 * _CT_HELD[][1])),
            backend in _CT_BOTH

            @test DI.derivative(f, backend, 2.0) ≈ 4.0
        end
        # The result itself is the memory
        @test_throws "may be read afterwards" DI.derivative(
            x -> (_CT_BUF[1] = x; _CT_BUF), _CT_R, 2.0)

        # Nothing is lost when the active value is not read back
        kept = (
            "write only" => x -> (_CT_BUF[1] = x; x^2),
            "write only, in a call" => x -> _ct_put(x)^2,
            "another array is read" => x -> (_CT_BUF[1] = x; _CT_TABLE[1] * x + x^2 - 3x),
            "read before" => x -> (s = _CT_BUF[2]; _CT_BUF[2] = x; x^2 + 0 * s),
            "constant written" => x -> (fill!(_CT_BUF, 1.0); x^2 * _CT_BUF[1]),
            "the other branch reads" => x -> x > 0 ? (_CT_BUF[1] = x; x^2) : _CT_BUF[1] * x,
            "local array" => x -> (b = [0.0]; _ct_put_in(b, x); _ct_take_from(b)^2),
            "two arrays in one result" => x -> (b = [0.0];
            c = _ct_two(_CT_TABLE, b, x);
            c[2][1] = 2x;
            c[1][1] * x + c[2][1]^2 / 4 - 3x),
            "with a rule" => x -> _ct_ruled(x), "the function has a rule" => _ct_ruled)
        for (name, f) in kept
            @testset "$name" begin
                @test DI.derivative(f, _CT_R, 2.0) ≈ 4.0
            end
        end

        point, buffer = [1.0, 2.0], [0.0, 0.0]
        message = try
            DI.gradient(_ct_through, _CT_R, point, DI.Constant(buffer))
        catch e
            sprint(showerror, e)
        end
        for part in (
            "_ct_through", "argument 2", "DI.Cache", "EnzymeRules.reverse", "rrule")
            @test occursin(part, message)
        end
        for backend in _CT_BOTH
            @test DI.gradient(_ct_through, backend, point, DI.Cache(buffer)) ≈ [2.0, 4.0]
        end
    end

    @testset "try" begin
        for backend in _CT_BOTH
            @testset "$f" for (f, expected) in (
                (_try_catch, [12, 9]), (_try_finally, [13, 9]), (_try_rethrow, [12, 9]),
                (_try_in_loop, [72, 54]), (_try_restores, [48, 36]),
                (_try_integer, [12, 9]), (_try_array, [6, 4]), (_try_lock, [12, 9]))
                @test DI.gradient(f, backend, [3.0, 2.0]) ≈ expected
            end
            # Never the derivative of the `catch`, nor of the value that the error left behind
            for f in (_try_catch, _try_finally, _try_rethrow, _try_in_loop, _try_integer,
                _try_array)
                @test_throws DomainError DI.gradient(f, backend, [-3.0, 2.0])
            end
            # Made of the same instruction as a `try`: without it, the function would read another value
            @test_throws IRDiffStructurizationError DI.gradient(
                _with_scoped, backend, [3.0, 2.0])
        end
    end
    # Julia gives such types to the values of which it only knows a bound, as in the solvers of OrdinaryDiffEq
    @testset "Types with free parameters" begin
        open_type = Base.unwrap_unionall
        E = TypeVar(:E)
        V = TypeVar(:V, AbstractVector{E})
        @testset "$T" for (T, closed, activity) in (
            (open_type(Vector), Vector, IRDiff.ACT_DUPLICATED),
            (open_type(Array{Float64}), Array{Float64}, IRDiff.ACT_DUPLICATED),
            (open_type(Vector{<:Integer}), Vector{<:Integer}, IRDiff.ACT_DUPLICATED),
            (open_type(Tuple{S,Vector{S}} where {S}), Tuple{S,Vector{S}} where {S},
                IRDiff.ACT_ACTIVE),
            (Union{Nothing,open_type(Vector)},
                Union{Nothing,Vector}, IRDiff.ACT_DUPLICATED),
            # A parameter whose bound has another one
            (Base.RefValue{V}, Base.RefValue{W} where {F,W<:AbstractVector{F}},
                IRDiff.ACT_DUPLICATED),
            (Type{Base.RefValue{V}},
                Type{Base.RefValue{W}} where {F,W<:AbstractVector{F}},
                IRDiff.ACT_CONST),
            (Vector{Float64}, Vector{Float64}, IRDiff.ACT_DUPLICATED))
            found = IRDiff.close_type(IRDiff.TypeRef(T)).type
            @test found == closed
            @test !Base.has_free_typevars(found)
            @test IRDiff._activity(T) == IRDiff._activity(closed) == activity
            @test IRDiff._inactive(T) == IRDiff._inactive(closed)
            types = IRDiff.TypeMap()
            types[1] = T
            @test types[1] == closed
        end
        @test IRDiff._eltype(open_type(Vector)) === Any
        @test IRDiff._eltype(open_type(Array{Float64})) === Float64
    end
    @testset "Globals accessed by their name" begin
        x = [3.0, 2.0]
        for backend in _CT_BOTH, f in (_ct_swap, _ct_modify, _ct_replace, _ct_read_ordered)
            @test_throws ArgumentError DI.gradient(f, backend, x)
        end
        @test_throws ArgumentError DI.gradient(_ct_set_once_reverse, _CT_R, x)
        @test_throws ArgumentError DI.gradient(_ct_set_once_forward, _CT_F, x)
        # Writing without reading back loses nothing
        @test DI.gradient(_ct_swap_only, _CT_R, x) == [6, 4]
        for backend in _CT_BOTH
            @test DI.gradient(_ct_read_only, backend, x) == [6, 4]
            @test DI.gradient(_ct_swap_integer, backend, x) == [12, 8]
        end
    end
    @testset "Messages" begin
        x = [1.0, 2.0]
        for backend in _CT_BOTH
            for f in (_ct_informs, _ct_informs_value, _ct_informs_branch)
                prep = DI.prepare_gradient(f, backend, x)
                g = @test_logs (:info, "called") DI.gradient(f, prep, backend, x)
                @test g == [2, 4]
                y, g = @test_logs (:info, "called") DI.value_and_gradient(
                    f, prep, backend, x)
                @test (y, g) == (5, [2, 4])
            end
            for f in (_ct_warns_hidden, _ct_debugs)
                @test (@test_logs DI.gradient(f, backend, x)) == [2, 4]
            end
            # The code of a derivative is copied for the next order
            hessian = @test_logs (:info, "called") match_mode=:any DI.hessian(
                _ct_informs_value, DI.SecondOrder(_CT_F, backend), x)
            @test hessian == [2 0; 0 2]
            third = @test_logs (:info, "called") match_mode=:any DI.derivative(
                a -> DI.derivative(
                    b -> DI.derivative(_ct_informs_cube, backend, b), _CT_F, a),
                _CT_F, 2.0)
            @test third ≈ 6
        end
    end
    @testset "Rules that return nothing" begin
        x = [1.0, 2.0]
        source(f, x, backend) = only(filter(
            r -> r.used, find_rules(f, x; backend).rules)).source
        for backend in _CT_BOTH
            @test DI.gradient(y -> _ct_declined(y), backend, x) == 2x
            @test DI.gradient(y -> _ct_declined(y), backend, view(x, 1:2)) == 100x
            @test DI.gradient(y -> _ct_declined_config(y), backend, x) == 2x
            @test source(_ct_declined, x, backend) === :code
            @test source(_ct_declined, view(x, 1:2), backend) === :ChainRules
        end
        # Only for some values: this is not known at compile time
        @test DI.gradient(y -> _ct_declined_value(y), _CT_R, x) == 100x
        @test_throws ErrorException DI.gradient(
            y -> _ct_declined_value(y), _CT_R, [-1.0, 2.0])
    end
    @testset "Constant arrays written with their own numbers" begin
        gradient(f, x) = DI.gradient(
            _with_remade, AutoIRDiff(), [0.5], DI.Constant(f), DI.Constant((x,)))
        data = [1.5, 2.0, 2.5]
        @test gradient(_write_back!, copy(data)) ≈ [-9]
        @test gradient(_double!, copy(data)) ≈ [-9 + 12]
        @test gradient(_write_back_column!, [1.5 0.0; 2.0 0.0]) ≈ [-5]
        @test gradient(_write_back_column!, transpose([1.5 2.0; 0.0 0.0])) ≈ [-5]
        @test_throws ArgumentError gradient(_scale_by_active!, copy(data))
    end
    @testset "Derivatives exchanged by the parts of one argument" begin
        for backend in (AutoIRDiff(), AutoIRDiffForward()),
            f in (_struct_part, _struct_product, _struct_view, _tuple_arrays)

            @test DI.gradient(f, backend, [2.0, 1.0]) == [3, 0]
        end
    end
    @testset "rrule_via_ad runs the function once" begin
        x = [1.0]
        y, pb = rrule_via_ad(IRDiffRuleConfig(IRDiffConfig()), _ct_mut!, x)
        @test y === 4.0 && x == [2.0]
        @test pb(1.0)[2] == [4.0]
        @test x == [2.0]
        z = [1.0, 2.0]
        _, pb = rrule_via_ad(IRDiffRuleConfig(IRDiffConfig()), v -> sum(abs2, v), z)
        @test pb(1.0)[2] == [2.0, 4.0]
        @test pb(2.0)[2] == [4.0, 8.0]
    end

    @testset "ifelse on memory" begin
        fs = (x -> sum(ifelse(x[1] > 0, x, 2x)),
            x -> (y = 3 .* x;
            z = ifelse(x[1] > 0, x .+ 0, y);
            z[2] = z[2]^2;
            sum(z) +
            sum(y)),
            x -> (r = ifelse(x[1] > 0, Ref(x[1]), Ref(3x[2])); r[]^2),
            x -> (r = ifelse(x[1] > 0, (x, x[2]), (2x, x[1])); sum(r[1]) * r[2]))
        for f in fs, x in ([1.0, 2.0], [-1.0, 2.0]), b in _CT_BOTH
            @test DI.gradient(f, b, x)≈_ct_fd(f, x) rtol=1e-6
        end
        f = first(fs)
        so = DI.SecondOrder(_CT_F, _CT_R)
        @test DI.hessian(x -> f(x)^2, so, [1.0, 2.0]) ≈ [2.0 2.0; 2.0 2.0]
    end

    @testset "setfield! of an array" begin
        for set! in (_ct_set!, _ct_set_call!)
            fs = (x -> (b = _CtBox(zero(x)); set!(b, 2x); sum(abs2, b.v)),
                x -> (b = _CtBox(2x); s = sum(b.v); set!(b, 3x); s * sum(b.v)),
                x -> (b = _CtBox(zero(x));
                y = 2x;
                set!(b, y);
                b.v[1] *= x[2];
                sum(b.v) +
                sum(y)),
                x -> (b = _CtBox(x);
                s = 0.0;
                for i in 1:3
                    set!(b, b.v .* x)
                    s += sum(b.v)
                end;
                s))
            for f in fs, b in _CT_BOTH
                @test DI.gradient(f, b, [1.0, 2.0])≈_ct_fd(f, [1.0, 2.0]) rtol=1e-6
            end
        end
    end

    @testset "setfield! and ifelse at the second order" begin
        f(x) = (b = _CtBox(zero(x)); _ct_set!(b, x .^ 3); y = ifelse(x[1] > 0, b.v, x); sum(y))
        for b in (DI.SecondOrder(_CT_F, _CT_R), _CT_R)
            @test DI.hessian(f, b, [1.0, 2.0]) ≈ [6.0 0.0; 0.0 12.0]
        end
    end

    @testset "The same array in several components" begin
        A = [1.0]
        s = make_shadow((A, A))
        @test s[1] === s[2]
        s = make_shadow((a = A, b = (A,)))
        @test s.a === s.b[1]
        @test make_shadow(Ref{Real}(1.0)) isa Base.RefValue{Real}
        f(x) = ((a, b) = (x, x); a[1] = a[1] * b[2]; sum(a) * sum(b))
        for b in _CT_BOTH
            @test DI.gradient(f, b, [1.0, 2.0]) == [16.0, 16.0]
        end
    end

    @testset "Values and types of the reductions" begin
        for b in _CT_BOTH
            f = x -> sum(mapreduce(identity, Base.add_sum, Int8[100, 100]; dims = 1)) * x
            @test DI.value_and_derivative(f, b, 1.0) == (200.0, 200.0)
            f = x -> mapreduce(identity, +, Float64[]; init = 0) isa Int ? x : 2x
            @test DI.derivative(f, b, 1.0) == 1.0
            for f in (
                x -> sum(y -> y * x, fill(-0.0, 3)), x -> sum(y -> y * x, fill(-0.0, 100)),
                x -> mapreduce(y -> y * x, +, fill(-0.0, 100)),
                x -> sum(fill(-0.0 * x, 4, 3); dims = 1)[1])
                @test DI.value_and_derivative(f, b, 1.0)[1] === f(1.0)
            end
        end
    end

    @testset "Values of the functions on the parts of a number" begin
        for b in _CT_BOTH,
            (f, x) in (
                (prevfloat, Inf), (nextfloat, -Inf), (nextfloat, Inf), (nextfloat, 1.0),
                (x -> modf(x)[1], -2.0), (x -> modf(x)[1], -Inf), (
                    x -> ldexp(x, -1040), 1.1e-10))

            y, d = DI.value_and_derivative(x -> f(x), b, x)
            @test _ct_same(y, f(x))
            @test d == (f(1.1e-10) == ldexp(1.1e-10, -1040) ? ldexp(1.0, -1040) : 1.0)
        end
        for f in (x -> nextfloat(x)^3, x -> prevfloat(x)^3, x -> modf(x + 1)[1]^3,
                x -> ldexp(x, 2)^3 / 64),
            b in (_CT_R, _CT_F, DI.SecondOrder(_CT_F, _CT_R),
                DI.SecondOrder(_CT_R, _CT_F))

            @test DI.second_derivative(f, b, 0.3)≈1.8 rtol=1e-12
        end
        for b in _CT_BOTH
            @test DI.derivative(x -> x^0.0, b, 0.0) == 0.0
            @test DI.derivative(x -> sum([x, x] .^ 0.0), b, 0.0) == 0.0
            @test DI.gradient(x -> x[1]^x[2], b, [0.0, 0.0])[1] == 0.0
            @test DI.derivative(x -> abs2(complex(complex(x, 2x))), b, 1.5) ≈ 15.0
        end
        @test DI.pushforward(x -> max(x[1], x[2]), _CT_F, [1.0, 1.0], ([1e308, 1e308],)) ==
              (1e308,)
    end

    @testset "invoke of a method that dispatch does not select" begin
        # On a constant: the value of the function is kept
        f(x) = x * invoke(_ct_int, Tuple{Integer}, round(Int, x))
        g(x) = invoke(_ct_real, Tuple{Real}, x) + 0.0
        for b in _CT_BOTH
            @test DI.value_and_derivative(f, b, 3.2) == (f(3.2), 4.0)
            @test_throws "invoke" DI.derivative(g, b, 3.2)
        end
    end

    @testset "Values of an abstract type" begin
        fs = (x -> _ct_any_area(_ct_make(x, 2)), x -> _ct_area(_ct_make(x, 2))::Float64,
            x -> _ct_any_area(_CtShape[_CtShape2(x)][1]),
            x -> _ct_area(Dict{Symbol,_CtShape}(:a => _CtShape2(x))[:a])::Float64,
            x -> _ct_held(_CtHolder(_CtShape2(x))),
            x -> _ct_held_field(_CtHolder(_CtShape2(x))),
            x -> (m = _CtMutableHolder(_CtShape1(0.0)); m.s = _CtShape2(x); _ct_held(m)))
        for f in fs
            @test DI.derivative(f, _CT_F, 2.0) == 8.0
            @test_throws ArgumentError DI.derivative(f, _CT_R, 2.0)
        end
        h = _CtHolder(_CtShape2(2.0))
        @test_throws "_CtHolder" DI.gradient(_ct_held, _CT_R, h)
        @test_throws ArgumentError DI.pullback(
            x -> _ct_get(_CtHolder(_CtShape2(x))), _CT_R, 2.0, (_CtShape2(1.0),))
        # The type is found, or the value is constant
        @test DI.derivative(x -> _ct_area(_CtHolder(_CtShape2(x)).s), _CT_R, 2.0) == 8.0
        @test DI.derivative(
            x -> x * _ct_held_field(_CtHolder(_CtShape2(3.0))), _CT_R, 2.0) ==
              18.0
    end

    @testset "GPU rules" begin
        X = [1.0 2 3; 4 5 6]
        for inds in (
                (Bool[1, 0], :), (:, Bool[1, 0, 1]), (Bool[1 0 1; 0 1 0],), ([1, 1], 2),
                ([1, 1], [3, 3, 1]), (Bool[1, 0], [2, 2]), ([6, 1, 1],), ([6 1; 1 2],), (
                    :, [3, 3]),
                (2:-1:1, [1, 1]), (Int[], :), (falses(2, 3),)), to in (identity, JLArray)
            f(x) = sum(abs2, x[inds...])
            dX = to(zero(X))
            IRDiff.gpu_getindex_gather_rev!(dX, to(2 .* X[inds...]), inds...)
            @test vec(Array(dX))≈_ct_fd(f, X) rtol=1e-6
            # Two real numbers for each complex one, and the products where no kernel adds these numbers
            for T in (ComplexF64, Float16)
                Y = T.(X[inds...] ./ 8)
                dZ, dW = to(zeros(T, 2, 3)), zeros(T, 2, 3)
                IRDiff.gpu_getindex_gather_rev!(dZ, to(T <: Complex ? Y .* im : Y), inds...)
                IRDiff.gpu_getindex_gather_rev!(dW, T <: Complex ? Y .* im : Y, inds...)
                @test Array(dZ) ≈ dW
            end
        end
        @test IRDiff.has_scatter(JLArray(X), JLArray(X))
        @test !IRDiff.has_scatter(JLArray(Float16.(X)), JLArray(Float16.(X)))
        # The size of the indices times that of the array would be 80 GB here
        long = JLArray(ones(100_000))
        idx = JLArray(repeat(1:50_000, 2))
        g = DI.gradient(x -> sum(abs2, x[idx]), _CT_R, long)
        @test Array(g) == [fill(4.0, 50_000); zeros(50_000)]
        x = [0.3, 0.9, 1.4]
        cubes(i) = x -> sum(x[i] .^ 3)
        i = [2, 2, 3]
        for inner in (_CT_R, _CT_F)
            H = DI.hessian(cubes(JLArray(i)), DI.SecondOrder(_CT_F, inner), JLArray(x))
            @test Array(H) ≈ [0 0 0; 0 12x[2] 0; 0 0 6x[3]]
        end
        for A in ([1.0 2; 3 4], [1.0 2; 3 4; 5 7], [1.0 3 5; 2 4 7]),
            B in ([1.0, 2, 4][1:size(A, 1)], [1.0 2; 2 -1; 4 3][1:size(A, 1), :])

            Y = A \ B
            dA, dB = zero(A), zero(B)
            IRDiff.gpu_ldiv_rev!(dA, dB, A, B, Y, 2 .* Y)
            @test vec(dA)≈_ct_fd(a -> sum(abs2, a \ B), A) rtol=1e-5
            @test vec(dB)≈_ct_fd(b -> sum(abs2, A \ b), B) rtol=1e-5
        end
        A, b = [1.0 2; 2 4; 3 6], [1.0, 2, 4]
        @test_throws ArgumentError IRDiff.gpu_ldiv_rev!(
            zero(A), zero(b), A, b, A \ b, [1.0, 0.0])
        x = [1.0, 2.0, 3.0]
        for f in (x -> sum(abs2, vcat(x[1:2], sum(x))),
            x -> sum(abs2, hcat(sum(x), permutedims(x))))
            @test Array(DI.gradient(f, _CT_R, JLArray(x)))≈_ct_fd(f, x) rtol=1e-6
        end
    end

    @testset "Caches: options, redefinitions and worlds" begin
        m = Module()
        for (name, value) in (
            (:IRDiff, IRDiff), (:DI, DI), (:ChainRulesCore, ChainRulesCore))
            Core.eval(m, :(const $name = $value))
        end
        Core.eval(m, :(using .IRDiff, .ChainRulesCore))
        @eval m begin
            r(x) = x^2
            ChainRulesCore.rrule(::typeof(r), x) = (x^2, dy -> (NoTangent(), 1000x * dy))
            ChainRulesCore.frule((_, dx), ::typeof(r), x) = (x^2, 1000x * dx)
            mid(x) = r(x) + 1
            nested(x) = mid(x) * 1.0
            slope(B, on) = DI.derivative(
                nested, B(chainrules_fallback = on, chainrules_warn = false), 3.0)
            # A rule whose pullback calls `coef`
            g(x) = x^2
            coef(x) = 2x
            ChainRulesCore.rrule(::typeof(g), x) = (g(x), dy -> (NoTangent(), coef(x) * dy))
            IRDiff.@import_chainrule g(::Float64)
            with_rule(x) = 3 * g(x)
            h(x) = x^2
            old(x) = h(x) + 0.0
            function plan(world)
                p = IRDiff.get_or_compile_plan(old, Tuple{Float64},
                    (ACT_CONST, ACT_ACTIVE), IRDiffConfig(); world = world)
                tape = IRDiff._empty_tape(p.tape_type.type)
                y = p.fwds_mc.oc(tape, old, 2.0, nothing, nothing)
                return y, p.rev_mc.oc(tape, 1.0, old, 2.0, nothing, nothing)[2]
            end
        end
        for B in (AutoIRDiff, AutoIRDiffForward)
            @test [@invokelatest(m.slope(B, on)) for on in (false, true, false)] ==
                  [6.0, 3000.0, 6.0]
        end
        slope() = @invokelatest DI.derivative(@invokelatest(m.with_rule), _CT_R, 2.0)
        @test slope() == 12.0
        @eval m coef(x)=20x
        @test slope() == 120.0
        world = Base.get_world_counter()
        @eval m h(x)=x^3
        @test @invokelatest(m.plan(Base.get_world_counter())) == (8.0, 12.0)
        @test @invokelatest(m.plan(world)) == (4.0, 4.0)
        @test @invokelatest(m.plan(Base.get_world_counter())) == (8.0, 12.0)
    end

    # The type of such a tuple is not concrete for Julia: `Tuple{Matrix{Float64},Union{Nothing,Matrix{Float64}}}`
    @testset "A tuple with an element that may be nothing" begin
        x = [0.3 0.7 1.1; 0.9 0.4 1.3]
        total(m) = m === nothing ? 0.0 : sum(abs2, m)
        in_loop(x) =
            sum(1:3) do k
                y, m = _ct_in_place(x, isodd(k))
                k * sum(abs2, y) + total(m)
            end
        # The arrays of the result are modified afterwards
        function modified(x)
            y, m = _ct_in_place(x, true)
            y .*= 2
            m === nothing || (m .= m .^ 2)
            return sum(y) + total(m)
        end
        fs = Any[in_loop, modified]
        for c in (true, false)
            push!(fs, x -> sum(_ct_arrays(x, c)[1]))
            push!(fs, x -> ((y, m, r) = _ct_arrays(x, c); sum(y .* r) + total(m)))
            push!(fs, x -> ((s, m) = _ct_number_and_array(x, c); s^2 + total(m)))
            push!(
                fs, x -> ((y, s) = _ct_array_and_number(x, c); sum(y) * something(s, 1.0)))
            push!(fs, x -> ((y, m) = _ct_two_kinds(x, c); sum(y .^ 2) + sum(abs2, m)))
            push!(fs, x -> _ct_receives(_ct_array_and_number(x, c)))
        end
        for f in fs, backend in _CT_BOTH
            @test vec(DI.gradient(f, backend, x))≈_ct_fd(f, x) rtol=1e-6
        end
        g = fs[4]
        H = DI.hessian(g, DI.SecondOrder(_CT_F, _CT_R), x)
        @test H ≈ DI.hessian(g, DI.SecondOrder(_CT_F, _CT_F), x)
    end

    # The shadow of `A'` is a view of that of `A`: the product goes to the parent, without scalar indexing on a GPU array
    @testset "Products with an adjoint or a transpose" begin
        A = [0.3 0.7 1.1; 0.9 0.4 1.3]
        v = [0.4, 1.2, 0.7]
        function into(A)
            C = similar(A, size(A, 1), size(A, 1))
            C .= A[1, 1]
            mul!(C, A, A', A[1, 2], A[2, 1])
            return sum(sin, C)
        end
        cases = Any[
            (A -> sum(sin, A * A'), A), (A -> sum(sin, A' * A), A),
            (A -> sum(sin, A * transpose(A)), A), (A -> sum(sin, (A * A') * A), A),
            (A -> sum(sin, (2 .* A)' * (A .^ 2)), A),
            (A -> sum(sin, (A .^ 2)' * (A * A')'), A),
            (v -> sum(sin, v * v'), v), (v -> sum(sin, v' * (v * v')), v)]
        for (f, x) in cases, backend in _CT_BOTH
            @test vec(DI.gradient(f, backend, x))≈_ct_fd(f, x) rtol=1e-6
            @test Array(DI.gradient(f, backend, JLArray(x))) ≈ DI.gradient(f, backend, x)
        end
        for backend in _CT_BOTH
            @test vec(DI.gradient(into, backend, A))≈_ct_fd(into, A) rtol=1e-6
        end
        # Complex numbers: `A'` and `transpose(A)` are not the same, nor are their shadows
        Z = [0.2+0.5im 0.7-0.3im; 0.4+0.1im -0.6+0.9im; 1.1-0.2im 0.3+0.8im]
        M(u) = complex.(reshape(u, 3, 2), reshape(u .^ 2, 3, 2))
        u = [0.3, 0.7, 1.1, 0.9, 0.4, 1.3]
        for f in (u -> sum(abs2, Z' * M(u) .+ 1im), u -> sum(abs2, M(u)' * Z .+ 1im),
            u -> sum(abs2, transpose(M(u)) * Z .+ 1im),
            u -> sum(abs2, transpose(Z) * M(u)'' .+ 1im),
            u -> sum(abs2, Z' * transpose(M(u))' .+ 1im),
            u -> sum(abs2, M(u) * M(u)' .+ 1im))
            @test DI.gradient(f, _CT_R, u)≈_ct_fd(f, u) rtol=1e-6
        end
        g = A -> sum(sin, A * A')
        @test DI.hessian(g, DI.SecondOrder(_CT_F, _CT_R), A) ≈
              DI.hessian(g, DI.SecondOrder(_CT_F, _CT_F), A)
    end

    @testset "The tape drops its references" begin
        s = Stack{Any}()
        r = Ref(1.0)
        foreach(_ -> push_tape!(s, r), 1:100)
        reset!(s)
        @test isempty(s.data) && s.ptr == 0
        s = Stack{Float64}()
        push_tape!(s, 1.0)
        n = length(s.data)
        reset!(s)
        @test length(s.data) == n && s.ptr == 0
    end

    @testset "Unknown nodes of the IR are refused" begin
        src = copy(only(code_lowered(sin, Tuple{Float64})))
        for node in (Core.PhiCNode(Any[1]), Core.EnterNode(1))
            src.code = Any[node, Core.ReturnNode(nothing)]
            @test IRDiff._code_references_env_slot(src)
            @test IRDiff._inline_constant_captures!(copy(src), (1.0,)) === nothing
            @test_throws ArgumentError IRDiff._static_conv(node)
            @test_throws ArgumentError IRDiff._rewrite_codeinfo_for_inference(node)
        end
        src.code = Any[Core.GotoNode(2), Core.ReturnNode(nothing)]
        @test !IRDiff._code_references_env_slot(src)
        # A forbidden call that is not in an `Expr`
        @test_throws ArgumentError IRDiff._static_conv(Core.ReturnNode(prepare_gradient))
    end

    @testset "The extensions keep to their interface" begin
        used = Set{Symbol}()
        for (dir, _, files) in walkdir(joinpath(pkgdir(IRDiff), "ext")), file in files
            code = read(joinpath(dir, file), String)
            for m in eachmatch(r"IRDiff\.@?([\w!]+)", code)
                push!(used, Symbol(m[1]))
            end
            # `using IRDiff: a, b`, on several lines
            for m in eachmatch(r"using IRDiff:((?:[^\n]*,\n)*[^\n]*)", code),
                n in split(m[1], ',')

                push!(used, Symbol(strip(n)))
            end
        end
        is_module(n) = getfield(IRDiff, n) isa Module &&
                       parentmodule(getfield(IRDiff, n)) !== IRDiff
        @test all(n -> isdefined(IRDiff, n), IRDiff._EXTENSION_INTERFACE)
        # The macro `@ignore_rules` and the types of other packages are not parts of IRDiff that may change
        internal = filter(used) do n
            !Base.isexported(IRDiff, n) && !Base.isexported(IRDiff, Symbol('@', n)) &&
                !is_module(n) && Base.binding_module(IRDiff, n) === IRDiff
        end
        @test internal == Set(IRDiff._EXTENSION_INTERFACE)
    end

    @testset "Calls on a dictionary that are replaced by their argument" begin
        f(x) = (d = Dict(1 => x[1]); merge!(d); sizehint!(d, 8); d[1] * x[2])
        @test gradient(f, [2.0, 3.0]) == [3.0, 2.0]
    end
end

#=============================================================================
 OpaqueClosure, stored-and-returned objects, forward globals & read-only arrays
=============================================================================#
const _CT_OC_VARARG_RET = Base.Experimental.@opaque (xs...) -> sum(abs2, xs)::Float64
const _CT_OC_SINE = Base.Experimental.@opaque (a::Float64,) -> sin(exp(a))
const _CT_OC_NORM = Base.Experimental.@opaque (v::Vector{Float64},) -> sum(abs2, v)
const _CT_OC_SQ = Base.Experimental.@opaque (a::Float64,) -> a^2
const _CT_OC_CUBE = Base.Experimental.@opaque (a::Float64,) -> a^3
const _CT_OC_MUT = Base.Experimental.@opaque (v::Vector{Float64}, a::Float64) -> (
v[1] += a^2; v[2] *= a; nothing)
const _CT_OC_VIEW = Base.Experimental.@opaque (v::Vector{Float64},) -> view(v, 1:2)
const _CT_OC_UNTYPED = Base.Experimental.@opaque a -> a^2 + sin(a)
const _CT_OC_UNTYPED_RET = Base.Experimental.@opaque (a::Any,) -> (a^2 + sin(a))::Float64
const _CT_OC_VARARG = Base.Experimental.@opaque (xs...) -> sum(abs2, xs)
const _CT_OC_ZERO = Base.Experimental.@opaque () -> 3.0
function _ct_boxed_helper(a::Float64)
    s = 0.0
    f = () -> (s += a^2)
    f()
    f()
    return s
end
const _CT_OC_BOX = Base.Experimental.@opaque (a::Float64,) -> _ct_boxed_helper(a)
const _CT_OC_BOX_RET = Base.Experimental.@opaque (a::Float64,) -> _ct_boxed_helper(a)::Float64
const _CT_CAP_V = [2.0]
const _CT_OC_CAP_MUT = Base.Experimental.@opaque (a::Float64,) -> a^2 * _CT_CAP_V[1]

struct _CtOCHolder{O}
    oc::O
end
struct _CtMixS
    v::Vector{Float64}
    s::Float64
end
struct _CtTagS
    s::Float64
    tag::Symbol
end
const _CT_OC_MIX = Base.Experimental.@opaque (m::_CtMixS,) -> sum(abs2, m.v) + m.s^3
const _CT_OC_TAG = Base.Experimental.@opaque (t::_CtTagS,) -> t.s^2

const _CT_G_REF = Ref(0.0)
const _CT_OC_GWRITE = Base.Experimental.@opaque (a::Float64,) -> (_CT_G_REF[] = a^2; true)

const _CT_G_FWD = Ref(0.0)
@noinline _ct_ecrit_g(a) = (_CT_G_FWD[] = a^2; true)
struct _CtFnBox{Fn}
    f::Fn
end
@noinline _ct_run_box(b, a) = (b.f(a); nothing)

_ct_wa_helper(a) = 2.0 * a^2
const _CT_OC_WA_OLD = Base.Experimental.@opaque (a::Float64,) -> _ct_wa_helper(a)
_ct_wa_helper(a) = 10.0 * a^2
const _CT_OC_WA_NEW = Base.Experimental.@opaque (a::Float64,) -> _ct_wa_helper(a)

@noinline _ct_inval_fn(a::Float64) = a^2
const _CT_OC_INVAL = Base.Experimental.@opaque (a::Float64,) -> _ct_inval_fn(a)

@noinline _ct_ajoute!(l) = (b = zeros(2); push!(l, b); b)
@noinline _ct_ajoute_dict!(d, k) = get!(() -> zeros(2), d, k)
@noinline _ct_ajoute_ref!(r) = (b = zeros(2); r[] = b; b)
mutable struct _CtBoxVec
    v::Vector{Float64}
end
@noinline _ct_ajoute_field!(box) = (b = zeros(2); box.v = b; b)
@noinline _ct_ajoute_deux!(l1, l2) = (b = zeros(2); push!(l1, b); push!(l2, b); b)
@noinline _ct_store_ref!(r, b) = (r[] = b; nothing)
@noinline _ct_ajoute_indirect!(r) = (b = zeros(2); _ct_store_ref!(r, b); b)

@noinline _ct_my_push!(l, v) = (push!(l, v); nothing)
mutable struct _CtBag
    data::Vector{Vector{Float64}}
end
@noinline _ct_bag_push!(bag::_CtBag, v) = (push!(bag.data, v); nothing)
struct _CtHolder
    v::Vector{Float64}
end
const _CT_HOLDER = _CtHolder([1.0, 2.0])
@noinline _ct_store_bag!(b, v) = (push!(b, v); nothing)

struct _CtReadOnlyMat{T} <: AbstractMatrix{T}
    m::Matrix{T}
end
Base.size(a::_CtReadOnlyMat) = size(a.m)
Base.getindex(a::_CtReadOnlyMat, i::Int, j::Int) = a.m[i, j] * (i + j)

struct _CtTwoStacks
    a::Vector{Vector{Float64}}
    b::Vector{Vector{Float64}}
end
@noinline function _ct_tuple_disjoint(t)
    ts, x_const, y_act = t
    push!(ts.a, x_const)
    ts.b[1][1] = y_act[1]
    return ts.b[1][1] + ts.a[end][1]
end
@noinline function _ct_tuple_deep(t)
    ts = t[1][1]
    push!(ts.a, t[2])
    ts.b[1][1] = t[3][1]
    return ts.b[1][1] + ts.a[end][1]
end
@noinline function _ct_tuple_same(t)
    ts, x_const, y_act = t
    push!(ts.a, x_const)
    ts.a[1][1] = y_act[1]
    return ts.a[1][1]
end

struct _CtBCBox{T}
    val::T
end
@noinline _ct_use_bc(w::_CtBCBox) = sum(Base.Broadcast.materialize(w.val))
@noinline _ct_use_bc_pair(w::_CtBCBox) = sum(Base.Broadcast.materialize(w.val[1])) +
                                         sum(Base.Broadcast.materialize(w.val[2]))

@enum _CtEnum _CT_A _CT_B
struct _CtWithEnum
    x::Float64
    mode::_CtEnum
end
struct _CtActiveEnumStruct <: Enum{Int}
    x::Float64
end
const _CT_OPAQUE_PAIR = Base.Experimental.@opaque (x::Float64, y::Float64) -> x * y
function _ct_opaque_union(x::Float64, flag::Bool)
    y = flag ? x : nothing
    return _CT_OPAQUE_PAIR(x, y)
end

@testset "OpaqueClosure, stored-and-returned objects & forward globals" begin
    x0 = [3.0, 2.0]
    R_nw = AutoIRDiff(chainrules_warn = false, boxes_warn = false)
    F_nw = AutoIRDiffForward(chainrules_warn = false, boxes_warn = false)

    @testset "OpaqueClosure" begin
        f_pair(x, oc) = oc(x[1], x[2])
        f_one(x, oc) = oc(x[1])
        for b in (R_nw, F_nw)
            @test DI.derivative(_CT_OC_SQ, b, 3.0) ≈ 6.0
            @test DI.gradient(_CT_OC_NORM, b, x0) ≈ 2x0
            @test_throws ArgumentError DI.gradient(f_pair, b, x0, DI.Constant(_CT_OC_SQ))
            @test_throws ArgumentError DI.gradient(
                f_one, b, Float32.(x0), DI.Constant(_CT_OC_SQ))
        end
        for b in (R_nw, F_nw)
            @test DI.gradient(x -> _CT_OC_SQ(x[1]) * x[2], b, x0) ≈ [12.0, 9.0]
            @test DI.gradient(x -> (v = copy(x); _CT_OC_MUT(v, x[1]); sum(v)), b, x0) ≈
                  [9.0, 3.0]
            @test DI.gradient(x -> sum(abs2, _CT_OC_VIEW(x)), b, [3.0, 2.0, 5.0]) ≈
                  [6.0, 4.0, 0.0]
            @test DI.gradient(x -> _CT_OC_UNTYPED_RET(x[1]) * x[2], b, x0) ≈
                  [(6.0 + cos(3.0)) * 2.0, 9.0 + sin(3.0)]
            @test DI.gradient(x -> _CT_OC_VARARG(x[1], x[2]), b, x0) ≈ [6.0, 4.0]
            @test DI.gradient(x -> _CT_OC_ZERO() * x[1] + x[2], b, x0) ≈ [3.0, 1.0]
            @test DI.gradient(x -> _CT_OC_BOX_RET(x[1]) * x[2], b, x0) ≈ [24.0, 18.0]
        end
        # Uninferred Any-returning opaques: refused in reverse, accepted in forward
        @test_throws ArgumentError DI.gradient(x -> _CT_OC_UNTYPED(x[1]) * x[2], R_nw, x0)
        @test DI.gradient(x -> _CT_OC_UNTYPED(x[1]) * x[2], F_nw, x0) ≈
              [(6.0 + cos(3.0)) * 2.0, 9.0 + sin(3.0)]
        @test_throws ArgumentError DI.gradient(x -> _CT_OC_BOX(x[1]) * x[2], R_nw, x0)
        @test DI.gradient(x -> _CT_OC_BOX(x[1]) * x[2], F_nw, x0) ≈ [24.0, 18.0]

        # World-age preservation
        f_arg(x, oc) = oc(x[1]) * x[2]
        for b in (R_nw, F_nw)
            @test DI.gradient(x -> _CT_OC_WA_OLD(x[1]) * x[2], b, x0) ≈ [24.0, 18.0]
            @test DI.gradient(x -> _CT_OC_WA_NEW(x[1]) * x[2], b, x0) ≈ [120.0, 90.0]
            p = DI.prepare_gradient(f_arg, b, x0, DI.Constant(_CT_OC_WA_OLD))
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(_CT_OC_WA_OLD)) ≈ [24.0, 18.0]
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(_CT_OC_WA_NEW)) ≈ [120.0, 90.0]
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(_CT_OC_WA_OLD)) ≈ [24.0, 18.0]
        end

        # Dynamic arg, branch, vector of opaques, struct field
        f_branch(x, o1, o2) = (x[1] > 0 ? o1 : o2)(x[1]) * x[2]
        f_vec(x, ocs) = ocs[1](x[1]) * x[2] + ocs[2](x[2])
        f_struct(x, h) = h.oc(x[1]) * x[2]
        for b in (R_nw, F_nw)
            @test DI.gradient(f_arg, b, x0, DI.Constant(_CT_OC_SQ)) ≈ [12.0, 9.0]
            @test DI.gradient(f_arg, b, x0, DI.Constant(_CT_OC_CUBE)) ≈ [54.0, 27.0]
            @test DI.gradient(
                f_branch, b, [3.0, 2.0], DI.Constant(_CT_OC_SQ), DI.Constant(_CT_OC_CUBE)) ≈
                  [12.0, 9.0]
            @test DI.gradient(
                f_branch, b, [-3.0, 2.0], DI.Constant(_CT_OC_SQ), DI.Constant(_CT_OC_CUBE)) ≈
                  [54.0, -27.0]
            @test DI.gradient(f_vec, b, x0, DI.Constant([_CT_OC_SQ, _CT_OC_CUBE])) ≈
                  [12.0, 21.0]
            @test DI.gradient(f_struct, b, x0, DI.Constant(_CtOCHolder(_CT_OC_SQ))) ≈
                  [12.0, 9.0]
        end

        # Same (source, world) with different capture types & values on reused prep
        make_cap(c) = Base.Experimental.@opaque (a::Float64,) -> a^2 * c
        oc_int, oc_flt, oc_flt2 = make_cap(2), make_cap(2.5), make_cap(5.0)
        for b in (R_nw, F_nw)
            p = DI.prepare_gradient(f_arg, b, x0, DI.Constant(oc_int))
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(oc_int)) ≈ [24.0, 18.0]
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(oc_flt)) ≈ [30.0, 22.5]
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(oc_flt2)) ≈ [60.0, 45.0]
            @test DI.gradient(f_arg, p, b, x0, DI.Constant(oc_int)) ≈ [24.0, 18.0]
        end

        # Captured mutable vector modified between calls on same prep
        f_cap_mut(x) = _CT_OC_CAP_MUT(x[1]) * x[2]
        for b in (R_nw, F_nw)
            p = DI.prepare_gradient(f_cap_mut, b, x0)
            _CT_CAP_V[1] = 2.0
            @test DI.gradient(f_cap_mut, p, b, x0) ≈ [24.0, 18.0]
            _CT_CAP_V[1] = 7.0
            @test DI.gradient(f_cap_mut, p, b, x0) ≈ [84.0, 63.0]
        end

        # ACT_MIXED & inactive-field structs through dynamic opaque
        f_mix(x, oc) = oc(_CtMixS([x[1]], x[2]))
        f_tag(x, oc) = oc(_CtTagS(x[1], :ok)) * x[2]
        for b in (R_nw, F_nw)
            @test DI.gradient(f_mix, b, x0, DI.Constant(_CT_OC_MIX)) ≈ [6.0, 12.0]
            @test DI.gradient(f_tag, b, x0, DI.Constant(_CT_OC_TAG)) ≈ [12.0, 9.0]
        end

        # Global write inside const & arg opaque refused in reverse, forward & batch
        f_gw_const(x) = (_CT_OC_GWRITE(x[1]); _CT_G_REF[] + x[2])
        f_gw_arg(x, oc) = (oc(x[1]); _CT_G_REF[] + x[2])
        for b in (R_nw, F_nw, AutoIRDiffForward(; chunksize = 2))
            @test_throws ArgumentError DI.gradient(f_gw_const, b, x0)
            @test_throws ArgumentError DI.gradient(
                f_gw_arg, b, x0, DI.Constant(_CT_OC_GWRITE))
        end

        # Local new_opaque_closure: active capture refused, constant capture allowed
        @noinline call_oc(oc, a) = oc(a)
        function f_local_act(x)
            c = x[2]
            oc = Base.Experimental.@opaque (a::Float64,) -> a^2 * c
            return call_oc(oc, x[1])
        end
        function f_local_const(x)
            c = 5.0
            oc = Base.Experimental.@opaque (a::Float64,) -> a^2 * c
            return (call_oc(oc, x[1])::Float64) * x[2]
        end
        for b in (R_nw, F_nw)
            @test_throws ArgumentError DI.gradient(f_local_act, b, x0)
            @test DI.gradient(f_local_const, b, x0) ≈ [60.0, 45.0]
        end

        # clear_plan_cache! resets opaque registry cleanly
        IRDiff.clear_plan_cache!()
        for b in (R_nw, F_nw)
            @test DI.gradient(x -> _CT_OC_SQ(x[1]) * x[2], b, x0) ≈ [12.0, 9.0]
            @test DI.gradient(f_arg, b, x0, DI.Constant(_CT_OC_SQ)) ≈ [12.0, 9.0]
        end

        # Second order (FF, FR, RF, RR) on dynamic arg opaque (scalar & mutating)
        f_mut_arg(x, oc) = (v = copy(x); oc(v, x[1]); sum(v))
        for (b1, b2) in ((F_nw, F_nw), (F_nw, R_nw), (R_nw, F_nw), (R_nw, R_nw))
            # A discarded primal still leaves a live tape, including non-linear intermediates.
            for (fn, oc, expected) in (
                (f_pair, _CT_OC_VARARG_RET, [2.0, 2.0]),
                (f_one, _CT_OC_SINE,
                    [exp(3.0) * cos(exp(3.0)) -
                     exp(6.0) * sin(exp(3.0)), 0.0]),
                (f_one, _CT_OC_UNTYPED_RET, [2.0 - sin(3.0), 0.0]))
                p = DI.prepare_gradient(fn, b1, x0, DI.Constant(oc))
                g = x -> sum(DI.gradient(fn, p, b1, x, DI.Constant(oc)))
                @test DI.gradient(g, b2, x0) ≈ expected
            end
            p1 = DI.prepare_gradient(f_arg, b1, x0, DI.Constant(_CT_OC_SQ))
            g1 = x -> sum(DI.gradient(f_arg, p1, b1, x, DI.Constant(_CT_OC_SQ)))
            @test DI.gradient(g1, b2, x0) ≈ [10.0, 6.0]

            pm1 = DI.prepare_gradient(f_mut_arg, b1, x0, DI.Constant(_CT_OC_MUT))
            gm1 = x -> sum(DI.gradient(f_mut_arg, pm1, b1, x, DI.Constant(_CT_OC_MUT)))
            @test DI.gradient(gm1, b2, x0) ≈ [3.0, 1.0]
        end

        # Fast-cache invalidation when a custom rule is added at a newer world
        p_inval_r = DI.prepare_gradient(f_arg, R_nw, x0, DI.Constant(_CT_OC_INVAL))
        p_inval_f = DI.prepare_gradient(f_arg, F_nw, x0, DI.Constant(_CT_OC_INVAL))
        @test DI.gradient(f_arg, p_inval_r, R_nw, x0, DI.Constant(_CT_OC_INVAL)) ≈
              [12.0, 9.0]
        @test DI.gradient(f_arg, p_inval_f, F_nw, x0, DI.Constant(_CT_OC_INVAL)) ≈
              [12.0, 9.0]
        @eval ChainRulesCore.rrule(::typeof(_ct_inval_fn), a::Float64) = (
            a^2, dy -> (ChainRulesCore.NoTangent(), 100.0 * dy))
        @eval ChainRulesCore.frule((_, da), ::typeof(_ct_inval_fn), a::Float64) = (
            a^2, 100.0 * da)
        @test Base.invokelatest(
            DI.gradient, f_arg, p_inval_r, R_nw, x0, DI.Constant(_CT_OC_INVAL)) ≈
              [200.0, 9.0]
        @test Base.invokelatest(
            DI.gradient, f_arg, p_inval_f, F_nw, x0, DI.Constant(_CT_OC_INVAL)) ≈
              [200.0, 9.0]
    end

    @testset "Stored-and-returned objects & field/element constant-write separation" begin
        function f_list(x)
            l = Vector{Vector{Float64}}()
            b = _ct_ajoute!(l)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(l[1])
        end
        function f_dict(x)
            d = Dict{Int,Vector{Float64}}()
            b = _ct_ajoute_dict!(d, 1)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(d[1])
        end
        function f_ref(x)
            r = Ref(zeros(2))
            b = _ct_ajoute_ref!(r)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(r[])
        end
        function f_field(x)
            box = _CtBoxVec(zeros(2))
            b = _ct_ajoute_field!(box)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(box.v)
        end
        function f_deux(x)
            l1, l2 = Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
            b = _ct_ajoute_deux!(l1, l2)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(l1[1]) + sum(l2[1])
        end
        function f_indirect(x)
            r = Ref(zeros(2))
            b = _ct_ajoute_indirect!(r)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(r[])
        end
        function f_loop(x)
            l = Vector{Vector{Float64}}()
            for k in 1:3
                b = _ct_ajoute!(l)
                b[1] = k * x[1]^2
                b[2] = k * x[2]^2
            end
            return sum(sum, l)
        end
        function f_branch_stored(x)
            l = Vector{Vector{Float64}}()
            b = x[1] > 0 ? _ct_ajoute!(l) : (c = zeros(2); push!(l, c); c)
            b[1] = x[1]^2 * 5.0
            b[2] = x[2]^3
            return sum(l[1])
        end
        for b in (R_nw, F_nw)
            @test DI.gradient(f_list, b, x0) ≈ [30.0, 12.0]
            @test DI.gradient(f_dict, b, x0) ≈ [30.0, 12.0]
            @test DI.gradient(f_ref, b, x0) ≈ [30.0, 12.0]
            @test DI.gradient(f_field, b, x0) ≈ [30.0, 12.0]
            @test DI.gradient(f_deux, b, x0) ≈ [60.0, 24.0]
            @test DI.gradient(f_indirect, b, x0) ≈ [30.0, 12.0]
            @test DI.gradient(f_loop, b, x0) ≈ [36.0, 24.0]
            @test DI.gradient(f_branch_stored, b, x0) ≈ [30.0, 12.0]
        end

        # Pushing a constant vector alongside an active vector does not mutate the constant vector
        A_const = [10.0, 20.0]
        function f_push_const_and_act(x, A)
            l = Vector{Vector{Float64}}()
            _ct_my_push!(l, A)
            _ct_my_push!(l, x)
            return sum(l[1]) + sum(abs2, l[2])
        end
        function f_bag_const_and_act(x, A)
            bag = _CtBag(Vector{Vector{Float64}}())
            _ct_bag_push!(bag, A)
            _ct_bag_push!(bag, x)
            return sum(bag.data[1]) + sum(abs2, bag.data[2])
        end
        function f_holder_promoted(x)
            b = Vector{Vector{Float64}}()
            v = _CT_HOLDER.v
            _ct_store_bag!(b, v)
            _ct_store_bag!(b, x)
            return sum(b[1]) + sum(abs2, b[2])
        end
        for b in (R_nw, F_nw)
            @test DI.gradient(f_push_const_and_act, b, x0, DI.Constant(A_const)) ≈
                  [6.0, 4.0]
            @test DI.gradient(f_bag_const_and_act, b, x0, DI.Constant(A_const)) ≈ [6.0, 4.0]
            @test DI.gradient(f_holder_promoted, b, x0) ≈ [6.0, 4.0]
        end

        # Negative guards: writing an active element INTO a constant vector via a container MUST throw
        @noinline _ct_write_elem!(l, v) = (l[1][1] = v; nothing)
        function f_bad_elem(x, A)
            l = Vector{Vector{Float64}}()
            _ct_my_push!(l, A)
            _ct_write_elem!(l, x[1]^2)
            return A[1] + x[2]
        end
        @noinline _ct_bag_write!(bag::_CtBag, v) = (bag.data[1][1] = v; nothing)
        function f_bad_bag(x, A)
            bag = _CtBag(Vector{Vector{Float64}}())
            _ct_bag_push!(bag, A)
            _ct_bag_write!(bag, x[1]^2)
            return A[1] + x[2]
        end
        for b in (R_nw, F_nw)
            @test_throws ArgumentError DI.gradient(
                f_bad_elem, b, x0, DI.Constant(copy(A_const)))
            @test_throws ArgumentError DI.gradient(
                f_bad_bag, b, x0, DI.Constant(copy(A_const)))
        end
    end

    @testset "Globals in forward mode" begin
        f_g1(x) = (_ct_ecrit_g(x[1]); _CT_G_FWD[] + x[2])
        f_gbox(x) = (_ct_run_box(_CtFnBox(_ct_ecrit_g), x[1]); _CT_G_FWD[] + x[2])
        for b in (R_nw, F_nw, AutoIRDiffForward(; chunksize = 2))
            @test_throws ArgumentError DI.gradient(f_g1, b, x0)
            @test_throws ArgumentError DI.gradient(f_gbox, b, x0)
        end
    end

    @testset "Read-only AbstractArray" begin
        A_ro = [1.0 2.0; 3.0 4.0]
        for b in (R_nw, F_nw)
            @test DI.gradient(M -> sum(_CtReadOnlyMat(M)), b, A_ro) ≈ [2.0 3.0; 3.0 4.0]
        end
    end

    @testset "Disjoint struct fields inside tuples" begin
        x_const = [1.0, 2.0]
        f_disjoint(y) = _ct_tuple_disjoint((
            _CtTwoStacks(Vector{Float64}[], [zeros(2)]), x_const, y))
        f_deep(y) = _ct_tuple_deep((
            (_CtTwoStacks(Vector{Float64}[], [zeros(2)]),), x_const, y))
        f_same(y) = _ct_tuple_same((
            _CtTwoStacks(Vector{Float64}[], [zeros(2)]), x_const, y))
        for b in (R_nw, F_nw)
            @test DI.gradient(f_disjoint, b, [3.0, 4.0]) ≈ [1.0, 0.0]
            @test DI.gradient(f_deep, b, [3.0, 4.0]) ≈ [1.0, 0.0]
            @test_throws ArgumentError DI.gradient(f_same, b, [3.0, 4.0])
        end
    end

    @testset "Broadcasted wrapped in a struct" begin
        f_bc1(x) = _ct_use_bc(_CtBCBox(Base.Broadcast.broadcasted(tanh, x)))
        f_bc2(x) = _ct_use_bc(_CtBCBox(Base.Broadcast.broadcasted(*, x[1], x)))
        function f_bc3(x)
            s = 0.0
            for k in 1:3
                b1 = Base.Broadcast.broadcasted(tanh, k .* x)
                b2 = Base.Broadcast.broadcasted(sin, x .+ k)
                s += _ct_use_bc_pair(_CtBCBox((b1, b2)))
            end
            return s
        end
        xv = [0.4, -0.7, 1.2]
        for fn in (f_bc1, f_bc2, f_bc3)
            @test DI.gradient(fn, R_nw, xv)≈DI.gradient(fn, F_nw, xv) rtol=1e-10
        end
    end

    @testset "Inactive values stored in arrays of references" begin
        function f_undef_nothing(x)
            v = Vector{Union{Nothing,Vector{Float64}}}(undef, 4)
            v[1] = x
            v[2] = nothing
            return sum(v[1])
        end
        function f_overwrite_with_nothing(x)
            v = Vector{Union{Nothing,Vector{Float64}}}(undef, 2)
            v[1] = copy(x)
            s = sum(v[1] .^ 2)
            v[1] = nothing
            v[2] = x
            return s + sum(v[2])
        end
        function f_overwrite_nothing_with_vec(x)
            v = Vector{Union{Nothing,Vector{Float64}}}(undef, 2)
            v[1] = nothing
            b = v[1] === nothing ? 2.0 : 0.0
            v[1] = x
            return b * sum(v[1] .^ 2)
        end
        function f_int_union(x)
            v = Vector{Union{Int,Vector{Float64}}}(undef, 2)
            v[1] = 3
            v[2] = x
            v[1] = x .* 2
            v[2] = 5
            return sum(v[1])
        end
        xv = [1.5, -2.0, 0.5]
        for fn in (f_undef_nothing, f_overwrite_with_nothing,
            f_overwrite_nothing_with_vec, f_int_union)
            @test DI.gradient(fn, R_nw, xv)≈DI.gradient(fn, F_nw, xv) rtol=1e-12
        end
    end

    @testset "OpaqueClosure called with Union argument in forward mode" begin
        @test DI.derivative(x -> _ct_opaque_union(x, true), F_nw, 2.5) ≈ 5.0
        @test_throws ArgumentError DI.derivative(
            x -> _ct_opaque_union(x, false), F_nw, 2.5)
    end

    @testset "Primitive Enum inactivity and non-primitive Enum subtypes" begin
        @test IRDiff.is_inactive_type(_CtEnum)
        @test !IRDiff.is_inactive_type(_CtActiveEnumStruct)
        @test IRDiff.zero_tangent(_CT_A) === nothing
        @test IRDiff.zero_tangent(_CtWithEnum(3.0, _CT_A)) === _CtWithEnum(0.0, _CT_A)
        @test IRDiff.zero_tangent(_CtActiveEnumStruct(3.0)) === _CtActiveEnumStruct(0.0)
        @test DI.pushforward(
            w -> w.mode == _CT_A ? w.x^2 : w.x^3, F_nw, _CtWithEnum(3.0, _CT_A),
            (_CtWithEnum(1.0, _CT_A),)) == (6.0,)
        @test DI.pushforward(
            e -> e.x^2, F_nw, _CtActiveEnumStruct(3.0),
            (_CtActiveEnumStruct(1.0),)) == (6.0,)
    end

    @testset "zero_shadow! forward rule on shared-reference containers and immutables" begin
        f_shared(x::Float64) = begin
            v = [x, 2x]
            a = [(v, v)]
            IRDiff.zero_shadow!(a)
            return a[1][1][1]
        end
        @test DI.derivative(f_shared, AutoIRDiffForward(; chunksize = 1), 3.0) == 0.0
        @test DI.gradient(
            x -> f_shared(x[1]) + x[2]^2, AutoIRDiffForward(; chunksize = 2),
            [3.0, 4.0]) == [0.0, 8.0]
        @test DI.gradient(
            x -> IRDiff.zero_shadow!((x[1], x[2]))[1] + x[2]^2,
            AutoIRDiffForward(; chunksize = 2), [3.0, 4.0]) == [0.0, 8.0]
    end
end
