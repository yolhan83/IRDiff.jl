# What the reverse pass computes again instead of reading it from the tape (`src/reverse/recomputed_values.jl`): how many numbers are
# recorded, and gradients of functions that write in their memory after they read it.
module RecomputedValues
using Test
using IRDiff
import ForwardDiff
import DifferentiationInterface as DI
const D = IRDiff
const R = AutoIRDiff()
const X = [0.7, -0.4, 1.3, 0.25, 0.9, -1.1]

# The stacks of numbers of a tape, with those of the functions that are called
function records(T::Type)
    T <: D.Stack && return records_of(T.parameters[1])
    T <: D.Tape && return sum(records, fieldtypes(T.parameters[1]); init = 0)
    return 0
end
records_of(T) = T <: AbstractFloat ? 1 : T <: D.Tape ? records(T) : 0
records(f, x = X) = records(typeof(D.prepare_gradient(f, x; backend = R).tape))
# How many times the reverse pass calls `g`
function reverse_calls(f, g)
    sci = D.closure_source(D.prepare_gradient(f, X; backend = R).plan.rev_mc.oc)
    return count(i -> D._extract_call(D._statement(i)).fn.f === g,
        (i for b in D.IRStructurizer.eachblock(sci.entry)
        for i in D.IRStructurizer.instructions(b)))
end

# An exponential written with cheap operations: a dozen intermediate values
@inline function long(x)
    n = round(x * 1.4426950408889634)
    r = muladd(n, -0.6931471805599453, x)
    p = evalpoly(r, (1.0, 1.0, 0.5, 1 / 6, 1 / 24, 1 / 120))
    t = p * reinterpret(Float64, (unsafe_trunc(Int, n) + 1023) << 52)
    return ifelse(x > 0, t, x * t) / (1 + t)
end
@noinline called(x) = long(x)
@noinline read_entry(u, i) = long(u[i])
@noinline read_index(x, p, i) = long(x[p[i]]) * x[p[i]]
@noinline change!(u, i) = (o = u[i]; u[i] = long(o) * o; u[i] * o)

macro looped(body)
    return esc(:(x -> begin
        r = 0.0
        for i in eachindex(x)
            $body
        end
        r
    end))
end
function simd(x)
    r = 0.0
    @inbounds @simd for i in eachindex(x)
        r += long(x[i])
    end
    return r
end
function while_loop(x)
    r, i = 0.0, 1
    while i <= length(x)
        r += long(x[i])
        i += 1
    end
    return r
end
function in_place(x)
    u = copy(x)
    for i in eachindex(u)
        u[i] = long(u[i])
    end
    return sum(u)
end
@generated function added(x, ::Val{N}) where {N}
    return Expr(:block, (:(x += $(k / 7)) for k in 1:N)..., :(x * x * x))
end
@generated function divided(x, ::Val{N}) where {N}
    return Expr(:block, (:(x /= $(1 + k / 7)) for k in 1:N)..., :(x * x * x))
end

@testset "What is recorded" begin
    # Everything comes from `x[i]`, which the reverse pass reads again
    @test records(@looped r += long(x[i])) == 0
    @test records(simd) == 0
    @test records(@looped r += called(x[i])) == 0
    @test records(@looped x[i] > 0.3 ? (r += long(x[i])) : (r -= x[i] * x[i])) == 0
    # One number for each iteration is enough: the sine, the variable
    @test records(@looped r += long(sin(x[i]))) == 1
    @test records(@looped r = long(r + x[i])) == 1
    # With the number that is overwritten, and the variable that a `while` always records
    @test records(in_place) == 2
    @test records(while_loop) == 2
    # An expensive function is not called again
    for f in (exp, sin, log1p)
        g = @looped (a = f(abs(x[i])); r += long(a) * a)
        @test records(g) == 1
        @test reverse_calls(g, f) <= 1       # that of its derivative
    end
    # Up to 32 cheap operations or 4 divisions for one number
    @test records(@looped r += added(x[i], Val(20))) == 0
    @test records(@looped r += added(x[i], Val(60))) == 1
    @test records(@looped r += divided(x[i], Val(3))) == 0
    @test records(@looped r += divided(x[i], Val(8))) == 1
end

const CASES = Any[
    "written after it is read" => function (x)
        u, r = copy(x), 0.0
        for i in eachindex(u)
            v = u[i]
            r += long(v)
            u[i] = v * r
            r += long(u[i])
        end
        return r
    end,
    "read by a function, then written" => function (x)
        u, r = copy(x), 0.0
        for i in eachindex(u)
            r += read_entry(u, i)
            u[i] = 2r
        end
        return r + sum(u)
    end,
    "written by a function" => function (x)
        u, r = copy(x), 0.0
        for i in eachindex(u)
            r += change!(u, i) * u[i]
            r += change!(u, 1)
        end
        return r
    end,
    "constant indices, then changed" => function (x)
        p, r = collect(eachindex(x)), 0.0
        for i in eachindex(p)
            r += read_index(x, p, i)
            p[i] = 1
        end
        return r
    end,
    "undefined before a branch" => function (x)
        local t, s
        r = 0.0
        for (i, v) in enumerate(x)
            if isodd(i)
                t = v * v
                s = t * v
            else
                r += t * s * v
            end
        end
        return r
    end,
    "exits" => function (x)
        r = 0.0
        for v in x
            a = v * v
            b = a * v
            b < -0.5 && continue
            c = b * a
            r += c * b + long(c)
            a > 1.5 && break
        end
        return r
    end,
    "nested loops" => function (x)
        r = 0.0
        for i in eachindex(x)
            a = long(x[i])
            s = a
            for j in 1:i
                s = long(s + a * x[j])
            end
            r += s * a
        end
        return r
    end,
    "a variable passed on" => function (x)
        p, q = x[1], x[2]
        for v in x
            p, q = q, long(p * v) + q
        end
        return p * q
    end,
    "computed but not used" => @looped((a = x[i]^2; b = a * a * a; c = b / (1 + b); r += a)),
    "`invoke`" => @looped((a = invoke(abs, Tuple{Real}, x[i]^2); r += a * a * x[i]))]

@testset "$name" for (name, f) in CASES
    p = DI.prepare_gradient(f, R, X)
    for x in (X, 2 .* X, reverse(X), abs.(X) .+ 0.1)
        expected = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, p, R, copy(x)) ≈ expected
        @test all(
            ((c, g),) -> g ≈ c .* expected, zip((1, 2), DI.pullback(f, R, x, (1.0, 2.0))))
    end
    v = [1.0, -0.5, 0.3, 0.8, -1.2, 0.4]
    @test DI.hvp(f, DI.SecondOrder(AutoIRDiffForward(), R), X, (v,))[1] ≈
          ForwardDiff.hessian(f, X) * v
end

end
