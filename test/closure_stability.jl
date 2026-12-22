# No dynamic dispatch inside the generated closures. `JET` and `@inferred` stop at the call of an `OpaqueClosure`: here the
# code of the closure itself is inferred, then read, with the closures and the functions of IRDiff that it calls.
module ClosureStabilityTests

using IRDiff, LinearAlgebra, Test

const CC = IRDiff.CC

function typed_code(oc::Core.OpaqueClosure)
    args = typeof(oc).parameters[1].parameters
    mi = CC.specialize_method(
        oc.source, Tuple{typeof(oc.captures),args...}, Core.svec())
    return typed_code(mi)
end
function typed_code(mi::Core.MethodInstance)
    CC.typeinf_code(CC.NativeInterpreter(Base.get_world_counter()), mi, true)
end

resolve(x) = x
resolve(x::QuoteNode) = x.value
resolve(x::GlobalRef) = isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : x
# Julia 1.14: typed code refers to a global by its `Core.BindingPartition`
function resolve(x::Core.BindingPartition)
    IRDiff._is_const_partition(x) ? Base.partition_restriction(x) : x
end

# Latest-world calls are `Core.Builtin` on Julia 1.13 and would otherwise be skipped
# silently by the builtin guard of `dispatches!` (demonstrated hole, audit §5.7 probe 8b).
# Mirror of `_STRICT_DYNAMIC_ENTRIES` in `src/compiler/strict.jl`.
const _DYNAMIC_LATEST = (
    Base.invokelatest, Core._call_latest, Base.invoke_in_world, Core._call_in_world)

closure(x) = nothing
closure(x::Core.OpaqueClosure) = x
closure(x::IRDiff.MistyClosure) = x.oc

# The calls that choose their method when the program runs, in `code` and what it calls, with where they are
function dispatches!(found, seen, code::Core.CodeInfo, where)
    for stmt in code.code
        s = stmt isa Expr && stmt.head === :(=) ? stmt.args[2] : stmt
        s isa Expr || continue
        for a in s.args
            oc = closure(resolve(a))
            oc === nothing || visit!(found, seen, oc)
        end
        if s.head === :invoke
            mi = s.args[1]
            mi isa Core.CodeInstance && (mi = CC.get_ci_mi(mi))
            mi.def isa Method && mi.def.module === IRDiff && visit!(found, seen, mi)
        elseif s.head === :call
            f = resolve(s.args[1])
            f === Core._apply_iterate && (push!(found, where => s); continue)
            # Latest-world builtins must be reported, not skipped as ordinary builtins.
            f in _DYNAMIC_LATEST && (push!(found, where => s); continue)
            T = f isa Union{Core.SSAValue,Core.Argument,Core.SlotNumber} ?
                CC.widenconst(CC.argextype(f, code, CC.VarState[])) : Core.Typeof(f)
            T <: Union{Core.Builtin,Core.IntrinsicFunction} && continue
            T <: Core.OpaqueClosure && isconcretetype(T) && continue
            push!(found, where => s)
        end
    end
    return found
end
function visit!(found, seen, x)
    key = x isa Core.OpaqueClosure ? x.source : x
    key in seen && return found
    push!(seen, key)
    code = typed_code(x)
    code isa Core.CodeInfo && dispatches!(found, seen, code, key)
    return found
end
dispatches(x) = visit!(Any[], Base.IdSet{Any}(), x)

@noinline squares(x) = x .^ 2
@noinline fill_squares!(y, x) = (for i in eachindex(y)
    y[i] = x[i]^2
end;
nothing)
struct Point{T}
    a::T
    v::Vector{T}
end

const SHAPES = [
    "number" => x -> sin(x[1]) * x[2] + exp(x[1]),
    "branch" => x -> x[1] > 0 ? x[1] * x[2] : x[3]^2,
    "loop" => x -> (s = 0.0;
    for i in eachindex(x)
        s += x[i]^2 * x[1]
    end;
    s),
    "while" => x -> (y = x[1];
    while y < 10
        y = 2y + x[2]^2
    end;
    y),
    "break" => x -> (s = 0.0;
    for v in x
        v > 1 && break
        s += v^2
    end;
    s),
    "broadcast" => x -> sum(sin.(x) .* x .+ 1),
    "broadcast in place" => x -> (y = copy(x); y .*= x[1]; y .+= x; sum(abs2, y)),
    "loop with a carried array" => x -> (y = x;
    for i in 1:2
        y = y .* 2
    end;
    sum(y)),
    "product" => x -> dot(x, (x * x') * x),
    "calls" => x -> (y = similar(x); fill_squares!(y, x); sum(squares(y))),
    "view" => x -> (v = view(x, 1:2); sum(v) * v[1]),
    "struct" => x -> (p = Point(x[1], x .* 2); p.a * p.v[2]),
    "vector of numbers" => x -> (v = [x[1], x[2]]; push!(v, x[3]); v[1] * v[3]),
    "closure" => x -> (a = x[1]; sum(map(t -> t * a, x))),
    "sum of a function" => x -> sum(t -> t^2 + sin(t), x),
    "vector that grows" => x -> (v = copy(x); append!(v, x); sum(abs2, v)),
    "vector of vectors" => x -> (vs = [x .* i for i in 1:2]; sum(vs[2]) * vs[1][1]),
    "dictionary" => x -> (d = Dict(1 => x[1]); d[2] = x[2]; d[1] * d[2]),
    "solve" => x -> (A = x * x' + I; sum(abs2, Matrix(A) \ x)),
    "least squares" => x -> (A = [x x .^ 2]; sum(abs2, A \ x)),
    "constant overwritten" => x -> (c = ones(eltype(x), 3); y = x .* c; c .= 2; sum(y .* c)),
    "reshape" => x -> (A = reshape(x, 1, 3); sum(A' * A))
]

@testset "No dynamic dispatch in the closures" begin
    # The check sees what it must see
    unstable(x) = x[1] + 1
    @test !isempty(dispatches(CC.specialize_method(
        which(unstable, (Vector{Any},)), Tuple{typeof(unstable),Vector{Any}}, Core.svec())))
    # Latest-world calls are seen too (regression test for the builtin skip above).
    with_latest(x) = Base.invokelatest(sin, x)
    with_iw(x) = Base.invoke_in_world(Base.get_world_counter(), sin, x)
    for f in (with_latest, with_iw)
        @test !isempty(dispatches(CC.specialize_method(
            which(f, (Float64,)), Tuple{typeof(f),Float64}, Core.svec())))
    end
    for T in (Float64, Float32)
        x = T[0.3, 1.2, 0.7]
        @testset "$name, $T" for (name, f) in SHAPES
            plan = prepare_gradient(f, x).plan
            @test isempty(dispatches(plan.fwds_mc.oc))
            @test isempty(dispatches(plan.rev_mc.oc))
            @test isempty(dispatches(prepare_pushforward(f, x).plan.mc.oc))
            @test isempty(dispatches(prepare_pushforward(f, x; width = 3).plan.mc.oc))
        end
    end
end

# A variable that a closure captures and that is assigned twice lives in a `Core.Box`, whose content has no type
@testset "No boxed variable" begin
    boxed = String[]
    Base.visit(Core.methodtable) do m
        # The generators of `@generated` functions run once, at compile time: their file is "none" (Julia 1.14:
        # their name holds `@generator`)
        m.module === IRDiff && isdefined(m, :source) && string(m.file) != "none" &&
            !occursin("@generator", string(m.name)) || return
        code = Base.uncompressed_ast(m).code
        any(st -> occursin("Core.Box", string(st)), code) &&
            push!(boxed, "$(basename(string(m.file))):$(m.line) $(m.name)")
    end
    @test boxed == String[]
end

end # module
