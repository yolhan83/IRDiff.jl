# Shared setup for container storage & element-type matrix tests.
using IRDiff, LinearAlgebra, Test, FiniteDifferences, ForwardDiff, JLArrays
import DifferentiationInterface as DI
import Random

const R, F = AutoIRDiff(), AutoIRDiffForward()
const FR, RF = DI.SecondOrder(F, R), DI.SecondOrder(R, F)
const FDM = central_fdm(5, 1)

# `mk` builds a value from `x`, `rd` gives a number from it
struct FI
    a::Float64
    n::Int
end
struct FS
    a::Float64
    s::Symbol
end
struct P2
    a::Float64
    b::Float64
end
struct AI
    v::Vector{Float64}
    n::Int
end
struct A1
    v::Vector{Float64}
end
struct AA
    v::Vector{Float64}
    w::Vector{Float64}
end
struct NS
    p::FI
    q::P2
end
struct NA
    p::AI
    q::A1
end
mutable struct Box{T}
    e::T
    k::Int
end
mk(::Val{:FI}, x, i) = FI(x[i]^2, i)
rd(e::FI) = e.a * e.n
mk(::Val{:FS}, x, i) = FS(x[i]^2, :s)
rd(e::FS) = e.a^2
mk(::Val{:P2}, x, i) = P2(x[i]^2, x[1])
rd(e::P2) = e.a * e.b
mk(::Val{:AI}, x, i) = AI(x .* i, i)
rd(e::AI) = sum(abs2, e.v) * e.n
mk(::Val{:A1}, x, i) = A1(x .* i)
rd(e::A1) = sum(abs2, e.v)
mk(::Val{:AA}, x, i) = AA(x .* i, x .+ i)
rd(e::AA) = dot(e.v, e.w)
mk(::Val{:NS}, x, i) = NS(FI(x[i]^2, i), P2(x[1], x[i]))
rd(e::NS) = e.p.a * e.p.n * e.q.b + e.q.a
mk(::Val{:NA}, x, i) = NA(AI(x .* i, i), A1(x .+ i))
rd(e::NA) = dot(e.p.v, e.q.v) * e.p.n
mk(::Val{:tFI}, x, i) = (x[i]^2, i)
rd(e::Tuple{Float64,Int}) = e[1] * e[2]
mk(::Val{:tAI}, x, i) = (x .* i, i)
rd(e::Tuple{Vector{Float64},Int}) = sum(abs2, e[1]) * e[2]
mk(::Val{:tAS}, x, i) = (x .* i, :u)
rd(e::Tuple{Vector{Float64},Symbol}) = sum(abs2, e[1])
mk(::Val{:nAI}, x, i) = (v = x .* i, n = i)
rd(e::@NamedTuple{v::Vector{Float64}, n::Int}) = sum(abs2, e.v) * e.n
mk(::Val{:nFI}, x, i) = (a = x[i]^2, n = i)
rd(e::@NamedTuple{a::Float64, n::Int}) = e.a * e.n
mk(::Val{:ttA}, x, i) = ((x .* i, i), (x[:],))
function rd(e::Tuple{Tuple{Vector{Float64},Int},Tuple{Vector{Float64}}})
    dot(e[1][1], e[2][1]) * e[1][2]
end
mk(::Val{:V}, x, i) = x .* i
rd(e::Vector{Float64}) = sum(abs2, e)
mk(::Val{:F}, x, i) = x[i]^2
rd(e::Real) = e^2
@noinline _ni(t, x) = mk(t, x, 2)
@noinline _id(e) = (e, 1)[1]

const CONTAINERS = Pair{Symbol,Any}[
    :lit => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)]; rd(v[1]) * rd(v[2])),
    :compr => (t, x) -> (v = [mk(t, x, i) for i in 1:2]; rd(v[1]) * rd(v[2])),
    :undef => (t, x) -> (e = mk(t, x, 1);
    v = Vector{typeof(e)}(undef, 2);
    v[1] = e;
    v[2] = mk(t, x, 2);
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(v[2])),
    :push => (t, x) -> (v = [mk(t, x, 1)];
    for i in 1:2
        push!(v, mk(t, x, i))
    end;
    e = pop!(v);
    rd(v[1]) * rd(v[2]) * rd(e)),
    :map => (t, x) -> (v = map(i -> mk(t, x, i), [1, 2]); sum(rd, v)),
    :vcat => (t, x) -> (v = vcat([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :append => (t, x) -> (v = append!([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :copy => (t, x) -> (
    v = copy([mk(t, x, 1), mk(t, x, 2)]); w = v[2:2]; rd(v[1]) * rd(w[1])),
    :matrix => (t, x) -> (
    v = reshape([mk(t, x, 1), mk(t, x, 2)], 1, 2); rd(v[1, 1]) * rd(v[1, 2])),
    :dict => (t, x) -> (e = mk(t, x, 1);
    d = Dict{Symbol,typeof(e)}();
    d[:a] = e;
    d[:b] = mk(t, x, 2);
    d[:a] = mk(t, x, 2);
    rd(d[:a]) * rd(d[:b])),
    :dictlit => (t, x) -> (d = Dict(:a => mk(t, x, 1), :b => mk(t, x, 2));
    s = 0.0;
    for (k, v) in d
        s += rd(v)
    end;
    s * rd(d[:a])),
    :dictbig => (t, x) -> (
    d = Dict(i => mk(t, x, 1 + i % 2) for i in 1:40); rd(d[3]) * rd(d[40])),
    :iddict => (t, x) -> (e = mk(t, x, 1);
    d = IdDict{Symbol,typeof(e)}();
    d[:a] = e;
    d[:b] = mk(t, x, 2);
    d[:a] = mk(t, x, 2);
    rd(d[:a]) * rd(d[:b])),
    :ref => (t, x) -> (r = Ref(mk(t, x, 1)); a = rd(r[]); r[] = mk(t, x, 2); a * rd(r[])),
    :box => (t, x) -> (
    r = Box(mk(t, x, 1), 3); a = rd(r.e); r.e = mk(t, x, 2); a * rd(r.e) * r.k),
    :tuple => (t, x) -> (r = (mk(t, x, 1), x[1], mk(t, x, 2)); rd(r[1]) * r[2] * rd(r[3])),
    :branch => (t, x) -> (e = x[1] > 100 ? mk(t, x, 1) : mk(t, x, 2); rd(e)),
    :loopvar => (t, x) -> (e = mk(t, x, 1);
    s = 0.0;
    for i in 1:2
        s += rd(e)
        e = mk(t, x, i)
    end;
    s * rd(e)),
    :late => (t, x) -> (s = 0.0;
    local e;
    for i in 1:3
        i > 1 && (s += rd(e))
        e = mk(t, x, 1 + i % 2)
    end;
    s),
    :whilev => (t, x) -> (e = mk(t, x, 1);
    i = 1;
    while rd(e) < 50 && i < 4
        e = mk(t, x, 1 + i % 2)
        i += 1
    end;
    rd(e) * i),
    :deepcopy => (t, x) -> (v = deepcopy([mk(t, x, 1), mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :sliceset => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 1), mk(t, x, 2)];
    v[2:3] = v[1:2];
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(v[2]) * rd(v[3])),
    :appendself => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    append!(v, v);
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(v[3]) + rd(v[4])),
    :prepend => (t, x) -> (
    v = prepend!([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1]) * rd(v[2])^2),
    :insert => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    insert!(v, 2, mk(t, x, 2));
    rd(v[1]) * rd(v[2]) + rd(v[3])),
    :pushfirst => (t, x) -> (
    v = [mk(t, x, 1)]; pushfirst!(v, mk(t, x, 2)); rd(v[1]) * rd(v[2])^2),
    :popfirst => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 2)]; e = popfirst!(v); rd(v[1]) * rd(e)^2),
    :deleteat => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 2), mk(t, x, 2)]; deleteat!(v, 1); rd(v[1]) * rd(v[2])),
    :resize => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    resize!(v, 1);
    push!(v, mk(t, x, 2));
    rd(v[1]) * rd(v[2])),
    :emptyb => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    e = v[1];
    empty!(v);
    push!(v, mk(t, x, 2));
    rd(v[1]) * rd(e)),
    :reducevcat => (t, x) -> (
    v = reduce(vcat, [[mk(t, x, 1)], [mk(t, x, 2)]]); rd(v[1]) * rd(v[2])),
    :hcat => (t, x) -> (v = hcat([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1, 1]) * rd(v[1, 2])),
    :reverse => (t, x) -> (
    v = reverse([mk(t, x, 1), mk(t, x, 2)]); rd(v[1]) * rd(v[2])^2),
    :filter => (t, x) -> (
    v = filter(e -> rd(e) > 0, [mk(t, x, 1), mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :copyto => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 1)]; copyto!(v, [mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :copyto5 => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 1)];
    copyto!(v, 2, [mk(t, x, 1), mk(t, x, 2)], 2, 1);
    rd(v[1]) * rd(v[2])),
    :view => (t, x) -> (v = @view([mk(t, x, 1), mk(t, x, 2)][1:2]);
    w = copy(v);
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(w[1])),
    :fill => (t, x) -> (
    v = fill(mk(t, x, 1), 3); v[2] = mk(t, x, 2); rd(v[1]) * rd(v[2]) * rd(v[3])),
    :fillb => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 1)]; fill!(v, mk(t, x, 2)); rd(v[1]) * rd(v[2])),
    :bcast => (t, x) -> (v = mk.(Ref(t), Ref(x), 1:2); sum(rd.(v))),
    :bcasteq => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 1)]; v .= mk.(Ref(t), Ref(x), 1:2); sum(rd.(v))),
    :cat3 => (t, x) -> (
    v = cat([mk(t, x, 1)], [mk(t, x, 2)]; dims = 1); rd(v[1]) * rd(v[2])),
    :perm => (t, x) -> (
    v = permutedims([mk(t, x,1) mk(t, x,2)]); rd(v[1]) * rd(v[2])^2),
    :collect => (t, x) -> (v = collect(mk(t, x, i) for i in 1:2); rd(v[1]) * rd(v[2])),
    :sortby => (t, x) -> (
    v = sort([mk(t, x, 1), mk(t, x, 2)]; by = rd); rd(v[1]) * rd(v[2])^2),
    :mapdict => (t, x) -> (d = Dict(i => mk(t, x, i) for i in 1:2);
    delete!(d, 1);
    d[3] = d[2];
    w = collect(values(d));
    rd(w[1]) * rd(d[3])),
    :foldl => (t, x) -> foldl((s, e) -> s * rd(e), [mk(t, x, 1), mk(t, x, 2)]; init = 1.0),
    :noinl => (t, x) -> (e = _ni(t, x); rd(_id(e)))
]

const ELEMENTS = (:FI, :FS, :AI, :tAI, :nAI, :ttA, :V, :F)
# The others are only different by their shadows: one container of each kind
const OTHERS = (:P2, :A1, :AA, :NS, :NA, :tFI, :tAS, :nFI)
const SOME = (:compr, :push, :dict, :iddict, :ref, :late, :insert, :vcat)

const ARRAY_BASIC_KEYS = (
    :lit, :compr, :undef, :push, :map, :vcat, :append, :copy,
    :matrix, :deepcopy, :sliceset, :appendself, :prepend, :insert, :pushfirst)
const ARRAY_OPS_KEYS = (
    :popfirst, :deleteat, :resize, :emptyb, :reducevcat, :hcat, :reverse, :filter,
    :copyto, :copyto5, :view, :fill, :fillb, :bcast, :bcasteq, :cat3,
    :perm, :collect, :sortby, :foldl, :noinl)
const DICT_REF_KEYS = (
    :dict, :dictlit, :dictbig, :iddict, :mapdict, :ref,
    :box, :tuple, :branch, :loopvar, :late, :whilev)

@assert length(ARRAY_BASIC_KEYS) + length(ARRAY_OPS_KEYS) + length(DICT_REF_KEYS) ==
        length(CONTAINERS)
@assert Set((ARRAY_BASIC_KEYS..., ARRAY_OPS_KEYS..., DICT_REF_KEYS...)) ==
        Set(first.(CONTAINERS))

# The same buffers are used twice, at two points
function check(g, backend)
    p = DI.prepare_gradient(g, backend, [0.7, 1.3])
    return all(([0.7, 1.3], [1.1, 0.4], [0.7, 1.3])) do x
        isapprox(copy(DI.gradient(g, p, backend, x)),
            grad(FDM, g, x)[1]; rtol = 1e-6, atol = 1e-7)
    end
end
function same_as_forwarddiff(f, x = [0.7, 1.3])
    all((R, F)) do b
        isapprox(DI.gradient(f, b, x), ForwardDiff.gradient(f, x); rtol = 1e-10)
    end
end

function run_container_subset(keys)
    subset = filter(p -> first(p) in keys, CONTAINERS)
    @testset "$c of $e" for (c, f) in subset, e in (ELEMENTS..., OTHERS...)
        e in OTHERS && !(c in SOME) && continue
        t = Val(e)
        @test check(x -> f(t, x), R)
        c in SOME && @test check(x -> f(t, x), F)
    end
end
