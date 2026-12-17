# Random programs that change the length of vectors (`push!`, `pop!`, `insert!`, `empty!`...), fill vectors of structs and
# dictionaries, often inside a branch, against ForwardDiff. Not part of `runtests.jl`.
#     julia --project=test test/fuzz_vectors.jl 1 100        # seeds 1 to 100, reverse and forward
#     SO=1 julia --project=test test/fuzz_vectors.jl 1 100   # Hessians too
#     julia --project=test test/fuzz_vectors.jl 7            # only print the program of seed 7
# Programs that throw by themselves are skipped (about one half).
using IRDiff, ForwardDiff, Random;
import DifferentiationInterface as DI
struct Cell{T}
    a::T
    n::Int
end
struct Bag{T}
    v::Vector{T}
    n::Int
end
pick(r, xs) = xs[rand(r, 1:length(xs))]
idx(r, v) = pick(r, ["1", "length($v)", "1+mod(i,length($v))", "1+mod(length($v),2)"])
function scal(r, d = 2)
    d == 0 && return pick(r,
        ["x[1]", "x[2]", "x[3]", "e", "s", "v[$(idx(r,"v"))]", "w[$(idx(r,"w"))]",
            "c[$(idx(r,"c"))].a", "b.v[$(idx(r,"b.v"))]", "0.5", "d[:a]"])
    k = rand(r, 1:6)
    a, b = scal(r, d - 1), scal(r, d - 1)
    k == 1 ? "sin($a)" :
    k == 2 ? "($a*$b)" :
    k == 3 ? "($a+$b)" : k == 4 ? "tanh($a-$b)" : k == 5 ? "cos($a)*$b" : a
end
function cond(r)
    pick(r, [
        "x[1]>0.3", "isodd(i)", "i>1", "$(scal(r,1))>0.2", "length(v)>3", "e<w[1]"])
end
function vec_(r)
    pick(r,
        ["v", "w", "[$(scal(r,1)),$(scal(r,1))]", "v[1:end]",
            "w.*$(scal(r,0))", "b.v", "copy(v)", "reverse(w)"])
end
function stmt(r, d, ind)
    p = "  "^ind
    V = pick(r, ["v", "w"])
    k = rand(r, 1:(d > 0 ? 24 : 20))
    k == 1 ? "$(p)push!($V,$(scal(r)))\n" :
    k == 2 ? "$(p)length($V)>1 && pop!($V)\n" :
    k == 3 ? "$(p)e=length($V)>1 ? pop!($V) : $(scal(r,1))\n" :
    k == 4 ? "$(p)insert!($V,$(pick(r,["1","length($V)+1","2"])),$(scal(r)))\n" :
    k == 5 ? "$(p)length($V)>1 && deleteat!($V,$(idx(r,V)))\n" :
    k == 6 ? "$(p)pushfirst!($V,$(scal(r)))\n" :
    k == 7 ? "$(p)length($V)>1 && (e=popfirst!($V))\n" :
    k == 8 ? "$(p)length($V)<9 && append!($V,$(vec_(r)))\n" :
    k == 9 ? "$(p)length($V)<9 && prepend!($V,$(vec_(r)))\n" :
    k == 10 ? "$(p)$V[$(idx(r,V))]=$(scal(r))\n" :
    k == 11 ? "$(p)e=$(scal(r))\n" :
    k == 12 ? "$(p)s+=$(scal(r))\n" :
    k == 13 ? "$(p)$(cond(r)) && push!($V,e)\n" :
    k == 14 ? "$(p)$(cond(r)) && push!(c,Cell($(scal(r)),i))\n" :
    k == 15 ? "$(p)c[$(idx(r,"c"))]=Cell($(scal(r)),2)\n" :
    k == 16 ? "$(p)b=Bag($(vec_(r)),b.n+1)\n" :
    k == 17 ?
    "$(p)$V=filter(q->q>$(pick(r,["-9.0","0.1"])),$V); isempty($V) && push!($V,e)\n" :
    k == 18 ? "$(p)$(cond(r)) && (empty!($V); push!($V,$(scal(r))))\n" :
    k == 19 ? "$(p)$(cond(r)) && (d[:a]=$(scal(r)))\n" :
    k == 20 ? "$(p)resize!($V,1); push!($V,$(scal(r)))\n" :
    k == 21 ?
    "$(p)if $(cond(r))\n$(block(r,d-1,ind+1))$(p)else\n$(block(r,d-1,ind+1))$(p)end\n" :
    k == 22 ? "$(p)if $(cond(r))\n$(block(r,d-1,ind+1))$(p)end\n" :
    "$(p)for i in 1:$(rand(r,2:3))\n$(block(r,d-1,ind+1))$(p)end\n"
end
block(r, d, ind) = join(stmt(r, d, ind) for _ in 1:rand(r, 2:4))
function gen(r)
    "x->begin\n  T=eltype(x); i=1; e=x[1]*x[2]; s=zero(T); v=[x[1],x[2]]; w=[x[3]^2]; c=[Cell(x[2],1)]; b=Bag([x[3],x[1]],1); d=Dict(:a=>x[1]*x[3])\n" *
    block(
        r, 2, 1) * block(r, 2, 1) *
    "  s+sum(abs2,v)+2*sum(w)+c[end].a*c[1].n+c[1].a+sum(b.v)*b.n+d[:a]\nend"
end
function main(a, b, so)
    n = Dict{String,Int}()
    for seed in a:b
        r = Xoshiro(seed)
        src = gen(r)
        f = eval(Meta.parse(src))
        x = [0.713, 0.437, 1.291]
        ref = try
            Base.invokelatest(ForwardDiff.gradient, f, x)
        catch e
            n["skip"] = get(n, "skip", 0) + 1
            continue
        end
        (all(isfinite, ref) && maximum(abs, ref) < 1e8) || continue
        for (m, bk) in (("R", AutoIRDiff()), ("F", AutoIRDiffForward()))
            st = try
                p = Base.invokelatest(DI.prepare_gradient, f, bk, x)
                Base.invokelatest(DI.gradient, f, p, bk, x .+ 0.01)
                g = Base.invokelatest(DI.gradient, f, p, bk, x)
                isapprox(g, ref; rtol = 1e-7, atol = 1e-9) ? "ok" : "WRONG"
            catch e
                "THROW " * first(replace(sprint(showerror, e), '\n' => ' '), 110)
            end
            k = startswith(st, "THROW") ? "$m THROW" : "$m $st"
            n[k] = get(n, k, 0) + 1
            st == "ok" || (println("seed $seed $m $st"); flush(stdout))
        end
        if so
            H = Base.invokelatest(ForwardDiff.hessian, f, x)
            st = try
                isapprox(
                    Base.invokelatest(DI.hessian, f,
                        DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()), x),
                    H;
                    rtol = 1e-6,
                    atol = 1e-8) ? "ok" : "WRONG"
            catch e
                "THROW " * first(replace(sprint(showerror, e), '\n' => ' '), 110)
            end
            k = "H " * first(st, 5)
            n[k] = get(n, k, 0) + 1
            st == "ok" || (println("seed $seed H $st"); flush(stdout))
        end
    end
    println(n)
end
length(ARGS) == 1 ? println(gen(Xoshiro(parse(Int, ARGS[1])))) :
main(parse(Int, ARGS[1]), parse(Int, ARGS[2]), get(ENV, "SO", "0") == "1")
