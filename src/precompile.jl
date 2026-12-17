#=============================================================================
 Precompilation

 The compiler of IRDiff is itself Julia code: without this workload, the first derivative of a session waits for
 it to be compiled. The generated closures cannot be stored, so the plans made here are thrown away.
=============================================================================#

module _Workload

scalar(x) = sin(x) * x^2 + exp(-x)
function loop(x)
    s = zero(eltype(x))
    for i in eachindex(x)
        s += x[i]^2 * x[1]
    end
    return s
end
branch(x) = x[1] > 0 ? x[1] * x[2] : x[3]
function while_loop(x)
    y = x[1]
    while y < 10
        y = y * 2 + x[2]
    end
    return y
end
broadcast(x) = sum(sin.(x) .* x .+ 1)
linear(x) = sum((x * x') * x)
squared_norm(x) = sum(abs2, tanh.(x))
function in_place!(y, x)
    for i in eachindex(y)
        y[i] = 2 * x[i]
    end
    return nothing
end
function calls(x)
    y = similar(x)
    in_place!(y, x)
    return sum(abs2, y)
end
function dict(x)
    d = Dict(:a => x[1], :b => x[2])
    d[:a] = d[:b] * x[3]
    return d[:a] * d[:b]
end

end # module

@setup_workload begin
    x = [0.5, 1.5, 2.5]
    @compile_workload begin
        W = _Workload
        prep = prepare_ad(W.scalar, 0.5)
        execute_ad!(prep, 1.0, W.scalar, 0.5)
        pushforward(W.scalar, 0.5, 1.0)
        for f in (W.loop, W.branch, W.while_loop, W.broadcast, W.linear, W.calls)
            prep = prepare_ad(f, x)
            execute_ad!(prep, 1.0, f, x)
            pushforward(f, x, x)
        end
        for (f, y) in (
            (W.dict, x), (W.squared_norm, x), (W.broadcast, big.(x)), (W.loop, big.(x)))
            prep = prepare_ad(f, y)
            execute_ad!(prep, one(eltype(y)), f, y)
        end
    end
    clear_plan_cache!()
end
