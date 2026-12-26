# OhMyThreads captured state, buffers per task, and `tforeach` / `@tasks` loops.
module OhMyThreadsCapturesLoopsTests
include("helpers/ohmythreads.jl")

@testset "OhMyThreads: captured state" begin
    @test check(x -> tmapreduce(i -> x[i] * x[1] * W[i], +, 1:12); second = true)
    @test check(x -> (a = x[2]; tmapreduce(t -> a * t^2, +, x)))
    @test check(x -> (a = x[3]; sum(abs2, tmap(i -> a * x[i], 1:12))); second = true)
    @test check(x -> (m = Model(x[1], x[2:5], 3);
    tmapreduce(i -> m.scale * m.weights[i]^m.power, +, 1:4)))
    # A vector of vectors, read then written. Julia 1.14.0-rc1 crashed when the reverse pass put back undefined entries.
    @test check(x -> (v = [x[1:2], x[2:3]]; tmapreduce(i -> sum(abs2, v[i]), +, 1:2)))
    function with_buffers(x)
        buffers = [zeros(eltype(x), 4) for _ in 1:4]
        return tmapreduce(+, 1:4) do i
            b = buffers[i]
            b .= x[i] .* (1:4)
            sum(abs2, b)
        end
    end
    @test check(with_buffers)
    # The derivative goes on in the array that the function has written
    @test check(x -> (y = zeros(eltype(x), 12);
    tmap(i -> (y[i] = x[i]^2; x[i]), 1:12);
    sum(y .* W)))
    # An array that was used before the function writes in it
    @test check(x -> (y = x .^ 2;
    s = sum(abs2, y);
    tmap(i -> (y[i] = x[i]^3; 0.0), 1:12);
    s * sum(y)))
    # One buffer per task
    function with_task_index(x)
        buffers = [zeros(eltype(x), 4) for _ in 1:4]
        f = WithTaskIndex((task, i) -> (b = buffers[task]; b .= x[i] .* (1:4); sum(abs2, b)))
        return tmapreduce(f, +, 1:12; ntasks = 4)
    end
    @test check(with_task_index)
end

@testset "OhMyThreads: tforeach and @tasks loops" begin
    # Without a keyword argument, then with one
    function squares(x)
        y = zeros(eltype(x), 12)
        tforeach(i -> (y[i] = x[i]^2 * x[1]), 1:12)
        return sum(y .* W)
    end
    @test check(squares; second = true)
    for scheduler in (:serial, :static, :greedy)
        @test check(x -> (y = zeros(eltype(x), 12);
        tforeach(i -> (y[i] = x[i]^2 * x[1]), 1:12; scheduler);
        sum(y .* W)))
    end
    # Several arrays, and elements that the function writes in
    @test check(x -> (y = zeros(eltype(x), 12);
    tforeach((i, t) -> (y[i] = t^3), 1:12, x);
    sum(y .*
        W)))
    @test check(x -> (Y = reshape(x, 3, 4) .^ 2;
        tforeach(c -> (c .*= x[1]), eachcol(Y));
        sum(vec(Y) .* W)); second = true)
    @test check(x -> (y = x .^ 2;
    tforeach(v -> (v .*= x[1]), chunks(y; n = 3));
    sum(y .*
        W)))
    @test check(x -> (y = zeros(eltype(x), 12);
    tforeach(I -> foreach(i -> y[i] = x[i]^2, I), index_chunks(x; n = 3));
    sum(y .* W)))
    # Values used before the loop replaces them, and a loop over nothing
    @test check(x -> (y = x .^ 2;
    s = sum(abs2, y);
    tforeach(i -> (y[i] = x[i]^3), 1:12);
    s *
    sum(y)))
    @test check(x -> (y = x .^ 2; tforeach(i -> (y[i] = 0), 1:0); sum(y)))
    function buffer_per_task(x)
        buffers = [zeros(eltype(x), 2) for _ in 1:4]
        y = zeros(eltype(x), 12)
        f = WithTaskIndex((task, i) -> (b = buffers[task];
        b .= x[i] .* (1:2);
        y[i] = b[1] *
               b[2]))
        tforeach(f, 1:12; ntasks = 4)
        return sum(y .* W)
    end
    @test check(buffer_per_task)
    function macro_loop(x)
        y = zeros(eltype(x), 12)
        @tasks for i in 1:12
            @set ntasks = 3
            y[i] = x[i]^2 * x[1]
        end
        return sum(y .* W)
    end
    @test check(macro_loop)
end
end # module
