using Test
using IRDiff
import DifferentiationInterface as DI

@testset "Rule metadata invalidates compiled plans" begin
    f = x -> sum(abs2, x)
    x = [2.0, 3.0]
    for (hook, flag) in ((:reads_back, false), (:is_opaque, true))
        p = Base.invokelatest(IRDiff.prepare_gradient, f, x)
        @test Base.invokelatest(IRDiff.is_plan_valid, p.plan)
        @eval IRDiff.$hook(::typeof($f), ::Type{Tuple{Vector{Float64}}}) = $flag
        @test !Base.invokelatest(IRDiff.is_plan_valid, p.plan)
        fresh = Base.invokelatest(IRDiff.prepare_gradient, f, x)
        @test fresh.plan !== p.plan
        @test Base.invokelatest(IRDiff.gradient, fresh, f, x) == 2x
    end
end

@testset "Nested plan invalidation" begin
    m = Module()
    Core.eval(m, :(const DI = $DI))
    Core.eval(m, :(const R = $(AutoIRDiff())))
    Core.eval(m, :(const F = $(AutoIRDiffForward())))
    @eval m begin
        h(x) = x^3
        f(x) = h(x) + 1
        gf(x) = DI.derivative(f, F, x)
        gr(x) = DI.derivative(f, R, x)
        v(x::Vector{Float64}) = sum(t -> t * sin(t), x)
        g(x::Vector{Float64}) = sum(DI.gradient(v, R, x))
        nested(x) = DI.gradient(g, R, x)
        prepare(x) = DI.prepare_gradient(g, R, x)
        prepared(p, x) = DI.gradient(g, p, R, x)
        function check()
            return [(DI.value_and_derivative(f, b, 2.0),
                        DI.value_and_derivative(gf, b, 2.0),
                        DI.value_and_derivative(gr, b, 2.0)) for b in (F, R)]
        end
    end

    # Same input and return types throughout. A stale plan can run successfully
    # and silently compute both the old primal and the old derivative.
    @test @invokelatest(m.check()) == fill(((9.0, 12.0), (12.0, 12.0), (12.0, 12.0)), 2)
    old = Base.get_world_counter()
    @eval m h(x)=2x^3
    @test @invokelatest(m.check()) == fill(((17.0, 24.0), (24.0, 24.0), (24.0, 24.0)), 2)
    @eval m f(x)=x^4
    @test @invokelatest(m.check()) == fill(((16.0, 32.0), (32.0, 48.0), (32.0, 48.0)), 2)
    @eval m f(x::Float64)=x^2
    @test @invokelatest(m.check()) == fill(((4.0, 4.0), (4.0, 2.0), (4.0, 2.0)), 2)

    @test Base.invoke_in_world(old, @invokelatest(m.check)) ==
          fill(((9.0, 12.0), (12.0, 12.0), (12.0, 12.0)), 2)
    @test @invokelatest(m.check()) == fill(((4.0, 4.0), (4.0, 2.0), (4.0, 2.0)), 2)

    # Removing a specialization restores dispatch to the generic method.
    Base.delete_method(@invokelatest(which(m.f, (Float64,))))
    @test @invokelatest(m.check()) == fill(((16.0, 32.0), (32.0, 48.0), (32.0, 48.0)), 2)

    # Changing the reduction also changes the layout of the internal tape.
    x = [0.3, 0.7]
    expected = @. 2cos(x) - x * sin(x)
    @test @invokelatest(m.nested(x)) ≈ expected
    prep = @invokelatest(m.prepare(x))
    @eval m begin
        v(x::Vector{Float64}) = mapreduce(t -> t * sin(t), +, x)
        g(x::Vector{Float64}) = sum(DI.gradient(v, R, x))
    end
    @test @invokelatest(m.nested(x)) ≈ expected
    @test @invokelatest(m.prepared(prep, x)) ≈ expected
    @eval m v(x::Vector{Float64})=sum(abs2, x)
    @test @invokelatest(m.nested(x)) ≈ fill(2.0, length(x))
    @test @invokelatest(m.prepared(prep, x)) ≈ expected
end
