# Sparse Jacobians and Hessians through `AutoSparse`
module SparseTests

using IRDiff, ForwardDiff, SparseArrays, Test
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
import DifferentiationInterface as DI
using DifferentiationInterface: AutoSparse, SecondOrder

function sparse_backend(b)
    AutoSparse(
        b; sparsity_detector = TracerSparsityDetector(),
        coloring_algorithm = GreedyColoringAlgorithm())
end

# Second differences: tridiagonal
function differences!(y, x)
    n = length(x)
    for i in 1:n
        l = i == 1 ? zero(eltype(x)) : x[i - 1]
        r = i == n ? zero(eltype(x)) : x[i + 1]
        y[i] = l - 2 * x[i] + r + x[i]^3
    end
    return nothing
end
differences(x) = (y = similar(x); differences!(y, x); y)
broadcasted(x) = x[2:end] .* x[1:(end - 1)] .+ sin.(x[2:end])
function energy(x)
    s = zero(eltype(x))
    for i in 2:length(x)
        s += (x[i] - x[i - 1])^2 * x[i] + sin(x[i])
    end
    return s
end

const x = [0.1 * i + sin(i) for i in 1:12]

@testset "AutoSparse" begin
    @testset "Jacobian, $(nameof(typeof(b)))" for b in (AutoIRDiff(), AutoIRDiffForward())
        backend = sparse_backend(b)
        for f in (differences, broadcasted)
            J = ForwardDiff.jacobian(f, x)
            @test DI.jacobian(f, backend, x) isa SparseMatrixCSC
            @test DI.jacobian(f, backend, x) ≈ J
            prep = DI.prepare_jacobian(f, backend, zero(x))
            out = similar(sparse(J))
            @test DI.jacobian!(f, out, prep, backend, x) ≈ J
            @test DI.jacobian!(f, out, prep, backend, 2x) ≈ ForwardDiff.jacobian(f, 2x)
        end
        y = similar(x)
        J = ForwardDiff.jacobian(differences, x)
        @test DI.jacobian(differences!, y, backend, x) ≈ J
        @test nnz(DI.jacobian(differences!, y, backend, x)) == 34
        prep = DI.prepare_jacobian(differences!, y, backend, x)
        out = similar(sparse(J))
        @test DI.jacobian!(differences!, y, out, prep, backend, x) ≈ J
        @test y ≈ differences(x)
    end
    @testset "Hessian" begin
        for b in (SecondOrder(AutoIRDiffForward(), AutoIRDiff()), AutoIRDiff(),
            SecondOrder(AutoIRDiff(), AutoIRDiffForward()))
            backend = sparse_backend(b)
            H = ForwardDiff.hessian(energy, x)
            @test DI.hessian(energy, backend, x) isa SparseMatrixCSC
            @test DI.hessian(energy, backend, x) ≈ H
            prep = DI.prepare_hessian(energy, backend, zero(x))
            out = similar(sparse(H))
            @test DI.hessian!(energy, out, prep, backend, x) ≈ H
            y, g, h = DI.value_gradient_and_hessian(energy, prep, backend, 2x)
            @test y ≈ energy(2x) && g ≈ ForwardDiff.gradient(energy, 2x) &&
                  h ≈ ForwardDiff.hessian(energy, 2x)
        end
    end
end

end # module
