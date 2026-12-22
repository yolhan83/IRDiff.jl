#=============================================================================
 Precompilation: gradients and second derivatives (forward over reverse) through DifferentiationInterface
=============================================================================#

@setup_workload begin
    x = [0.5, 1.5, 2.5]
    W = IRDiff._Workload
    @compile_workload begin
        backend = IRDiff.AutoIRDiff()
        DI.derivative(W.scalar, backend, 0.5)
        for f in (W.broadcast, W.loop)
            DI.gradient(f, backend, x)
            DI.hessian(f, backend, x)
        end
    end
    IRDiff.clear_plan_cache!()
end
