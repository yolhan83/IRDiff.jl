# Shared setup for OhMyThreads extension tests (`ext/IRDiffOhMyThreadsExt.jl`).
using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
import ForwardDiff
using StaticArrays: SVector
using OhMyThreads: OhMyThreads, tmap, tmap!, tmapreduce, treduce, treducemap, tcollect,
                   tforeach,
                   index_chunks, chunks, @tasks, WithTaskIndex, SerialScheduler,
                   StaticScheduler,
                   GreedyScheduler, RoundRobin, TeamScheduler

const FWD = AutoIRDiffForward(chainrules_warn = false, boxes_warn = false)
const REV = AutoIRDiff(chainrules_warn = false, boxes_warn = false)
const X = [0.3 + 0.1i + 0.01i^2 for i in 1:12]
const W = [1.0 + i / 7 for i in 1:12]

struct Model{T}
    scale::T
    weights::Vector{T}
    power::Int
end

function check(f; x = X, second = false)
    y, g = f(x), ForwardDiff.gradient(f, x)
    for backend in (FWD, REV)
        x0 = copy(x)
        v, d = DI.value_and_gradient(f, backend, x0)
        (v ≈ y && typeof(v) === typeof(y) && d ≈ g && x0 == x) || return false
    end
    second || return true
    return DI.hessian(f, DI.SecondOrder(FWD, REV), x) ≈ ForwardDiff.hessian(f, x)
end
