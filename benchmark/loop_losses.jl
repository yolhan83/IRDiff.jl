# Second-order workloads shared with the numerical regression tests.
function stencil_loss(x, nt = 20)
    n = length(x)
    u = copy(x)
    v = similar(x)
    for t in 1:nt
        @inbounds for i in 2:(n - 1)
            a, b, c = u[i - 1], u[i], u[i + 1]
            v[i] = b + 0.1 * (a - 2b + c) + 0.01 * sin(b) * (c - a)
        end
        v[1] = u[1]
        v[n] = u[n]
        u, v = v, u
    end
    return sum(abs2, u)
end

function early_exit_loss(x)
    s = zero(eltype(x))
    for z0 in x
        z = z0
        for t in 1:100
            if z > 0.8
                break
            elseif z < -0.5
                z = sin(z)
                continue
            end
            z = tanh(z + 0.1)
        end
        s += z * z
    end
    return s
end
