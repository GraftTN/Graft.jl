using Test
using GraftEvolution: AdaptiveGlobalKrylov, Evolution, step!
using GraftFoundation: TruncationScheme, TensorMap, mps_topology, ℂ, ←, ⊗
using GraftNetworks: TTNO, ZipMemoryError
using GraftTestUtils: product_ttns
using LinearAlgebra: dot, norm, normalize

_agk_matches(actual, target) = norm(actual - target) <= 1e-10 * max(1, norm(target))

@testset "Adaptive global Krylov: reduced algebra" begin
    E = Evolution
    settings = (; krylovdim=3, zip_maxdim=8,
                basis_trunc=TruncationScheme(maxdim=4),
                output_trunc=TruncationScheme(maxdim=6),
                gram_rtol=1e-12, step_rtol=nothing)
    @test_throws UndefKeywordError AdaptiveGlobalKrylov(; settings...)
    gk = AdaptiveGlobalKrylov(; settings..., memory_cap_bytes=1 << 20)
    @test gk.last_info === nothing
    @test gk.defect_memory_cap_bytes === nothing

    @testset "reference action Gram and zero step" begin
        t = mps_topology(2)
        P, unit = ℂ^2, ℂ^1
        M = ComplexF64[1.0 0.4im; 0.2 0.8]
        root = TensorMap(reshape(M, 1, 2, 2, 1), unit ⊗ P ← P ⊗ unit)
        leaf = TensorMap(reshape(M, 2, 2, 1), P ← P ⊗ unit)
        H = TTNO(t, [root, leaf])
        states = [product_ttns(ComplexF64, t, Dict(:site1 => v, :site2 => [1, 0]))
                  for v in ([1, 0], [0, 1])]
        @test step!(gk, states[1], H, 0.0) === states[1]
        @test gk.last_info === nothing
        @test_throws ZipMemoryError E._agk_action_gram(states, H, 65)
        C = E._agk_action_gram(states, H, 1 << 20)
        @test _agk_matches(C, (M' * M)[1, 1] * (M' * M))
    end

    for T in (Float64, ComplexF64)
        # Positive triangular coordinates make the implicit orthonormal
        # columns e1,e2,e3, independently of our Cholesky update.
        b = T <: Real ? -0.4 : -0.4 + 0.7im
        V = hcat(T[1, 0, 0, 0], normalize(T[b, 1, 0, 0]),
                 normalize(T[0.5, -b, 2, 0]))
        H = T[1.2  b     0.5  0.1;
              0.4  0.5  -0.2  0.3;
              0.7  0.6   b   -1.0;
              0.3  0.1   1.0  0.0]
        p = E._AGKProjection(T, 3)
        hermitian = zeros(T, 3, 3)
        HH = H + H'
        calls, hermitian_calls = Ref(0), Ref(0)
        for j in 1:3
            W = V[:, 1:j]
            basis = collect(eachcol(W))
            if j > 1
                s = W[:, 1:j-1]' * W[:, j]
                pivot = E._agk_append!(p, s, gk.gram_rtol)
                @test _agk_matches(pivot, abs2(W[j, j]))
            end
            n = E._agk_column!(p.A, basis, false) do left, right
                calls[] += 1
                dot(left, H * right)
            end
            nh = E._agk_column!(hermitian, basis, true) do left, right
                hermitian_calls[] += 1
                dot(left, HH * right)
            end
            @test n == 2j - 1 && calls[] == j^2
            @test nh == j && hermitian_calls[] == j * (j + 1) ÷ 2
            L, reduced = E._agk_reduced(p, j)
            @test _agk_matches(p.S[1:j, 1:j], W' * W)
            @test _agk_matches(L * L', W' * W)
            @test _agk_matches(p.A[1:j, 1:j], W' * H * W)
            @test _agk_matches(hermitian[1:j, 1:j], W' * HH * W)
            @test _agk_matches(reduced, H[1:j, 1:j])
            a = E._agk_projection_coefficients(p, j)
            @test _agk_matches(W' * (H * W[:, j] - W * a), zeros(T, j))
        end

        L, reduced = E._agk_reduced(p, 3)
        beta = 2.75
        for z in (T <: Real ? (-0.31,) : (-0.31, -0.22im, -0.14 + 0.35im))
            x = E._agk_exp(reduced, z)
            q = E._agk_coordinates(x, beta)
            c = L' \ q
            target = beta * exp(z * H[1:3, 1:3])[:, 1]
            @test _agk_matches(V * c, [target; 0])
            previous = E._agk_exp(last(E._agk_reduced(p, 2)), z)
            old = beta * exp(z * H[1:2, 1:2])[:, 1]
            change = norm(target - [old; 0]) / norm(target)
            @test _agk_matches(E._agk_delta(x, previous), change)

            out = V * c + T[0.1, b, 0, 0.25]
            distance = E._agk_assembly_distance_sq(p.S, c, V' * out, norm(out))
            @test _agk_matches(distance, norm(out - V * c)^2)
            C = (H * V)' * (H * V)
            defect = E._agk_defect_sq(L, C, reduced, q)
            @test _agk_matches(defect, norm(H * (V * c) - [reduced * q; 0])^2)
        end
    end

    @testset "stopping and cancellation" begin
        x = E._AGKExponential([2.0, 0.0], 0.0)
        prev = E._AGKExponential([1.0], 0.0)
        @test E._agk_delta(x, prev) == 0.5  # norm alone changed
        for shift in (-800.0, 800.0)
            x = E._agk_exp([shift 0.25; 0.25 shift], 1.0)
            prev = E._agk_exp(fill(shift, 1, 1), 1.0)
            target = [cosh(0.25), sinh(0.25)]
            @test _agk_matches(E._agk_delta(x, prev), norm(target - [1, 0]) / norm(target))
        end
        @test E._agk_status(1, 3, nothing, 1e-4) === nothing
        @test E._agk_status(2, 3, 1e-5, 1e-4) === :stabilized
        @test E._agk_status(3, 3, 0.2, 1e-4) === :dimension_limit
        @test E._agk_status(3, 3, 0.0, nothing) === :dimension_limit

        p = E._AGKProjection(Float64, 2)
        H = [2.0 0.0; 0.0 -1.0]
        v = [1.0, 0.0]
        p.A[1, 1] = dot(v, H * v)
        a = E._agk_projection_coefficients(p, 1)
        residual = H * v - only(a) * v
        resolution = E._agk_trial_resolution(a, 1)
        for magnitude in (norm(residual), eps(only(a)))
            status, pivot = E._agk_admit!(p, magnitude, resolution, 1e-12, false) do
                error("attempted to normalize an unresolved eigenseed residual")
            end
            @test status === :numerical_breakdown && pivot === nothing
        end
        status, _ = E._agk_admit!(() -> [1.0], p, 1.0, resolution, 1e-12, true)
        @test status === :stagnation
        @test E._agk_append!(p, [1 - eps()], 1e-12) <= 1e-12
        @test p.L == p.S == [1 0; 0 0]
        @test_throws DomainError E._agk_append!(p, [1.1], 1e-12)
        status, pivot = E._agk_admit!(() -> [0.0], p, 1e-10, resolution, 1e-12, false)
        @test status === nothing && pivot == 1
        @test E._agk_assembly_distance_sq(p.S, v, v, 1.0) === nothing
    end
end
