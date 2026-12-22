module AdaptiveKrylovTreeTests

using Test
using LinearAlgebra: dot, norm, qr
using Random: Xoshiro
using GraftEvolution: AdaptiveGlobalKrylov, AdaptiveKrylovInfo, Evolution,
    KrylovStagnation, step!
using GraftFoundation: TensorMap, TreeTopology, TruncationScheme, childslot,
    dim, dual, flip, mps_topology, nodeindex, numind, ℂ, ←, ⊗
using GraftNetworks: TTNO, ZipOperator, ZipMemoryError, center, check_arrows,
    exact_linear_combination, move_center!, update_tensor!, virtualspace
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2, spin_ops
using GraftTestUtils: categorical_coordinates, product_ttns, random_ttns, to_dense
using GraftTTNOBuild: ttno_from_opsum

const CAP = 16 * 1024^2
matches(x, y) = norm(x - y) <= 1e-10 * max(1, norm(y))

function propagator(; k=3, work=16, basis=work, output=work, gram_rtol=1e-12,
                    step_rtol=nothing, cap=CAP, defect=nothing)
    return AdaptiveGlobalKrylov(; krylovdim=k, zip_maxdim=work,
        basis_trunc=TruncationScheme(maxdim=basis),
        output_trunc=TruncationScheme(maxdim=output),
        gram_rtol, step_rtol, memory_cap_bytes=cap, defect_memory_cap_bytes=defect)
end

# Independent dense Krylov oracle: QR of uncompressed powers, not a
# Cholesky update of the solver's stored states.
function dense_krylov(H, initial, z, k)
    powers = [initial]
    for _ in 2:k
        push!(powers, H * last(powers))
    end
    Q = Matrix(qr(hcat(powers...)).Q)
    B = Q' * H * Q
    q = exp(z * B) * (Q' * initial)
    state = Q * q
    old = Q[:, 1:k-1] * exp(z * B[1:k-1, 1:k-1]) * (Q[:, 1:k-1]' * initial)
    return (; state, delta=norm(state - old) / norm(state),
            defect_sq=norm(H * state - Q * (B * q))^2)
end

function chain(T)
    t = mps_topology(3)
    spin = spin_ops(; elt=T)
    phys = Dict(site => ℂ^2 for site in t.ids)
    terms = OpSum() + Term(-0.6, SiteOp(:site1, :X, spin.X)) +
        Term(0.45, SiteOp(:site2, :Sp, spin.Sp)) +
        Term(0.2, SiteOp(:site3, :Z, spin.Z)) +
        Term(0.4, SiteOp(:site1, :Z, spin.Z), SiteOp(:site3, :X, spin.X))
    H = ttno_from_opsum(terms, t, phys; elt=T, hermitian=false)
    psi = random_ttns(Xoshiro(113), T, t, phys, ℂ^2)
    update_tensor!(psi, t.root, T(1.7) * psi[t.root])
    return psi, H
end

# Same dual physical leg and dual odd branch as the tree zip fixture.
function graded_comb(T)
    t = TreeTopology(:a, [:a => :b, :a => :c, :b => :d])
    f = fermion_ops_z2(; elt=T)
    phys = Dict(:a => f.P, :b => f.P, :c => dual(f.P), :d => f.P)
    terms = OpSum() + Term(2.0, SiteOp(:a, :I, f.I)) +
        Term(0.3, SiteOp(:c, :N, flip(f.N, (1, 2)))) +
        Term(-0.7, SiteOp(:a, :Cd, f.Cd), SiteOp(:d, :C, f.C)) +
        Term(-0.7, SiteOp(:a, :C, f.C), SiteOp(:d, :Cd, f.Cd))
    H = ttno_from_opsum(terms, t, phys; elt=T, hermitian=true)
    # Keep the dense oracle independent of the virtual bend under test.
    matrix = to_dense(H)
    psi = random_ttns(Xoshiro(131), T, t, phys, f.P)
    d = nodeindex(t, :d)
    b = t.parent[d]
    for net in (psi, H)
        net.tensors[b] = flip(net[b], childslot(t, b, d))
        net.tensors[d] = flip(net[d], numind(net[d]))
    end
    return psi, H, matrix
end

function check_projected(T, psi, H, matrix)
    initial = categorical_coordinates(psi)
    z = T <: Real ? -0.21 : -0.19 + 0.17im
    gk = propagator(; defect=CAP)
    out = copy(psi)
    @test step!(gk, out, H, z) === out
    info = gk.last_info
    @test info isa AdaptiveKrylovInfo
    @test info.status === :dimension_limit && info.dimension == 3
    @test info.sandwich_count == (H.ishermitian ? 6 : 9)
    @test length(info.direction_zips) == 2 && info.breakdown_zip === nothing
    @test all(r -> all(c -> !c.range_clipped, r.cuts),
              [info.direction_zips; info.output_zip])
    @test info.basis_bytes > 0 && info.operator_bytes > 0
    @test eltype(out) === T && check_arrows(out) && center(out) == psi.topo.root
    @test virtualspace(out, out.topo.root) == virtualspace(psi, psi.topo.root)
    model = dense_krylov(matrix, initial, z, info.dimension)
    @test matches(categorical_coordinates(out), model.state)
    @test matches(info.last_delta, model.delta)
    @test matches(info.defect_sq, model.defect_sq)
    @test matches(info.gram_condition, 1.0)
end

function check_clipped_comb(psi, H, matrix)
    v = categorical_coordinates(psi)
    residual = matrix * v - dot(v, matrix * v) * v
    gk = propagator(; k=2, work=1)
    out = step!(gk, copy(psi), H, -0.21)
    report = only(gk.last_info.direction_zips)
    @test any(c -> c.range_clipped, report.cuts)
    @test !report.target_unresolved && !report.zip_loss_unresolved
    @test matches(report.target_norm_sq, norm(residual)^2)
    @test report.zip_loss_sq > 0 && report.exterior_contractions > 0
    @test matches(report.zip_loss_sq, norm(residual)^2 - report.zip_norm_sq)
    @test gk.last_info.assembly_distance_sq > 0 && check_arrows(out)
end

function check_projector_string()
    t = mps_topology(120)
    sites = reverse(t.ids)  # flip the leaf, farthest from the coefficient
    spin = spin_ops()
    p0 = TensorMap(ComplexF64[1 0; 0 0], ℂ^2 ← ℂ^2)
    string = Term(1.0, SiteOp(first(sites), :X, spin.X),
                  (SiteOp(site, :P0, p0) for site in sites[2:end])...)
    terms = OpSum() + Term(1.0, SiteOp(first(sites), :I, spin.I)) + string
    H = ttno_from_opsum(terms, t, Dict(site => spin.P for site in sites); hermitian=true)
    entries = Dict(site => ComplexF64[1, 0] for site in sites)
    psi = product_ttns(ComplexF64, t, entries)
    z = -1.0im
    gk = propagator(; k=2, work=4)
    step!(gk, psi, H, z)
    @test gk.last_info.dimension == 2

    # All spectator sites stay in |0>. Exponentiate the exact dense
    # restriction, then measure the full state error, including leakage.
    target = exp(z * [1.0 1.0; 1.0 1.0])[:, 1]
    entries[first(sites)] = target
    reference = product_ttns(ComplexF64, t, entries)
    difference = exact_linear_combination([psi, reference], [1, -1])
    @test norm(difference) <= 1e-10 * max(1, norm(target))
end

function check_weak_directions()
    t = mps_topology(4)
    sites = [Symbol(:site, i) for i in 1:4]
    spin = spin_ops()
    phys = Dict(site => spin.P for site in sites)
    seed = product_ttns(ComplexF64, t, Dict(site => [1, 0] for site in sites))
    flips = [SiteOp(site, :X, spin.X) for site in sites]
    for (K, g) in ((1.0, 1e-8), (1.0, 1e-7), (1e3, 3e-5))
        terms = OpSum() + Term(2K, SiteOp(first(sites), :I, spin.I)) + Term(g, flips...)
        for i in 1:3
            terms += Term(0.37i * K, SiteOp(sites[i], :Z, spin.Z),
                          SiteOp(sites[i+1], :Z, spin.Z))
        end
        # The exact projected residual is g|1111>. Its squared weight can
        # vanish in the Gram subtraction while g itself is well resolved.
        H = ttno_from_opsum(terms, t, phys; hermitian=true)
        psi = copy(seed)
        gk = propagator(; work=1)
        @test_throws KrylovStagnation step!(gk, psi, H, -1.0im)
        @test psi.tensors == seed.tensors && center(psi) == center(seed)
        @test gk.last_info === nothing
    end
end

function check_eigenseed(n)
    t = mps_topology(n)
    spin = spin_ops()
    sites = [Symbol(:site, i) for i in 1:n]
    phys = Dict(site => spin.P for site in sites)
    plus = product_ttns(ComplexF64, t, Dict(site => [1, 1] / sqrt(2) for site in sites))
    terms = OpSum()
    for i in 1:n-1
        terms += Term(-1.0, SiteOp(sites[i], :X, spin.X), SiteOp(sites[i+1], :X, spin.X))
    end
    for site in sites
        terms += Term(-0.7, SiteOp(site, :X, spin.X))
    end
    shift = n - 1 + 0.7n
    z = -0.1im
    if n == 4
        H = ttno_from_opsum(terms, t, phys; hermitian=true)
        # Operator preparation removes the null channel before the cap binds.
        gk = propagator(; work=1)
        out = step!(gk, copy(plus), H, z)
        report = gk.last_info.breakdown_zip
        @test gk.last_info.status === :numerical_breakdown && gk.last_info.dimension == 1
        @test all(c -> !c.range_clipped, report.cuts)
        @test matches(to_dense(out), exp(-shift * z) * to_dense(plus))
        gk.memory_cap_bytes = 1
        @test_throws ZipMemoryError step!(gk, out, H, z)
        @test gk.last_info === nothing
    end

    # H + shift*I annihilates this seed. Both Hv and the projected
    # coefficients are now roundoff, even before the subtraction.
    shifted = terms + Term(shift, SiteOp(first(sites), :I, spin.I))
    H0 = ttno_from_opsum(shifted, t, phys; hermitian=true)
    for k in (1, 4)
        gk = propagator(; k, step_rtol=1e-8, defect=CAP)
        out = step!(gk, copy(plus), H0, z)
        info = gk.last_info
        @test info.status === (k == 1 ? :dimension_limit : :numerical_breakdown)
        @test info.dimension == info.sandwich_count == 1 && isempty(info.direction_zips)
        @test info.defect_sq === nothing && info.defect_unresolved
        @test matches(to_dense(out), to_dense(plus))
    end
end

function check_norm_change()
    # H = [0 -4.25; 1 1] on the first site: (H - I/2)^2 = -4I.
    # At z = π the two-dimensional solution points along the seed again,
    # but has amplitude exp(π/2), versus one at dimension one.
    t = mps_topology(2)
    spin = spin_ops(; elt=Float64)
    terms = OpSum() + Term(-4.25, SiteOp(:site1, :Sp, spin.Sp)) +
        Term(1.0, SiteOp(:site1, :Sm, spin.Sm)) + Term(1.0, SiteOp(:site1, :N, spin.N))
    H = ttno_from_opsum(terms, t, Dict(site => spin.P for site in t.ids);
                        elt=Float64, hermitian=false)
    psi = product_ttns(Float64, t, Dict(site => [1, 0] for site in t.ids))
    initial = to_dense(psi)
    gk = propagator(; k=2, step_rtol=1e-8)
    step!(gk, psi, H, π)
    @test matches(to_dense(psi), exp(π / 2) * initial)
    @test matches(gk.last_info.last_delta, 1 - exp(-π / 2))
    @test gk.last_info.status === :dimension_limit
end

function check_times()
    psi, H = chain(ComplexF64)
    before = copy(psi)
    initial, matrix = categorical_coordinates(psi), to_dense(H)
    times = [0.0, -1e-6im, -0.3im, -0.23 + 0.04im]
    gk = propagator(; step_rtol=1e-5)
    outputs = Evolution._agk_evaluate(gk, psi, H, times)
    @test outputs[1][1].tensors == psi.tensors && outputs[1][2] === nothing
    @test outputs[2][2].status === :stabilized && outputs[2][2].dimension == 2
    @test all(i -> outputs[i][2].dimension == 3, 3:4)
    for i in 2:4
        out, info = outputs[i]
        model = dense_krylov(matrix, initial, times[i], info.dimension)
        @test matches(categorical_coordinates(out), model.state)
        @test matches(info.last_delta, model.delta)
    end
    @test psi.tensors == before.tensors && gk.last_info === nothing
end

function junction(T)
    t = TreeTopology(:root, [:root => :junction, :root => :a,
        :junction => :b, :junction => :c, :junction => :d])
    sites = (:a, :b, :c, :d)
    spin = spin_ops(; elt=T)
    phys = Dict(site => spin.P for site in sites)
    flips = [SiteOp(site, :X, spin.X) for site in sites]
    terms = OpSum() + Term(2.0, SiteOp(:a, :I, spin.I)) + Term(1.0, flips...)
    H = ttno_from_opsum(terms, t, phys; elt=T, hermitian=true)
    zero = product_ttns(T, t, Dict(site => T[1, 0] for site in sites))
    plus = product_ttns(T, t, Dict(site => T[1, 1] / sqrt(2) for site in sites))
    return zero, plus, H
end

function check_junction(T)
    seed, plus, H = junction(T)
    z = T <: Real ? -0.25 : -0.25im
    target = zeros(T, 16)
    target[1], target[end] = exp(2z) * cosh(z), exp(2z) * sinh(z)
    gk = propagator(; k=2, work=2, basis=1)
    out = step!(gk, copy(seed), H, z)
    info = gk.last_info
    @test matches(to_dense(out), target)
    @test info.sandwich_count == 3 && length(info.direction_zips) == 1
    @test all(c -> dim(virtualspace(seed, c.child)) == 1 &&
              c.retained_rank == dim(virtualspace(out, c.child)) == 2, info.output_zip.cuts)
    @test info.defect_sq === nothing && !info.defect_unresolved

    # A rank-one output loses the smaller component even though the projected
    # residual itself is representable at rank one.
    clipped = propagator(; k=2, work=1)
    compressed = step!(clipped, copy(seed), H, z)
    report = clipped.last_info
    @test matches(to_dense(compressed), target[1] * to_dense(seed))
    @test any(c -> c.range_clipped, report.output_zip.cuts)
    @test matches(report.output_zip.zip_residual_norm, abs(target[end]))
    @test matches(report.assembly_distance_sq, norm(to_dense(compressed) - target)^2)
    @test report.assembly_distance_sq > 0 && report.output_zip.exterior_contractions > 0

    # Starting now at the actual two-channel output, the rank-one residual
    # compression leaves a nonorthogonal trial in the same invariant space.
    next = propagator(; k=2, work=8, basis=1, output=2)
    restored = step!(next, copy(out), H, -z)
    overlap = abs(target[end]) / norm(target)
    @test matches(next.last_info.gram_condition, (1 + overlap) / (1 - overlap))
    @test matches(to_dense(restored), to_dense(seed))

    eigen = propagator()
    expected = exp(3z) * to_dense(plus)
    step!(eigen, plus, H, z)
    @test eigen.last_info.status === :numerical_breakdown
    @test eigen.last_info.dimension == eigen.last_info.sandwich_count == 1
    @test isempty(eigen.last_info.direction_zips) && eigen.last_info.breakdown_zip !== nothing
    @test matches(to_dense(plus), expected)

    move_center!(out, :c)
    original, operators = copy(out), copy.(H.tensors)
    @test step!(gk, out, H, zero(T)) === out && gk.last_info === nothing
    @test center(out) == center(original) && out.tensors == original.tensors
    for (failed, exception) in ((propagator(; cap=1), ZipMemoryError),
                                (propagator(; k=2, defect=4 * sizeof(T) + 1), ZipMemoryError),
                                (propagator(; k=2, work=1, gram_rtol=0.99), KrylovStagnation))
        @test_throws exception step!(failed, out, H, z)
        @test center(out) == center(original) && out.tensors == original.tensors
        @test H.tensors == operators && failed.last_info === nothing
    end
end

@testset "Adaptive global Krylov: tree propagation" begin
    @testset "Reference action Gram and zero step" begin
        t = mps_topology(2)
        P, unit = ℂ^2, ℂ^1
        M = ComplexF64[1.0 0.4im; 0.2 0.8]
        root = TensorMap(reshape(M, 1, 2, 2, 1), unit ⊗ P ← P ⊗ unit)
        leaf = TensorMap(reshape(M, 2, 2, 1), P ← P ⊗ unit)
        H = TTNO(t, [root, leaf])
        states = [product_ttns(ComplexF64, t, Dict(:site1 => v, :site2 => [1, 0]))
                  for v in ([1, 0], [0, 1])]
        gk = propagator()
        @test step!(gk, states[1], H, 0.0) === states[1]
        @test gk.last_info === nothing
        op = ZipOperator(H; memory_cap_bytes=CAP)
        @test_throws ZipMemoryError Evolution._agk_action_gram(states, op, 65)
        C = Evolution._agk_action_gram(states, op, CAP)
        @test matches(C, (M' * M)[1, 1] * (M' * M))
    end
    for T in (Float64, ComplexF64)
        @testset "Non-Hermitian chain ($T)" begin
            psi, H = chain(T)
            check_projected(T, psi, H, to_dense(H))
        end
        @testset "Graded comb ($T)" begin
            psi, H, matrix = graded_comb(T)
            check_projected(T, psi, H, matrix)
            check_clipped_comb(psi, H, matrix)
        end
        @testset "Physical-leg-free junction ($T)" check_junction(T)
    end
    @testset "120-site projector string" check_projector_string()
    @testset "Clipped weak directions" check_weak_directions()
    @testset "Cancellation inside the action" for n in (4, 6)
        check_eigenseed(n)
    end
    @testset "Norm-only change" check_norm_change()
    @testset "Independent stopping at cumulative times" check_times()
end

end # module
