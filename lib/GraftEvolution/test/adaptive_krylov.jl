module AdaptiveKrylovTreeTests

using Test
using LinearAlgebra: norm, qr
using Random: Xoshiro
using GraftEvolution: AdaptiveGlobalKrylov, AdaptiveKrylovInfo, Evolution,
    KrylovStagnation, step!
using GraftFoundation: TensorMap, TreeTopology, TruncationScheme, childslot,
    dim, dual, flip, mps_topology, nodeindex, numind, ℂ, ←, ⊗
using GraftNetworks: TTNO, ZipOperator, ZipMemoryError, center, check_arrows, move_center!,
    update_tensor!, virtualspace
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
    psi = random_ttns(Xoshiro(131), T, t, phys, f.P)
    d = nodeindex(t, :d)
    b = t.parent[d]
    for net in (psi, H)
        net.tensors[b] = flip(net[b], childslot(t, b, d))
        net.tensors[d] = flip(net[d], numind(net[d]))
    end
    return psi, H
end

function check_projected(T, fixture)
    psi, H = fixture(T)
    initial = categorical_coordinates(psi)
    matrix = to_dense(H)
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
        @testset "Non-Hermitian chain ($T)" check_projected(T, chain)
        @testset "Graded comb ($T)" check_projected(T, graded_comb)
        @testset "Physical-leg-free junction ($T)" check_junction(T)
    end
    @testset "Independent stopping at cumulative times" check_times()
end

end # module
