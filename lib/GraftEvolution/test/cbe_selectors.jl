import GraftFoundation
import GraftEvolution
import Random
using GraftEvolution: AbstractCBE, CBESelectionInfo, LGVDCBEInfo,
    PredictorCBE, NaiveCBE, LGVDCBE, TDVP1_CBE, TDVP1_LSE, step!
using GraftFoundation: TensorMap, TruncationScheme, binary_topology, blocks, catdomain,
    codomain, domain, dim, FermionParity, Vect, isleaf, left_null, mps_topology, nnodes,
    nodeid, norm, permute, star_topology, TruncationScheme, ℂ, ←, ⊗
using GraftNetworks: center, check_arrows, virtualspace
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2, spin_ops
using GraftTTNOBuild: ttno_from_opsum
using GraftTestUtils: categorical_coordinates, product_ttns, to_dense
using LinearAlgebra: adjoint, transpose
using Random: Xoshiro, randn!
using Test

const _CBE = GraftEvolution.Evolution

function _cbe_random_map(rng, cod, dom)
    tensor = zeros(ComplexF64, cod ← dom)
    for (_, block) in blocks(tensor)
        randn!(rng, block)
    end
    return tensor
end

@testset "typed TDVP-only CBE strategies" begin
    @test TDVP1_CBE().cbe isa PredictorCBE
    @test PredictorCBE() isa AbstractCBE
    @test NaiveCBE(rng=Xoshiro(11)) isa AbstractCBE
    @test LGVDCBE() isa AbstractCBE
    @test_throws UndefKeywordError NaiveCBE()
    @test TDVP1_CBE(cbe=NaiveCBE(rng=Xoshiro(12))).cbe.rng isa Xoshiro

    lgvd = LGVDCBE()
    @test lgvd.preselection_threshold == 1e-4
    @test lgvd.final_selection_threshold == 1e-6
    @test lgvd.trim_threshold == 1e-12
    @test fieldtype(CBESelectionInfo, :selected_rank) === Int
    @test fieldtype(LGVDCBEInfo, :strict_schedule_applied) === Bool
end

@testset "Local expansion replaces a saturated bond before the link move" begin
    cap = TruncationScheme(maxdim=1)
    function methods_at_cap(order)
        common = (; order, trunc=cap, verbose=false)
        return (TDVP1_LSE(; common..., max_add=1),
                TDVP1_CBE(; common..., cbe=PredictorCBE(max_add=1)),
                TDVP1_CBE(; common..., cbe=NaiveCBE(rng=Xoshiro(37), max_add=1,
                                                     poweriter=1)))
    end

    # At rank one, a single-site update alone cannot flip either spin.
    tree = star_topology(3, 1)
    spin = spin_ops()
    terms = OpSum() + Term(1.0, SiteOp(:center, :X, spin.X), SiteOp(:b1_1, :X, spin.X))
    H = ttno_from_opsum(terms, tree, Dict(s => spin.P for s in tree.ids); hermitian=true)
    seed = product_ttns(ComplexF64, tree, Dict(s => [1, 0] for s in tree.ids))
    flipped = product_ttns(ComplexF64, tree,
        Dict(s => (s in (:center, :b1_1) ? [0, 1] : [1, 0]) for s in tree.ids))
    for ev in methods_at_cap(1)
        ψ = copy(seed)
        step!(ev, ψ, H, -im * (π / 2))
        @test norm(to_dense(ψ) + im * to_dense(flipped)) < 1e-10
        @test center(ψ) == tree.root && check_arrows(ψ)
        @test all(dim(virtualspace(ψ, c)) == 1 for c in tree.children[tree.root])
    end

    # Each half-step retains the hopping amplitude -i sin(π/3), not the
    # old sector's cos(π/3). The second hop must switch the parity back.
    t = mps_topology(2)
    f = fermion_ops_z2()
    phys = Dict(s => f.P for s in t.ids)
    hopping = OpSum() +
        Term(1.0, SiteOp(:site1, :Cd, f.Cd), SiteOp(:site2, :C, f.C)) +
        Term(1.0, SiteOp(:site2, :Cd, f.Cd), SiteOp(:site1, :C, f.C))
    hop = ttno_from_opsum(hopping, t, phys; hermitian=true)
    ket = product_ttns(ComplexF64, t, phys,
        Dict(:site1 => FermionParity(0), :site2 => FermionParity(1)))
    ref = -0.75 * categorical_coordinates(ket)
    for ev in methods_at_cap(2)
        ψ = copy(ket)
        step!(ev, ψ, hop, -im * (2π / 3))
        @test norm(categorical_coordinates(ψ) - ref) < 1e-10
        @test dim(virtualspace(ψ, only(t.children[t.root]))) == 1
        @test check_arrows(ψ)
    end
end

@testset "partner injection preserves explicit domain order" begin
    rng = Xoshiro(21)
    partner = _cbe_random_map(rng, ℂ^2 ⊗ ℂ^3, ℂ^1)
    Np = left_null(partner)
    injection = _CBE._cbe_right_injection(Np)
    Z = _cbe_random_map(rng, ℂ^4 ⊗ ℂ^2 ⊗ ℂ^3, one(ℂ^1))
    Zs = permute(Z, ((1,), (2, 3)))

    @test codomain(injection) == domain(Zs)
    @test_throws Exception Zs * transpose(adjoint(Np))
    @test Zs * injection isa TensorMap
end

@testset "zero-weight splice is exactly state preserving" begin
    rng = Xoshiro(31)
    tA = _cbe_random_map(rng, ℂ^5, ℂ^2)
    Q, _ = GraftFoundation.left_orth(tA)
    complement = left_null(Q)
    direction = _cbe_random_map(rng, domain(complement), ℂ^1)
    direction, _ = GraftFoundation.left_orth(direction)
    E = complement * direction

    U, R = _CBE._cbe_state_preserving_splice(tA, Q, E)

    @test U == catdomain(Q, E)
    @test dim(domain(U)) == dim(domain(Q)) + dim(domain(E))
    @test norm(U * R - tA) <= 100 * eps(Float64) * max(norm(tA), 1)
end

@testset "partial Predictor and implicit Naive range selection" begin
    rng = Xoshiro(2026031546)
    M = _cbe_random_map(rng, ℂ^8, ℂ^6)
    exact = _CBE._cbe_exact_directions(M, 2)
    exact_projector = exact * exact'

    predictor, predictor_info = _CBE._cbe_predictor_directions(
        PredictorCBE(max_add=2, spawn_threshold=0, neigs=2, krylovdim=4),
        (; M, Θ=M), -0.01im, 2)
    @test predictor_info.solver === :krylov_svd
    @test dim(domain(predictor)) == 2
    @test norm(predictor * predictor' - exact_projector) < 1e-10

    even, odd = FermionParity(0), FermionParity(1)
    graded_codomain = Vect[FermionParity](even => 4, odd => 3)
    graded_domain = Vect[FermionParity](even => 3, odd => 2)
    graded = _cbe_random_map(rng, graded_codomain, graded_domain)
    graded_exact = _CBE._cbe_exact_directions(graded, 2)
    graded_predictor, graded_info = _CBE._cbe_predictor_directions(
        PredictorCBE(max_add=2, spawn_threshold=0, neigs=2, krylovdim=4),
        (; M=graded, Θ=graded), -0.01im, 2)
    @test graded_info.solver === :exact_svd_sector_fallback
    @test norm(graded_predictor * graded_predictor' -
               graded_exact * graded_exact') < 1e-12

    policy(seed) = NaiveCBE(
        rng=Xoshiro(seed), max_add=2, oversample=4, poweriter=1,
        enr_atol=0, enr_rtol=0)
    oracle, oracle_info = _CBE._cbe_naive_exact_oracle(
        policy(0x0ac1e), (; M, Θ=M), 2)
    @test oracle_info.solver === :exact_svd_oracle
    @test norm(oracle * oracle' - exact_projector) < 1e-12
    sampled1, sampled_exact1 = _CBE._cbe_implicit_rsvd_directions(
        policy(0x51eed), M, 2)
    sampled2, sampled_exact2 = _CBE._cbe_implicit_rsvd_directions(
        policy(0x51eed), M, 2)
    zero_sampled, zero_exact = _CBE._cbe_implicit_rsvd_directions(
        policy(0x51eed), M, 0)
    sampled_projector = sampled1 * sampled1'

    # Projector distance is the sine-principal-angle oracle and is invariant
    # under singular-vector phases and rotations inside degenerate subspaces.
    @test sampled_exact1 isa _CBE.CBEExactLeftSVD
    @test sampled_exact1.values ≈ sampled_exact2.values rtol=1e-13 atol=1e-13
    @test norm(sampled_projector - sampled2 * sampled2') < 1e-13
    @test norm(sampled_projector - exact_projector) < 1e-10
    @test isnothing(zero_sampled)
    @test isnothing(zero_exact)

    global_rng = Random.default_rng()
    saved_global_rng = copy(global_rng)
    try
        expected = rand(global_rng, UInt64)
        copy!(global_rng, saved_global_rng)
        _CBE._cbe_implicit_rsvd_directions(
            policy(0x600d), M, 2)
        @test rand(global_rng, UInt64) == expected
    finally
        copy!(global_rng, saved_global_rng)
    end
end

@testset "reusable exact CBE spectra and thresholded projectors" begin
    rng = Xoshiro(2026080303)
    even, odd = FermionParity(0), FermionParity(1)
    maps = (
        dense=_cbe_random_map(rng, ℂ^7, ℂ^5),
        fermion_parity=_cbe_random_map(
            rng,
            Vect[FermionParity](even => 4, odd => 3),
            Vect[FermionParity](even => 3, odd => 2)),
    )

    for (label, M) in pairs(maps)
        @testset "$label spectrum and projector" begin
            exact = _CBE.CBEExactLeftSVD(M)
            reference_values = sort!(
                Float64.(collect(GraftFoundation.svd_vals(M))); rev=true)
            @test exact.values ≈ reference_values rtol=1e-13 atol=1e-13

            cutoff = (reference_values[2] + reference_values[3]) / 2
            directions = _CBE._cbe_exact_directions(
                exact, length(reference_values); atol=cutoff)
            reference, _, _ = GraftFoundation.split_svd(
                M,
                GraftFoundation.TruncationScheme(
                    maxdim=length(reference_values), atol=cutoff))
            expected_rank = count(>(cutoff), reference_values)

            @test dim(domain(directions)) == expected_rank
            @test norm(directions * directions' - reference * reference') < 1e-12
        end
    end

    graded = maps.fermion_parity
    exact = _CBE.CBEExactLeftSVD(graded)
    cutoff = (exact.values[2] + exact.values[3]) / 2
    dz = -0.25im
    spawn_threshold = cutoff * abs(dz) / norm(graded)
    predictor, info = _CBE._cbe_predictor_directions(
        PredictorCBE(
            max_add=length(exact.values),
            spawn_threshold=spawn_threshold,
            neigs=length(exact.values),
            krylovdim=length(exact.values)),
        (; M=graded, Θ=graded), dz, length(exact.values))
    reference = _CBE._cbe_exact_directions(
        exact, length(exact.values); atol=cutoff)

    @test info.solver === :exact_svd_sector_fallback
    @test info.singular_threshold ≈ cutoff rtol=1e-13
    @test info.selected_rank == count(>(cutoff), exact.values)
    @test info.score_max ≈ abs(dz) * first(exact.values) / norm(graded)
    @test norm(predictor * predictor' - reference * reference') < 1e-12

    dense = maps.dense
    exact = _CBE.CBEExactLeftSVD(dense)
    final_cutoff = (exact.values[2] + exact.values[3]) / 2
    pre_cutoff = (exact.values[3] + exact.values[4]) / 2
    naive = NaiveCBE(
        rng=Xoshiro(2026080304), max_add=length(exact.values), rsvd=false,
        enr_atol=final_cutoff, enr_rtol=0)
    naive_directions, naive_info = _CBE._cbe_naive_exact_oracle(
        naive, (; M=dense, Θ=dense), length(exact.values))
    production_directions, production_info = _CBE._cbe_naive_directions(
        naive, dense, length(exact.values))
    reference = _CBE._cbe_exact_directions(
        exact, length(exact.values); atol=final_cutoff)

    @test naive_info.solver === :exact_svd_oracle
    @test naive_info.singular_threshold == final_cutoff
    @test naive_info.selected_rank == count(>(final_cutoff), exact.values)
    @test naive_info.score_max ≈ first(exact.values)
    @test norm(naive_directions * naive_directions' -
               reference * reference') < 1e-12
    @test production_info.solver === :exact_svd
    @test production_info.selected_rank == naive_info.selected_rank
    @test production_info.score_max ≈ naive_info.score_max
    @test norm(production_directions * production_directions' -
               reference * reference') < 1e-12

    lgvd = LGVDCBE(
        max_add=length(exact.values),
        preselection_threshold=pre_cutoff / first(exact.values),
        final_selection_threshold=final_cutoff / first(exact.values))
    lgvd_directions, lgvd_info = _CBE._lgvd_c1_directions(
        lgvd, (; M=dense), length(exact.values))

    @test lgvd_info.selector === :full_c1
    @test lgvd_info.preselected_rank == count(>(pre_cutoff), exact.values)
    @test lgvd_info.selected_rank == count(>(final_cutoff), exact.values)
    @test norm(lgvd_directions * lgvd_directions' -
               reference * reference') < 1e-12
end

@testset "exact selector and strict LGVD topology guard" begin
    rng = Xoshiro(41)
    M = _cbe_random_map(rng, ℂ^5, ℂ^4)
    directions = _CBE._cbe_exact_directions(M, 2)
    @test dim(domain(directions)) == 2
    @test norm(directions' * directions -
               GraftFoundation.id(domain(directions))) < 1e-12

    @test _CBE._lgvd_require_chain(mps_topology(4)) === nothing
    @test_throws ArgumentError _CBE._lgvd_require_chain(star_topology(3, 1))
end

@testset "zero-dimensional CBE complements exit cleanly without planner hang" begin
    M_empty_cod = zeros(ComplexF64, ℂ^0 ← ℂ^2)
    M_empty_dom = zeros(ComplexF64, ℂ^2 ← ℂ^0)
    theta = _cbe_random_map(Xoshiro(77), ℂ^2, ℂ^1)
    pred = PredictorCBE(max_add=4, spawn_threshold=1e-12, neigs=2, krylovdim=4)
    naive = NaiveCBE(rng=Xoshiro(78), max_add=4, rsvd=true)
    for M in (M_empty_cod, M_empty_dom)
        dirs, info = _CBE._cbe_predictor_directions(pred, (; M, Θ=theta), -0.05im, 4)
        @test isnothing(dirs) && info.available_rank == 0 && info.selected_rank == 0
        ndirs, ninfo = _CBE._cbe_naive_directions(naive, M, 4)
        @test isnothing(ndirs) && ninfo.available_rank == 0 && ninfo.selected_rank == 0
        odirs, oinfo = _CBE._cbe_naive_exact_oracle(naive, (; M, Θ=theta), 4)
        @test isnothing(odirs) && oinfo.available_rank == 0 && oinfo.selected_rank == 0
    end

    SP = spin_ops()
    # 1) Leaves-only binary tree: internal nodes have 0-dim complement Np on product states.
    tb = binary_topology(2)
    bsites = [nodeid(tb, n) for n in 1:nnodes(tb) if isleaf(tb, n)]
    bphys = Dict(s => SP.P for s in bsites)
    Hb = OpSum()
    for s in bsites
        Hb += Term(-1.0, SiteOp(s, :X, SP.X))
    end
    for k in 1:(length(bsites) - 1)
        Hb += Term(-1.0, SiteOp(bsites[k], :Z, SP.Z), SiteOp(bsites[k + 1], :Z, SP.Z))
    end
    Hbt = ttno_from_opsum(Hb, tb, bphys; hermitian=true)
    psib = product_ttns(ComplexF64, tb, Dict(s => ComplexF64[1, 0] for s in bsites))
    evb = TDVP1_CBE(cbe=PredictorCBE(max_add=4, spawn_threshold=1e-12, neigs=4, krylovdim=8),
                    order=2, trunc=TruncationScheme(maxdim=8), verbose=false)
    for _ in 1:2
        step!(evb, psib, Hbt, -0.05im)
    end
    @test check_arrows(psib) && isapprox(norm(psib[center(psib)]), 1.0; atol=1e-12)

    # 2) MPS-4: boundary leaf reaches chi == 2 on step 1 so dim(Na) == 0 on step 2+.
    tm = mps_topology(4)
    msites = [Symbol(:site, k) for k in 1:4]
    mphys = Dict(s => SP.P for s in msites)
    Hm = OpSum()
    for s in msites
        Hm += Term(-1.0, SiteOp(s, :X, SP.X))
    end
    for k in 1:3
        Hm += Term(-1.0, SiteOp(msites[k], :Z, SP.Z), SiteOp(msites[k + 1], :Z, SP.Z))
    end
    Hmt = ttno_from_opsum(Hm, tm, mphys; hermitian=true)
    psim = product_ttns(ComplexF64, tm, Dict(s => ComplexF64[1, 0] for s in msites))
    evm = TDVP1_CBE(cbe=PredictorCBE(max_add=4, spawn_threshold=1e-12, neigs=4, krylovdim=8),
                    order=2, trunc=TruncationScheme(maxdim=8), verbose=false)
    for _ in 1:3
        step!(evm, psim, Hmt, -0.05im)
    end
    @test check_arrows(psim) && isapprox(norm(psim[center(psim)]), 1.0; atol=1e-12)
    @test maximum(dim(virtualspace(psim, n)) for n in 1:nnodes(tm) if tm.parent[n] != 0) >= 2
end
