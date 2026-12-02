using Test
using GraftFoundation: FermionParity, TensorMap, TruncationScheme, U1Irrep,
    Vect, block, blocks, codomain, dim, domain, dual, id, mps_topology, norm, oneunit,
    sectors, ⊠, ⊗, ←, ℂ
using GraftNetworks: BUGCoreMemoryError, BUGStructuredCore, TTNS,
    bug_enlarge_frame, bug_leg_frame, bug_materialize_core, bug_prolongate_leg,
    bug_transform_legs, bug_truncate!, center, check_arrows

@testset "Retained frame and structured BUG residual" begin
    Q = FermionParity ⊠ U1Irrep
    q0 = one(Q)
    q1 = FermionParity(1) ⊠ U1Irrep(1)
    old = dual(Vect[Q](q0 => 1, q1 => 1))
    ambient = dual(Vect[Q](q0 => 2, q1 => 2))
    retained = zeros(ComplexF64, ambient ← old)
    direction = zero(retained)
    endpoint = zero(retained)
    for q in sectors(old)
        block(retained, q)[1, 1] = 1
        block(direction, q)[2, 1] = 1
        block(endpoint, q)[1, 1] = q == q0 ? 0 : 1
        block(endpoint, q)[2, 1] = q == q0 ? 1e-8 : 1e-4im
    end
    fit = bug_enlarge_frame(retained, endpoint; atol=1e-7)
    @test dim(only(domain(fit.complement)), q0) == 0
    @test dim(only(domain(fit.complement)), dual(q1)) == 1
    @test norm(fit.frame * fit.old_embedding - retained) == 0
    @test norm(retained' * fit.complement) < 1e-13
    @test fit.error ≈ 1e-8 atol=1e-13

    V = dual(old)
    phys = Vect[Q](q0 => 2, q1 => 1)
    outgoing = oneunit(V)
    edge = bug_enlarge_frame(retained, direction; atol=1e-13)
    O, J = edge.old_embedding, edge.new_embedding
    embeddings = (O, O, O)
    new_embeddings = (J, J, J)
    base_space = old ⊗ old ⊗ old ⊗ phys ← outgoing
    fixed = zeros(ComplexF64, base_space)
    base = zero(fixed)
    for (q, B) in blocks(fixed)
        B[:, 1] .= (cos(k) + sin(k) * im for k in axes(B, 1))
        block(base, q)[:, 1] .= (sin(2k) - cos(3k) * im for k in axes(B, 1))
    end
    fixed = fixed / norm(fixed)
    coframe = bug_leg_frame(base, 2)
    prolongated = bug_prolongate_leg(
        id(ComplexF64, old), coframe, base, 2)
    @test norm(prolongated - base) < 1e-13
    phase = exp(0.37im)
    single = bug_prolongate_leg(
        conj(phase) * id(ComplexF64, old), phase * coframe, base, 2)
    @test norm(single - base) < 1e-13
    # The selected new-only edge space is isomorphic to old, with identical arrows.
    core = BUGStructuredCore(base, (nothing, single, nothing), embeddings, new_embeddings)
    materialized = bug_materialize_core(core; max_bytes=10^7)
    split = bug_enlarge_frame(fixed, core; atol=1e-13, max_bytes=10^7)
    embedded = bug_transform_legs(fixed, embeddings)
    residual = materialized - embedded * (embedded' * materialized)
    @test norm(split.frame * split.old_embedding - embedded) == 0
    @test norm(split.complement * split.factor - residual) < 1e-13
    @test norm(split.frame' * split.frame - id(ComplexF64, domain(split.frame))) < 1e-13
    @test codomain(split.frame)[4] == phys
    @test_throws BUGCoreMemoryError bug_materialize_core(core; max_bytes=1)
end

@testset "Hierarchical BUG truncation evidence" begin
    topology = mps_topology(2)
    bond = ℂ^2
    root = zeros(ComplexF64, bond ⊗ bond ← ℂ^1)
    block(root, first(sectors(bond)))[:, 1] .= [3, 0, 0, 1]
    state = TTNS(topology, [root, id(ComplexF64, bond)], topology.root)
    for (policy, limiting) in ((TruncationScheme(maxdim=1), :cap),
                               (TruncationScheme(atol=1.5), :tolerance))
        staged = copy(state)
        report = bug_truncate!(staged, policy)
        edge = only(report.edges)
        @test center(staged) == topology.root && check_arrows(staged)
        @test edge.before_rank == 2 && edge.retained_rank == 1
        @test edge.disposition == limiting
        @test only(edge.tails).second ≈ [1.0]
        @test report.discarded_bound ≈ 1.0
    end
end
