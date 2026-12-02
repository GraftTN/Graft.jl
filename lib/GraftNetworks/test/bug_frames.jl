using Test
using GraftFoundation: FermionParity, TensorMap, TreeTopology, TruncationScheme, U1Irrep,
    Vect, binary_topology, block, blocks, codomain, dim, domain, dual, id, left_orth,
    mps_topology, nnodes, norm, oneunit, sectors, ⊠, ⊗, ←, ℂ
using GraftNetworks: BUGCoreMemoryError, BUGStructuredCore, TTNS,
    bug_enlarge_frame, bug_leg_frame, bug_materialize_core, bug_prolongate_leg,
    bug_transform_legs, bug_truncate!, center, check_arrows, virtualspace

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

@testset "BUG truncation maintains co-range sufficiency on physical-less branching nodes" begin
    # Physical-less root with two children: truncating child 2 below child 1's rank
    # previously left dim(child 1) > dim(child 2) so co-range QR failed on the next step.
    topo = TreeTopology(:root, [:root => :left, :root => :right])
    P = ℂ^4
    bond = ℂ^3
    root = zeros(ComplexF64, bond ⊗ bond ← ℂ^1)
    # Rank-3 matrix with singular values [1.0, 0.5, 0.08]
    root_mat = block(root, first(sectors(bond)))
    root_mat[1, 1] = 1.0          # (1, 1)
    root_mat[5, 1] = 0.5          # (2, 2)
    root_mat[9, 1] = 0.08         # (3, 3)
    # Give left and right leaves isometric embeddings into P
    leaf_emb = zeros(ComplexF64, P ← bond)
    B = block(leaf_emb, first(sectors(bond)))
    B[1, 1] = 1.0; B[2, 2] = 1.0; B[3, 3] = 1.0
    # Perturb slightly so child 1 keeps rank 3 at tol=0.05 while after descending into
    # child 1, child 2 drops to rank 2 at discarded_weight=0.008 (0.08^2 / 1.2564 = 0.0051)
    # More directly: construct a depth-2 physical-less binary tree where child 2's subtree
    # caps child 2 at rank 2 while child 1 kept rank 3.
    topo2 = binary_topology(2)  # root -> (n1_1, n1_2), each -> 2 leaves
    # Build root (bond 3 x 3), n1_1 (2 x 2 -> 3), n1_2 (2 x 2 -> 3), leaves (2 -> 2)
    P2 = ℂ^2
    b3 = ℂ^3
    r2 = zeros(ComplexF64, b3 ⊗ b3 ← ℂ^1)
    rm = reshape(block(r2, first(sectors(b3))), 3, 3)
    rm[1, 1] = 1.0; rm[2, 2] = 0.4; rm[3, 3] = 0.1
    # Make n1_1 isometric (2x2 -> 3) and n1_2 rank-2 (2x2 -> 3, third col tiny)
    u1 = zeros(ComplexF64, P2 ⊗ P2 ← b3)
    b1 = block(u1, first(sectors(b3)))
    b1[1, 1] = 1.0; b1[2, 2] = 1.0; b1[3, 3] = 1.0
    u2 = copy(u1)
    # Give leaf 4 only rank 1 so n1_2's subtree structurally squeezes n1_2 down to rank 2!
    leaf_full = id(ComplexF64, P2)
    leaf_r1 = zeros(ComplexF64, P2 ← ℂ^1)
    block(leaf_r1, first(sectors(P2)))[1, 1] = 1.0
    u2_r2 = zeros(ComplexF64, P2 ⊗ ℂ^1 ← b3)
    b2 = block(u2_r2, first(sectors(b3)))
    b2[1, 1] = 1.0; b2[2, 2] = 1.0
    # Verify root -> (n1_1: dim 3, n1_2: dim 3) before truncation; after descending into
    # n1_2, _move_center_edge! shrinks n1_2 to dim 2, leaving n1_1 over-declared (3 > 2).
    psi = TTNS(topo2, [r2, u1, u2_r2, leaf_full, leaf_full, leaf_full, leaf_r1], topo2.root)
    report = bug_truncate!(psi, TruncationScheme(maxdim=4, discarded_weight=1e-12))
    @test center(psi) == topo2.root && check_arrows(psi)
    @test dim(virtualspace(psi, 2)) == 2
    @test dim(virtualspace(psi, 3)) == 2
    @test all(e -> e.retained_rank == dim(virtualspace(psi, e.child)), report.edges)
    # Every edge must now satisfy full-rank co-range QR sufficiency
    for n in 1:nnodes(topo2), (slot, child) in enumerate(topo2.children[n])
        frame, _ = left_orth(bug_leg_frame(psi[n], slot))
        co = dual(only(domain(frame)))
        old = virtualspace(psi, child)
        @test all(q -> dim(co, q) == dim(old, q), sectors(old))
    end

    # Graded (FermionParity ⊠ U1Irrep) physical-less branching test
    Q = FermionParity ⊠ U1Irrep
    q0 = one(Q)
    q1 = FermionParity(1) ⊠ U1Irrep(1)
    Vg = Vect[Q](q0 => 1, q1 => 2)
    Vsub = Vect[Q](q0 => 1, q1 => 1)
    Pg = Vect[Q](q0 => 1, q1 => 1)
    # root :: Vg ⊗ dual(Vg) ← 1, with child 1 having q1=>2 and child 2 squeezing q1=>1
    rg = zeros(ComplexF64, Vg ⊗ dual(Vg) ← oneunit(Vg))
    block(rg, q0)[1, 1] = 1.0
    block(rg, q0)[2, 1] = 0.5
    block(rg, q0)[5, 1] = 0.2
    c1 = zeros(ComplexF64, Pg ⊗ Pg ← Vg)
    block(c1, q0)[1, 1] = 1.0
    block(c1, q1)[1, 1] = 1.0
    block(c1, q1)[2, 2] = 1.0
    c2 = zeros(ComplexF64, dual(Pg) ⊗ oneunit(Vg) ← dual(Vg))
    block(c2, q0)[1, 1] = 1.0
    block(c2, dual(q1))[1, 1] = 1.0
    lg1 = id(ComplexF64, Pg)
    lg2 = id(ComplexF64, dual(Pg))
    lg_unit = id(ComplexF64, oneunit(Vg))
    psig = TTNS(topo2, [rg, c1, c2, lg1, lg1, lg2, lg_unit], topo2.root)
    rep_g = bug_truncate!(psig, TruncationScheme(maxdim=6, discarded_weight=1e-12))
    @test center(psig) == topo2.root && check_arrows(psig)
    @test all(e -> e.retained_rank == dim(virtualspace(psig, e.child)), rep_g.edges)
    for n in 1:nnodes(topo2), (slot, child) in enumerate(topo2.children[n])
        frame, _ = left_orth(bug_leg_frame(psig[n], slot))
        co = dual(only(domain(frame)))
        old = virtualspace(psig, child)
        @test all(q -> dim(co, q) == dim(old, q), sectors(old))
    end
end
