using Test
using GraftFoundation: FermionParity, TensorMap, TreeTopology, TruncationScheme,
    U1Irrep, Vect, absorb_on_leg, binary_topology, block, childslot, codomain, dim,
    domain, dual, edges, id, left_orth, mps_topology, nchildren, nnodes,
    norm, postorder, sectors, star_topology, ⊠, ⊗, ←, ℂ
using GraftNetworks: TTNS, bug_leg_frame, bug_restore_leg_frame, bug_truncate!,
    center, check_arrows, exact_linear_combination, global_subspace_expand!,
    pivotal_link, topology, virtualspace
using GraftTestUtils: canonicalize!, categorical_coordinates, to_dense
using Random: Xoshiro

function _gse_product_state(topo, occupations)
    unit = ℂ^1
    tensors = map(1:nnodes(topo)) do node
        children = nchildren(topo, node)
        child_space = children == 0 ? one(unit) :
            reduce(⊗, ntuple(_ -> unit, children))
        local_state = ComplexF64[
            occupations[node] == 1,
            occupations[node] == 2,
        ]
        array = reshape(
            local_state,
            ntuple(_ -> 1, children)...,
            2,
            1,
        )
        TensorMap(array, child_space ⊗ ℂ^2 ← unit)
    end
    return TTNS(topo, tensors, topo.root)
end

function _gse_correlated_ancillary(topo)
    first_state = _gse_product_state(topo, fill(1, nnodes(topo)))
    second_state = _gse_product_state(topo, fill(2, nnodes(topo)))
    return exact_linear_combination(
        [first_state, second_state], ComplexF64[1, 1])
end

@testset "synchronous global subspace expansion" begin
    topology = mps_topology(3)
    input = _gse_product_state(topology, fill(1, nnodes(topology)))

    for reverse in (false, true)
        state = copy(input)
        ancillary = _gse_correlated_ancillary(topology)
        ancillary_before = copy(ancillary)
        _, report = global_subspace_expand!(
            state,
            [ancillary];
            trunc=TruncationScheme(maxdim=4),
            max_add=2,
            reverse,
        )

        @test length(report.edges) == nnodes(topology) - 1
        @test all(edge.rank_before == 1 for edge in report.edges)
        @test all(edge.rank_after == 2 for edge in report.edges)
        @test all(edge.rank_added == 1 for edge in report.edges)
        @test report.state_embedding_error < 1e-13
        @test report.ancillary_projection_error < 1e-13
        @test all(dim(virtualspace(state, child)) == 2
                  for child in 1:nnodes(topology)
                  if topology.parent[child] != 0)
        @test all(norm(ancillary[node] - ancillary_before[node]) == 0
                  for node in 1:nnodes(topology))
        @test center(state) == (reverse ? first(postorder(topology)) : topology.root)
        @test check_arrows(state)
        @test check_arrows(ancillary)
    end
end

@testset "branching common-basis installation" begin
    topology = star_topology(3, 1)
    state = _gse_product_state(topology, fill(1, nnodes(topology)))
    ancillary = _gse_correlated_ancillary(topology)
    ancillary_before = copy(ancillary)
    _, report = global_subspace_expand!(
        state,
        [ancillary];
        trunc=TruncationScheme(maxdim=3),
        max_add=1,
    )

    @test length(report.edges) == 3
    @test all(edge.rank_added == 1 for edge in report.edges)
    @test all(dim(virtualspace(state, child)) == 2 for child in 2:4)
    @test all(norm(ancillary[node] - ancillary_before[node]) == 0
              for node in 1:nnodes(topology))
    @test report.state_embedding_error < 1e-13
    @test check_arrows(state)
    @test check_arrows(ancillary)
end

@testset "global subspace expansion guards" begin
    topology = mps_topology(2)
    state = _gse_product_state(topology, fill(1, nnodes(topology)))
    ancillary = _gse_correlated_ancillary(topology)
    @test_throws ArgumentError global_subspace_expand!(
        copy(state), TTNS[])
    @test_throws ArgumentError global_subspace_expand!(
        copy(state), [copy(ancillary)]; max_add=-1)
    @test_throws ArgumentError global_subspace_expand!(
        copy(state), [copy(ancillary)];
        trunc=TruncationScheme(maxdim=0))
end

# Direct QR check at both ends of every edge, independent of the fitted profile.
function _gse_endpoint_ranks_fit(state)
    t = topology(state)
    return all(edges(t)) do (child, parent)
        space_ = virtualspace(state, child)
        below, _ = left_orth(state[child])
        above, _ = left_orth(bug_leg_frame(state[parent], childslot(t, parent, child)))
        return all(sectors(space_)) do q
            dim(only(domain(below)), q) == dim(space_, q) &&
                dim(only(domain(above)), dual(q)) == dim(space_, q)
        end
    end
end

# Project `source` into the frames of `frames`, one edge at a time toward the
# center of `frames`. Returns the edge overlaps and the projected source.
function _gse_frame_projection(frames, source, report)
    t = topology(frames)
    tensors = copy(source.tensors)
    overlaps = map(report.edges) do edge
        slot = childslot(t, edge.parent, edge.child)
        up = edge.selected_from == :child
        from, to = up ? (edge.child, edge.parent) : (edge.parent, edge.child)
        open(A) = up ? A : bug_leg_frame(A, slot)
        link = open(frames[from])' * open(tensors[from])
        tensors[from] = frames[from]
        tensors[to] = up ? absorb_on_leg(tensors[to], pivotal_link(link), slot) :
            tensors[to] * pivotal_link(transpose(link))
        return link
    end
    return overlaps, TTNS(t, tensors, center(frames))
end

_gse_is_unitary(X) =
    norm(X' * X - id(ComplexF64, domain(X))) < 1e-9 &&
    norm(X * X' - id(ComplexF64, codomain(X))) < 1e-9

const _GSEQ = FermionParity ⊠ U1Irrep
_gse_sector(n) = FermionParity(mod(n, 2)) ⊠ U1Irrep(n)

# A physical-leg-free junction whose branches differ in size, dual physical
# legs, and an odd root charge.
function _gse_graded_state(rng, bond_multiplicity)
    t = TreeTopology(:root, [:root => :a, :root => :b,
                             :a => :a1, :a => :a2, :b => :b1])
    P = Vect[_GSEQ](_gse_sector(0) => 1, _gse_sector(1) => 2, _gse_sector(2) => 1)
    physical = Dict(:a => P, :a1 => P, :a2 => dual(P), :b => P, :b1 => dual(P))
    bond(n) = Vect[_GSEQ](
        (_gse_sector(k) => bond_multiplicity for k in -2:2)...)
    tensors = map(1:nnodes(t)) do n
        legs = Any[bond(c) for c in t.children[n]]
        haskey(physical, t.ids[n]) && push!(legs, physical[t.ids[n]])
        out = n == t.root ? Vect[_GSEQ](_gse_sector(1) => 1) : bond(n)
        randn(rng, ComplexF64, reduce(⊗, legs) ← out)
    end
    state = canonicalize!(TTNS(t, tensors, t.root))
    state.tensors[t.root] /= norm(state)
    return state
end

function _gse_random_gauge(rng, state)
    t = topology(state)
    tensors = copy(state.tensors)
    for (child, parent) in edges(t)
        V = virtualspace(state, child)
        first_factor, _ = left_orth(randn(rng, ComplexF64, V ← V))
        second_factor, _ = left_orth(randn(rng, ComplexF64, V ← V))
        rotation = first_factor * second_factor'
        tensors[child] = tensors[child] * rotation'
        tensors[parent] = absorb_on_leg(
            tensors[parent], rotation, childslot(t, parent, child))
    end
    return TTNS(t, tensors, center(state))
end

@testset "graded branched enrichment, reverse=$reverse" for reverse in (false, true)
    rng = Xoshiro(20261223)
    seed = _gse_graded_state(rng, 2)
    bug_truncate!(seed, TruncationScheme(maxdim=3))
    ancillaries = [_gse_graded_state(rng, 1), _gse_graded_state(rng, 2)]
    t = topology(seed)
    seed_ranks = [dim(virtualspace(seed, c)) for (c, _) in edges(t)]
    @test length(unique(seed_ranks)) > 1 ||
        length(unique(virtualspace(seed, c) for (c, _) in edges(t))) > 1
    before = categorical_coordinates(seed)
    kept = [copy(source) for source in ancillaries]

    function enrich(state, sources; kwargs...)
        result = copy(state)
        _, report = global_subspace_expand!(result, sources; reverse, kwargs...)
        return result, report
    end
    function check(state, report)
        @test norm(categorical_coordinates(state) - before) < 1e-12
        @test report.state_embedding_error < 1e-12
        @test domain(state[t.root]) == domain(seed[t.root])
        @test center(state) == (reverse ? first(postorder(t)) : t.root)
        @test check_arrows(state)
        @test _gse_endpoint_ranks_fit(state)
        @test all(edge.rank_after == dim(virtualspace(state, edge.child)) ==
                  edge.rank_before + edge.rank_added for edge in report.edges)
        @test all(edge.capacity_loss == edge.rank_tentative - edge.rank_after >= 0
                  for edge in report.edges)
        @test report.capacity_loss ==
            sum(edge.capacity_loss for edge in report.edges)
        @test sort([edge.child for edge in report.edges]) == sort(first.(edges(t)))
        # Every frame points toward the promised center.
        for edge in report.edges
            frame = edge.selected_from == :child ? state[edge.child] :
                bug_leg_frame(state[edge.parent],
                              childslot(t, edge.parent, edge.child))
            @test norm(frame' * frame - id(ComplexF64, domain(frame))) < 1e-12
        end
    end

    clipped = (; trunc=TruncationScheme(maxdim=7), max_add=2)
    state, report = enrich(seed, ancillaries; clipped...)
    check(state, report)
    @test all(edge.rank_added <= 2 for edge in report.edges)
    @test any(edge.rank_added > 0 for edge in report.edges)
    @test all(norm(source[n] - copy_[n]) == 0
              for (source, copy_) in zip(ancillaries, kept) for n in 1:nnodes(t))
    @test all(center(source) == t.root for source in ancillaries)

    # The reported loss is the actual distance to the enriched manifold.
    for (source, lost) in zip(ancillaries, report.ancillary_projection_errors)
        prepared = canonicalize!(copy(source), center(state))
        _, projected = _gse_frame_projection(state, prepared, report)
        distance = norm(categorical_coordinates(projected) -
                        categorical_coordinates(source))
        @test distance ≈ lost atol = 1e-10
        @test lost > 1e-3
    end

    # Independent bond rotations of the seed and of each ancillary.
    rotated, rotated_report = enrich(
        _gse_random_gauge(rng, seed),
        [_gse_random_gauge(rng, source) for source in ancillaries]; clipped...)
    check(rotated, rotated_report)
    @test [edge.rank_after for edge in rotated_report.edges] ==
        [edge.rank_after for edge in report.edges]
    overlaps, _ = _gse_frame_projection(rotated, state, report)
    @test all(_gse_is_unitary, overlaps)

    # With room for every direction the manifold holds both ancillaries.
    wide, wide_report = enrich(
        seed, ancillaries; trunc=TruncationScheme(maxdim=200), max_add=200)
    check(wide, wide_report)
    if wide_report.capacity_loss == 0
        @test wide_report.ancillary_projection_error < 1e-10
    end
end

@testset "bond capacity of a neutral junction, reverse=$reverse" for reverse in (false, true)
    pair = TreeTopology(:root, [:root => :left, :root => :right])
    leaf(v) = TensorMap(reshape(ComplexF64.(v), 2, 1), ℂ^2 ← ℂ^1)
    ones_junction() = TensorMap(ones(ComplexF64, 1, 1, 1), ℂ^1 ⊗ ℂ^1 ← ℂ^1)
    product(l, r) = TTNS(pair, [ones_junction(), leaf(l), leaf(r)], pair.root)
    ranks(state) = [dim(virtualspace(state, c)) for (c, _) in edges(topology(state))]
    seed = product([1, 0], [1, 0])
    options = (; trunc=TruncationScheme(maxdim=4), max_add=2, reverse)

    both = exact_linear_combination(
        [seed, product([0, 1], [0, 1])], ComplexF64[1, 1])
    state = copy(seed)
    _, report = global_subspace_expand!(state, [both]; options...)
    @test ranks(state) == [2, 2]
    @test report.capacity_loss == 0 && report.sweeps == 1
    @test report.ancillary_projection_error < 1e-14
    @test _gse_endpoint_ranks_fit(state)

    # Only one leaf changes, so that direction has no partner across the root.
    state = copy(seed)
    one_sided = product([0, 1], [1, 0])
    _, report = global_subspace_expand!(state, [one_sided]; options...)
    @test ranks(state) == [1, 1]
    @test norm(to_dense(state) - to_dense(seed)) < 1e-14
    @test _gse_endpoint_ranks_fit(state)
    if reverse
        # The center ends on the changed leaf, which represents it already.
        @test report.capacity_loss == 0 && report.sweeps == 1
        @test report.ancillary_projection_error < 1e-14
    else
        @test report.capacity_loss == 1 && report.sweeps == 2
        @test report.ancillary_projection_error ≈ 1
        @test maximum(e.ancillary_complement_norm for e in report.edges) ≈ 1
    end
end

@testset "a capacity cut propagates below the junction" begin
    t = binary_topology(2)
    function product(occupied)
        tensors = map(1:nnodes(t)) do n
            isempty(t.children[n]) || return TensorMap(
                ones(ComplexF64, 1, 1, 1), ℂ^1 ⊗ ℂ^1 ← ℂ^1)
            TensorMap(reshape(ComplexF64[!(n in occupied), n in occupied], 2, 1),
                      ℂ^2 ← ℂ^1)
        end
        return TTNS(t, tensors, t.root)
    end
    leaves = [n for n in 1:nnodes(t) if isempty(t.children[n])]
    state = product(())
    _, report = global_subspace_expand!(
        state, [product((leaves[1],))]; trunc=TruncationScheme(maxdim=4))
    by_child = Dict(edge.child => edge for edge in report.edges)
    branch = t.parent[leaves[1]]
    for n in (leaves[1], branch)
        @test by_child[n].rank_tentative == 2
        @test by_child[n].rank_after == dim(virtualspace(state, n)) == 1
    end
    @test report.capacity_loss == 2
    @test _gse_endpoint_ranks_fit(state)
    @test norm(to_dense(state) - to_dense(product(()))) < 1e-14
end

@testset "graded capacity cut drops the weakest new direction" begin
    t = TreeTopology(:root, [:root => :left, :root => :right])
    q0, q1 = _gse_sector(0), _gse_sector(1)
    V(a, b) = Vect[_GSEQ](q0 => a, q1 => b)
    P = V(3, 2)
    # Matrix elements pair equal charges of `left` with the dual leg `right`.
    function paired(left, right, entries)
        space_ = left ⊗ dual(right) ← Vect[_GSEQ](q0 => 1)
        root = randn(Xoshiro(1), ComplexF64, space_)
        embed(p, v) = begin
            A = zeros(ComplexF64, p ← v)
            for q in sectors(v), k in 1:dim(v, q)
                block(A, q)[k, k] = 1
            end
            A
        end
        block(root, q0)[:, 1] .= entries
        return TTNS(t, [root, embed(P, left), embed(dual(P), dual(right))], t.root)
    end
    seed = paired(V(1, 0), V(1, 0), [1])
    # `left` gains charge-0 vectors 2 (weight .5) and 3 (weight .1), `right`
    # only vector 2. Both gain one charge-1 vector, weaker than either.
    sources = [
        paired(V(3, 1), V(2, 1), [1, 0, 0, 0, 0.5, 0, 0.05]),
        paired(V(3, 1), V(2, 1), [0, 0, 0.1, 0, 0, 0, 0]),
    ]
    state = copy(seed)
    _, report = global_subspace_expand!(
        state, sources; trunc=TruncationScheme(maxdim=5))
    left, right = report.edges
    @test (left.rank_tentative, right.rank_tentative) == (4, 3)
    @test (left.rank_after, right.rank_after) == (3, 3)
    @test report.capacity_loss == 1 && report.sweeps == 2
    @test dim(virtualspace(state, 2), q0) == 2
    @test dim(virtualspace(state, 2), q1) == 1
    frame = block(state[2], q0)
    @test norm(frame[3, :]) < 1e-14 && norm(frame[2, :]) ≈ 1
    @test report.ancillary_projection_errors ≈ [0, 0.1] atol = 1e-14
    @test _gse_endpoint_ranks_fit(state)
    @test norm(categorical_coordinates(state) -
               categorical_coordinates(seed)) < 1e-14
end

@testset "failed expansion leaves the state and gauge untouched" begin
    t = TreeTopology(:root, [:root => :left, :root => :right])
    root = TensorMap(reshape(ComplexF64[1, 0], 2, 1, 1), ℂ^2 ⊗ ℂ^1 ← ℂ^1)
    leaf = TensorMap(reshape(ComplexF64[1, 0], 2, 1), ℂ^2 ← ℂ^1)
    infeasible = TTNS(t, [root, id(ComplexF64, ℂ^2), leaf], t.root)
    other = TTNS(t, [TensorMap(ones(ComplexF64, 1, 1, 1), ℂ^1 ⊗ ℂ^1 ← ℂ^1),
                     leaf, leaf], t.root)
    broken = copy(other)
    broken.tensors[2] = broken[2] * NaN
    for (state, source, reverse) in (
            (infeasible, other, false), (infeasible, other, true),
            (other, broken, false), (other, broken, true))
        tensors, gauge = copy(state.tensors), center(state)
        @test_throws Exception global_subspace_expand!(state, [source]; reverse)
        @test all(state[n] === tensors[n] for n in 1:nnodes(t))
        @test center(state) == gauge
    end
    @test_throws "exceeds the adjacent row space" global_subspace_expand!(
        infeasible, [other])
end
