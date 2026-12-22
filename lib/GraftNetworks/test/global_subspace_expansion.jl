using Test
using GraftFoundation: FermionParity, TensorMap, TreeTopology, TruncationScheme,
    U1Irrep, Vect, absorb_on_leg, binary_topology, block, blocks, childslot,
    codomain, dim, domain, dual, edges, id, left_orth, mps_topology, nchildren,
    nnodes, norm, oneunit, postorder, sectors, space, star_topology, ⊠, ⊗, ←, ℂ
using GraftNetworks: Networks, TTNS, ZipMemoryError, bug_leg_frame, bug_truncate!, center,
    check_arrows, exact_linear_combination, global_subspace_expand!, hasphys,
    move_center!, topology, virtualspace
using GraftTestUtils: canonicalize!, categorical_coordinates, product_ttns,
    random_ttns, to_dense
using LinearAlgebra: I, normalize, qr, svd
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

    leaf = first(postorder(topology))
    for reverse in (false, true), target in (topology.root, leaf)
        state = copy(input)
        ancillary = _gse_correlated_ancillary(topology)
        ancillary_before = copy(ancillary)
        _, report = global_subspace_expand!(
            state,
            [ancillary];
            trunc=TruncationScheme(maxdim=4),
            max_add=2,
            reverse,
            target,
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
        @test center(state) == report.target == target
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

# Orthonormal columns spanning every state that keeps the frames of `state` and
# changes only its center tensor. Uses nothing from the enrichment itself.
function _gse_manifold(state)
    prototype = state[center(state)]
    columns = Vector{ComplexF64}[]
    for (q, B) in blocks(prototype), k in eachindex(B)
        tensor = zeros(ComplexF64, codomain(prototype) ← domain(prototype))
        block(tensor, q)[k] = 1
        tensors = copy(state.tensors)
        tensors[center(state)] = tensor
        push!(columns, vec(categorical_coordinates(
            TTNS(topology(state), tensors, center(state)))))
    end
    return reduce(hcat, columns)
end

_gse_distance(manifold, v) = norm(v - manifold * (manifold' * v))
_gse_same_span(A, B) = size(A) == size(B) && norm(B - A * (A' * B)) < 1e-9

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

@testset "graded branched enrichment, reverse=$reverse, target=$place" for
        reverse in (false, true), place in (:root, :leaf)
    rng = Xoshiro(20261223)
    seed = _gse_graded_state(rng, 2)
    bug_truncate!(seed, TruncationScheme(maxdim=3))
    ancillaries = [_gse_graded_state(rng, 1), _gse_graded_state(rng, 2)]
    t = topology(seed)
    target = place === :root ? t.root : first(postorder(t))
    @test length(unique(virtualspace(seed, c) for (c, _) in edges(t))) > 1
    before = categorical_coordinates(seed)
    vectors = [vec(categorical_coordinates(source)) for source in ancillaries]
    kept = [copy(source) for source in ancillaries]

    function enrich(state, sources; kwargs...)
        result = copy(state)
        _, report = global_subspace_expand!(
            result, sources; reverse, target, kwargs...)
        return result, report
    end
    function check(state, report)
        @test norm(categorical_coordinates(state) - before) < 1e-12
        @test report.state_embedding_error < 1e-12
        @test domain(state[t.root]) == domain(seed[t.root])
        @test center(state) == report.target == target
        @test check_arrows(state)
        @test _gse_endpoint_ranks_fit(state)
        @test all(edge.rank_after == dim(virtualspace(state, edge.child)) ==
                  edge.rank_before + edge.rank_added for edge in report.edges)
        @test all(edge.rank_tentative - edge.rank_after ==
                  edge.capacity_loss + edge.reselection_loss &&
                  edge.capacity_loss >= 0 && edge.reselection_loss >= 0
                  for edge in report.edges)
        @test all(edge.arbitrary_completions == 0 for edge in report.edges)
        @test all(edge.selected_from == (reverse ? :parent : :child)
                  for edge in report.edges)
        @test [edge.child for edge in report.edges] == sort(first.(edges(t)))
        Networks._gse_check_canonical(state)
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
    manifold = _gse_manifold(state)
    @test norm(manifold' * manifold - I) < 1e-10
    for (v, lost) in zip(vectors, report.ancillary_projection_errors)
        @test _gse_distance(manifold, v) ≈ lost atol = 1e-10
        @test lost > 1e-3
    end

    # Independent bond rotations of the seed and of each ancillary.
    rotated, rotated_report = enrich(
        _gse_random_gauge(rng, seed),
        [_gse_random_gauge(rng, source) for source in ancillaries]; clipped...)
    check(rotated, rotated_report)
    @test _gse_same_span(manifold, _gse_manifold(rotated))

    # Zero-weight directions of an earlier enrichment are part of the seed.
    again, again_report = enrich(state, ancillaries;
        trunc=TruncationScheme(maxdim=7), max_add=0)
    check(again, again_report)
    @test _gse_same_span(manifold, _gse_manifold(again))

    # With room for every direction the manifold holds both ancillaries, unless
    # a branch has more directions than the rest of the junction can pair.
    wide, wide_report = enrich(
        seed, ancillaries; trunc=TruncationScheme(maxdim=200), max_add=200)
    check(wide, wide_report)
    @test wide_report.ancillary_projection_error < 1e-10 ||
        wide_report.capacity_loss > 0
end

# Dense reference for the selection on an ungraded tree. A side of an edge is a
# matrix from its physical sites (listed first) to the bond.
function _gse_dense_side(tensor, parts, free)
    A = convert(Array, tensor)
    legs = [k for k in 1:ndims(A) if k != free]
    A = reshape(permutedims(A, (legs..., free)), :, size(A, free))
    # `parts` follows the leg order; the first leg runs fastest.
    basis = reduce((x, y) -> kron(y, x), last.(parts))
    return reduce(vcat, first.(parts)), basis * A
end

function _gse_dense_subtree(t, frames, n)
    parts = Any[_gse_dense_subtree(t, frames, c) for c in t.children[n]]
    push!(parts, ([n], Matrix{ComplexF64}(I, 2, 2)))
    return _gse_dense_side(frames[n], parts, length(parts) + 1)
end

function _gse_dense_above(t, coframes, frames, child)
    n = t.parent[child]
    parts = Any[_gse_dense_subtree(t, frames, c) for c in t.children[n] if c != child]
    push!(parts, ([n], Matrix{ComplexF64}(I, 2, 2)))
    push!(parts, n == t.root ? (Int[], ones(ComplexF64, 1, 1)) :
        _gse_dense_above(t, coframes, frames, n))
    return _gse_dense_side(coframes[child], parts, length(parts) + 1)
end

_gse_dense_selection(t, selection, child) = selection.upward ?
    _gse_dense_subtree(t, selection.near.up, child) :
    _gse_dense_above(t, selection.near.down, selection.near.up, child)

# Rows on `sites`, columns on all other sites; every site has dimension two.
function _gse_unfold(t, state, sites)
    order, vector = _gse_dense_subtree(t, state.tensors, t.root)
    A = reshape(vector, ntuple(_ -> 2, length(order)))
    rest = setdiff(order, sites)
    position = [findfirst(==(n), order) for n in (sites..., rest...)]
    return reshape(permutedims(A, position), 2^length(sites), :)
end

@testset "selection matches a dense covariance, reverse=$reverse" for reverse in (false, true)
    t = TreeTopology(:root, [:root => :a, :root => :b,
                             :a => :a1, :a => :a2, :b => :b1])
    rng = Xoshiro(7)
    spaces = Dict(id_ => ℂ^2 for id_ in t.ids)
    bond = Dict(:a => ℂ^2, :b => ℂ^2, :a1 => ℂ^1, :a2 => ℂ^1, :b1 => ℂ^1)
    seed = random_ttns(rng, ComplexF64, t, spaces, bond)
    sources = [random_ttns(rng, ComplexF64, t, spaces, ℂ^2) for _ in 1:2]
    original = [virtualspace(seed, n) for n in 1:nnodes(t)]
    problem = Networks._gse_problem(seed, sources, original)
    policy = (; trunc=TruncationScheme(maxdim=3), max_add=1, atol=1e-12, rtol=1e-10)
    selection = reverse ? Networks._gse_select_parents(problem; policy...) :
        Networks._gse_select_children(problem; policy...)
    side(child) = _gse_dense_selection(t, selection, child)
    for (child, _) in edges(t)
        sites, frame = side(child)
        @test norm(frame' * frame - I) < 1e-12
        # Rows still allowed next to this edge: the frames already chosen on its
        # own side, tensored with every state of the sites not covered by them.
        earlier = reverse ? (t.parent[child] == t.root ? Int[] : [t.parent[child]]) :
            t.children[child]
        allowed = Matrix{ComplexF64}(I, 2^length(sites), 2^length(sites))
        for other in earlier
            inner_sites, inner = side(other)
            rest = setdiff(sites, inner_sites)
            projector = kron(Matrix(I, 2^length(rest), 2^length(rest)), inner * inner')
            index = permutedims(reshape(1:2^length(sites), ntuple(_ -> 2, length(sites))),
                [findfirst(==(n), sites) for n in (inner_sites..., rest...)])
            lifted = similar(projector)
            lifted[vec(index), vec(index)] = projector
            allowed = lifted * allowed
        end
        F = svd(_gse_unfold(t, problem.canonical[1], sites))
        rank = dim(original[child])
        B = F.U[:, 1:rank]
        @test F.S[rank] > 1e-3
        residual = allowed * reduce(hcat, [_gse_unfold(t, u, sites) for u in sources])
        residual -= B * (B' * residual)
        U, sigma, _ = svd(residual)
        added = size(frame, 2) - rank
        @test added == min(1, count(>(1e-10), sigma))
        # A gap at the cutoff makes the dense choice unique.
        @test length(sigma) == added || sigma[added] > 1.02 * sigma[added + 1]
        reference = hcat(B, U[:, 1:added])
        @test norm(reference - frame * (frame' * reference)) < 1e-10
    end
end

@testset "selection errors match dense distances, reverse=$reverse" for reverse in (false, true)
    t = TreeTopology(:root, [:root => :a, :root => :b,
                             :a => :a1, :a => :a2, :b => :b1])
    rng = Xoshiro(23)
    spaces = Dict(id_ => ℂ^2 for id_ in t.ids)
    seed = random_ttns(rng, ComplexF64, t, spaces, ℂ^1)
    # Correlations that the clipped bonds cannot hold.
    sources = [random_ttns(rng, ComplexF64, t, spaces, ℂ^2) for _ in 1:3]
    options = (; trunc=TruncationScheme(maxdim=2), max_add=1)
    problem = Networks._gse_problem(
        seed, sources, [virtualspace(seed, n) for n in 1:nnodes(t)])
    selection = (reverse ? Networks._gse_select_parents : Networks._gse_select_children)(
        problem; options..., atol=1e-12, rtol=1e-10)
    for target in 1:nnodes(t)
        state = copy(seed)
        _, report = global_subspace_expand!(state, sources; options..., reverse, target)
        prototype = state[target]
        units = map(1:length(convert(Array, prototype))) do k
            entries = zeros(ComplexF64, size(convert(Array, prototype)))
            entries[k] = 1
            tensors = copy(state.tensors)
            tensors[target] = TensorMap(entries, space(prototype))
            TTNS(t, tensors, target)
        end
        for edge in report.edges
            sites, frame = _gse_dense_selection(t, selection, edge.child)
            old = dim(selection.old_spaces[edge.child])
            added = frame[:, (old + 1):end]
            manifold = reduce(hcat, [vec(_gse_unfold(t, u, sites)) for u in units])
            expected = norm([_gse_distance(manifold,
                vec(added * (added' * _gse_unfold(t, u, sites)))) for u in sources])
            @test edge.selection_error ≈ expected atol = 1e-12
        end
        @test maximum(edge.selection_error for edge in report.edges) > 1e-3
    end
end

# Products of basis vectors on a root with one bond per child.
_gse_basis_product(t, amplitude, indices, dims) = begin
    v(n) = ComplexF64[k == indices[n] for k in 1:dims[n]]
    state = product_ttns(ComplexF64, t, Dict(n => v(n) for n in keys(indices)))
    state.tensors[t.root] *= amplitude
    state
end

@testset "zero-weight state columns follow the ancillaries, target=$target" for target in (1, 2)
    t = TreeTopology(:root, [:root => :L, :root => :R])
    e, o = FermionParity(0), FermionParity(1)
    V, C = Vect[FermionParity](e => 2), Vect[FermionParity](o => 1)
    P, PL = Vect[FermionParity](o => 3), Vect[FermionParity](e => 3)
    # Declared rank two, Schmidt rank one, on the edge to L.
    A = zeros(ComplexF64, V ⊗ V ⊗ P ← C)
    block(A, o)[6, 1] = 1
    L = zeros(ComplexF64, PL ← V)
    block(L, e)[1, 1] = block(L, e)[2, 2] = 1
    swap = zeros(ComplexF64, V ← V)
    block(swap, e) .= [0 1; 1 0]
    R = id(ComplexF64, V)
    seed = TTNS(t, [A, L, R], 1)
    swapped = TTNS(t, [absorb_on_leg(A, swap, 2), L, R * swap'], 1)
    function source(r, p, amplitude)
        u = product_ttns(ComplexF64, t, Dict(:root => P, :L => PL, :R => V),
            Dict(:root => (o => p), :L => (e => 1), :R => (e => r)))
        u.tensors[1] *= amplitude
        return u
    end
    sources = [source(1, 1, 2.0), source(1, 3, 1.0), source(2, 1, 0.4)]
    # The two strongest of three orthogonal directions fit next to the seed.
    expected = target == 1 ? zeros(3) : [0, 0, 0.4]
    spans = map((seed, swapped)) do state
        _, report = global_subspace_expand!(state, sources; reverse=true, target,
            trunc=TruncationScheme(maxdim=3), max_add=1)
        @test report.ancillary_projection_errors ≈ expected atol = 1e-13
        @test all(edge.arbitrary_completions == 0 for edge in report.edges)
        _gse_manifold(state)
    end
    @test _gse_same_span(spans...)
end

@testset "declared rank without any signal is kept and counted" begin
    even = Vect[FermionParity](FermionParity(0) => 2, FermionParity(1) => 1)
    odd = Vect[FermionParity](FermionParity(1) => 1)
    for V in (ℂ^2, dual(ℂ^2), even, dual(even))
        t = mps_topology(2)
        plain = !(V isa typeof(even))
        P = plain ? ℂ^3 : Vect[FermionParity](FermionParity(0) => 3, FermionParity(1) => 3)
        C = plain ? ℂ^1 : oneunit(P)
        q = first(sectors(C))
        # Every column of the bond is declared; only the first carries weight.
        frame = zeros(ComplexF64, P ← V)
        foreach(((_, B),) -> foreach(k -> B[k, k] = 1, 1:size(B, 2)), blocks(frame))
        centered = zeros(ComplexF64, V ⊗ P ← C)
        block(centered, q)[1, 1] = 1
        seed = TTNS(t, [centered, frame], 1)
        before = categorical_coordinates(seed)
        for reverse in (false, true), target in 1:2
            state = copy(seed)
            _, report = global_subspace_expand!(state, [copy(seed)]; reverse, target)
            edge = only(report.edges)
            @test edge.rank_after == edge.rank_before == dim(V)
            @test edge.arbitrary_completions == (target == 2 ? dim(V) - 1 : 0)
            @test virtualspace(state, 2) == V
            @test check_arrows(state) && _gse_endpoint_ranks_fit(state)
            @test norm(categorical_coordinates(state) - before) < 1e-14
        end
    end
end

@testset "small seed weight is state content, start=$start, target=$target" for
        (start, target) in ((2, 1), (1, 2), (2, 2), (1, 1))
    t = TreeTopology(:root, [:root => :L, :root => :R])
    e, o = FermionParity(0), FermionParity(1)
    V, W, C = Vect[FermionParity](e => 2), Vect[FermionParity](e => 1),
        Vect[FermionParity](o => 1)
    P, PL = Vect[FermionParity](o => 3), Vect[FermionParity](e => 3)
    R = zeros(ComplexF64, V ← W)
    block(R, e)[1, 1] = 1
    other = product_ttns(ComplexF64, t, Dict(:root => P, :L => PL, :R => V),
        Dict(:root => (o => 3), :L => (e => 3), :R => (e => 1)))
    rng = Xoshiro(3)
    for scale in (1, 1000), rotate in (false, true), reverse in (false, true)
        values = scale .* [1, 1e-14]
        # Rows of the root block: (L bond, R bond, physical), L fastest.
        A, L = zeros(ComplexF64, V ⊗ W ⊗ P ← C), zeros(ComplexF64, PL ← V)
        on_root, on_leaf = start == 1 ? (values, [1, 1]) : ([1, 1], values)
        block(A, o)[1, 1], block(A, o)[4, 1] = on_root
        block(L, e)[1, 1], block(L, e)[2, 2] = on_leaf
        if rotate
            Q = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
            G = zeros(ComplexF64, V ← V)
            block(G, e) .= Q
            A, L = absorb_on_leg(A, G, 1), L * G'
        end
        seed = TTNS(t, [A, L, R], start)
        before = categorical_coordinates(seed)
        _, report = global_subspace_expand!(
            seed, [other]; reverse, max_add=0, target)
        @test norm(categorical_coordinates(seed) - before) < 1e-12
        @test report.state_embedding_error < 1e-12
        @test all(edge.arbitrary_completions == 0 for edge in report.edges)
        # Both Schmidt vectors, built without the network, stay representable.
        manifold = _gse_manifold(seed)
        for k in 1:2
            schmidt = product_ttns(ComplexF64, t, Dict(:root => P, :L => PL, :R => V),
                Dict(:root => (o => k), :L => (e => k), :R => (e => 1)))
            # Rounding of the rotated input alone turns the weak vector by about
            # eps / 1e-14, a few percent.
            @test _gse_distance(manifold, vec(categorical_coordinates(schmidt))) <
                (rotate ? 0.3 : 1e-12)
        end
    end
end

@testset "a column cancelled by its environment is not state content" begin
    t = TreeTopology(:root, [:root => :A, :root => :S, :A => :L])
    e, o = FermionParity(0), FermionParity(1)
    even(n) = Vect[FermionParity](e => n)
    odd(n) = Vect[FermionParity](o => n)
    # The bond to L has declared rank two. Its second column is orthogonal to the
    # weight arriving from the root and vanishes only in that contraction.
    root = zeros(ComplexF64, odd(2) ⊗ even(2) ← odd(1))
    block(root, o)[1:2, 1] .= [1, 3] / 4
    A = zeros(ComplexF64, even(2) ⊗ odd(11) ← odd(2))
    M = block(A, o)
    M[1, :] .= [1, 3] / 4
    M[4, :] .= [-3, 1] / 4
    M[5, 1] = M[7, 2] = 1 / 2
    M[9, 1] = M[11, 2] = M[13, 1] = M[15, 2] = 1 / 4
    L = zeros(ComplexF64, even(3) ← even(2))
    block(L, e)[1, 1] = block(L, e)[2, 2] = 1
    S = id(ComplexF64, even(2))
    physical = Dict(:A => odd(11), :S => even(2), :L => even(3))
    function source(a, s, l, amplitude)
        u = product_ttns(ComplexF64, t, physical,
            Dict(:A => (o => a), :S => (e => s), :L => (e => l)))
        u.tensors[1] *= amplitude
        return u
    end
    sources = [source(9, 1, 2, 2.0), source(10, 1, 3, 1.0), source(11, 2, 1, 0.5)]
    # Dense reference: rows (A, S), columns L, in the parity-even sector of L.
    # Seed row and weights follow from the tensors above without the network.
    seed_row = kron([1, 0], [(M[2p - 1, 1] + 3 * M[2p - 1, 2]) / 4 for p in 1:11])
    zero_row = kron([1, 0], [(M[2p, 1] + 3 * M[2p, 2]) / 4 for p in 1:11])
    @test norm(zero_row) == 0
    row(a, s) = kron([k == s for k in 1:2], [k == a for k in 1:11])
    unfolded = hcat(2 * row(9, 1), row(10, 1), 0.5 * row(11, 2))
    b = normalize(seed_row)
    kept = svd(unfolded - b * (b' * unfolded))
    @test kept.S ≈ [2, 1, 0.5]
    rng = Xoshiro(41)
    # Beyond a norm of about 28 roundoff may exceed the absolute floor below which
    # state columns can be replaced; see the next test.
    for scale in (1, 10), (start, targets) in ((1, (1, 4)), (3, (4, 3)))
        plain = move_center!(TTNS(t, [root * scale, A, S, L], 1), start)
        for target in targets, every in (false, true)
            spans = map(0:6) do trial
                x = copy(plain)
                for child in (every ? (2, 3, 4) : (3,))
                    trial == 0 && break
                    V = virtualspace(x, child)
                    # The product keeps the arrow of a dual bond.
                    G = left_orth(randn(rng, ComplexF64, V ← V))[1] *
                        left_orth(randn(rng, ComplexF64, V ← V))[1]'
                    parent = t.parent[child]
                    x.tensors[child] = x[child] * G'
                    x.tensors[parent] = absorb_on_leg(
                        x[parent], G, childslot(t, parent, child))
                end
                before = categorical_coordinates(x)
                problem = Networks._gse_problem(
                    x, sources, [virtualspace(x, n) for n in 1:4])
                selection = Networks._gse_select_parents(problem;
                    trunc=TruncationScheme(maxdim=3), max_add=1, atol=1e-12, rtol=1e-10)
                @test dim(selection.old_spaces[4]) == 1
                _, report = global_subspace_expand!(x, sources; target, reverse=true,
                    trunc=TruncationScheme(maxdim=3), max_add=1)
                @test norm(categorical_coordinates(x) - before) < 1e-14 * scale
                @test [edge.rank_after for edge in report.edges][3] == 3
                if target == 4
                    @test report.ancillary_projection_errors ≈ [0, 0, kept.S[3]] atol = 1e-13
                    @test all(edge.arbitrary_completions == 0 for edge in report.edges)
                end
                _gse_manifold(x)
            end
            target == 4 && @test all(span -> _gse_same_span(spans[1], span), spans)
        end
    end
end

@testset "a heavier selected direction is not displaced, reverse=$reverse" for
        reverse in (false, true)
    t = TreeTopology(:root, [:root => :left, :root => :right])
    rng = Xoshiro(5)
    for amplitudes in ((2, 1), (1, 2), (1.2, 1)), trial in 1:3
        l, r = Matrix(qr(randn(rng, ComplexF64, 4, 4)).Q), Matrix(qr(randn(rng, ComplexF64, 3, 3)).Q)
        product(i, j, amplitude) = begin
            u = product_ttns(ComplexF64, t, Dict(:left => l[:, i], :right => r[:, j]))
            u.tensors[1] *= amplitude
            u
        end
        a, b = amplitudes
        sources = [product(2, 1, a), product(3, 2, b)]
        # Rows on `left`: the seed vector l1 and the two new ones, by weight.
        dense = hcat(a * l[:, 2], b * l[:, 3])
        found = svd(dense - l[:, 1:1] * (l[:, 1:1]' * dense))
        for target in (1, 3)
            state = product(1, 1, 1)
            _, report = global_subspace_expand!(state, sources; reverse, target,
                max_add=2, trunc=TruncationScheme(maxdim=3))
            @test [edge.rank_after for edge in report.edges] == [2, 2]
            frame = convert(Array, state[2])
            strongest = found.U[:, 1]
            @test norm(strongest - frame * (frame' * strongest)) < 1e-13
            @test norm(report.ancillary_projection_errors) ≈ found.S[2] atol = 1e-13
            # Both bonds selected the direction that finally found no place.
            weaker = a > b ? [b, b] : reverse ? [0, a] : [a, 0]
            @test [edge.selection_error for edge in report.edges] ≈ weaker atol = 1e-13
        end
    end
end

@testset "seed weight above the absolute floor survives a large norm" begin
    @test Networks._GSE_SEED_FLOOR == 1e-13
    t = TreeTopology(:root, [:root => :L, :root => :R])
    e, o = FermionParity(0), FermionParity(1)
    V, W, C = Vect[FermionParity](e => 2), Vect[FermionParity](e => 1),
        Vect[FermionParity](o => 1)
    P, PL = Vect[FermionParity](o => 3), Vect[FermionParity](e => 3)
    R = zeros(ComplexF64, V ← W)
    block(R, e)[1, 1] = 1
    other = product_ttns(ComplexF64, t, Dict(:root => P, :L => PL, :R => V),
        Dict(:root => (o => 3), :L => (e => 3), :R => (e => 1)))
    rng = Xoshiro(17)
    # Below 16 eps of the norm, but above the floor; and an exact zero.
    for weak in (2.0^-39, 0.0), start in 1:2, target in 1:3, reverse in (false, true),
            rotate in (false, true)
        values = [1000, weak]
        A, L = zeros(ComplexF64, V ⊗ W ⊗ P ← C), zeros(ComplexF64, PL ← V)
        block(A, o)[1, 1], block(A, o)[4, 1] = start == 1 ? values : [1, 1]
        block(L, e)[1, 1], block(L, e)[2, 2] = start == 2 ? values : [1, 1]
        if rotate
            G = zeros(ComplexF64, V ← V)
            block(G, e) .= Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
            A, L = absorb_on_leg(A, G, 1), L * G'
        end
        seed = TTNS(t, [A, L, R], start)
        before = categorical_coordinates(seed)
        _, report = global_subspace_expand!(
            seed, [other]; reverse, max_add=0, target)
        # Rounding of a vector of norm 1000 itself is about 1e-13.
        @test norm(categorical_coordinates(seed) - before) < 1e-12
        @test report.state_embedding_error < 1e-12
        @test all(isfinite(norm(seed[n])) for n in 1:3)
        # The weak column is kept but reported where the center crosses the bond.
        across_L = report.edges[1]
        crossed = (start == 2) != (target == 2)
        @test across_L.rank_after == 2
        weak > 0 && @test across_L.arbitrary_completions == (crossed ? 1 : 0)
        rotate || weak == 0 || @test norm(categorical_coordinates(seed) - before) < 1e-13
    end
end

@testset "replaced seed weight is bounded in total, one edge" begin
    t = TreeTopology(:root, [:root => :L, :root => :R])
    e, o = FermionParity(0), FermionParity(1)
    even(n) = Vect[FermionParity](e => n)
    odd(n) = Vect[FermionParity](o => n)
    n = 129
    # Each weight is below 16 eps of the norm and below 1e-13; together they are not.
    weak = 27 * 2.0^-48
    root = zeros(ComplexF64, even(n) ⊗ even(1) ⊗ odd(n) ← odd(1))
    L, R = zeros(ComplexF64, even(n) ← even(n)), zeros(ComplexF64, even(2) ← even(1))
    for k in 1:n
        block(root, o)[k + (k - 1) * n, 1] = 1
        block(L, e)[k, k] = k == 1 ? 32 : weak
    end
    block(R, e)[1, 1] = 1
    other = product_ttns(ComplexF64, t, Dict(:root => odd(n), :L => even(n), :R => even(2)),
        Dict(:root => (o => 1), :L => (e => 1), :R => (e => 1)))
    # Only even charges on the leaves: plain matrices give the coordinates.
    dense(s) = vec(block(s[2], e) * reshape(block(s[1], o), dim(virtualspace(s, 2)), n)) *
        transpose(vec(block(s[3], e)))
    before = dense(TTNS(t, [root, L, R], 2))
    @test sqrt(n - 1) * weak > 1e-12
    for target in 1:3, reverse in (false, true)
        seed = TTNS(t, [root, L, R], 2)
        _, report = global_subspace_expand!(seed, [other]; reverse, target, max_add=0,
            trunc=TruncationScheme(maxdim=n))
        @test norm(dense(seed) - before) < (target == 2 ? 1e-13 : 1.5e-13)
        @test report.replaced_seed_norm <= 1e-13
        # The budget has room for one such column.
        target == 2 || @test report.replaced_seed_norm ≈ weak rtol = 1e-3
        @test report.edges[1].rank_after == n
        target == 2 || @test report.edges[1].arbitrary_completions >= n - 2
        @test center(seed) == target && check_arrows(seed)
    end
end

@testset "replaced seed weight is bounded in total, several edges" begin
    # The input center is on :far and the target on :other, so columns are dropped
    # on two edges on the way up and on one on the way down.
    t = TreeTopology(:root, [:root => :near, :root => :other, :near => :far])
    K = 40
    d = K + 1
    # norm * |0000> + weak * sum_k (|kk00> + |0kk0> + |00kk>) along the chain
    # far, near, root, other: every bond has K Schmidt values `weak`.
    function pairs(scale, weak)
        w = weak / scale
        far = other = Matrix{ComplexF64}(I, d, d)
        near = zeros(ComplexF64, d, d, d) # (far, physical, up)
        root = zeros(ComplexF64, d, d, d, 1) # (near, other, physical, charge)
        near[1, 1, 1] = root[1, 1, 1, 1] = 1
        for k in 2:d
            near[k, k, 1] = w
            near[1, k, k] = 1
            root[k, 1, k, 1] = w
            root[1, k, k, 1] = w
        end
        index(name) = findfirst(==(name), t.ids)
        tensors = Vector{Any}(undef, 4)
        tensors[index(:root)] = TensorMap(root * scale, ℂ^d ⊗ ℂ^d ⊗ ℂ^d ← ℂ^1)
        tensors[index(:near)] = TensorMap(near, ℂ^d ⊗ ℂ^d ← ℂ^d)
        tensors[index(:far)] = tensors[index(:other)] = TensorMap(far, ℂ^d ← ℂ^d)
        state = canonicalize!(TTNS(t, [x for x in tensors], t.root))
        return move_center!(state, index(:far)), index(:other)
    end
    unit = product_ttns(ComplexF64, t,
        Dict(name => ComplexF64[k == 1 for k in 1:d] for name in t.ids))
    for (scale, weak, all_replaced) in ((32, 9.5e-14, false), (32, 2e-14, false),
                                        (1, 1e-15, true)), reverse in (false, true)
        seed, target = pairs(scale, weak)
        before = categorical_coordinates(seed)
        _, report = global_subspace_expand!(seed, [unit]; reverse, target, max_add=0,
            trunc=TruncationScheme(maxdim=d))
        @test norm(categorical_coordinates(seed) - before) < (all_replaced ? 2e-14 : 1.5e-13)
        @test all(edge.rank_after == d for edge in report.edges)
        @test 0 < report.replaced_seed_norm <= 1e-13
        total = sqrt(3K) * weak
        if all_replaced
            @test report.replaced_seed_norm ≈ total rtol = 0.2
        else
            # The budget is used up jointly, not once per edge.
            @test total > 2e-13 && report.replaced_seed_norm > 0.8e-13
            @test sum(edge.arbitrary_completions for edge in report.edges) >=
                3K - floor(Int, (1e-13 / weak)^2 * 1.5)
        end
    end
end

@testset "nodes that only relabel a cut do not change the result, reverse=$reverse" for
        reverse in (false, true)
    plain = TreeTopology(:root, [:root => :left, :root => :right])
    inserted = [
        TreeTopology(:root, [:root => :m, :root => :right, :m => :left]),
        TreeTopology(:root, [:root => :left, :root => :m, :m => :right]),
        TreeTopology(:root, [:root => :m1, :root => :right, :m1 => :m2, :m2 => :left]),
        TreeTopology(:root, [:root => :m1, :root => :m2, :m1 => :left, :m2 => :right]),
    ]
    rng = Xoshiro(9)
    l, r = (Matrix(qr(randn(rng, ComplexF64, n, n)).Q) for n in (3, 2))
    function run(t, amplitudes, place)
        product(i, j, amplitude) = begin
            u = product_ttns(ComplexF64, t, Dict(:left => l[:, i], :right => r[:, j]))
            u.tensors[1] *= amplitude
            u
        end
        state = product(1, 1, 1)
        before = to_dense(state)
        node(id_) = findfirst(==(id_), t.ids)
        _, report = global_subspace_expand!(state,
            [product(2, 1, amplitudes[1]), product(3, 2, amplitudes[2])];
            reverse, target=node(place), max_add=2, trunc=TruncationScheme(maxdim=3))
        @test norm(to_dense(state) - before) < 1e-14
        ranks = Dict(t.ids[edge.child] => edge.rank_after for edge in report.edges)
        errors = Dict(t.ids[edge.child] => edge.selection_error for edge in report.edges)
        return report.ancillary_projection_errors, ranks, errors
    end
    # Dense: the bond holds l1 and the heavier of l2, l3; the lighter one is lost.
    for amplitudes in ((2, 1), (1, 2)), place in (:root, :right, :left)
        losses, ranks, _ = run(plain, amplitudes, place)
        lost = [amplitudes[1] < amplitudes[2] ? amplitudes[1] : 0,
                amplitudes[2] < amplitudes[1] ? amplitudes[2] : 0]
        @test losses ≈ (place === :left ? zeros(2) : lost) atol = 1e-13
        for t in inserted
            other, other_ranks, other_errors = run(t, amplitudes, place)
            @test other ≈ losses atol = 1e-13
            @test all(==(2), values(other_ranks)) && all(==(2), values(ranks))
            @test maximum(values(other_errors)) <= norm(losses) + 1e-13
        end
    end
end

@testset "the opposite end keeps partners of newly selected columns" begin
    t = TreeTopology(:root, [:root => :A, :root => :B])
    dims = Dict(:root => 3, :A => 3, :B => 3)
    product(r, a, b, amplitude) =
        _gse_basis_product(t, amplitude, Dict(:root => r, :A => a, :B => b), dims)
    sources = [product(1, 2, 1, 2), product(3, 3, 1, 1)]
    # Dense selection across A: rows (B, root), columns A.
    vector(r, a, b) = [x == a && y == b && z == r for y in 1:3, z in 1:3, x in 1:3]
    unfold(x) = reshape(ComplexF64.(x), 9, 3)
    seed = unfold(vector(1, 1, 1))
    dense = [2 * unfold(vector(1, 2, 1)), unfold(vector(3, 3, 1))]
    B = svd(seed).U[:, 1:1]
    selected = svd(reduce(hcat, [M - B * (B' * M) for M in dense]))
    @test selected.S[1] ≈ 1 && selected.S[2] < 1e-14
    partner = normalize(dense[2]' * selected.U[:, 1])
    for target in (1, 2, 3)
        state = product(1, 1, 1, 1)
        _, report = global_subspace_expand!(
            state, sources; reverse=true, max_add=1, target)
        across_A = report.edges[1]
        @test across_A.rank_after == 2
        if target == 1
            frame = convert(Array, state[2])
            @test norm(partner - frame * (frame' * partner)) < 1e-13
        end
        # With the center at B the heavier direction selected across B can stay,
        # and it needs the one place on A. Otherwise B has no partner for it.
        losses = ([2, 0], [0, 0], [0, 1])[target]
        @test report.ancillary_projection_errors ≈ losses atol = 1e-13
        errors = ([0, 2], [0, 0], [1, 0])[target]
        @test [edge.selection_error for edge in report.edges] ≈ errors atol = 1e-13
    end
    # Two partners compete for the one place their common column provides.
    state = product(1, 1, 1, 1)
    _, report = global_subspace_expand!(state,
        [product(3, 2, 1, 2), product(3, 3, 1, 1)]; reverse=true, max_add=1)
    across_A = report.edges[1]
    @test across_A.capacity_loss == across_A.reselection_loss == 0
    @test across_A.selection_error ≈ 1
    @test report.ancillary_projection_errors ≈ [0, 1] atol = 1e-13
end

@testset "independent sources of very different norm, reverse=$reverse" for reverse in (false, true)
    t = mps_topology(2)
    rng = Xoshiro(11)
    # Generic orthonormal local bases, so nothing is aligned with the axes.
    left, right = (Matrix(qr(randn(rng, ComplexF64, 5, 5)).Q) for _ in 1:2)
    corner(k, amplitude) = begin
        state = product_ttns(ComplexF64, t,
            Dict(:site1 => left[:, k], :site2 => right[:, k]))
        state.tensors[t.root] *= amplitude
        state
    end
    unit(k) = vec(categorical_coordinates(corner(k, 1)))
    for target in 1:2, amplitudes in ((1e15, 1), (1, 1e15), (1e15, 1e8, 1))
        sources = [corner(k + 1, a) for (k, a) in enumerate(amplitudes)]
        # An exact copy must not turn into a roundoff direction.
        push!(sources, corner(2, amplitudes[1] / 3))
        state = corner(1, 1)
        _, report = global_subspace_expand!(state, sources;
            reverse, target, max_add=4, atol=0.0, rtol=0.0)
        @test only(report.edges).rank_added == length(amplitudes)
        manifold = _gse_manifold(state)
        @test all(_gse_distance(manifold, unit(k + 1)) < 1e-9
                  for k in eachindex(amplitudes))
        @test all(lost < 1e-9 * max(1, norm(source)) for (lost, source) in
                  zip(report.ancillary_projection_errors, sources))
    end
end

@testset "planned memory bounds the stored payload, reverse=$reverse" for reverse in (false, true)
    rng = Xoshiro(20261223)
    seed = _gse_graded_state(rng, 2)
    bug_truncate!(seed, TruncationScheme(maxdim=3))
    sources = [_gse_graded_state(rng, 1), _gse_graded_state(rng, 2)]
    t = topology(seed)
    options = (; reverse, trunc=TruncationScheme(maxdim=7), max_add=2)
    state = copy(seed)
    _, report = global_subspace_expand!(state, sources; options...)
    memory = report.memory
    @test memory.peak_bytes == memory.source_copy_bytes + memory.joint_frame_bytes +
        memory.selection_bytes + memory.installation_bytes + memory.workspace_bytes
    @test (memory.joint_frame_bytes > 0) == reverse

    payload(x) = x === nothing ? 0 : x isa TensorMap ? 16 * dim(space(x)) :
        x isa AbstractVector && !(eltype(x) <: Number) ? sum(payload, x; init=0) : 0
    original = [virtualspace(seed, n) for n in 1:nnodes(t)]
    problem = Networks._gse_problem(seed, sources, original)
    select = reverse ? Networks._gse_select_parents : Networks._gse_select_children
    policy = (; trunc=options.trunc, max_add=options.max_add, atol=1e-12, rtol=1e-10)
    selection = select(problem; policy...)
    @test sum(x -> payload(x.tensors), problem.canonical) +
        payload(problem.weight) + payload(problem.coframes) <= memory.source_copy_bytes
    if reverse
        frames, up = Networks._gse_joint_frames(problem)
        @test 0 < payload(frames) + payload(up) <= memory.joint_frame_bytes
    end
    @test payload(selection.columns) + payload(selection.links) <= memory.selection_bytes
    limits = [virtualspace(state, n) for n in 1:nnodes(t)]
    place = Networks._gse_install(problem, selection, limits, t.root;
                                  atol=1e-12, rtol=1e-10).place
    @test payload(state.tensors) + payload(place.links) + payload(place.defects) <=
        memory.installation_bytes
    tensors, gauge = copy(seed.tensors), center(seed)
    refused = try
        global_subspace_expand!(seed, sources;
            memory_cap_bytes=memory.peak_bytes - 1, options...)
        nothing
    catch error
        error
    end
    @test refused isa ZipMemoryError && refused.stage === :gse_sweep
    @test refused.requested_bytes == memory.peak_bytes
    @test all(seed[n] === tensors[n] for n in 1:nnodes(t)) && center(seed) == gauge
    global_subspace_expand!(seed, sources;
        memory_cap_bytes=memory.peak_bytes, options...)
    @test norm(categorical_coordinates(seed) - categorical_coordinates(state)) < 1e-12
end

@testset "a change confined to one branch adds nothing across its edge" begin
    t = TreeTopology(:root, [:root => :A, :root => :B])
    dims = Dict(:root => 2, :A => 2, :B => 2)
    seed = _gse_basis_product(t, 1, Dict(:root => 1, :A => 1, :B => 1), dims)
    changed = _gse_basis_product(t, 1, Dict(:root => 1, :A => 1, :B => 2), dims)
    for target in 1:3
        state = copy(seed)
        _, report = global_subspace_expand!(
            state, [changed]; reverse=true, target, max_add=1)
        across_A, across_B = report.edges
        @test across_B.rank_tentative == across_B.rank_after == 1
        @test across_B.ancillary_complement_norm < 1e-14
        # A sees the changed sibling, but the bond of B cannot carry it there.
        @test (across_A.rank_tentative, across_A.rank_after) == (2, 1)
        @test (across_A.capacity_loss, across_A.reselection_loss) == (0, 1)
        @test report.ancillary_projection_error ≈ (target == 3 ? 0 : 1) atol = 1e-14
    end
end

@testset "reconciliation keeps feasible provisional directions" begin
    t = TreeTopology(:root, [:root => :left, :root => :right])
    dims = Dict(:left => 3, :right => 2)
    product(l, r, amplitude) =
        _gse_basis_product(t, amplitude, Dict(:left => l, :right => r), dims)
    # Tentative ranks (3, 2) fit as (2, 2); dropping the weaker left direction
    # leaves the right one without weight, but it is still needed by the other.
    for reverse in (false, true), target in 1:3
        state = product(1, 1, 1)
        _, report = global_subspace_expand!(
            state, [product(2, 1, 2), product(3, 2, 1)]; reverse, target,
            max_add=2, trunc=TruncationScheme(maxdim=3))
        @test [edge.rank_after for edge in report.edges] == [2, 2]
        @test report.capacity_loss == 1 && report.reselection_loss == 0
        # Without a physical leg the rows next to the right bond are the left
        # bond, so the direction of weight two takes its one new place in either
        # orientation, although across the left bond only the other source is new.
        expected = target == 2 ? [0, 0] : [0, 1]
        @test report.ancillary_projection_errors ≈ expected atol = 1e-14
        @test all(edge.selection_error ≈ expected[2] for edge in report.edges) ||
            all(edge.selection_error < 1e-14 for edge in report.edges)
        @test _gse_endpoint_ranks_fit(state)
    end
end

@testset "ancillary inputs: arrows, scales and gauge" begin
    t = mps_topology(2)
    function leaf_centered(k, V; amplitude=1)
        A = TensorMap(reshape(ComplexF64[1, 0, 0], 1, 3, 1), V ⊗ ℂ^3 ← ℂ^1)
        B = TensorMap(reshape(ComplexF64[j == k for j in 1:3], 3, 1), ℂ^3 ← V)
        return TTNS(t, [A, B * amplitude], 2)
    end
    for reverse in (false, true), target in 1:2
        # Open column legs with opposite arrows.
        state = leaf_centered(1, ℂ^1)
        _, report = global_subspace_expand!(
            state, [leaf_centered(2, ℂ^1), leaf_centered(3, dual(ℂ^1))];
            reverse, target)
        expected = reverse || target == 2 ? 1 : 3
        @test report.edges[1].rank_after == expected
        @test report.ancillary_projection_error ≈ 0 + (reverse && target == 1) atol = 1e-14

        # A huge parallel source must not hide a small orthogonal one.
        function corner(k, amplitude)
            u = _gse_basis_product(t, amplitude, Dict(:site1 => k, :site2 => k),
                                   Dict(:site1 => 3, :site2 => 3))
            return u
        end
        state = corner(1, 1)
        _, report = global_subspace_expand!(state, [corner(1, 1e15), corner(3, 1)];
            max_add=1, atol=0.0, rtol=0.0, reverse, target)
        @test report.edges[1].rank_added == 1
        @test report.ancillary_projection_errors[2] < 1e-14
    end
    # Its center tensor is not at the stated center, so losses would be wrong.
    broken = leaf_centered(2, ℂ^1)
    broken.tensors[1] *= 3
    @test_throws "not canonical" global_subspace_expand!(
        leaf_centered(1, ℂ^1), [broken])
    @test_throws "not canonical" global_subspace_expand!(
        broken, [leaf_centered(1, ℂ^1)])
    @test_throws ArgumentError global_subspace_expand!(
        leaf_centered(1, ℂ^1), [leaf_centered(2, ℂ^1)]; target=3)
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
    @test report.capacity_loss == 1 && report.reselection_loss == 0
    @test report.ancillary_projection_error ≈ 1
    @test maximum(e.ancillary_complement_norm for e in report.edges) ≈ 1
    # With the center on the changed leaf, that leaf represents it already.
    _, report = global_subspace_expand!(
        copy(seed), [one_sided]; target=2, options...)
    @test report.ancillary_projection_error < 1e-14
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
    @test report.capacity_loss == 1 && report.reselection_loss == 0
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
