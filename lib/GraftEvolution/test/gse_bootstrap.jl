using Test
import GraftEvolution
using GraftEvolution: AugmentedBUG2, BUG, GSEInfo, GlobalSubspaceExpansionInfo,
    GlobalSubspaceEdgeInfo, ParallelBUG1, ParallelBUG2V2, TDVP1_GSE,
    gse_enrich!, step!
using GraftFoundation: TensorMap, TreeTopology, TruncationScheme, binary_topology,
    codomain, dim, domain, dual, flip, isleaf, mps_topology, nnodes, nodeid, postorder, ⊗, ←, ℂ
using GraftNetworks: TTNS, ZipMemoryError, ZipOperator, ZipReport, center,
    check_arrows, move_center!, virtualspace
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2, spin_ops
using GraftTestUtils: categorical_coordinates, dense_hamiltonian, product_ttns,
    random_ttns, to_dense
using GraftTTNOBuild: ttno_from_opsum
using LinearAlgebra: norm
using Random: Xoshiro

function _gse_fixture(::Type{T}=ComplexF64) where {T<:Number}
    topology = mps_topology(3)
    spin = spin_ops()
    spaces = Dict(Symbol(:site, site) => spin.P for site in 1:3)
    hamiltonian = OpSum() +
        Term(0.7,
             SiteOp(:site1, :X12, spin.X),
             SiteOp(:site2, :X21, spin.X)) +
        Term(-0.4,
             SiteOp(:site2, :X23, spin.X),
             SiteOp(:site3, :X32, spin.X)) +
        Term(0.2, SiteOp(:site2, :Z2, spin.Z))
    operator = ttno_from_opsum(
        hamiltonian, topology, spaces; hermitian=true)
    state = product_ttns(
        T,
        topology,
        Dict(Symbol(:site, site) => T[1, 0] for site in 1:3),
    )
    return state, operator, hamiltonian
end

function _paper_gse(; kwargs...)
    defaults = (;
        ancillary_order=2,
        ancillary_shift=0.17,
        ancillary_trunc=TruncationScheme(maxdim=16),
        trunc=TruncationScheme(maxdim=8),
        max_add=4,
        enrichment_atol=0.0,
        enrichment_rtol=1e-12,
        zip_maxdim=32,
        memory_cap_bytes=2^24,
        order=1,
        krylovdim=12,
        tol=1e-12,
        verbose=false,
    )
    return TDVP1_GSE(; merge(defaults, (; kwargs...))...)
end

@testset "Yang--White ancillary enrichment" begin
    state, operator, _ = _gse_fixture()
    initial = to_dense(state)
    evolver = _paper_gse()

    returned, info = gse_enrich!(evolver, state, operator)

    @test returned === state
    @test info === evolver.last_info
    @test info isa GSEInfo
    @test info.ancillary_shift == 0.17
    @test info.action_count == 2
    @test length(info.ancillary_compression) == 2
    @test all(report -> report isa ZipReport, info.ancillary_compression)
    @test 0 < info.operator_bytes <= info.operator_peak_bytes
    @test info.ancillary_bytes > 0
    @test info.ancillary_generation_seconds >= 0
    @test info.enrichment_seconds >= 0
    @test info.propagation_seconds == 0
    @test info.expansion isa GlobalSubspaceExpansionInfo
    @test all(edge isa GlobalSubspaceEdgeInfo for edge in info.expansion.edges)
    @test length(info.expansion.edges) == 2
    @test any(edge.rank_added > 0 for edge in info.expansion.edges)
    @test info.expansion.state_embedding_error < 1e-12
    @test norm(to_dense(state) - initial) < 1e-12
    @test info.enriched_bond_dimensions == info.final_bond_dimensions
    @test [edge.rank_after for edge in info.expansion.edges] ==
        info.enriched_bond_dimensions
    @test info.expansion.sweeps >= 1
    @test 0 <= info.expansion.replaced_seed_norm <= 1e-13
    @test info.expansion.capacity_loss ==
        sum(edge.rank_tentative - edge.rank_after
            for edge in info.expansion.edges)
    @test info.expansion.ancillary_projection_error ==
        maximum(info.expansion.ancillary_projection_errors)
    @test center(state) == state.topo.root
    @test info.expansion.target == nodeid(state.topo, state.topo.root)
end

@testset "caller-owned ancillary shift is independent of dz" begin
    first_state, operator, _ = _gse_fixture()
    second_state = copy(first_state)
    first = _paper_gse(ancillary_shift=0.031)
    second = _paper_gse(ancillary_shift=0.031)

    _, first_info = gse_enrich!(first, first_state, operator)
    _, second_info = gse_enrich!(second, second_state, operator)

    @test first_info.ancillary_shift == 0.031
    @test second_info.ancillary_shift == 0.031
    @test first_info.enriched_bond_dimensions ==
        second_info.enriched_bond_dimensions
    @test [edge.rank_added for edge in first_info.expansion.edges] ==
        [edge.rank_added for edge in second_info.expansion.edges]
end

@testset "GSE plus TDVP1 and typed diagnostics" begin
    state, operator, hamiltonian = _gse_fixture()
    initial = to_dense(state)
    dense_operator = dense_hamiltonian(hamiltonian, state)
    step_size = -0.01im
    reference = exp(step_size * dense_operator) * initial
    evolver = _paper_gse()

    step!(evolver, state, operator, step_size)

    @test evolver.last_info isa GSEInfo
    @test evolver.last_info.propagation_seconds >= 0
    @test norm(to_dense(state) - reference) < 1e-9
    @test evolver.last_info.final_bond_dimensions ==
        [2, 2]
end

struct _GSEBadStep <: Number end

@testset "TDVP1_GSE step is transactional" begin
    state, operator, _ = _gse_fixture()
    before = to_dense(state)
    before_center = center(state)
    evolver = _paper_gse()

    @test_throws Exception step!(evolver, state, operator, _GSEBadStep())
    @test norm(to_dense(state) - before) == 0
    @test center(state) == before_center
    @test evolver.last_info === nothing
    @test evolver.cache === nothing
end

@testset "refused allocation leaves the state and gauge intact" begin
    state, operator, _ = _gse_fixture()
    move_center!(state, first(postorder(state.topo)))
    tensors, gauge = copy(state.tensors), center(state)
    prepared = ZipOperator(operator; memory_cap_bytes=2^24)
    # Refuse the operator preparation, then the first compression after it.
    for cap in (1, prepared.peak_bytes)
        evolver = _paper_gse(memory_cap_bytes=cap)
        @test_throws ZipMemoryError gse_enrich!(evolver, state, operator)
        @test_throws ZipMemoryError step!(evolver, state, operator, -0.01im)
        @test all(state[n] === tensors[n] for n in eachindex(tensors))
        @test center(state) == gauge
        @test evolver.last_info === nothing && evolver.cache === nothing
    end
    for invalid in ((; memory_cap_bytes=0), (; zip_maxdim=15))
        @test_throws ArgumentError gse_enrich!(
            _paper_gse(; invalid...), state, operator)
    end
end

@testset "a zero shift applies and prepares no operator" begin
    state, operator, _ = _gse_fixture()
    initial = to_dense(state)
    evolver = _paper_gse(; ancillary_order=3, ancillary_shift=0.0)
    _, info = gse_enrich!(evolver, state, operator)
    @test info.ancillary_order == length(info.ancillary_compression) == 3
    @test info.action_count == info.operator_bytes == info.operator_peak_bytes == 0
    @test all(edge.rank_added == 0 for edge in info.expansion.edges)
    @test norm(to_dense(state) - initial) < 1e-14
end

@testset "a refused enrichment sweep leaves the state intact" begin
    state, operator, _ = _gse_fixture()
    probe = _paper_gse()
    _, info = gse_enrich!(probe, copy(state), operator)
    memory = info.expansion.memory
    @test memory.memory_cap_bytes == probe.memory_cap_bytes
    earlier = maximum(r -> r.memory.peak_bytes, info.ancillary_compression;
                      init=info.operator_peak_bytes)
    @test earlier < memory.peak_bytes
    tensors, gauge = copy(state.tensors), center(state)
    evolver = _paper_gse(memory_cap_bytes=memory.peak_bytes - 1)
    @test_throws "gse_sweep" gse_enrich!(evolver, state, operator)
    @test all(state[n] === tensors[n] for n in eachindex(tensors))
    @test center(state) == gauge && evolver.last_info === nothing
end

# A chain, a junction without a physical leg, and a graded tree with a dual leg.
function _recurrence_fixture(kind, ::Type{T}) where {T}
    if kind === :graded
        topology = TreeTopology(:a, [:a => :b, :a => :c, :b => :d])
        fermion = fermion_ops_z2(; elt=T)
        P = fermion.P
        spaces = Dict(:a => P, :b => P, :c => dual(P), :d => P)
        terms = OpSum() + Term(2.0, SiteOp(:a, :I, fermion.I)) +
            Term(0.3, SiteOp(:c, :N, flip(fermion.N, (1, 2)))) +
            Term(-0.7, SiteOp(:a, :Cd, fermion.Cd), SiteOp(:d, :C, fermion.C)) +
            Term(-0.7, SiteOp(:a, :C, fermion.C), SiteOp(:d, :Cd, fermion.Cd))
        bond = P
    else
        topology = kind === :chain ? mps_topology(4) : binary_topology(2)
        spin = spin_ops(; elt=T)
        sites = [nodeid(topology, n) for n in 1:nnodes(topology)
                 if kind === :chain || isleaf(topology, n)]
        spaces = Dict(site => spin.P for site in sites)
        terms = OpSum()
        for (a, b) in zip(sites, sites[2:end])
            terms += Term(0.7, SiteOp(a, :X, spin.X), SiteOp(b, :X, spin.X))
        end
        for site in sites
            terms += Term(0.3, SiteOp(site, :Z, spin.Z))
        end
        bond = ℂ^2
    end
    operator = ttno_from_opsum(terms, topology, spaces; elt=T, hermitian=true)
    state = random_ttns(Xoshiro(41), T, topology, spaces, bond)
    return state, operator
end

@testset "zip auxiliaries match dense shifted powers, $kind $T" for
        kind in (:chain, :junction, :graded), T in (Float64, ComplexF64)
    state, operator = _recurrence_fixture(kind, T)
    dense = to_dense(operator)
    shift = T <: Real ? 0.25 : 0.25 - 0.4im
    evolver = _paper_gse(; ancillary_order=3, ancillary_shift=shift,
        ancillary_trunc=TruncationScheme(maxdim=64), zip_maxdim=64)
    target = categorical_coordinates(state)
    auxiliaries, reports, _ =
        GraftEvolution.Evolution._gse_ancillaries(evolver, state, operator)
    @test length(auxiliaries) == length(reports) == 3
    for (auxiliary, report) in zip(auxiliaries, reports)
        target = target - shift * (dense * target)
        @test eltype(auxiliary) === T
        @test all(cut -> !cut.range_clipped, report.cuts)
        @test norm(categorical_coordinates(auxiliary) - target) <=
            1e-10 * max(1, norm(target))
    end
end

@testset "a clipped auxiliary budget reports its loss" begin
    state, operator = _recurrence_fixture(:junction, ComplexF64)
    initial = categorical_coordinates(state)
    target = initial - 0.25 * (to_dense(operator) * initial)
    rank_one = TruncationScheme(maxdim=1)
    for zip_maxdim in (1, 64)
        evolver = _paper_gse(; ancillary_order=1, ancillary_shift=0.25,
            ancillary_trunc=rank_one, zip_maxdim)
        (auxiliary,), _, _ =
            GraftEvolution.Evolution._gse_ancillaries(evolver, state, operator)
        _, info = gse_enrich!(evolver, copy(state), operator)
        report = only(info.ancillary_compression)
        clipped = zip_maxdim == 1
        @test any(cut -> cut.range_clipped, report.cuts) == clipped
        reported = if clipped
            report.zip_residual_norm + report.sweep_discarded_bound
        else
            # Nothing was clipped, so the zip adds no loss and measures none.
            @test report.zip_residual_norm === nothing
            report.sweep_discarded_bound
        end
        error = norm(categorical_coordinates(auxiliary) - target)
        @test 1e-3 < error <= reported * (1 + 1e-10)
    end
end

@testset "no bond ever carries the block-sum rank" begin
    topology = binary_topology(3)
    spin = spin_ops()
    sites = [nodeid(topology, n) for n in 1:nnodes(topology) if isleaf(topology, n)]
    spaces = Dict(site => spin.P for site in sites)
    terms = OpSum()
    for i in eachindex(sites), j in (i + 1):length(sites)
        terms += Term(inv(j - i), SiteOp(sites[i], :X, spin.X), SiteOp(sites[j], :X, spin.X))
        terms += Term(inv(j - i)^2, SiteOp(sites[i], :Z, spin.Z), SiteOp(sites[j], :Z, spin.Z))
    end
    operator = ttno_from_opsum(terms, topology, spaces; hermitian=true)
    state = random_ttns(Xoshiro(43), ComplexF64, topology, spaces, ℂ^4)
    evolver = _paper_gse(; ancillary_order=1, ancillary_shift=0.1, zip_maxdim=8,
        ancillary_trunc=TruncationScheme(maxdim=6))
    ranks = Dict(n => dim(virtualspace(state, n)) for n in 1:nnodes(topology))
    _, info = gse_enrich!(evolver, state, operator)
    report = only(info.ancillary_compression)
    # An exact `u - s H u` has rank chi * (1 + w) on every edge.
    summed = [ranks[cut.child] * (1 + dim(virtualspace(operator, cut.child)))
              for cut in report.cuts]
    @test [cut.raw_channels for cut in report.cuts] == summed
    @test maximum(summed) > 2 * evolver.zip_maxdim
    @test all(cut -> cut.zip_rank <= 8 && cut.retained_rank <= 6, report.cuts)
    @test any(edge.rank_added > 0 for edge in info.expansion.edges)
end

@testset "a vanishing auxiliary adds nothing" begin
    topology = binary_topology(1)
    spin = spin_ops()
    sites = [nodeid(topology, n) for n in 2:3]
    # |00> has eigenvalue 2, so the shift 1/2 annihilates it.
    operator = ttno_from_opsum(
        OpSum() + Term(2.0, SiteOp(sites[1], :Id, spin.X * spin.X)),
        topology, Dict(site => spin.P for site in sites); hermitian=true)
    state = product_ttns(
        ComplexF64, topology, Dict(site => ComplexF64[1, 0] for site in sites))
    initial = to_dense(state)
    _, info = gse_enrich!(_paper_gse(ancillary_shift=0.5), state, operator)
    @test info.enriched_bond_dimensions == [1, 1]
    @test norm(to_dense(state) - initial) < 1e-14
end

# Dense columns spanned by the state's frames when only its center varies.
function _center_span(state)
    c = center(state)
    prototype = state[c]
    count = length(convert(Array, prototype))
    columns = map(1:count) do k
        entries = zeros(eltype(state), size(convert(Array, prototype)))
        entries[k] = 1
        tensors = copy(state.tensors)
        tensors[c] = TensorMap(entries, codomain(prototype) ← domain(prototype))
        to_dense(TTNS(state.topo, tensors, c))
    end
    return reduce(hcat, columns)
end

@testset "GSE alone admits a four-body direction, reverse=$reverse, target=$place" for
        reverse in (false, true), place in (:root, :leaf)
    topology = binary_topology(2)
    spin = spin_ops()
    sites = [nodeid(topology, n) for n in 1:nnodes(topology) if isleaf(topology, n)]
    hamiltonian = OpSum() +
        Term(2.0, SiteOp(first(sites), :Id, spin.X * spin.X)) +
        Term(1.0, (SiteOp(site, :X, spin.X) for site in sites)...)
    operator = ttno_from_opsum(
        hamiltonian, topology, Dict(site => spin.P for site in sites);
        hermitian=true)
    state = product_ttns(
        ComplexF64, topology, Dict(site => ComplexF64[1, 0] for site in sites))
    initial = to_dense(state)
    target = place === :root ? topology.root : first(postorder(topology))
    flipped = to_dense(product_ttns(
        ComplexF64, topology, Dict(site => ComplexF64[0, 1] for site in sites)))
    dense_operator = dense_hamiltonian(hamiltonian, state)
    @test norm(dense_operator * initial - 2 * initial - flipped) < 1e-13

    _, info = gse_enrich!(
        _paper_gse(; ancillary_shift=0.25, reverse), state, operator; target)

    @test norm(to_dense(state) - initial) < 1e-12
    @test info.propagation_seconds == 0
    @test info.enriched_bond_dimensions == fill(2, nnodes(topology) - 1)
    @test all(edge.rank_added == 1 for edge in info.expansion.edges)
    @test info.expansion.capacity_loss == 0
    @test info.expansion.ancillary_projection_error < 1e-12
    @test center(state) == target
    @test check_arrows(state)
    # Recombining only the center gives |1111>, so every frame on the way to
    # it contains the flipped configuration of its side of the cut.
    span = _center_span(state)
    @test norm(span * (span' * flipped) - flipped) < 1e-12

    # The consumer that starts at `target` moves in the enlarged space at once.
    dz = -0.05im
    exact = exp(2dz) * (cosh(dz) * initial + sinh(dz) * flipped)
    if place === :root
        for order in (ParallelBUG1(), ParallelBUG2V2(), AugmentedBUG2())
            advanced = copy(state)
            step!(BUG(; order, trunc=TruncationScheme(maxdim=8),
                      memory_cap_bytes=2^28), advanced, operator, dz)
            @test norm(to_dense(advanced) - exact) < 1e-11
        end
    else
        advanced = product_ttns(ComplexF64, topology,
            Dict(site => ComplexF64[1, 0] for site in sites))
        evolver = _paper_gse(; ancillary_shift=0.25, reverse, order=2)
        step!(evolver, advanced, operator, dz)
        @test evolver.last_info.expansion.target == nodeid(topology, target)
        @test norm(to_dense(advanced) - exact) < 1e-11
    end
end

@testset "TDVP1 keeps the enrichment on its first center path" begin
    topology = mps_topology(2)
    P = ℂ^3
    X = TensorMap(ComplexF64[0 0 1; 0 0 0; 1 0 0], P ← P)
    operator = ttno_from_opsum(
        OpSum() + Term(1.0, SiteOp(:site1, :x, X), SiteOp(:site2, :x, X)),
        topology, Dict(:site1 => P, :site2 => P); hermitian=true)
    product(v) = product_ttns(ComplexF64, topology, Dict(:site1 => v, :site2 => v))
    dz = -0.05im
    exact = cosh(dz) * to_dense(product(ComplexF64[1, 0, 0])) +
        sinh(dz) * to_dense(product(ComplexF64[0, 0, 1]))
    for reverse in (false, true), order in (1, 2)
        state = product(ComplexF64[1, 0, 0])
        step!(_paper_gse(; reverse, order, ancillary_order=1, ancillary_shift=0.25,
                         trunc=TruncationScheme(maxdim=2), max_add=1),
              state, operator, dz)
        @test norm(to_dense(state) - exact) < 1e-12
    end
end

@testset "GSE rejects bonds that cannot hold their own rank" begin
    topology = binary_topology(1)
    root = TensorMap(reshape(ComplexF64[1, 0], 2, 1, 1), ℂ^2 ⊗ ℂ^1 ← ℂ^1)
    wide = TensorMap(ComplexF64[1 0; 0 1], ℂ^2 ← ℂ^2)
    narrow = TensorMap(reshape(ComplexF64[1, 0], 2, 1), ℂ^2 ← ℂ^1)
    state = TTNS(topology, [root, wide, narrow], topology.root)
    spin = spin_ops()
    sites = [nodeid(topology, n) for n in 2:3]
    operator = ttno_from_opsum(
        OpSum() + Term(1.0, (SiteOp(site, :X, spin.X) for site in sites)...),
        topology, Dict(site => spin.P for site in sites); hermitian=true)
    before = copy(state.tensors)
    evolver = _paper_gse()
    @test_throws ArgumentError gse_enrich!(evolver, state, operator)
    @test_throws ArgumentError step!(evolver, state, operator, -0.01im)
    @test all(state[n] === before[n] for n in 1:nnodes(topology))
    @test center(state) == topology.root
    @test evolver.last_info === nothing && evolver.cache === nothing
end
