module TreeZipTests

using Test
using Random: Xoshiro
using GraftFoundation: TensorMap, TreeTopology, TruncationScheme, absorb_on_leg,
    childslot, dim, dual, flip, id, mps_topology, nodeindex, norm, numind, ⊗, ←, ℂ
using GraftNetworks: TTNS, ZipOperator, ZipMemoryError, center, check_arrows,
    move_center!, virtualspace, zip_compress
using GraftContractions: zip_exterior_metrics
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2, spin_ops
using GraftTestUtils: categorical_coordinates, product_ttns, random_ttns, to_dense
using GraftTTNOBuild: ttno_from_opsum

const ZIP_MEMORY_CAP = 16 * 1024^2
const ZIP_TOL = 1e-10

function shifted_flip_operator(T, topo, sites)
    spin = spin_ops(; elt=T)
    phys = Dict(site => spin.P for site in sites)
    flips = [SiteOp(site, :X, spin.X) for site in sites]
    terms = OpSum() + Term(2.0, SiteOp(first(sites), :I, spin.I)) + Term(1.0, flips...)
    return ttno_from_opsum(terms, topo, phys; elt=T, hermitian=true)
end

function dense_fixture(T, topo, sites)
    phys = Dict(site => ℂ^2 for site in sites)
    state = random_ttns(Xoshiro(113), T, topo, phys, ℂ^2)
    other = random_ttns(Xoshiro(127), T, topo, phys, ℂ^2)
    operator = shifted_flip_operator(T, topo, sites)
    return (; state, other, operator)
end

chain_fixture(T) = dense_fixture(T, mps_topology(3), (:site1, :site2, :site3))

const JUNCTION_SITES = (:a, :b, :c, :d)

function junction_topology()
    return TreeTopology(:root, [:root => :junction, :root => :a,
        :junction => :b, :junction => :c, :junction => :d])
end

junction_fixture(T) = dense_fixture(T, junction_topology(), JUNCTION_SITES)

function flip_edge!(network, child)
    topo = network.topo
    parent = topo.parent[child]
    slot = childslot(topo, parent, child)
    network.tensors[parent] = flip(network[parent], slot)
    network.tensors[child] = flip(network[child], numind(network[child]))
    return network
end

function graded_comb_fixture(T)
    topo = TreeTopology(:a, [:a => :b, :a => :c, :b => :d])
    fermion = fermion_ops_z2(; elt=T)
    P = fermion.P
    phys = Dict(:a => P, :b => P, :c => dual(P), :d => P)
    terms = OpSum() + Term(2.0, SiteOp(:a, :I, fermion.I)) +
        Term(0.3, SiteOp(:c, :N, flip(fermion.N, (1, 2)))) +
        Term(-0.7, SiteOp(:a, :Cd, fermion.Cd), SiteOp(:d, :C, fermion.C)) +
        Term(-0.7, SiteOp(:a, :C, fermion.C), SiteOp(:d, :Cd, fermion.Cd))
    operator = ttno_from_opsum(terms, topo, phys; elt=T, hermitian=true)
    state = random_ttns(Xoshiro(131), T, topo, phys, P)
    other = random_ttns(Xoshiro(137), T, topo, phys, P)
    # The :d cut carries odd operator channels as well as odd state channels.
    child = nodeindex(topo, :d)
    flip_edge!(operator, child)
    flip_edge!(state, child)
    flip_edge!(other, child)
    return (; state, other, operator)
end

function schmidt_fixture(T; swapped=false)
    topo = mps_topology(2)
    P = ℂ^2
    entries = reshape(T[1, 0, 0, 3] ./ sqrt(10), 2, 2, 1)
    root = TensorMap(entries, P ⊗ P ← ℂ^1)
    child = id(T, P)
    if swapped
        swap = TensorMap(T[0 1; 1 0], P ← P)
        root = absorb_on_leg(root, swap, 1)
        child = swap
    end
    state = TTNS(topo, [root, child], topo.root)
    target = T[0, 0, 0, 3] ./ sqrt(10)
    return (; state, target)
end

function shifted_product_fixture(T)
    topo = junction_topology()
    sites = JUNCTION_SITES
    state = product_ttns(T, topo, Dict(site => T[1, 0] for site in sites))
    operator = shifted_flip_operator(T, topo, sites)
    target = zeros(T, 2^length(sites))
    target[end] = one(T)
    return (; state, operator, target)
end

function check_unclipped(T)
    for (name, fixture) in (("chain", chain_fixture),
                            ("junction", junction_fixture),
                            ("graded comb", graded_comb_fixture))
        @testset "$name" begin
            (; state, other, operator) = fixture(T)
            x = categorical_coordinates(state)
            y = categorical_coordinates(other)
            H = to_dense(operator)
            prepared = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
            α, β = T <: Real ? (3.0, -0.35) : (3.0 + 0.7im, -0.35 + 0.2im)
            # Cancel the identity part of Hx, and cancel a whole source in the plain sum.
            action_sources = ((α, prepared, state), (-2α, nothing, state), (β, nothing, other))
            state_sources = ((α, nothing, state), (-α, nothing, copy(state)), (β, nothing, other))
            cases = (("operator and states", action_sources, α * (H * x - 2x) + β * y),
                     ("states only", state_sources, β * y))
            for (label, sources, target) in cases
                @testset "$label" begin
                    result, report = zip_compress(
                        sources; metrics=zip_exterior_metrics, zip_maxdim=64,
                        trunc=TruncationScheme(maxdim=64), memory_cap_bytes=ZIP_MEMORY_CAP)
                    @test eltype(result) === T
                    @test all(cut -> !cut.range_clipped, report.cuts)
                    @test norm(categorical_coordinates(result) - target) <=
                        ZIP_TOL * max(1, norm(target))
                end
            end
        end
    end
end

function check_schmidt_clip(T)
    for swapped in (false, true)
        @testset "virtual basis swapped: $swapped" begin
            (; state, target) = schmidt_fixture(T; swapped)
            result, report = zip_compress(
                ((one(T), nothing, state),); metrics=zip_exterior_metrics,
                zip_maxdim=1, trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
            @test norm(categorical_coordinates(result) - target) <= ZIP_TOL * max(1, norm(target))
            cut = only(report.cuts)
            @test cut.range_clipped && cut.zip_rank == cut.retained_rank == 1
            @test report.sweep_discarded_bound == 0
            @test !report.zip_loss_unresolved
            residual = report.zip_residual_norm
            @test residual !== nothing && abs(residual - inv(sqrt(10))) <= ZIP_TOL
        end
    end
end

function check_projected_residual(T)
    (; state, operator, target) = shifted_product_fixture(T)
    prepared = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    result, _ = zip_compress(
        ((one(T), prepared, state), (T(-2), nothing, state)); metrics=zip_exterior_metrics,
        zip_maxdim=1, trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test norm(categorical_coordinates(result) - target) <= ZIP_TOL * max(1, norm(target))
    @test all(dim(virtualspace(result, child)) == 1 for child in eachindex(result.topo.parent)
              if result.topo.parent[child] != 0)
end

function check_clipped_action(T)
    (; state, other, operator) = graded_comb_fixture(T)
    op = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    β = T <: Real ? T(-0.6) : T(-0.6 + 0.4im)
    target = to_dense(operator) * categorical_coordinates(state) +
             β * categorical_coordinates(other)
    out, r = zip_compress(((β, nothing, other), (one(T), op, state));
        metrics=zip_exterior_metrics, zip_maxdim=1, trunc=TruncationScheme(maxdim=1),
        memory_cap_bytes=ZIP_MEMORY_CAP)
    first_cut = first(r.cuts)
    @test first_cut.child == nodeindex(state.topo, :d)
    @test first_cut.range_clipped && first_cut.discarded_raw_channels > 0
    # :d is last in the dense site order. Its two parity sectors have
    # orthogonal exteriors, so their norms are the Schmidt values.
    halves = reshape(target, :, 2)
    tail = min(norm(halves[:, 1]), norm(halves[:, 2]))
    @test !first_cut.tail_unresolved
    @test abs(first_cut.weighted_tail_norm - tail) <= ZIP_TOL * max(1, norm(target))
    @test r.sweep_discarded_bound == 0
    @test !r.target_unresolved && !r.zip_loss_unresolved
    @test r.zip_loss_sq > 0
    @test abs(r.target_norm_sq - norm(target)^2) <= ZIP_TOL * max(1, norm(target)^2)
    @test abs(r.zip_residual_norm - norm(target - categorical_coordinates(out))) <=
        ZIP_TOL * max(1, norm(target))
    @test r.sibling_contractions > 0 && r.exterior_contractions > 0
    @test 0 < r.memory.peak_double_layer_bytes <= r.memory.peak_bytes <= ZIP_MEMORY_CAP
end

function check_refusals(T)
    (; state, operator) = shifted_product_fixture(T)
    move_center!(state, :c)
    original = copy(state)
    original_H = copy.(operator.tensors)
    @test_throws ZipMemoryError ZipOperator(operator; memory_cap_bytes=1)
    op = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    prepared = copy.(op.operator.tensors)
    terms = ((one(T), op, state), (T(-2), nothing, state))
    config = (; metrics=zip_exterior_metrics, zip_maxdim=1, trunc=TruncationScheme(maxdim=1))
    refusal = try
        zip_compress(terms; config..., memory_cap_bytes=1)
    catch e
        e
    end
    @test refusal isa ZipMemoryError
    @test refusal.node in state.topo.ids && refusal.requested_bytes > refusal.memory_cap_bytes
    @test_throws "zip_maxdim >= trunc.maxdim" zip_compress(terms; config...,
        trunc=TruncationScheme(maxdim=2), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test_throws "at most one" zip_compress((terms[1], terms[1]); config...,
        memory_cap_bytes=ZIP_MEMORY_CAP)
    @test center(state) == center(original) && state.tensors == original.tensors
    @test operator.tensors == original_H && op.operator.tensors == prepared
end

function check_growth(T)
    (; state, operator, target) = shifted_product_fixture(T)
    op = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    terms = ((one(T), op, state), (zero(T), op, state))
    out, r = zip_compress(terms; metrics=zip_exterior_metrics,
        zip_maxdim=2, trunc=TruncationScheme(maxdim=2), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test all(c -> dim(virtualspace(state, c.child)) == 1 &&
        c.retained_rank == dim(virtualspace(out, c.child)) == 2, r.cuts)
    @test check_arrows(out) && center(out) == out.topo.root
    @test norm(to_dense(out) - 2 * to_dense(state) - target) <= ZIP_TOL * sqrt(5)
    @test r.target_norm_sq === r.zip_loss_sq === r.zip_residual_norm === nothing
    @test r.memory.peak_double_layer_bytes == r.exterior_contractions == 0
    _, swept = zip_compress(terms; metrics=zip_exterior_metrics,
        zip_maxdim=2, trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test abs(swept.sweep_discarded_bound - 1) <= ZIP_TOL
    @test sum(c -> c.sweep_discarded_norm, swept.cuts) == swept.sweep_discarded_bound
end

@testset "Tree zip ($T)" for T in (Float64, ComplexF64)
    @testset "Unclipped sums" begin
        check_unclipped(T)
    end
    @testset "Schmidt clipping and zip residual" begin
        check_schmidt_clip(T)
    end
    @testset "Rank-one projected residual" begin
        check_projected_residual(T)
    end
    @testset "Graded clipped action and lost weight" check_clipped_action(T)
    @testset "Allocation and input guards" check_refusals(T)
    @testset "Rank growth and separate sweep loss" check_growth(T)
end

end # module TreeZipTests
