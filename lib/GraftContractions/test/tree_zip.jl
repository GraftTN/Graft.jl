module TreeZipTests

using Test
using Random: Xoshiro
using GraftFoundation: TensorMap, TreeTopology, TruncationScheme, absorb_on_leg,
    childslot, dim, dual, flip, id, mps_topology, nodeindex, norm, numind, ⊗, ←, ℂ
using GraftNetworks: TTNS, ZipOperator, virtualspace, zip_compress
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
end

end # module TreeZipTests
