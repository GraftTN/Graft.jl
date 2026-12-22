module ZipScaledOperatorTests

using Test
using LinearAlgebra: diagm
using GraftFoundation: TensorMap, TruncationScheme, dim, domain, mps_topology,
    norm, ℂ, ←
using GraftNetworks: TTNO, ZipOperator, zip_compress
using GraftContractions: EnvCache, build_env, zip_exterior_metrics
using GraftSymbolic: OpSum, SiteOp, Term, spin_ops
using GraftTestUtils: product_ttns, to_dense
using GraftTTNOBuild: ttno_from_opsum
import GraftNetworks

const NETWORKS = GraftNetworks.Networks
const ZIP_MEMORY_CAP = 16 * 1024^2

function scaled_operator_fixture(T)
    topo = mps_topology(4)
    sites = reverse(topo.ids) # site1 is the leaf; the coefficient lives at site4.
    phys = Dict(site => ℂ^2 for site in sites)
    spin = spin_ops(; elt=T)
    base = OpSum()
    for i in 1:3
        base += Term(0.37 * i, SiteOp(sites[i], :Z, spin.Z),
                     SiteOp(sites[i + 1], :Z, spin.Z))
    end

    reference = ttno_from_opsum(
        base + Term(0.5, SiteOp(sites[1], :X, spin.X), SiteOp(sites[4], :X, spin.X)),
        topo, phys; elt=T, hermitian=true)

    scale = 1e-15
    scaled = ttno_from_opsum(
        base + Term(0.5 / scale, SiteOp(sites[1], :scaled_X, scale * spin.X),
                    SiteOp(sites[4], :X, spin.X)),
        topo, phys; elt=T, hermitian=true)
    return scaled, reference
end

function reciprocal_virtual_rescale(H, leaf, scale)
    A = H.tensors[leaf]
    unfolded = NETWORKS._compression_unfold(A)
    d = dim(domain(unfolded))
    weights = ones(eltype(H), d)
    weights[1] = scale
    gauge = TensorMap(diagm(weights), ℂ^d ← ℂ^d)
    inverse_gauge = TensorMap(diagm(inv.(weights)), ℂ^d ← ℂ^d)

    transformed = TTNO(H.topo, copy.(H.tensors); ishermitian=true)
    transformed.tensors[leaf] = NETWORKS._restore_compression_unfold(unfolded * gauge, A)
    NETWORKS._absorb_compression_factor!(transformed, leaf, inverse_gauge)
    return transformed
end

@testset "Prepared operator retains scaled and gauged channels ($T)" for T in (Float64, ComplexF64)
    scaled, reference = scaled_operator_fixture(T)
    expected = to_dense(reference)

    prepared = ZipOperator(scaled; memory_cap_bytes=ZIP_MEMORY_CAP)
    @test norm(to_dense(prepared.operator) - expected) <= 1e-12 * norm(expected)

    leaf = only(n for n in eachindex(reference.topo.ids)
                if isempty(reference.topo.children[n]))
    gauged = reciprocal_virtual_rescale(reference, leaf, 1e-15)
    prepared_gauged = ZipOperator(gauged; memory_cap_bytes=ZIP_MEMORY_CAP)
    @test norm(to_dense(prepared_gauged.operator) - expected) <= 1e-12 * norm(expected)
end

function projector_string_fixture(n, T)
    topo = mps_topology(n)
    sites = reverse(topo.ids)
    phys = Dict(site => ℂ^2 for site in sites)
    spin = spin_ops(; elt=T)
    p0 = TensorMap(T[1 0; 0 0], ℂ^2 ← ℂ^2)
    projector_string = Term(1.0, SiteOp(sites[1], :X, spin.X),
        (SiteOp(sites[i], :P0, p0) for i in 2:n)...)
    terms = OpSum() + Term(1.0, SiteOp(sites[1], :I, spin.I)) + projector_string
    operator = ttno_from_opsum(terms, topo, phys; elt=T, hermitian=true)

    zero_entries = Dict(site => T[1, 0] for site in sites)
    flip_entries = copy(zero_entries)
    flip_entries[sites[1]] = T[0, 1]
    zero_state = product_ttns(T, topo, zero_entries)
    flipped_state = product_ttns(T, topo, flip_entries)
    return operator, zero_state, flipped_state
end

function matrix_element(ket, operator, bra)
    topo = ket.topo
    return build_env(EnvCache(topo), ket, operator, bra, topo.root, 0)
end

@testset "Long projector string keeps its product-state matrix elements" begin
    operator, zero_state, flipped_state = projector_string_fixture(120, ComplexF64)
    prepared = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    @test abs(matrix_element(zero_state, prepared.operator, zero_state) - 1) <= 1e-12
    @test abs(matrix_element(zero_state, prepared.operator, flipped_state) - 1) <= 1e-12
end

@testset "Weak target direction is reported as clipped" begin
    T = Float64
    topo = mps_topology(4)
    sites = topo.ids
    phys = Dict(site => ℂ^2 for site in sites)
    spin = spin_ops(; elt=T)
    weak = 1e-7
    terms = OpSum() + Term(2.0, SiteOp(sites[1], :I, spin.I)) +
        Term(weak, (SiteOp(site, :X, spin.X) for site in sites)...)
    for i in 1:3
        terms += Term(0.37 * i, SiteOp(sites[i], :Z, spin.Z),
                      SiteOp(sites[i + 1], :Z, spin.Z))
    end
    operator = ttno_from_opsum(terms, topo, phys; elt=T, hermitian=true)
    state = product_ttns(T, topo, Dict(site => T[1, 0] for site in sites))
    prepared = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)

    # The weak flip is independent of the diagonal terms. Even when its
    # squared weight is below the Gram floor it is not a null channel.
    _, report = zip_compress(((one(T), prepared, state), (-4.22, nothing, state));
        metrics=zip_exterior_metrics, zip_maxdim=1,
        trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
    clipped = filter(cut -> cut.range_clipped, report.cuts)
    @test !isempty(clipped)
    @test all(cut -> cut.retained_rank == 1, clipped)
end

end # module ZipScaledOperatorTests
