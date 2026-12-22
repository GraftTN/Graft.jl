using Test
using Graft
using GraftTestUtils: product_ttns, to_dense
using LinearAlgebra: norm

isdefined(@__MODULE__, Symbol("@graft_testset")) || include("test_harness.jl")

@graft_testset "Adaptive GK opening then a fresh GSE interval" begin
    t = mps_topology(2)
    spin = spin_ops()
    phys = Dict(:site1 => spin.P, :site2 => spin.P)
    terms = OpSum() + Term(1.0, SiteOp(:site1, :X, spin.X), SiteOp(:site2, :X, spin.X))
    H = ttno_from_opsum(terms, t, phys; hermitian=true)
    psi = product_ttns(ComplexF64, t, Dict(:site1 => [1, 0], :site2 => [1, 0]))
    z1, z2 = -0.2im, -0.03im
    gk = AdaptiveGlobalKrylov(; krylovdim=2, zip_maxdim=2,
        basis_trunc=TruncationScheme(maxdim=1), output_trunc=TruncationScheme(maxdim=1),
        gram_rtol=1e-12, step_rtol=nothing, memory_cap_bytes=16 * 1024^2)
    step!(gk, psi, H, z1)
    @test gk.last_info isa AdaptiveKrylovInfo
    @test gk.last_info.assembly_distance_sq > 0
    @test KrylovStagnation <: Exception
    # The rank-one output retains cosh(z1)|00>, not the uncompressed endpoint.
    opening = ComplexF64[cosh(z1), 0, 0, 0]
    @test norm(to_dense(psi) - opening) <= 1e-10 * max(1, norm(opening))

    gse = TDVP1_GSE(; ancillary_shift=0.25, ancillary_order=1,
        zip_maxdim=2, memory_cap_bytes=16 * 1024^2,
        ancillary_trunc=TruncationScheme(maxdim=2), trunc=TruncationScheme(maxdim=2),
        max_add=1, krylovdim=8, verbose=false)
    step!(gse, psi, H, z2)
    target = exp(z2 * to_dense(H)) * opening
    @test norm(to_dense(psi) - target) <= 1e-10 * max(1, norm(target))
end
