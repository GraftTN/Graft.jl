module ZipInteriorTests

using Test
using LinearAlgebra: ishermitian, norm, svdvals
using GraftFoundation: FermionParity, TreeTopology, TruncationScheme, nodeindex
using GraftNetworks: ZipOperator, virtualspace, zip_compress
using GraftContractions: zip_exterior_metrics
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2
using GraftTestUtils: categorical_coordinates, product_ttns, to_dense
using GraftTTNOBuild: ttno_from_opsum

@testset "Weighted interior zip tail in the odd sector ($T)" for T in (Float64, ComplexF64)
    topo = TreeTopology(:a, [:a => :b, :a => :c, :c => :d])
    f = fermion_ops_z2(; elt=T)
    phys = Dict(site => f.P for site in topo.ids)
    state = product_ttns(T, topo, phys, Dict(site => FermionParity(Int(site === :a)) for site in topo.ids))
    # One-way hops and pair creation populate both parity blocks of the cut.
    pair = T <: Real ? T(0.5) : T(0.5 + 0.25im)
    terms = OpSum() + Term(3, SiteOp(:a, :I, f.I)) +
        Term(0.5, SiteOp(:a, :C, f.C), SiteOp(:b, :Cd, f.Cd)) +
        Term(4, SiteOp(:a, :C, f.C), SiteOp(:c, :Cd, f.Cd)) +
        Term(pair, SiteOp(:c, :Cd, f.Cd), SiteOp(:d, :Cd, f.Cd)) +
        Term(1, SiteOp(:b, :Cd, f.Cd), SiteOp(:d, :Cd, f.Cd))
    operator = ttno_from_opsum(terms, topo, phys; elt=T, hermitian=false)
    H = to_dense(operator)
    @test !ishermitian(H)
    @test virtualspace(state, topo.root) == f.Q

    β = T <: Real ? T(-1) : T(-1 + 0.25im)
    x = categorical_coordinates(state)
    target = H * x + β * x
    # In dense site order (:a, :b, :c, :d), the columns span the :c subtree.
    s = svdvals(reshape(target, 4, 4))
    tail = norm(s[3:4])
    tol = 1e-10 * max(1, norm(target))
    @test s[2] > s[3] > tol

    cap_bytes = 16 * 1024^2
    prepared = ZipOperator(operator; memory_cap_bytes=cap_bytes)
    out, report = zip_compress(((one(T), prepared, state), (β, nothing, state));
        metrics=zip_exterior_metrics, zip_maxdim=2, trunc=TruncationScheme(maxdim=2),
        memory_cap_bytes=cap_bytes)
    # Both leaf ranges fit rank two, so the interior cut sees the full target.
    interior = nodeindex(topo, :c)
    @test [cut.child for cut in report.cuts if cut.range_clipped] == [interior]
    cut = only(cut for cut in report.cuts if cut.child == interior)
    @test cut.zip_rank == cut.retained_rank == 2
    @test !cut.tail_unresolved && cut.weighted_tail_norm !== nothing &&
        abs(cut.weighted_tail_norm - tail) <= tol
    @test report.sweep_discarded_bound == 0
    @test !report.zip_loss_unresolved && report.zip_residual_norm !== nothing &&
        abs(report.zip_residual_norm - tail) <= tol
    @test virtualspace(out, topo.root) == f.Q
    @test abs(norm(categorical_coordinates(out) - target) - tail) <= tol
end

end # module ZipInteriorTests
