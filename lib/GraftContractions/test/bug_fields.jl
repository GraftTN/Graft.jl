using GraftContractions: bug_project_field, bug_project_state, bug_reduced_field, inner
using GraftFoundation: FermionParity, TreeTopology, blocks, dot, mps_topology,
    norm, space, ℂ
using GraftNetworks: TTNS, apply, move_center!
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2, spin_ops
using GraftTestUtils: product_ttns, random_ttns
using GraftTTNOBuild: ttno_from_opsum
using Random: Xoshiro, randn
using Test

function _bug_test_local_projections(reference, state, H)
    acted = apply(H, state)
    for n in eachindex(reference.tensors)
        frame = move_center!(copy(reference), n)
        x = randn(Xoshiro(41 + n), ComplexF64, space(frame[n]))
        frame.tensors[n] = zero(x)
        inserted = TTNS(frame.topo, copy(frame.tensors), n)
        inserted.tensors[n] = x
        @test dot(x, bug_project_state(frame, state, n)) ≈ inner(inserted, state) atol=1e-12
        @test dot(x, bug_project_field(frame, state, H, n)) ≈ inner(inserted, acted) atol=1e-12
        reduced = bug_reduced_field(frame, H, n; optimize=false)
        @test norm(reduced(x) - bug_project_field(frame, inserted, H, n)) < 1e-12
        @test dot(x, reduced(x)) ≈ inner(inserted, apply(H, inserted)) atol=1e-12
    end
end

@testset "BUG rectangular projections and frozen local field" begin
    topo = TreeTopology(:root, [:root => :left, :root => :right, :left => :leaf])
    spin = spin_ops()
    physical = Dict(s => spin.P for s in (:left, :right, :leaf))
    terms = OpSum() + Term(0.75, SiteOp(:left, :Z, spin.Z)) +
        Term(-0.3, SiteOp(:leaf, :X, spin.X), SiteOp(:right, :Z, spin.Z))
    H = ttno_from_opsum(terms, topo, physical; hermitian=true)
    reference = random_ttns(Xoshiro(7), ComplexF64, topo, physical, ℂ^1)
    state = random_ttns(Xoshiro(19), ComplexF64, topo, physical, ℂ^2)
    _bug_test_local_projections(reference, state, H)

    n = topo.root
    reduced = bug_reduced_field(reference, H, n)
    before = reduced(reference[n])
    for (_, block) in blocks(H[n])
        fill!(block, 0)
    end
    @test reduced(reference[n]) ≈ before

    topo = mps_topology(2)
    fermion = fermion_ops_z2()
    physical = Dict(:site1 => fermion.P, :site2 => fermion.P)
    terms = OpSum() + Term(0.4, SiteOp(:site2, :N, fermion.N)) +
        Term(-0.7, SiteOp(:site1, :Cd, fermion.Cd), SiteOp(:site2, :C, fermion.C)) +
        Term(-0.7, SiteOp(:site1, :C, fermion.C), SiteOp(:site2, :Cd, fermion.Cd))
    H = ttno_from_opsum(terms, topo, physical; hermitian=true)
    reference = product_ttns(ComplexF64, topo, physical,
                             Dict(:site1 => FermionParity(0), :site2 => FermionParity(1)))
    _bug_test_local_projections(reference, apply(H, reference), H)
end
