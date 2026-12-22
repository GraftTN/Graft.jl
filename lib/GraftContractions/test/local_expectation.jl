using GraftContractions: expect
using GraftNetworks: apply_local, move_center!
using GraftSymbolic: OpSum, SiteOp, Term, fermion_ops_z2
using GraftTTNOBuild: ttno_from_opsum
using GraftTestUtils: random_ttns
using GraftFoundation: star_topology

# The parent leg of an odd tensor is odd, so closing bra and ket on it must not
# leave a fermionic supertrace sign in the local expectation value.
@testset "fermionic local expectation on even and odd states" begin
    F = fermion_ops_z2()
    for topo in (mps_topology(4), star_topology(3, 1))
        phys = Dict(site => F.P for site in topo.ids)
        even = random_ttns(Xoshiro(20261223), ComplexF64, topo, phys,
            Vect[FermionParity](0 => 2, 1 => 2))
        odd = apply_local(even, F.Cd, topo.ids[2])
        for state in (even, odd), site in topo.ids
            number = ttno_from_opsum(
                OpSum() + Term(1.0, SiteOp(site, :N, F.N)), topo, phys;
                hermitian=true)
            reference = expect(state, number) / inner(state, state)
            @test -1e-12 <= real(reference) <= 1 + 1e-12
            @test expect(state, F.N, site) ≈ reference atol=1e-12
            elsewhere = move_center!(copy(state), last(topo.ids))
            @test expect(elsewhere, F.N, site) ≈ reference atol=1e-12
        end
    end
end
