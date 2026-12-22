using Test
using Graft
using Graft.Backend: dim, domain, sectors, FermionParity, U1Irrep, ⊠
using LinearAlgebra

# The layout stages compile the sector-aware contraction planner for parity x
# particle-number spaces, which takes minutes. They always run when this file is
# called directly and belong to the extended tier of the umbrella suite.
const _SIAM_DIRECT_CALL = !isdefined(@__MODULE__, Symbol("@graft_testset"))
_SIAM_DIRECT_CALL && include("test_harness.jl")
isdefined(@__MODULE__, :SIAMHandoff) ||
    include(joinpath(@__DIR__, "fixtures", "siam_handoff", "siam_handoff.jl"))
using .SIAMHandoff

# No BUG or GSE trajectory runs here. The bare-BUG baseline is
# fixtures/siam_handoff/bare_bug_baseline.jl; the enriched gate is separate work.

@graft_testset "SIAM handoff fixture: model and settings" begin
    energies, couplings = bath_star()
    star = star_reference()
    @test star.energy ≈ -2.8737262729 atol = 1e-10
    # Both rotated baths must give the star form's levels and couplings.
    for layout in LAYOUTS
        model = layout_model(layout)
        for (impurity, bath) in ((:d_up, (:u1, :u2, :u3)), (:d_dn, (:b1, :b2, :b3)))
            h = zeros(3, 3)
            for (j, site) in enumerate(bath)
                h[j, j] = get(model.levels, site, 0.0)
            end
            v = zeros(3)
            for (a, b, amplitude) in model.hops
                j = findfirst(==(b), bath)
                j === nothing && continue
                if a === impurity
                    v[j] = amplitude
                else
                    i = findfirst(==(a), bath)
                    h[i, j] = h[j, i] = amplitude
                end
            end
            F = eigen(Symmetric(h))
            @test F.values ≈ sort(energies) atol = 1e-14
            @test abs.(F.vectors' * v) ≈ couplings[sortperm(energies)] atol = 1e-14
        end
    end

    settings = HandoffSettings()
    changed = HandoffSettings(; ancillary_shift=0.05im)
    @test is_approved(settings) && !is_approved(changed)
    for order in (ParallelBUG1(), ParallelBUG2V2(), AugmentedBUG2())
        evolver = bug_evolver(settings, order)
        @test evolver.order === order && evolver.trunc === settings.state_trunc
        @test_throws ArgumentError bug_evolver(changed, order)
        @test haskey(settings.error_budgets, nameof(typeof(order)))
    end
    # A frozen n_up must exceed every approved budget.
    signal = maximum(abs(ed_occupations(star, ed_evolve(star, star.seed, k * settings.dt))[1] -
                         ed_occupations(star, star.seed)[1]) for k in 0:settings.nsteps)
    @test signal ≈ 0.0281953 atol = 1e-7
    @test maximum(values(settings.error_budgets)) < signal / 5
end

"Replace the state by its exactly propagated ED vector, rebuilt as a tree state."
function exact_ed_step!(ψ, fixture)
    v = ed_evolve(fixture.ed, ed_coordinates(fixture.basis, ψ), fixture.settings.dt)
    kept = [(state, v[index]) for (state, index) in fixture.basis if abs(v[index]) > 1e-15]
    ϕ = exact_linear_combination(first.(kept), last.(kept))
    truncate_sweep!(ϕ, fixture.settings.seed_trunc)
    ψ.tensors .= ϕ.tensors
    ψ.center = center(ϕ)
    return ψ
end

function check_handoff_layout(layout)
    star = star_reference()
    fixture = handoff_fixture(layout)
    (; settings, ed, seed) = fixture
    tree = topology(seed)

    @test ed.energy ≈ star.energy atol = 1e-12
    @test abs(fixture.ground_energy - ed.energy) <= settings.ground_energy_atol

    @test center(seed) == tree.root && check_arrows(seed)
    @test norm(seed) ≈ 1 atol = 1e-12
    @test collect(sectors(domain(seed[tree.root])[1])) == [FermionParity(1) ⊠ U1Irrep(5)]
    @test nodeid(tree, tree.root) === :d_up && :d_dn in nodeid.(Ref(tree), tree.children[tree.root])
    # Zero-weight directions are gone: a repeated cleanup changes nothing.
    again = copy(seed)
    @test truncate_sweep!(again, settings.seed_trunc) <= 1e-12
    @test bond_dimensions(again) == bond_dimensions(seed)

    v = ed_coordinates(fixture.basis, seed)
    @test norm(v) ≈ 1 atol = 1e-12
    overlap = dot(ed.seed, v)
    # Energy error dE and gap g bound the normalized seed error by
    # 2 sqrt(2 dE / g), with the half-filled gap g = 0.37484.
    seed_bound = 2 * sqrt(2 * settings.ground_energy_atol / 0.37484)
    distance = norm(v - (overlap / abs(overlap)) * ed.seed)
    @test distance <= seed_bound
    for k in (0, settings.nsteps)
        t = k * settings.dt
        @test all(isapprox.(ed_occupations(ed, ed_evolve(ed, ed.seed, t)),
                            ed_occupations(star, ed_evolve(star, star.seed, t)); atol=1e-12))
    end

    exact = run_handoff((ψ, _) -> exact_ed_step!(ψ, fixture), fixture; integrator=:exact_ed)
    println("[siam] layout=$layout energy_error=$(fixture.ground_energy - ed.energy) " *
            "seed_distance=$distance overlap_defect=$(1 - abs(overlap)) " *
            "bonds=$(bond_dimensions(seed)) exact_ed_error=$(exact.max_error)")
    @test exact.failure === nothing && exact.completed_steps == settings.nsteps
    @test length(exact.occupations) == length(exact.exact) == settings.nsteps + 1
    @test exact.max_error <= seed_bound
    @test exact.seed_change <= settings.seed_preservation_atol
    @test exact.settings_approved
    @test within_budget(exact, 1e-4)

    # A frozen state must show the full ED change, not a small error.
    frozen = run_handoff((ψ, _) -> ψ, fixture; integrator=:frozen)
    @test frozen.max_error ≈ maximum(abs.(last(frozen.exact) .- first(frozen.exact))) atol = 1e-5
    @test all(budget -> !within_budget(frozen, budget), values(settings.error_budgets))

    # Failures keep the samples taken before them and never pass.
    late = run_handoff(fixture; integrator=:late_failure) do ψ, k
        k == 3 && error("injected")
        exact_ed_step!(ψ, fixture)
    end
    @test late.completed_steps == 2 && length(late.occupations) == 3
    @test late.failure.step == 3 && late.failure.error === :ErrorException
    @test occursin("injected", late.failure.message)
    @test late.max_error <= seed_bound && !within_budget(late, 1.0)
    early = run_handoff((ψ, _) -> ψ, fixture; integrator=:early_failure,
                        schedule=:prepared, prepare! =_ -> error("no enrichment"))
    @test early.failure.step == 0 && early.completed_steps == 0
    @test isnan(early.max_error) && !within_budget(early, 1.0)
    @test_throws InterruptException run_handoff(
        (_, _) -> throw(InterruptException()), fixture; integrator=:interrupted)

    # Runs copy the seed, so schedules cannot affect each other.
    @test ed_coordinates(fixture.basis, seed) == v
    return nothing
end

@graft_extended_testset _SIAM_DIRECT_CALL "SIAM handoff fixture: direct layout" begin
    check_handoff_layout(:direct)
end

@graft_extended_testset _SIAM_DIRECT_CALL "SIAM handoff fixture: FTPS layout" begin
    check_handoff_layout(:ftps)
end
