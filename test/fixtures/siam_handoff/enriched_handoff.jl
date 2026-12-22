# Pre-registered GSE-to-BUG handoff on the zero-temperature SIAM seed.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 julia -O0 --startup-file=no --project=test \
#       test/fixtures/siam_handoff/enriched_handoff.jl <direct|ftps> <run label>
#
# Gated: zero-time enrichment (both sweep directions), then every step by BUG.
# Comparison only: one full TDVP1_GSE step, then BUG for the remaining steps.
# Auxiliaries come from the tree zip under the approved `zip_maxdim`.
using Graft, Printf
include("siam_handoff.jl")
using .SIAMHandoff

# Workspace admission limit per operator preparation or zip; it never lowers a
# rank. Not part of the approved settings: chosen equal to the BUG cap, 1 GiB.
const ZIP_MEMORY_CAP_BYTES = 2^30

function gse_evolver(settings; reverse)
    is_approved(settings) || throw(ArgumentError("handoff settings are not the approved ones"))
    return TDVP1_GSE(; ancillary_order=settings.ancillary_order,
        ancillary_shift=settings.ancillary_shift, zip_maxdim=settings.zip_maxdim,
        memory_cap_bytes=ZIP_MEMORY_CAP_BYTES, ancillary_trunc=settings.ancillary_trunc,
        trunc=settings.state_trunc, max_add=settings.max_add,
        enrichment_atol=settings.enrichment_atol, enrichment_rtol=settings.enrichment_rtol,
        reverse, order=settings.tdvp_order, krylovdim=settings.tdvp_krylovdim,
        tol=settings.tdvp_tol, verbose=false)
end

function report(label, record, budget, seed_atol, gse)
    n_up, n_dn = occupation_errors(record.occupations, record.exact)
    in_budget = within_budget(record, budget)
    gated = record.schedule !== :tdvp1_gse_opening
    verdict = !gated ? "comparison" :
        in_budget && record.seed_change <= seed_atol ? "PASS" : "FAIL"
    @printf("[%s] layout=%s integrator=%s schedule=%s verdict=%s within_budget=%s steps=%d/%d max_error=%.6e n_up_error=%.6e n_dn_error=%.6e budget=%.1e seed_change=%.3e enriched_bonds=%s final_bonds=%s failure=%s\n",
            label, record.layout, record.integrator, record.schedule, verdict, in_budget,
            record.completed_steps, record.requested_steps, record.max_error, n_up, n_dn,
            budget, record.seed_change,
            gse.last_info === nothing ? "none" : gse.last_info.enriched_bond_dimensions,
            isempty(record.bonds) ? "none" : last(record.bonds), record.failure)
    if gse.last_info !== nothing
        info = gse.last_info
        expansion = info.expansion
        println("    expansion: target=", expansion.target, " sweeps=", expansion.sweeps,
                " tentative=", sum(edge -> edge.rank_tentative, expansion.edges),
                " installed=", sum(edge -> edge.rank_after, expansion.edges),
                " capacity_loss=", expansion.capacity_loss,
                " reselection_loss=", expansion.reselection_loss,
                " arbitrary_completions=",
                sum(edge -> edge.arbitrary_completions, expansion.edges),
                " state_embedding_error=", expansion.state_embedding_error,
                " ancillary_projection_errors=", expansion.ancillary_projection_errors)
        for edge in expansion.edges
            println("    edge ", edge.edge, ": ", edge.rank_before, " -> ", edge.rank_tentative,
                    " -> ", edge.rank_after, " capacity=", edge.capacity_loss,
                    " reselection=", edge.reselection_loss,
                    " completions=", edge.arbitrary_completions,
                    " projection_error=", edge.ancillary_projection_error,
                    " complement_norm=", edge.ancillary_complement_norm)
        end
        # `nothing` is an unmeasured or unresolved loss, not zero.
        for (n, zip) in enumerate(info.ancillary_compression)
            println("    auxiliary ", n, ": range_clipped_cuts=",
                    count(cut -> cut.range_clipped, zip.cuts),
                    " max_zip_rank=", maximum(cut -> cut.zip_rank, zip.cuts),
                    " max_retained_rank=", maximum(cut -> cut.retained_rank, zip.cuts),
                    " target_norm_sq=", zip.target_norm_sq,
                    " zip_residual_norm=", zip.zip_residual_norm,
                    " zip_loss_unresolved=", zip.zip_loss_unresolved,
                    " sweep_discarded_bound=", zip.sweep_discarded_bound,
                    " peak_bytes=", zip.memory.peak_bytes,
                    " memory_cap_bytes=", zip.memory.memory_cap_bytes)
        end
    end
    println("    occupations=", record.occupations)
    flush(stdout)
end

function main(layout, label)
    fixture = handoff_fixture(layout)
    (; settings, hamiltonian) = fixture
    energy_error = fixture.ground_energy - fixture.ed.energy
    @printf("[%s] layout=%s ground_energy_error=%.3e allowed=%.0e seed_bonds=%s\n", label, layout,
            energy_error, settings.ground_energy_atol, bond_dimensions(fixture.seed))
    abs(energy_error) <= settings.ground_energy_atol || error("ground energy misses its tolerance")
    dz = -im * settings.dt
    for order in (ParallelBUG1(), ParallelBUG2V2(), AugmentedBUG2())
        integrator = nameof(typeof(order))
        budget = settings.error_budgets[integrator]
        for reverse in settings.enrichment_reverse
            gse = gse_evolver(settings; reverse)
            record = run_handoff(bug_evolver(settings, order), fixture; integrator,
                schedule=reverse ? :enriched_reverse : :enriched_forward,
                prepare! =ψ -> gse_enrich!(gse, ψ, hamiltonian))
            report(label, record, budget, settings.seed_preservation_atol, gse)
        end
        gse, bug = gse_evolver(settings; reverse=false), bug_evolver(settings, order)
        record = run_handoff(fixture; integrator, schedule=:tdvp1_gse_opening) do ψ, step
            step!(step == 1 ? gse : bug, ψ, hamiltonian, dz)
        end
        report(label, record, budget, settings.seed_preservation_atol, gse)
    end
end

main(Symbol(ARGS[1]), ARGS[2])
