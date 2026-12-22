# Bare BUG on the zero-temperature SIAM seed, without enrichment. This is a
# comparison record, not an acceptance gate.
#
#   julia -O0 --startup-file=no --project=test \
#       test/fixtures/siam_handoff/bare_bug_baseline.jl <direct|ftps>
using Graft, Printf
include("siam_handoff.jl")
using .SIAMHandoff

function main(layout)
    fixture = handoff_fixture(layout)
    @printf("[fixture] layout=%s ground_energy_error=%.3e bonds=%s\n", layout,
            fixture.ground_energy - fixture.ed.energy, bond_dimensions(fixture.seed))
    for order in (ParallelBUG1(), ParallelBUG2V2(), AugmentedBUG2())
        name = nameof(typeof(order))
        record = run_handoff(bug_evolver(fixture.settings, order), fixture; integrator=name)
        errors = occupation_errors(record.occupations, record.exact)
        @printf("[bare] layout=%s integrator=%s approved=%s steps=%d/%d max_error=%.6e n_up_error=%.6e n_dn_error=%.6e budget=%.1e final_bonds=%s failure=%s\n",
                layout, name, record.settings_approved, record.completed_steps,
                record.requested_steps, record.max_error, errors...,
                fixture.settings.error_budgets[name], isempty(record.bonds) ? "none" : last(record.bonds), record.failure)
        flush(stdout)
    end
end

main(Symbol(only(ARGS)))
