# Diagnostic only: julia -O0 --startup-file=no --project=test test/fixtures/siam_handoff/tdvp_handoff.jl
using Graft
include("siam_handoff.jl")
using .SIAMHandoff

const GSE_STEPS = 5

function tdvp_handoff(layout::Symbol)
    fixture = handoff_fixture(layout)
    (; settings, hamiltonian) = fixture
    energy_error = abs(fixture.ground_energy - fixture.ed.energy)
    println("layout=", layout, " ground_energy_error=", energy_error)
    energy_error <= settings.ground_energy_atol || error("ground energy misses its tolerance")
    gse = gse_evolver(settings; reverse=false)
    tdvp2 = TDVP2(; order=settings.tdvp_order, trunc=settings.state_trunc,
        krylovdim=settings.tdvp_krylovdim, tol=settings.tdvp_tol, verbose=false)
    record = run_handoff(fixture; integrator=:TDVP2, schedule=:five_gse_steps) do ψ, step
        step!(step <= GSE_STEPS ? gse : tdvp2, ψ, hamiltonian, -im * settings.dt)
    end
    isnothing(record.failure) || error("SIAM $layout: $(record.failure)")
    isfinite(record.max_error) || error("nonfinite SIAM $layout error")
    # Record index 1 is t=0, not the first propagation step.
    for steps in (1:GSE_STEPS, (GSE_STEPS + 1):settings.nsteps)
        samples = steps .+ 1
        errors = occupation_errors(record.occupations[samples], record.exact[samples])
        println("layout=", layout, " steps=", steps, " max_abs_errors=", errors,
                " final_bonds=", record.bonds[last(samples)])
    end
    for k in (0, GSE_STEPS, GSE_STEPS + 1, settings.nsteps)
        println("layout=", layout, " t=", k * settings.dt,
                " occupations=", record.occupations[k + 1], " ed=", record.exact[k + 1])
    end
    flush(stdout)
end

foreach(tdvp_handoff, LAYOUTS)
