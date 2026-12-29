# Run from the Graft checkout with julia -O0 --project=test test/fixtures/siam_handoff/bug1_tdvp2.jl
# The three-bath TDVP2 control is the existing tdvp_handoff.jl trajectory.
# Pass --second-order to run both BUG2 variants without repeating the controls.
using Graft
using LinearAlgebra: Symmetric, eigen, norm, normalize
include("siam_handoff.jl")
using .SIAMHandoff
include("five_bath.jl")

const OPENING = 5
const BUG_ORDERS = if isempty(ARGS)
    (ParallelBUG1(),)
elseif ARGS == ["--second-order"]
    (ParallelBUG2V2(), AugmentedBUG2())
else
    error("usage: bug1_tdvp2.jl [--second-order]")
end
occupations(ψ, number) = map(site -> real(expect(ψ, number, site)), (:d_up, :d_dn))

function prepare_comparison(fixture, trunc)
    (; settings, hamiltonian, ed, number) = fixture
    energy_error = abs(fixture.ground_energy - ed.energy)
    println("ground_energy_error=", energy_error, " seed_bonds=", bond_dimensions(fixture.seed))
    energy_error <= settings.ground_energy_atol || error("DMRG ground energy misses ED")
    ψ = copy(fixture.seed)
    gse = gse_evolver(settings; reverse=false)
    for _ in 1:OPENING
        step!(gse, ψ, hamiltonian, -im * settings.dt)
    end
    target = ed_occupations(ed, ed_evolve(ed, ed.seed, OPENING * settings.dt))
    println("before_cut=", bond_dimensions(ψ), " n=", occupations(ψ, number), " ED=", target)
    trunc == settings.state_trunc && return ψ, nothing

    # Compress once, before copying for each method. Use the same ordered SVD
    # as BUG so structural zero directions do not count as discarded weight.
    move_center!(ψ, topology(ψ).root)
    cut = Graft.Networks.bug_truncate!(ψ, trunc)
    weight = sum(e -> abs2(e.discarded_norm), cut.edges)
    Graft.normalize!(ψ)
    # The product basis is ordered like the particle-sector ED eigenvectors.
    restart = [inner(state, ψ; optimize=false) for (state, _) in fixture.basis]
    abs(norm(restart)^2 - 1) <= 1e-10 || error("cut state is not in the ED particle sector")
    println("after_cut=", bond_dimensions(ψ), " n=", occupations(ψ, number),
            " cut_weight=", weight, " cap_edges=", count(e -> e.disposition === :cap, cut.edges))
    return ψ, restart
end

function propagate(fixture, start, evolver, substeps, exact, restarted)
    (; settings, hamiltonian, number) = fixture
    ψ = copy(start)
    dt = settings.dt / substeps
    samples = NTuple{2,Float64}[]
    bug_weight, cap_edges = 0.0, 0
    for _ in eachindex(exact)
        for _ in 1:substeps
            step!(evolver, ψ, hamiltonian, -im * dt)
            if evolver isa BUG
                edges = evolver.last_report.truncation.edges
                bug_weight += sum(e -> abs2(e.discarded_norm), edges)
                cap_edges += count(e -> e.disposition === :cap, edges)
            end
        end
        push!(samples, occupations(ψ, number))
    end
    errors = occupation_errors(samples, exact)
    cut_errors = isnothing(restarted) ? nothing : occupation_errors(samples, restarted)
    all(isfinite, errors) && (isnothing(cut_errors) || all(isfinite, cut_errors)) ||
        error("nonfinite occupation error")
    # With a Hermitian H the TDVP2 subflows preserve norm. Its squared-norm
    # loss is a proxy, not a direct SVD report. BUG is not norm preserving.
    println("method=", evolver isa BUG ? nameof(typeof(evolver.order)) : :TDVP2, " dt=", dt,
            " steps=", length(samples) * substeps, " max_errors=", errors,
            " restart_errors=", cut_errors, " final_n=", last(samples),
            " final_bonds=", bond_dimensions(ψ), " norm2_loss=", norm(start)^2 - norm(ψ)^2,
            evolver isa BUG ? " bug_cut_weight=$bug_weight cap_edges=$cap_edges" : "")
    flush(stdout)
end

function compare(fixture, trunc)
    (; settings, ed) = fixture
    start, restart = prepare_comparison(fixture, trunc)
    steps = (OPENING + 1):settings.nsteps
    exact = [ed_occupations(ed, ed_evolve(ed, ed.seed, k * settings.dt)) for k in steps]
    restarted = if !isnothing(restart)
        [ed_occupations(ed, ed_evolve(ed, restart, (k - OPENING) * settings.dt)) for k in steps]
    end
    println("ED_final=", last(exact), " restart_final=", isnothing(restart) ? nothing : last(restarted))
    flush(stdout)
    if !isnothing(restart) && ParallelBUG1() in BUG_ORDERS
        tdvp = TDVP2(; order=settings.tdvp_order, trunc, krylovdim=settings.tdvp_krylovdim,
                      tol=settings.tdvp_tol, verbose=false)
        propagate(fixture, start, tdvp, 1, exact, restarted)
    end
    for order in BUG_ORDERS, substeps in (1, 2)
        bug = BUG(; order, trunc, memory_cap_bytes=settings.bug_memory_cap_bytes,
                  ode=BUGKrylov(; krylovdim=settings.bug_krylovdim, tol=settings.bug_tol,
                                maxiter=settings.bug_maxiter))
        propagate(fixture, start, bug, substeps, exact, restarted)
    end
end

for layout in LAYOUTS
    println("P0 layout=", layout, " bath=3 cap=32")
    flush(stdout)
    compare(handoff_fixture(layout), HandoffSettings().state_trunc)
end
for layout in LAYOUTS
    println("P1 layout=", layout, " bath=5 cap=8")
    flush(stdout)
    compare(five_bath_fixture(layout), TruncationScheme(; maxdim=8, discarded_weight=1e-14))
end
