"""
Approved comparison of global Krylov, GSE and two-site openings (GraftHarness,
`global-krylov-bootstrap`, "Approved comparisons for Deliverable 4").

`test/krylov_comparison.jl` tests the four-spin case. `run_stage.jl` runs one stage of
the 8- and 12-spin comparison in its own process, and `launch.py` runs them all.
"""
module KrylovComparison

using Graft
using Graft.Backend: TensorMap, codomain, dim, ←, ℂ
using Graft.Contractions: zip_exterior_metrics
using Graft.Networks: ZipOperator, hasphys, zip_compress
using Graft.Trees: edges, postorder
using GraftTestUtils: random_ttns, to_dense
using LinearAlgebra: LinearAlgebra, Hermitian, Symmetric, Diagonal, I, norm, qr
using Random: Xoshiro
import TOML

export SETTINGS, LAYOUTS, SCHEDULES, comparison_problem, thermal_reference,
    write_reference, read_reference, rung_settings, opening_evolver, run_schedule,
    dense_purification, dense_propagate, dense_krylov, operator_rank_mismatches,
    strict_refusal, memory_probe, json

# Fixed by the approval and its pre-run amendment. Do not tune them to a result.
const SETTINGS = (;
    interval=0.05,                  # sampling interval in tau; beta = 2 tau
    samples=10,
    budget=1e-4,                    # each observable, every sample
    ladder=((16, 0.05), (32, 0.05), (64, 0.05), (64, 0.025)),
    discarded_weight=1e-8,
    krylovdim=8,
    gram_rtol=1e-12,
    step_rtol=1e-6,
    fixed_tol=1e-8,
    fit_tol=1e-10,
    fit_sweeps=4,
    ancillary_order=2,
    tdvp_order=2,
    tdvp_krylovdim=30,
    tdvp_tol=1e-12,
    zip_memory_cap_bytes=2^30,
    strict_krylovdim=Dict(4 => 4, 8 => 4, 12 => 3),
)
const LAYOUTS = (:chain, :tree)

# schedule => (opening evolver, evolver of all later steps)
const SCHEDULES = (;
    strict_gk=(:strict_gk, :tdvp2),
    fixed_gk=(:fixed_gk, :tdvp2),
    adaptive_gk=(:adaptive_gk, :tdvp2),
    adaptive_gk_throughout=(:adaptive_gk, :adaptive_gk),
    gse_tdvp1=(:gse_tdvp1, :tdvp2),
    gse_tdvp1_throughout=(:gse_tdvp1, :gse_tdvp1),
    tdvp2=(:tdvp2, :tdvp2),
    # Added before any 8- or 12-spin run. Labelled extra: never gated.
    gse_tdvp1_order3_extra=(:gse_tdvp1_order3, :tdvp2),
)

const NOT_APPLICABLE = "not applicable"

# ---------------------------------------------------------------- the problem

function _sites(layout::Symbol, n::Int)
    layout in LAYOUTS || throw(ArgumentError("layout must be chain or tree"))
    layout === :chain && return mps_topology(n), [Symbol(:site, i) for i in 1:n]
    ispow2(n) || throw(ArgumentError("the binary tree needs a power of two spins"))
    t = binary_topology(trailing_zeros(n))
    return t, [nodeid(t, i) for i in 1:nnodes(t) if isempty(t.children[i])]
end

function _hamiltonian(sites)
    spin = spin_ops()
    terms = OpSum()
    for i in eachindex(sites), j in (i + 1):length(sites)
        terms += Term(inv(j - i), SiteOp(sites[i], :X, spin.X), SiteOp(sites[j], :X, spin.X))
        terms += Term(inv(j - i)^2, SiteOp(sites[i], :Z, spin.Z), SiteOp(sites[j], :Z, spin.Z))
    end
    return terms
end

"""Long-range spin model with its infinite-temperature purification as seed."""
function comparison_problem(layout::Symbol, n::Int)
    topology, sites = _sites(layout, n)
    spin = spin_ops()
    problem = purification_problem(_hamiltonian(sites), topology,
        Dict(site => spin.P for site in sites); hermitian=true)
    ends = OpSum() + Term(1.0, SiteOp(first(sites), :X, spin.X), SiteOp(last(sites), :X, spin.X))
    # The builder's chain operator is not minimal (rank 23 instead of 14 for 12
    # spins). Remove numerical zeros only: relative to the operator's
    # Hilbert-Schmidt norm, about 5 * 2^n here, the threshold is roundoff.
    before = maximum(values(_bonds(problem.K)))
    compress!(problem.K; compression_atol=5e-14 * 2.0^n)
    operator_max_rank = (; before, after=maximum(values(_bonds(problem.K))))
    result = (; layout, n, sites, hamiltonian=problem.K, operator_max_rank,
        correlation=physical_ttno(problem, ends; hermitian=true),
        seed=infinite_temperature_state(problem).psi)
    mismatches = operator_rank_mismatches(result)
    isempty(mismatches) || error("operator ranks differ from the approved ones: $mismatches")
    return result
end

"""Backbone edges whose operator rank differs from the predicted minimal one."""
function operator_rank_mismatches(problem)
    H, n = problem.hamiltonian, problem.n
    t = topology(H)
    spins(node) = (nodeid(t, node) in problem.sites) + sum(spins, t.children[node]; init=0)
    found = Pair{Symbol,Tuple{Int,Int}}[]
    for (child, _) in edges(t)
        below = spins(child)
        below == 0 && continue          # ancilla edge
        smaller = min(below, n - below)
        expected = smaller == 1 ? 3 : 2 + 2smaller
        actual = dim(virtualspace(H, child))
        actual == expected || push!(found, nodeid(t, child) => (actual, expected))
    end
    return found
end

# ------------------------------------------------------------ dense reference

# Spin i is bit i-1 of the basis index; bit value 0 is spin up.
function _dense_hamiltonian(n::Int)
    H = zeros(Float64, 2^n, 2^n)
    for state in 0:(2^n - 1), i in 1:n, j in (i + 1):n
        flipped = state ⊻ (1 << (i - 1)) ⊻ (1 << (j - 1))
        aligned = isodd(count_ones(state & ((1 << (i - 1)) | (1 << (j - 1))))) ? -1 : 1
        H[flipped + 1, state + 1] += inv(j - i)
        H[state + 1, state + 1] += aligned * inv(j - i)^2
    end
    return Symmetric(H)
end

"""Exact energy per spin, ln(Z/2^N) per spin and <X_1 X_N> at every sample."""
function thermal_reference(n::Int)
    values, vectors = LinearAlgebra.eigen(_dense_hamiltonian(n))
    ends = 1 | (1 << (n - 1))
    flipped = [(state ⊻ ends) + 1 for state in 0:(2^n - 1)]
    correlations = vec(sum(vectors .* view(vectors, flipped, :); dims=1))
    return map(1:SETTINGS.samples) do sample
        beta = 2 * SETTINGS.interval * sample
        weights = exp.(-beta .* (values .- first(values)))
        z = sum(weights)
        (; energy=sum(weights .* values) / z / n,
           log_z=(log(z) - beta * first(values)) / n - log(2),
           correlation=sum(weights .* correlations) / z)
    end
end

function write_reference(path, n)
    rows = thermal_reference(n)
    open(path, "w") do io
        TOML.print(io, Dict("n" => n, "energy" => [r.energy for r in rows],
            "log_z" => [r.log_z for r in rows], "correlation" => [r.correlation for r in rows]))
    end
end

function read_reference(path, n)
    data = TOML.parsefile(path)
    data["n"] == n || throw(ArgumentError("reference is for $(data["n"]) spins, not $n"))
    return [(; energy, log_z, correlation) for (energy, log_z, correlation) in
            zip(data["energy"], data["log_z"], data["correlation"])]
end

"""State as a (spins x ancillas) matrix, spins in the order of `problem.sites`."""
function dense_purification(psi::TTNS, problem)
    t = topology(psi)
    open_sites = [nodeid(t, i) for i in 1:nnodes(t) if hasphys(psi, i)]
    axis(site) = something(findfirst(==(site), open_sites))
    spins = [axis(site) for site in problem.sites]
    ancillas = [axis(Symbol(site, :_thermal)) for site in problem.sites]
    amplitudes = reshape(to_dense(psi), ntuple(_ -> 2, length(open_sites)))
    return reshape(permutedims(amplitudes, (spins..., ancillas...)), 2^problem.n, 2^problem.n)
end

dense_propagate(M, n, tau) = exp(-tau * _dense_hamiltonian(n)) * M

"""Krylov approximation of exp(-tau H) M in the span of `k` powers of H."""
function dense_krylov(M, n, tau, k)
    H = _dense_hamiltonian(n)
    basis = reshape(M, :, 1) / norm(M)
    for _ in 2:k
        next = vec(H * reshape(basis[:, end], size(M)))
        for _ in 1:2                    # repeat for orthogonality at roundoff
            next -= basis * (basis' * next)
        end
        basis = hcat(basis, next / norm(next))
    end
    actions = reduce(hcat, [vec(H * reshape(v, size(M))) for v in eachcol(basis)])
    projected = Hermitian(basis' * actions)
    return reshape(norm(M) * basis * exp(-tau * projected)[:, 1], size(M))
end

# ------------------------------------------------------------------- evolvers

function rung_settings(chi::Int, dtau::Float64)
    trunc = TruncationScheme(; maxdim=chi, discarded_weight=SETTINGS.discarded_weight)
    return (; chi, dtau, trunc, zip_maxdim=2chi)
end

struct PreExpandedKrylov
    propagator::GlobalKrylov
    trunc::TruncationScheme
end

function _advance!(ev::PreExpandedKrylov, psi, H, dz)
    t = topology(psi)
    for child in postorder(t)
        t.parent[child] == 0 && continue
        expand!(psi, H, (child, t.parent[child]); scheme=:exact, trunc=ev.trunc,
                max_add=ev.trunc.maxdim)
    end
    return step!(ev.propagator, psi, H, dz)
end
_advance!(ev, psi, H, dz) = step!(ev, psi, H, dz)

function opening_evolver(kind::Symbol, rung; strict_krylovdim=4)
    s = SETTINGS
    if kind === :strict_gk
        return DirectKrylovBootstrap(; krylovdim=strict_krylovdim)
    elseif kind === :fixed_gk
        return PreExpandedKrylov(GlobalKrylov(; krylovdim=s.krylovdim, tol=s.fixed_tol,
            fit_nsweeps=s.fit_sweeps, fit_tol=s.fit_tol), rung.trunc)
    elseif kind === :adaptive_gk
        return AdaptiveGlobalKrylov(; krylovdim=s.krylovdim, zip_maxdim=rung.zip_maxdim,
            basis_trunc=rung.trunc, output_trunc=rung.trunc, gram_rtol=s.gram_rtol,
            step_rtol=s.step_rtol, memory_cap_bytes=s.zip_memory_cap_bytes)
    elseif kind in (:gse_tdvp1, :gse_tdvp1_order3)
        ancillary_order = kind === :gse_tdvp1 ? s.ancillary_order : 3
        return TDVP1_GSE(; ancillary_order, ancillary_shift=rung.dtau,
            zip_maxdim=rung.zip_maxdim, memory_cap_bytes=s.zip_memory_cap_bytes,
            ancillary_trunc=rung.trunc, trunc=rung.trunc, max_add=rung.chi,
            order=s.tdvp_order, krylovdim=s.tdvp_krylovdim, tol=s.tdvp_tol, verbose=false)
    elseif kind === :tdvp2
        return TDVP2(; order=s.tdvp_order, trunc=rung.trunc, krylovdim=s.tdvp_krylovdim,
            tol=s.tdvp_tol, verbose=false)
    end
    throw(ArgumentError("unknown evolver $kind"))
end

# ---------------------------------------------------------------- diagnostics

_node_bytes(A) = dim(codomain(A)) * dim(Graft.Backend.domain(A)) * sizeof(eltype(A))
_payload(psi::TTNS) = sum(_node_bytes, psi.tensors)
_bonds(psi::Union{TTNS,TTNO}) = Dict(nodeid(topology(psi), child) => dim(virtualspace(psi, child))
                         for (child, _) in edges(topology(psi)))

const _ZIP_KEYS = (:zip_count, :exterior_seconds, :max_panel_bytes, :peak_sibling_bytes,
    :peak_exterior_bytes, :peak_double_layer_bytes, :peak_workspace_bytes, :max_zip_rank,
    :clipped_cuts, :zip_residual_norms, :sweep_discarded_bounds)

"""Resources and losses over all zips of a step. A `nothing` loss is unresolved."""
function _zip_summary(reports)
    memory(field) = maximum(r -> getproperty(r.memory, field), reports)
    return (; zip_count=length(reports),
        exterior_seconds=sum(r -> r.exterior_seconds, reports),
        max_panel_bytes=memory(:max_panel_bytes),
        peak_sibling_bytes=memory(:peak_sibling_bytes),
        peak_exterior_bytes=memory(:peak_exterior_bytes),
        peak_double_layer_bytes=memory(:peak_double_layer_bytes),
        peak_workspace_bytes=memory(:peak_bytes),
        max_zip_rank=maximum(r -> maximum(cut -> cut.zip_rank, r.cuts), reports),
        clipped_cuts=sum(r -> count(cut -> cut.range_clipped, r.cuts), reports),
        zip_residual_norms=[r.zip_residual_norm for r in reports],
        sweep_discarded_bounds=[r.sweep_discarded_bound for r in reports])
end
const _NO_ZIP = NamedTuple{_ZIP_KEYS}(ntuple(_ -> NOT_APPLICABLE, length(_ZIP_KEYS)))

function _diagnostics(ev::AdaptiveGlobalKrylov, psi)
    info = ev.last_info
    reports = [info.direction_zips; info.output_zip]
    info.breakdown_zip === nothing || push!(reports, info.breakdown_zip)
    return (; retained_basis_bytes=info.basis_bytes, operator_bytes=info.operator_bytes,
        krylov_status=info.status, krylov_dimension=info.dimension,
        last_delta=info.last_delta, gram_condition=info.gram_condition,
        assembly_distance_sq=info.assembly_distance_sq, _zip_summary(reports)...)
end

function _diagnostics(ev::TDVP1_GSE, psi)
    info, expansion = ev.last_info, ev.last_info.expansion
    return (; retained_basis_bytes=info.ancillary_bytes, operator_bytes=info.operator_bytes,
        enrichment_peak_bytes=expansion.memory.peak_bytes,
        capacity_loss=expansion.capacity_loss, reselection_loss=expansion.reselection_loss,
        state_embedding_error=expansion.state_embedding_error,
        ancillary_projection_error=expansion.ancillary_projection_error,
        ancillary_seconds=info.ancillary_generation_seconds,
        enrichment_seconds=info.enrichment_seconds,
        propagation_seconds=info.propagation_seconds,
        _zip_summary(info.ancillary_compression)...)
end

function _diagnostics(ev::DirectKrylovBootstrap, psi)
    info = ev.last_info
    return (; retained_basis_bytes="see strict_basis_bytes",
        krylov_dimension=info.retained_dimension, gram_condition=info.gram_condition,
        projected_residual=info.projected_residual, output_bytes=_payload(psi), _NO_ZIP...)
end

function _diagnostics(ev::PreExpandedKrylov, psi)
    info = ev.propagator.last_info
    # KrylovKit keeps at most `krylovdim` vectors on the fixed manifold.
    return (; retained_basis_bytes=min(info.numops, SETTINGS.krylovdim) * _payload(psi),
        retained_basis_is_upper_estimate=true,
        converged=info.converged, residual=info.normres, actions=info.numops, _NO_ZIP...)
end

_diagnostics(::TDVP2, psi) = (; retained_basis_bytes=NOT_APPLICABLE, _NO_ZIP...)

# ---------------------------------------------------------------- trajectories

function _observables(psi, problem)
    norm_sq = real(inner(psi, psi))
    return (; energy=real(expect(psi, problem.hamiltonian)) / norm_sq / problem.n,
        log_z=log(norm_sq) / problem.n,
        correlation=real(expect(psi, problem.correlation)) / norm_sq)
end

# Expected ways for a method not to deliver a step. Anything else is a bug.
_outcome(error::ZipMemoryError) = :refused
_outcome(error::KrylovStagnation) = :stagnated
_outcome(error::ArgumentError) = occursin("max_exact", error.msg) ? :refused : :error
_outcome(error) = :error

"""
    run_schedule(problem, schedule, rung; reference=nothing, state_error=false,
                 strict_krylovdim)

Propagate the seed to `beta = 1` and return one record. The opening evolver takes
the first step of length `rung.dtau`, the second one all later steps. With a
`reference`, errors are recorded at the ten common samples and `status` is
`:pass` or `:over_budget`; without one it is `:completed`. A refusal or
stagnation is recorded, not raised.
"""
function run_schedule(problem, schedule::Symbol, rung; reference=nothing,
                      state_error::Bool=false,
                      strict_krylovdim::Int=SETTINGS.strict_krylovdim[problem.n])
    opening, later = SCHEDULES[schedule]
    steps_per_sample = round(Int, SETTINGS.interval / rung.dtau)
    steps = SETTINGS.samples * steps_per_sample
    psi, H = copy(problem.seed), problem.hamiltonian
    first_evolver = opening_evolver(opening, rung; strict_krylovdim)
    # One instance per role: an evolver owns caches bound to its own updates.
    later_evolver = opening === later ? first_evolver : opening_evolver(later, rung)
    exact = state_error ? dense_purification(psi, problem) : nothing
    # The strict evolver holds its basis and all exact actions but reports no
    # size. Rebuild them once, outside the timer and only when errors are wanted,
    # never in a run that measures peak memory.
    strict_basis_bytes = NOT_APPLICABLE
    if opening === :strict_gk && reference !== nothing
        strict_basis_bytes = sum(vectors -> sum(_payload, vectors),
            Graft.Evolution._direct_krylov_raw_basis(first_evolver, psi, H))
    end
    records, samples, status, message = [], [], :completed, nothing
    for step in 1:steps
        evolver = step == 1 ? first_evolver : later_evolver
        timed = try
            @timed _advance!(evolver, psi, H, -rung.dtau)
        catch error
            status, message = _outcome(error), sprint(showerror, error)
            status === :error && (message = sprint(showerror, error, catch_backtrace()))
            break
        end
        compile = timed.compile_time
        push!(records, (; step, evolver=step == 1 ? opening : later,
            kernel_seconds=timed.time - compile, compile_seconds=compile,
            gc_seconds=timed.gctime, allocated_bytes=timed.bytes,
            bonds=_bonds(psi), state_bytes=_payload(psi), _diagnostics(evolver, psi)...))
        (reference === nothing || step % steps_per_sample != 0) && continue
        sample = step ÷ steps_per_sample
        measured, target = _observables(psi, problem), reference[sample]
        errors = map((a, b) -> abs(a - b), measured, target)
        relative_state_error = if state_error
            wanted = dense_propagate(exact, problem.n, sample * SETTINGS.interval)
            norm(dense_purification(psi, problem) - wanted) / norm(wanted)
        else
            NOT_APPLICABLE
        end
        push!(samples, (; beta=2 * sample * SETTINGS.interval, measured, errors,
                        relative_state_error))
    end
    # NaN must neither pass nor hide in a maximum.
    all_errors = [e for s in samples for e in values(s.errors)]
    max_error = isempty(all_errors) ? nothing :
        all(isfinite, all_errors) ? maximum(all_errors) : Inf
    if status === :completed && reference !== nothing
        complete = length(samples) == SETTINGS.samples
        status = complete && max_error <= SETTINGS.budget ? :pass : :over_budget
    end
    return (; layout=problem.layout, n=problem.n, schedule, chi=rung.chi, dtau=rung.dtau,
            operator_max_rank=problem.operator_max_rank, status, message, max_error, strict_basis_bytes, completed_steps=length(records), requested_steps=steps,
            kernel_seconds=sum(r -> r.kernel_seconds, records; init=0.0),
            compile_seconds=sum(r -> r.compile_seconds, records; init=0.0),
            steps=records, samples), psi
end

"""Request a strict Krylov dimension that the exact-product guards must refuse."""
function strict_refusal(problem, krylovdim::Int; max_exact_bond::Int=4096)
    evolver = DirectKrylovBootstrap(; krylovdim, max_exact_bond)
    outcome = try
        step!(evolver, copy(problem.seed), problem.hamiltonian, -SETTINGS.interval)
        (:accepted, nothing)
    catch error
        (_outcome(error), sprint(showerror, error))
    end
    return (; layout=problem.layout, n=problem.n, krylovdim, max_exact_bond,
            status=outcome[1], message=outcome[2])
end

# --------------------------------------------------------- flagged memory case

"""Long-range Hamiltonian with `group` consecutive spins fused on every leaf."""
function _grouped_operator(depth::Int, group::Int)
    t = binary_topology(depth)
    leaves = [nodeid(t, i) for i in 1:nnodes(t) if isempty(t.children[i])]
    P = ℂ^(2^group)
    bare = (; X=ComplexF64[0 1; 1 0], Z=ComplexF64[1 0; 0 -1], I=ComplexF64[1 0; 0 1])
    # Spin 1 of a leaf is the fastest index, as in `_dense_hamiltonian`.
    embedded(name, spin) = foldl((A, a) -> kron(a == spin ? bare[name] : bare.I, A), 1:group;
                                 init=ones(ComplexF64, 1, 1))
    matrices = Dict((name, a) => embedded(name, a) for name in (:X, :Z), a in 1:group)
    operators = Dict(key => TensorMap(M, P ← P) for (key, M) in matrices)
    coupling(name, distance) = name === :X ? inv(distance) : inv(distance)^2
    terms = OpSum()
    if group > 1
        inside = sum(coupling(name, b - a) * matrices[(name, a)] * matrices[(name, b)]
                     for name in (:X, :Z) for a in 1:group for b in (a + 1):group)
        for leaf in leaves
            terms += Term(1.0, SiteOp(leaf, :inside, TensorMap(inside, P ← P)))
        end
    end
    for i in eachindex(leaves), j in (i + 1):length(leaves), a in 1:group, b in 1:group,
        name in (:X, :Z)
        terms += Term(coupling(name, (j - i) * group + b - a),
            SiteOp(leaves[i], Symbol(name, a), operators[(name, a)]),
            SiteOp(leaves[j], Symbol(name, b), operators[(name, b)]))
    end
    phys = Dict(leaf => P for leaf in leaves)
    return ttno_from_opsum(terms, t, phys; hermitian=true), phys
end

"""
    memory_probe(bond, path; repeats=3)

One auxiliary `u - s H u` on the 8-leaf tree without ancillas, by `path`
`:zip` (tree zip) or `:block_sum` (exact action, exact sum, truncation).

Bond 4 is the flagged case: the exact input of the GSE test, one spin per leaf.
Bonds 8 and 16 put four spins on each leaf, because two-level leaves cannot
hold those bonds. `nominal` sizes use the bond ranks `chi (1 + w)`; `installed`
sizes are what the code holds after its QR sweeps.
"""
function memory_probe(bond::Int, path::Symbol; repeats::Int=3)
    path in (:zip, :block_sum) || throw(ArgumentError("path must be zip or block_sum"))
    group = bond in (8, 16) ? 4 : 1
    ranks_before = nothing
    if group == 1
        t, sites = _sites(:tree, 8)
        phys = Dict(site => spin_ops().P for site in sites)
        H = ttno_from_opsum(_hamiltonian(sites), t, phys; hermitian=true)
    else
        H, phys = _grouped_operator(3, group)
        t = topology(H)
        ranks_before = _bonds(H)
        # Hilbert-Schmidt norm of the coupled spins, without ancillas.
        compress!(H; compression_atol=1e-14 * 5 * 2.0^(4 * group))
    end
    u = random_ttns(Xoshiro(43), ComplexF64, t, phys, ℂ^bond)
    shift, zip_rank, kept = 0.1, 2bond, (3bond) ÷ 2
    trunc = TruncationScheme(; maxdim=kept)
    cap = SETTINGS.zip_memory_cap_bytes
    exact_sum() = exact_linear_combination([u, apply(H, u; center=t.root)], [1.0, -shift])
    run() = path === :zip ?
        zip_compress(((1.0 + 0im, nothing, u),
                      (-shift + 0im, ZipOperator(H; memory_cap_bytes=cap), u));
            metrics=zip_exterior_metrics, zip_maxdim=zip_rank, trunc, memory_cap_bytes=cap) :
        truncated_linear_combination([u, apply(H, u; center=t.root)], [1.0, -shift]; trunc)

    state_ranks, operator_ranks = _bonds(u), _bonds(H)
    rank(id) = state_ranks[id] * (1 + operator_ranks[id])
    nodes = map(1:nnodes(t)) do n
        legs = Int[rank(nodeid(t, c)) for c in t.children[n]]
        isempty(legs) && push!(legs, dim(phys[nodeid(t, n)]))
        t.parent[n] == 0 || push!(legs, rank(nodeid(t, n)))
        prod(legs) * sizeof(ComplexF64)
    end
    setup = (; bond, path, spins_per_leaf=group, zip_maxdim=zip_rank, retained=kept,
        state_ranks, operator_ranks_before=ranks_before, operator_ranks,
        nominal_block_sum=(; largest_node_bytes=maximum(nodes), total_bytes=sum(nodes)))
    try
        run()                           # discarded warm-up
    catch error
        return (; setup..., status=_outcome(error), message=sprint(showerror, error))
    end
    runs = [(GC.gc(); @timed run()) for _ in 1:repeats]
    peak_rss_bytes = Int(Sys.maxrss())  # before the checks below add to it
    out, report = last(runs).value
    if path === :zip
        target_norm_sq = report.target_norm_sq
        details = _zip_summary([report])
    else
        target = exact_sum()
        target_norm_sq = norm(target)^2
        details = (; sweep_discarded_bound=report,
            installed_block_sum=(; bonds=_bonds(target), total_bytes=_payload(target),
                                 largest_node_bytes=maximum(_node_bytes, target.tensors)))
    end
    # Distance to u - s H u from contractions; resolves about 1e-8 of its norm.
    action = Graft.Contractions.build_env(EnvCache(t), u, H, out, t.root, 0)
    overlap = inner(out, u) - shift * action
    distance = target_norm_sq === nothing ? nothing :
        sqrt(max(0.0, target_norm_sq + norm(out)^2 - 2 * real(overlap)))
    return (; setup..., status=:completed, message=nothing,
        kernel_seconds=[r.time - r.compile_time for r in runs],
        allocated_bytes=[r.bytes for r in runs], peak_rss_bytes,
        distance_to_exact=distance, bonds=_bonds(out), stored_bytes=_payload(out), details...)
end

# ----------------------------------------------------------------------- JSON

json(x::Union{Bool,Integer}) = string(x)
json(x::Real) = isfinite(x) ? string(Float64(x)) : json(string(x))
json(::Nothing) = "null"
json(x::Symbol) = json(string(x))
json(x::AbstractString) = "\"" * escape_string(x, ('$',); keep=('$',)) * "\""
json(x::Union{AbstractVector,Tuple}) = "[" * join(json.(x), ",") * "]"
json(x::NamedTuple) = _json_object(pairs(x))
json(x::AbstractDict) = _json_object(sort!(collect(x); by=p -> string(first(p))))
_json_object(items) = "{" * join([json(string(k)) * ":" * json(v) for (k, v) in items], ",") * "}"

end # module
