"""
Zero-temperature SIAM fixture for checking how an enriched state is handed to a
basis-update integrator.

One particle-hole symmetric model is represented on two trees whose impurity
levels `d_up` and `d_dn` are joined directly: `:direct` gives each spin a
branched bath, `:ftps` gives each spin a bath chain. An independent
Jordan-Wigner exact diagonalization (ED) supplies the ground state and the
particle state `d_up^dagger |GS>`. The fixture depends on Graft and
GraftTestUtils only.
"""
module SIAMHandoff

using Graft
using Graft.Backend: FermionParity, U1Irrep, Vect, ⊠, ⊗, ←, blocks, dim, domain
using Graft.Parallel: SerialProposals
using GraftTestUtils: product_ttns
using LinearAlgebra: Symmetric, diag, dot, eigen, norm, normalize

export HandoffSettings, is_approved, HandoffFixture, HandoffRecord, LAYOUTS, bath_star,
    layout_model, star_reference, handoff_fixture, bug_evolver, gse_evolver, run_handoff,
    within_budget, occupation_errors, ed_coordinates, ed_evolve, ed_occupations, bond_dimensions

const LAYOUTS = (:direct, :ftps)
const UP_BATH = (:u1, :u2, :u3)
const DOWN_BATH = (:b1, :b2, :b3)
const UP_MODES = (:d_up, UP_BATH...)
const DOWN_MODES = (:d_dn, DOWN_BATH...)
const INTERACTION = 2.0

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

"""
    HandoffSettings(; kwargs...)

Every number of the handoff comparison in one place. The defaults were
pre-registered and approved by the user on 2026-12-23 and are fixed: do not
tune them to a result. [`is_approved`](@ref) holds only for the unmodified
defaults, and [`bug_evolver`](@ref) refuses any other settings.

The gate covers zero-time enrichment in both sweep directions followed by
`nsteps` BUG steps, for every integrator in `error_budgets` on both layouts.

`zip_maxdim` is the working rank of the tree zip that generates the auxiliaries.
"""
Base.@kwdef struct HandoffSettings
    symmetry::Symbol = :parity_x_particle_number
    # time grid
    dt::Float64 = 0.05
    nsteps::Int = 20
    # ground state and seed
    ground_trunc::TruncationScheme = TruncationScheme(maxdim=32, discarded_weight=1e-14)
    ground_nsweeps::Int = 30
    ground_solver_tol::Float64 = 1e-13
    ground_energy_atol::Float64 = 1e-11
    seed_trunc::TruncationScheme = TruncationScheme(maxdim=32, atol=1e-10)
    # GSE enrichment
    ancillary_shift::ComplexF64 = -0.05im
    ancillary_order::Int = 2
    ancillary_trunc::TruncationScheme = TruncationScheme(maxdim=64, discarded_weight=1e-14)
    zip_maxdim::Int = 64
    max_add::Int = 16
    enrichment_atol::Float64 = 1e-12
    enrichment_rtol::Float64 = 1e-10
    enrichment_reverse::Tuple{Vararg{Bool}} = (false, true)
    seed_preservation_atol::Float64 = 1e-12
    # propagation
    state_trunc::TruncationScheme = TruncationScheme(maxdim=32, discarded_weight=1e-14)
    bug_krylovdim::Int = 30
    bug_tol::Float64 = 1e-12
    bug_maxiter::Int = 100
    bug_memory_cap_bytes::Int = 1024^3
    tdvp_order::Int = 2
    tdvp_krylovdim::Int = 30
    tdvp_tol::Float64 = 1e-12
    # maximum absolute error over both occupations and all sampled times
    error_budgets::@NamedTuple{ParallelBUG1::Float64, ParallelBUG2V2::Float64,
                               AugmentedBUG2::Float64} =
        (ParallelBUG1=5e-3, ParallelBUG2V2=2.5e-4, AugmentedBUG2=2.5e-4)
end

const APPROVED_SETTINGS = HandoffSettings()

"Whether every value equals the approved pre-registration."
is_approved(settings::HandoffSettings) = settings === APPROVED_SETTINGS

# Workspace admission limit per operator preparation or zip; it never lowers a
# rank. Not part of the approved settings: chosen equal to the BUG cap, 1 GiB.
const ZIP_MEMORY_CAP_BYTES = 2^30

function gse_evolver(settings::HandoffSettings; reverse::Bool)
    is_approved(settings) || throw(ArgumentError("handoff settings are not the approved ones"))
    return TDVP1_GSE(; ancillary_order=settings.ancillary_order,
        ancillary_shift=settings.ancillary_shift, zip_maxdim=settings.zip_maxdim,
        memory_cap_bytes=ZIP_MEMORY_CAP_BYTES, ancillary_trunc=settings.ancillary_trunc,
        trunc=settings.state_trunc, max_add=settings.max_add,
        enrichment_atol=settings.enrichment_atol, enrichment_rtol=settings.enrichment_rtol,
        reverse, order=settings.tdvp_order, krylovdim=settings.tdvp_krylovdim,
        tol=settings.tdvp_tol, verbose=false)
end

"""
    bug_evolver(settings, order) -> BUG

Build one BUG variant from the approved settings; throws for any other settings.
"""
function bug_evolver(settings::HandoffSettings, order::AbstractBUGOrder)
    is_approved(settings) || throw(ArgumentError(
        "handoff settings differ from the approved pre-registration"))
    return BUG(; order, trunc=settings.state_trunc,
        memory_cap_bytes=settings.bug_memory_cap_bytes, execution=SerialProposals(),
        ode=BUGKrylov(; krylovdim=settings.bug_krylovdim, tol=settings.bug_tol,
                      maxiter=settings.bug_maxiter))
end

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

"Bath energies and couplings of the star form, for each spin."
bath_star() = ([cos(j * pi / 4) for j in 1:3], [sin(j * pi / 4) / sqrt(8) for j in 1:3])

"""
    layout_model(layout) -> (; topology, hops, levels)

Tree and one-body terms of a layout. Each bath is an orthogonal rotation of the
star form that leaves hopping only along tree edges.
"""
function layout_model(layout::Symbol)
    layout in LAYOUTS || throw(ArgumentError("unknown layout $layout; expected one of $LAYOUTS"))
    levels = Dict{Symbol,Float64}(:d_up => -INTERACTION / 2, :d_dn => -INTERACTION / 2)
    hops = Tuple{Symbol,Symbol,Float64}[]
    edges = [:d_up => :d_dn]
    for (impurity, (first_, second, third)) in ((:d_up, UP_BATH), (:d_dn, DOWN_BATH))
        push!(hops, (impurity, first_, 0.5))
        if layout === :direct
            levels[second], levels[third] = 0.5, -0.5
            append!(hops, [(first_, second, sqrt(1 / 8)), (first_, third, sqrt(1 / 8))])
        else
            append!(hops, [(first_, second, 0.5), (second, third, 0.5)])
        end
    end
    append!(edges, [a => b for (a, b, _) in hops])
    return (; topology=TreeTopology(:d_up, edges), hops, levels)
end

"Spinless-fermion operators graded by parity and total particle number."
function number_fermion_ops()
    Q = FermionParity ⊠ U1Irrep
    empty_ = FermionParity(0) ⊠ U1Irrep(0)
    filled = FermionParity(1) ⊠ U1Irrep(1)
    P = Vect[Q](empty_ => 1, filled => 1)
    Cd = zeros(ComplexF64, P ← P ⊗ Vect[Q](filled => 1))
    C = zeros(ComplexF64, P ← P ⊗ Vect[Q]((FermionParity(1) ⊠ U1Irrep(-1)) => 1))
    for op in (Cd, C), (_, block) in blocks(op)
        block[1, 1] = 1
    end
    N = zeros(ComplexF64, P ← P)
    for (sector, block) in blocks(N)
        block[1, 1] = sector == filled ? 1 : 0
    end
    return (; C, Cd, N, P, empty=empty_, filled)
end

function hamiltonian(model, ops)
    H = OpSum() + Term(INTERACTION, SiteOp(:d_up, :N, ops.N), SiteOp(:d_dn, :N, ops.N))
    for (site, level) in model.levels
        H += Term(level, SiteOp(site, :N, ops.N))
    end
    for (a, b, amplitude) in model.hops
        H += Term(amplitude, SiteOp(a, :Cd, ops.Cd), SiteOp(b, :C, ops.C))
        H += Term(amplitude, SiteOp(b, :Cd, ops.Cd), SiteOp(a, :C, ops.C))
    end
    physical = Dict(nodeid(model.topology, n) => ops.P for n in 1:nnodes(model.topology))
    return ttno_from_opsum(H, model.topology, physical; hermitian=true), physical
end

# ---------------------------------------------------------------------------
# Exact diagonalization, independent of the tensor-network code
# ---------------------------------------------------------------------------

"""
Jordan-Wigner matrices for `modes`. The first mode is the lowest bit of the
zero-based basis index, matching Graft's product-state order when `modes` lists
the tree nodes in storage order.
"""
function jordan_wigner(modes)
    lower, string_, identity_ = [0.0 1.0; 0.0 0.0], [1.0 0.0; 0.0 -1.0], [1.0 0.0; 0.0 1.0]
    return Dict(mode => reduce(kron, reverse(
        [j < k ? string_ : j == k ? lower : identity_ for j in eachindex(modes)]))
        for (k, mode) in enumerate(modes))
end

function exact_diagonalization(modes, hops, levels)
    c = jordan_wigner(modes)
    number(site) = c[site]' * c[site]
    H = INTERACTION * number(:d_up) * number(:d_dn)
    for (site, level) in levels
        H += level * number(site)
    end
    for (a, b, amplitude) in hops
        H += amplitude * (c[a]' * c[b] + c[b]' * c[a])
    end
    n_up, n_dn = diag(sum(number, UP_MODES)), diag(sum(number, DOWN_MODES))
    half_filled = findall(i -> n_up[i] ≈ 2 && n_dn[i] ≈ 2, eachindex(n_up))
    lowest = eigen(Symmetric(H[half_filled, half_filled]))
    ground = zeros(size(H, 1))
    ground[half_filled] = lowest.vectors[:, 1]
    spectrum = eigen(Symmetric(H))
    return (; energy=lowest.values[1], ground, seed=normalize(c[:d_up]' * ground),
            spectrum, number_up=diag(number(:d_up)), number_dn=diag(number(:d_dn)))
end

"ED of the original star form, used to check the two rotated layouts."
function star_reference()
    energies, couplings = bath_star()
    hops = Tuple{Symbol,Symbol,Float64}[]
    levels = Dict{Symbol,Float64}(:d_up => -INTERACTION / 2, :d_dn => -INTERACTION / 2)
    for (impurity, bath) in ((:d_up, UP_BATH), (:d_dn, DOWN_BATH)), j in 1:3
        push!(hops, (impurity, bath[j], couplings[j]))
        levels[bath[j]] = energies[j]
    end
    return exact_diagonalization((UP_MODES..., DOWN_MODES...), hops, levels)
end

"Exact propagation `exp(-i H t) v`."
ed_evolve(ed, v, t) =
    ed.spectrum.vectors * (cis.(-t .* ed.spectrum.values) .* (ed.spectrum.vectors' * v))

"Normalized impurity occupations `(n_up, n_dn)`."
function ed_occupations(ed, v)
    weight = abs2.(v)
    return (dot(ed.number_up, weight), dot(ed.number_dn, weight)) ./ sum(weight)
end

# ---------------------------------------------------------------------------
# Tree fixture
# ---------------------------------------------------------------------------

struct HandoffFixture{S,O,N,E,B}
    layout::Symbol
    settings::HandoffSettings
    ground::S
    ground_energy::Float64
    seed::S                 # compressed at the root; copy before each schedule
    hamiltonian::O
    number::N
    ed::E
    basis::B                # product states of the seed's charge => ED index
end

bond_dimensions(ψ) = [dim(virtualspace(ψ, n)) for n in 1:nnodes(topology(ψ))
                      if topology(ψ).parent[n] != 0]

"Product states with `particles` fermions, with their ED basis indices."
function product_basis(tree, physical, ops, particles)
    sites = [nodeid(tree, n) for n in 1:nnodes(tree)]
    return map(filter(bits -> count_ones(bits) == particles, 0:(2^length(sites) - 1))) do bits
        occupation = Dict(site => isodd(bits >> (k - 1)) ? ops.filled : ops.empty
                          for (k, site) in enumerate(sites))
        product_ttns(ComplexF64, tree, physical, occupation) => bits + 1
    end
end

"State vector in the ED basis; exact for states in the span of `basis`."
function ed_coordinates(basis, ψ)
    result = zeros(ComplexF64, 2^nnodes(topology(ψ)))
    for (state, index) in basis
        result[index] = inner(state, ψ; optimize=false)
    end
    return result
end

"""
    handoff_fixture(layout; settings=HandoffSettings()) -> HandoffFixture

Two-site DMRG ground state with `(N_up, N_dn) = (2, 2)`, and the particle state
`d_up^dagger |GS>` with zero-weight bond directions removed at the root.
"""
function handoff_fixture(layout::Symbol; settings::HandoffSettings=HandoffSettings())
    settings.symmetry === :parity_x_particle_number || throw(ArgumentError(
        "unsupported fixture symmetry $(settings.symmetry)"))
    model, ops = layout_model(layout), number_fermion_ops()
    H, physical = hamiltonian(model, ops)
    # Hopping conserves each spin's particle number, so this start fixes (2, 2).
    filled = (:d_up, :u2, :b1, :b2)
    ground = product_ttns(ComplexF64, model.topology, physical,
        Dict(site => site in filled ? ops.filled : ops.empty for site in keys(physical)))
    dmrg2!(ground, H; trunc=settings.ground_trunc, nsweeps=settings.ground_nsweeps,
           tol=settings.ground_solver_tol, verbose=false)
    energy = real(expect(ground, H)) / norm(ground)^2
    root = model.topology.root
    seed = move_center!(apply_local(ground, ops.Cd, :d_up), root)
    truncate_sweep!(seed, settings.seed_trunc)
    normalize!(seed)
    modes = [nodeid(model.topology, n) for n in 1:nnodes(model.topology)]
    ed = exact_diagonalization(modes, model.hops, model.levels)
    basis = product_basis(model.topology, physical, ops, 5)
    return HandoffFixture(layout, settings, ground, energy, seed, H, ops.N, ed, basis)
end

# ---------------------------------------------------------------------------
# Error record
# ---------------------------------------------------------------------------

"""
One schedule on one layout. `max_error` covers the samples actually taken, so
read it together with `completed_steps` and `failure`. Entry `k + 1` of the
occupation vectors is the sample at time `k * dt`.
"""
struct HandoffRecord
    layout::Symbol
    integrator::Symbol
    schedule::Symbol
    settings_approved::Bool
    completed_steps::Int
    requested_steps::Int
    max_error::Float64
    seed_change::Float64        # norm of the change made by `prepare!`
    occupations::Vector{NTuple{2,Float64}}
    exact::Vector{NTuple{2,Float64}}
    bonds::Vector{Vector{Int}}
    failure::Union{Nothing,NamedTuple{(:step, :error, :message),Tuple{Int,Symbol,String}}}
end

"Maximum absolute errors `(n_up, n_dn)` over the samples taken; `NaN` without samples."
function occupation_errors(occupations, exact)
    isempty(occupations) && return (NaN, NaN)
    return ntuple(s -> maximum(abs(a[s] - b[s]) for (a, b) in zip(occupations, exact)), 2)
end

"""
    run_handoff(advance!, fixture; integrator, schedule=:bare, prepare! = identity)
    run_handoff(evolver, fixture; integrator, kwargs...)

Copy the seed, call `prepare!(ψ)` at time zero, then call `advance!(ψ, step)`
for each step of the fixture's time grid, comparing both normalized impurity
occupations with ED at every sampled time. An evolver is advanced with
`step!(evolver, ψ, H, -im * dt)`. Failures end the run and are recorded; step
zero denotes `prepare!`.
"""
function run_handoff(advance!, fixture::HandoffFixture; integrator::Symbol,
                     schedule::Symbol=:bare, prepare! =identity)
    (; settings, ed) = fixture
    exact = [ed_occupations(ed, ed_evolve(ed, ed.seed, k * settings.dt))
             for k in 0:settings.nsteps]
    occupations, bonds = NTuple{2,Float64}[], Vector{Int}[]
    ψ = copy(fixture.seed)
    seed_change, failure, step = NaN, nothing, 0
    try
        prepare!(ψ)
        seed_change = norm(ed_coordinates(fixture.basis, ψ) -
                           ed_coordinates(fixture.basis, fixture.seed))
        for k in 0:settings.nsteps
            step = k
            k == 0 || advance!(ψ, k)
            sample = map(site -> real(expect(ψ, fixture.number, site)), (:d_up, :d_dn))
            all(isfinite, sample) || throw(DomainError(sample, "nonfinite occupation"))
            push!(occupations, sample)
            push!(bonds, bond_dimensions(ψ))
        end
    catch err
        err isa InterruptException && rethrow()
        failure = (; step, error=nameof(typeof(err)), message=sprint(showerror, err))
    end
    max_error = maximum(occupation_errors(occupations, exact))
    return HandoffRecord(fixture.layout, integrator, schedule, is_approved(settings),
        max(length(occupations) - 1, 0), settings.nsteps, max_error, seed_change,
        occupations, exact, bonds, failure)
end

run_handoff(evolver::Evolver, fixture::HandoffFixture; kwargs...) =
    run_handoff(fixture; kwargs...) do ψ, _
        step!(evolver, ψ, fixture.hamiltonian, -im * fixture.settings.dt)
    end

"Whether a run finished every step and stayed within an absolute error budget."
within_budget(record::HandoffRecord, budget::Real) =
    record.failure === nothing && record.completed_steps == record.requested_steps &&
    record.max_error <= budget

end # module
