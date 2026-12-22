"""
Diagnostics of one nonzero adaptive global Krylov step. `status` is
`:stabilized`, `:dimension_limit`, or `:numerical_breakdown`, not a bound on
the time error. `last_delta` is unavailable at dimension one.

`direction_zips` contains the accepted directions only. `breakdown_zip`
records an unclipped proposal with no numerically resolvable new direction,
not a claim of exact invariance.
`output_zip` describes the final assembly. `basis_bytes` and `operator_bytes`
are retained tensor payloads outside the zip workspace, not process RSS.

`assembly_distance_sq` measures only the final compression. `defect_sq` is
the optional pre-assembly Galerkin defect, not an accumulated error. A
cancellation-limited squared norm is `nothing`; `defect_unresolved` distinguishes
such a result from a disabled defect calculation.
"""
struct AdaptiveKrylovInfo
    status::Symbol
    dimension::Int
    gram_condition::Float64
    last_delta::Union{Nothing,Float64}
    sandwich_count::Int
    direction_zips::Vector{ZipReport}
    breakdown_zip::Union{Nothing,ZipReport}
    output_zip::ZipReport
    assembly_distance_sq::Union{Nothing,Float64}
    defect_sq::Union{Nothing,Float64}
    defect_unresolved::Bool
    basis_bytes::Int
    operator_bytes::Int
end

"""A clipped or truncated residual failed to add a resolvable direction."""
struct KrylovStagnation <: Exception
    dimension::Int
    trial_norm::Float64
    pivot::Union{Nothing,Float64}
    report::ZipReport
end

function Base.showerror(io::IO, error::KrylovStagnation)
    print(io, "adaptive Krylov compression stalled at dimension ", error.dimension,
          " (trial norm ", error.trial_norm, ", Gram pivot ", error.pivot, ")")
end

"""
    AdaptiveGlobalKrylov(; krylovdim, zip_maxdim, basis_trunc, output_trunc,
                           gram_rtol, step_rtol, memory_cap_bytes,
                           defect_memory_cap_bytes=nothing)

Propagate a TTNS by `exp(dz * H)` in a growing global trial space. Each
direction compresses the full projected residual once, using `basis_trunc`;
only the final state uses `output_trunc`. Both retained caps must fit
`zip_maxdim`. The seed is never truncated to the basis cap.

`krylovdim` is a work limit. `gram_rtol` thresholds the squared independent
component of a unit proposal. `step_rtol` thresholds the relative change of
successive Galerkin solutions at the same increment; use `nothing` to disable
early stabilization. A zero or failed step leaves the state untouched and
clears `last_info`. A nonzero step preserves the propagated amplitude and records
an [`AdaptiveKrylovInfo`](@ref) on success.

The trial norm check uses the prepared operator's RMS singular value as a
cancellation guard, not an error bound. It can underestimate the action
scale on a small subspace and admit roundoff directions. A tiny trial after
range clipping raises [`KrylovStagnation`](@ref), even when the squared
Gram diagnostics cannot resolve the lost weight.

`memory_cap_bytes` is the workspace cap for operator preparation and each
zip. Supplying a separate `defect_memory_cap_bytes` enables reference-only
direct double layers, budgeting their action Gram and contraction workspace.
No basis or contraction cache survives a call. For a GK opening followed
by GSE, pass this actual output to `step!(gse, psi, H, dz_next)` with the
next interval only.
"""
Base.@kwdef mutable struct AdaptiveGlobalKrylov <: Evolver
    krylovdim::Int
    zip_maxdim::Int
    basis_trunc::TruncationScheme
    output_trunc::TruncationScheme
    gram_rtol::Float64
    step_rtol::Union{Nothing,Float64}
    memory_cap_bytes::Int
    defect_memory_cap_bytes::Union{Nothing,Int} = nothing
    last_info::Union{Nothing,AdaptiveKrylovInfo} = nothing
end

function _agk_check(ev::AdaptiveGlobalKrylov, psi::TTNS, H::TTNO, times)
    topology(psi) == topology(H) && psi.hasphys == H.hasphys &&
        spacetype(psi) == spacetype(H) ||
        throw(ArgumentError("AdaptiveGlobalKrylov: incompatible state and operator"))
    T = eltype(psi)
    promote_type(T, eltype(H)) == T && (T <: Complex || all(isreal, times)) ||
        throw(ArgumentError("convert the adaptive Krylov state explicitly before propagation"))
    all(isfinite, times) || throw(ArgumentError("Krylov increments must be finite"))
    ev.krylovdim >= 1 || throw(ArgumentError("krylovdim must be positive"))
    1 <= ev.basis_trunc.maxdim <= ev.zip_maxdim &&
        1 <= ev.output_trunc.maxdim <= ev.zip_maxdim ||
        throw(ArgumentError("both retained ranks must lie in 1:zip_maxdim"))
    0 <= ev.gram_rtol < 1 || throw(ArgumentError("gram_rtol must lie in [0, 1)"))
    ev.step_rtol === nothing || ev.step_rtol >= 0 ||
        throw(ArgumentError("step_rtol must be nonnegative or nothing"))
end

# The prepared operator has its Hilbert-Schmidt norm at the root. Use the
# RMS singular value as a scale, not a bound: spectator identities should
# not inflate the roundoff floor exponentially with the number of sites.
function _agk_action_scale(op::ZipOperator, seed::TTNS)
    scale = norm(op.operator[topology(seed).root])
    for n in 1:nnodes(seed)
        hasphys(seed, n) && (scale /= sqrt(dim(physspace(seed, n))))
    end
    return scale
end

function _agk_extend!(ev, p, basis, op, action_scale)
    j = length(basis)
    a = _agk_projection_coefficients(p, j)
    sources = ((one(eltype(a)), op, basis[j]),
               ((-a[i], nothing, basis[i]) for i in 1:j)...)
    trial, report = zip_compress(sources; metrics=zip_exterior_metrics,
        zip_maxdim=ev.zip_maxdim, trunc=ev.basis_trunc,
        memory_cap_bytes=ev.memory_cap_bytes)
    resolution = _agk_trial_resolution(a, nnodes(trial), action_scale)
    magnitude = norm(trial)
    # Squared Gram diagnostics can miss a lost direction whose amplitude
    # is still resolvable. They cannot certify breakdown after clipping.
    clipped = report.sweep_discarded_bound > resolution ||
              any(cut -> cut.range_clipped, report.cuts)
    status, pivot = _agk_admit!(p, magnitude, resolution, ev.gram_rtol, clipped) do
        r = center(trial)
        update_tensor!(trial, r, trial[r] / magnitude)
        [inner(v, trial) for v in basis]
    end
    status === :stagnation &&
        throw(KrylovStagnation(j, magnitude, pivot, report))
    status === nothing && push!(basis, trial)
    return status, report
end

function _agk_action_gram(basis, op::ZipOperator, cap::Int)
    k = length(basis)
    T = eltype(first(basis))
    t = topology(first(basis))
    bytes = BigInt(k)^2 * sizeof(T)
    bytes <= cap || throw(ZipMemoryError(
        nodeid(t, t.root), :action_gram, bytes, cap))
    C = zeros(T, k, k)
    budget = cap - Int(bytes)
    for j in 1:k
        _agk_column!(C, view(basis, 1:j), true) do left, right
            Contractions.action_overlap(left, op, right; memory_cap_bytes=budget)
        end
    end
    return C
end

function _agk_assemble(ev, p, basis, beta, x, delta, status, directions,
                       breakdown, sandwiches, operator_bytes, C, action_scale)
    k = length(x.column)
    S = view(p.S, 1:k, 1:k)
    L = LinearAlgebra.LowerTriangular(view(p.L, 1:k, 1:k))
    q = _agk_coordinates(x, beta)
    c = L' \ q
    sources = ntuple(i -> (c[i], nothing, basis[i]), k)
    out, report = zip_compress(sources; metrics=zip_exterior_metrics,
        zip_maxdim=ev.zip_maxdim, trunc=ev.output_trunc,
        memory_cap_bytes=ev.memory_cap_bytes, gram=S)
    overlaps = [inner(basis[i], out) for i in 1:k]
    distance = _agk_assembly_distance_sq(S, c, overlaps, norm(out))
    defect = if C !== nothing
        _, T = _agk_reduced(p, k)
        _agk_defect_sq(view(C, 1:k, 1:k), T, q, c, action_scale, nnodes(out))
    end
    basis_bytes = sum(sizeof(eltype(v)) * dim(space(A))
                      for v in view(basis, 1:k) for A in v.tensors)
    info = AdaptiveKrylovInfo(status, k, LinearAlgebra.cond(S), delta,
        sandwiches[k], directions[1:k-1],
        status === :numerical_breakdown ? breakdown : nothing, report,
        distance, defect, C !== nothing && defect === nothing,
        basis_bytes, operator_bytes)
    return out, info
end

# Times are cumulative from psi. Each stops on its own prefix of this build;
# no subsequent step! can observe, recycle or extend the local basis.
function _agk_evaluate(ev::AdaptiveGlobalKrylov, psi::TTNS, H::TTNO,
                       times::AbstractVector{<:Number})
    _agk_check(ev, psi, H, times)
    active = findall(!iszero, times)
    isempty(active) && return [(copy(psi), nothing) for _ in times]
    beta = norm(psi)
    isfinite(beta) && beta > 0 ||
        throw(ArgumentError("adaptive Krylov requires a finite nonzero seed norm"))
    root = topology(psi).root
    seed = move_center!(copy(psi), root)
    update_tensor!(seed, root, seed[root] / beta)
    basis = [seed]
    # Use one operator gauge for the sandwich, zip and double layer.
    op = ZipOperator(H; memory_cap_bytes=ev.memory_cap_bytes)
    action_scale = _agk_action_scale(op, seed)
    T = eltype(psi)
    p = _AGKProjection(T, ev.krylovdim)
    values = Vector{_AGKExponential{T,real(T)}}(undef, length(times))
    deltas = Vector{Union{Nothing,Float64}}(nothing, length(times))
    statuses = Vector{Union{Nothing,Symbol}}(nothing, length(times))
    directions = ZipReport[]
    breakdown = nothing
    sandwiches = Int[]
    count = 0
    while !isempty(active)
        j = length(basis)
        count += _agk_column!(p.A, basis, ishermitian(H)) do left, right
            build_env(EnvCache(topology(right)), right, op.operator, left, root, 0)
        end
        push!(sandwiches, count)
        _, reduced = _agk_reduced(p, j)
        for i in active
            x = _agk_exp(reduced, convert(T, times[i]))
            j > 1 && (deltas[i] = _agk_delta(x, values[i]))
            values[i] = x
            statuses[i] = _agk_status(j, ev.krylovdim, deltas[i], ev.step_rtol)
        end
        filter!(i -> statuses[i] === nothing, active)
        isempty(active) && break
        status, report = _agk_extend!(ev, p, basis, op, action_scale)
        if status === :numerical_breakdown
            breakdown = report
            statuses[active] .= status
            break
        end
        push!(directions, report)
    end
    C = ev.defect_memory_cap_bytes === nothing ? nothing :
        _agk_action_gram(basis, op, ev.defect_memory_cap_bytes)
    return map(eachindex(times)) do i
        iszero(times[i]) && return copy(psi), nothing
        _agk_assemble(ev, p, basis, beta, values[i], deltas[i], statuses[i],
                      directions, breakdown, sandwiches,
                      op.storage_bytes, C, action_scale)
    end
end

function step!(ev::AdaptiveGlobalKrylov, psi::TTNS, H::TTNO, dz::Number)
    ev.last_info = nothing
    iszero(dz) && return psi
    result, info = only(_agk_evaluate(ev, psi, H, [dz]))
    _replace_state!(psi, result)
    ev.last_info = info
    return psi
end
