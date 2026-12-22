# V has unit columns, but compression need not preserve orthogonality.
# All leading principal blocks are immutable once their column is accepted.
struct _AGKProjection{T<:Number}
    S::Matrix{T}
    L::Matrix{T}
    A::Matrix{T}
end

function _AGKProjection(::Type{T}, k::Int) where {T<:Number}
    S = zeros(T, k, k)
    S[1, 1] = one(T)
    return _AGKProjection(S, copy(S), zeros(T, k, k))
end

# s = V'v for a normalized trial v. A rejected proposal writes nothing.
function _agk_append!(p::_AGKProjection, s::AbstractVector, gram_rtol::Real)
    j = length(s)
    L = LinearAlgebra.LowerTriangular(view(p.L, 1:j, 1:j))
    h = L \ s
    pivot = 1 - sum(abs2, h)
    # 1 - h'h is a difference of unit-scale quantities at dependence.
    floor = 64 * j * eps(typeof(pivot))
    isfinite(pivot) && pivot >= -floor ||
        throw(DomainError(pivot, "invalid adaptive Krylov Gram pivot"))
    pivot <= floor && return zero(pivot)
    pivot > gram_rtol || return pivot
    p.S[1:j, j+1] .= s
    p.S[j+1, 1:j] .= conj.(s)
    p.S[j+1, j+1] = 1
    p.L[j+1, 1:j] .= conj.(h)
    p.L[j+1, j+1] = sqrt(pivot)
    return pivot
end

# Use the same incremental fill for the optional Hermitian action Gram.
function _agk_column!(element::F, A::AbstractMatrix, basis::AbstractVector,
                      hermitian::Bool) where {F}
    j = length(basis)
    for i in 1:j-1
        A[i, j] = element(basis[i], basis[j])
        A[j, i] = hermitian ? conj(A[i, j]) : element(basis[j], basis[i])
    end
    diagonal = element(basis[j], basis[j])
    A[j, j] = hermitian ? real(diagonal) : diagonal
    return hermitian ? j : 2j - 1
end

function _agk_reduced(p::_AGKProjection, j::Int)
    L = LinearAlgebra.LowerTriangular(view(p.L, 1:j, 1:j))
    A = view(p.A, 1:j, 1:j)
    return L, (L \ A) / L'
end

function _agk_projection_coefficients(p::_AGKProjection, j::Int)
    L = LinearAlgebra.LowerTriangular(view(p.L, 1:j, 1:j))
    return L' \ (L \ view(p.A, 1:j, j))
end

# Cancellation can happen inside Hv_j as well as between Hv_j and Va.
# Compare amplitudes, not the coarser difference of squared Gram norms.
function _agk_trial_resolution(a::AbstractVector, nodes::Int, action_scale::Real)
    return 32 * (nodes + length(a)) * eps(real(eltype(a))) *
           (action_scale + sum(abs, a))
end

# Delay normalization and all overlaps until the norm check passes.
function _agk_admit!(normalized_overlaps::F, p::_AGKProjection, trial_norm::Real,
                     resolution::Real, gram_rtol::Real, clipped::Bool) where {F}
    isfinite(trial_norm) && isfinite(resolution) ||
        throw(DomainError(trial_norm, "nonfinite adaptive Krylov trial"))
    pivot = nothing
    if trial_norm > resolution
        pivot = _agk_append!(p, normalized_overlaps(), gram_rtol)
        pivot > gram_rtol && return nothing, pivot
    end
    return (clipped ? :stagnation : :numerical_breakdown), pivot
end

# Keep exp(shift) outside the small exponential. The seed amplitude is common
# to every prefix and enters only when recovering the physical coordinates.
struct _AGKExponential{T<:Number,R<:Real}
    column::Vector{T}
    shift::R
end

function _agk_exp(T::AbstractMatrix, z::Number)
    M = z * T
    R = real(eltype(M))
    shift = zero(R)
    if maximum(abs, M) > log(floatmax(R)) / 2
        shift = maximum(real, LinearAlgebra.eigvals(M))
        M -= shift * LinearAlgebra.I
    end
    return _AGKExponential(exp(M)[:, 1], shift)
end

function _agk_coordinates(x::_AGKExponential, beta::Real)
    scale = iszero(x.shift) ? beta : exp(log(beta) + x.shift)
    q = scale * x.column
    all(isfinite, q) && !iszero(q) ||
        throw(DomainError(scale, "adaptive Krylov amplitude is not representable"))
    return q
end

function _agk_delta(x::_AGKExponential, previous::_AGKExponential)
    scale = max(x.shift, previous.shift)
    difference = exp(x.shift - scale) * x.column
    denominator = norm(difference)
    difference[1:end-1] .-= exp(previous.shift - scale) .* previous.column
    return norm(difference) / denominator
end

function _agk_status(j::Int, limit::Int, delta::Union{Nothing,Real},
                     step_rtol::Union{Nothing,Real})
    if delta !== nothing && step_rtol !== nothing && delta <= step_rtol
        return :stabilized
    end
    return j == limit ? :dimension_limit : nothing
end

# A cancellation-limited contraction does not establish zero loss.
function _agk_squared_difference(value::Real, scale::Real, terms::Int)
    floor = 64 * terms * eps(typeof(value)) * scale
    return isfinite(value) && value > floor ? value : nothing
end

function _agk_assembly_distance_sq(S::AbstractMatrix, c::AbstractVector,
                                    overlaps::AbstractVector, output_norm::Real)
    total = real(dot(c, S * c)) + abs2(output_norm)
    cross = 2 * real(dot(c, overlaps))
    return _agk_squared_difference(total - cross, total + abs(cross), length(c))
end

function _agk_defect_sq(C::AbstractMatrix, T::AbstractMatrix, q::AbstractVector,
                         c::AbstractVector, action_scale::Real, nodes::Int)
    # c = L' \ q. Even a diagonal C entry can have lost all its digits in
    # the double layer. Scale the subtraction before that cancellation.
    full = real(dot(c, C * c))
    reduced = sum(abs2, T * q)
    weights = abs.(c)
    scale = max(dot(weights, abs.(C) * weights), abs2(action_scale * sum(weights))) +
            sum(abs2, abs.(T) * abs.(q))
    return _agk_squared_difference(full - reduced, scale, nodes + length(q))
end
