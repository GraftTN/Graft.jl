"""
    zip_exterior_metrics(sources, children; memory_cap_bytes, gram=nothing)

Metric provider for `GraftNetworks.zip_compress`. Pass the function itself
as `metrics`; the zip supplies active, root-aligned source tuples, requested
cut child indices, remaining workspace budget and any state Gram restricted
to those active terms. The returned workspace belongs to that zip alone.

Contract sibling overlaps on the original, unprojected sources bottom-up,
then propagate the coefficient-weighted exterior Grams `W * W'` top-down
without forming `W`. Include source cross terms and the true action-action
double layer. Reuse available contractions for the target norm; never
request a double layer solely to measure the zip loss.
"""
function zip_exterior_metrics(
        sources::Tuple{Vararg{ZipSource}}, children::AbstractVector{Int};
        memory_cap_bytes::Int, gram::Union{Nothing,AbstractMatrix{<:Number}}=nothing)
    error("not implemented")
end
