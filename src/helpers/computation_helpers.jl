# Computation helper functions for EntropyInvariant package

"""
    compute_invariant_measure(data::Vector{<:Real}) -> Real

Compute the invariant measure r_X for a 1D dataset.

This is the core innovation of the invariant entropy method, solving Edwin Thompson
Jaynes' limiting density of discrete points problem. The invariant measure makes the
entropy estimate invariant under scaling and translation transformations.

# Algorithm
1. Set aside every duplicated value (to handle sparse data)
2. Sort the values that occur once
3. Compute nearest-neighbor distances using `nn1()`
4. Take median of nearest-neighbor distances
5. Multiply by number of points to get scale-invariant measure

Formula: r_X = median(nearest_neighbor_distances) × num_points

The factor `num_points` is what makes r_X converge as the sample grows: the median
nearest-neighbor distance itself shrinks like 1/num_points, so on its own it would
add log(num_points) to every entropy estimate.

# Duplicated values
A value that occurs more than once has a nearest-neighbor distance of 0, which says
nothing about the spacing of the data. In sparse data this is mostly the value 0, but
the same holds for any repeated value (a saturation level, a fill value), so all of
them are set aside and `num_points` counts the values that occur once. Which points
are set aside depends only on repetition, never on where a value sits, so
r(a*x + b) = |a| * r(x) for any data.

Setting duplicates aside only makes sense when they are concentrated, as in sparse
data. When they are spread over many values, as in data rounded to a resolution close
to its spacing, the values that occur once no longer represent the data, so this
throws instead: after setting aside the most frequent value, the remaining
duplicates must not outnumber the values that occur once.

Only exact repeats count. Values that are very close but not identical, such as
readings at an instrument's noise floor (1e-12 instead of 0), are ordinary distinct
values: when they make up most of the data, the median lands inside that tight
cluster and the scale collapses to its spacing. Snap such readings to one exact value
(for example, everything below the detection limit to 0) before calling.

# Arguments
- `data::Vector{<:Real}`: 1D data vector

# Returns
- `Real`: The invariant measure r_X, or `NaN` when fewer than two values occur once
  -- there is no spacing to measure, so there is no scale. Every estimator returns
  `NaN` for a quantity that involves such a dimension.

# Example
```julia
x = rand(1000)
r_x = compute_invariant_measure(x)
# r_x represents the characteristic scale of the data distribution
```
"""
function compute_invariant_measure(data::Vector{<:Real})::Real
    sorted_data = sort(data)
    n = length(sorted_data)

    # Runs of equal values in sorted order (== rather than isequal, so -0.0 and
    # 0.0 count as the same value, just as their distance of 0 does).
    single_values = eltype(sorted_data)[]
    num_duplicated = 0
    largest_group = 0
    run_start = 1
    for i in 2:(n + 1)
        if i > n || sorted_data[i] != sorted_data[run_start]
            run_length = i - run_start
            if run_length == 1
                push!(single_values, sorted_data[run_start])
            else
                num_duplicated += run_length
                largest_group = max(largest_group, run_length)
            end
            run_start = i
        end
    end

    if num_duplicated - largest_group > length(single_values)
        throw(ArgumentError(
            "Invariant measure is degenerate: $(num_duplicated) of $n values " *
            "are exact duplicates, and even setting aside the most frequent " *
            "value ($largest_group copies), the remaining duplicates outnumber " *
            "the $(length(single_values)) values that occur once. Cannot " *
            "normalize this dimension -- consider deduplicating, adding " *
            "jitter, or excluding it from the analysis."
        ))
    end
    if length(single_values) < 2
        return NaN
    end
    nn_distances = nn1(single_values)
    median_distance = median(nn_distances)
    num_points = length(single_values)
    return median_distance * num_points
end

"""
    normalize_by_invariant_measure(mat::Matrix{<:Real}) -> Matrix{Float64}

Normalize each dimension of a matrix by its invariant measure.

This transformation ensures that the entropy estimate is invariant under
change of variables (scaling and translation). Each row (dimension) is
independently normalized by its own characteristic scale.

Eliminates 4 instances of complex inline invariant measure computation.

# Arguments
- `mat::Matrix{<:Real}`: Data matrix in canonical format (rows=dimensions, cols=points)

# Returns
- `Matrix{Float64}`: Normalized matrix where mat[i,:] /= r_X[i] for each dimension i

# Example
```julia
mat = rand(3, 1000)  # 3 dimensions, 1000 points
normalized = normalize_by_invariant_measure(mat)
# Each dimension now has unit invariant measure
```
"""
function normalize_by_invariant_measure(mat::Matrix{<:Real})::Matrix{Float64}
    normalized = Matrix{Float64}(copy(mat))
    num_dims = size(mat, 1)

    for i in 1:num_dims
        measure = compute_invariant_measure(mat[i, :])
        normalized[i, :] ./= measure
    end

    return normalized
end

"""
    compute_knn_distances(mat::Matrix{<:Real}, k::Int) -> KNNResult

Compute k-nearest neighbor distances for all points in a dataset.

Uses KDTree for efficient nearest neighbor search. Eliminates 8 instances
of duplicate KDTree creation and distance extraction throughout the codebase.

# Arguments
- `mat::Matrix{<:Real}`: Data matrix in canonical format (columns as points)
- `k::Int`: Number of nearest neighbors (excluding the point itself)

# Returns
- `KNNResult`: Struct containing indices, distances, and k-th distances

# Algorithm
1. Build KDTree for efficient spatial search
2. Query k+1 neighbors for each point (including the point itself)
3. Extract distance to k-th neighbor (index k+1, since 1st is the point itself)

# Example
```julia
mat = rand(3, 1000)  # 3 dimensions, 1000 points
knn = compute_knn_distances(mat, 3)
# knn.kth_distances[i] is distance from point i to its 3rd nearest neighbor
```
"""
function compute_knn_distances(mat::Matrix{<:Real}, k::Int)::KNNResult
    kdtree = KDTree(mat)
    indices, distances = sorted_knn(kdtree, mat, k + 1)
    kth_distances = [dists[k + 1] for dists in distances]
    return KNNResult(indices, distances, kth_distances)
end

"""
    sorted_knn(tree, points, k) -> (indices, distances)

`k` nearest neighbors of each column of `points`, sorted by distance with the
closest first, as plain `Vector{Vector{Int}}` and `Vector{Vector{Float64}}`.

Works with both NearestNeighbors 0.4 and 1.x. 0.4 returns each point's
neighbors unsorted unless asked through a positional `sortres` argument, which
1.x removed because it always sorts. So `knn` is called without it and the
result sorted here: needed on 0.4, a no-op on 1.x. Copying also turns the
views 1.x returns into plain vectors.
"""
function sorted_knn(tree, points, k::Int)
    indices, distances = knn(tree, points, k)
    perms = [sortperm(dists) for dists in distances]
    sorted_indices = [Vector{Int}(idxs[p]) for (idxs, p) in zip(indices, perms)]
    sorted_distances = [Vector{Float64}(dists[p]) for (dists, p) in zip(distances, perms)]
    return sorted_indices, sorted_distances
end

"""
    extract_nonzero_log_distances(distances::Vector{Float64}, noise::Int) -> Vector{Float64}

Extract logarithms of non-zero distances, optionally adding noise for degenerate cases.

Filters out zero distances (which would cause log(0) = -∞) and optionally adds
1 to handle degenerate cases where distances are very small.

# Arguments
- `distances::Vector{Float64}`: Vector of distances
- `noise::Int`: 0 for normal mode, 1 for degenerate mode (adds 1 before log)

# Returns
- `Vector{Float64}`: Log of non-zero distances (with optional +1)

# Example
```julia
dists = [0.1, 0.0, 0.5, 0.2]
log_dists = extract_nonzero_log_distances(dists, 0)
# Returns: [log(0.1), log(0.5), log(0.2)] (skips 0.0)

log_dists_deg = extract_nonzero_log_distances(dists, 1)
# Returns: [log(1.1), log(1.5), log(1.2)] (adds 1, skips 0.0)
```
"""
function extract_nonzero_log_distances(distances::Vector{Float64}, noise::Int)::Vector{Float64}
    return [log(d + noise) for d in distances if d != 0]
end

"""
Unit ball volumes for dimensions 1-3, used in k-NN entropy estimation.

- V₁ = 2.0 (line segment: [-1, 1])
- V₂ = π ≈ 3.14159 (circle with radius 1)
- V₃ = 4π/3 ≈ 4.18879 (sphere with radius 1)

For dimensions > 3, the volume can be computed using:
V_d = π^(d/2) / Γ(d/2 + 1)

These constants eliminate magic numbers throughout the codebase.
"""
const UNIT_BALL_VOLUMES = [2.0, π, 4π/3]

"""
Precomputed logarithms of unit ball volumes for computational efficiency.
"""
const LOG_UNIT_BALL_VOLUMES = log.(UNIT_BALL_VOLUMES)

"""
    compute_knn_entropy_nats(log_distances::Vector{Float64}, dimension::Int, k::Int, num_points::Int) -> Float64

Compute k-NN entropy estimate in nats (natural logarithm base).

Implements the Kraskov-Stögbauer-Grassberger (2004) k-NN entropy estimator:

    H = d⋅mean(log(ρₖ)) + log(V_d) + ψ(n) - ψ(k)

where:
- d: dimension of the space
- ρₖ: distance to k-th nearest neighbor for each point
- V_d: volume of d-dimensional unit ball
- ψ: digamma function
- n: number of points
- k: number of neighbors

# Arguments
- `log_distances::Vector{Float64}`: Logarithms of k-th nearest neighbor distances.
  Points whose k-th neighbor distance is exactly 0 (e.g. duplicates) are
  dropped from this average -- but that is a separate numerical workaround
  for the log(0) singularity, and must not shrink `num_points` below.
- `dimension::Int`: Dimensionality of the space (1, 2, or 3)
- `k::Int`: Number of neighbors used
- `num_points::Int`: Total number of points the k-NN search was run over.
  This is the N in ψ(N): it reflects the sample size behind the density
  estimate and is independent of how many individual points had a
  degenerate (zero) k-th-neighbor distance and were excluded from
  `log_distances` above.

# Returns
- `Float64`: Entropy estimate in nats (base e)

# Reference
Kraskov, A., Stögbauer, H., & Grassberger, P. (2004).
Estimating mutual information. Physical Review E, 69(6), 066138.

# Example
```julia
log_dists = [log(0.1), log(0.2), log(0.15), ...]  # n distances
H = compute_knn_entropy_nats(log_dists, 2, 3, length(log_dists))  # 2D space, k=3
```
"""
function compute_knn_entropy_nats(
    log_distances::Vector{Float64},
    dimension::Int,
    k::Int,
    num_points::Int
)::Float64
    if dimension < 1 || dimension > 3
        throw(ArgumentError("Unit ball volume only available for dimensions 1-3, got $dimension"))
    end

    mean_log_dist = mean(log_distances)
    log_volume = LOG_UNIT_BALL_VOLUMES[dimension]

    entropy = (dimension * mean_log_dist +
               log_volume +
               digamma(num_points) -
               digamma(k))

    return entropy
end

"""
    convert_to_base(entropy_nats::Float64, base::Real) -> Float64

Convert entropy from nats (base e) to specified logarithmic base.

Conversion formula: H_base = H_nats × log_e(base)

# Arguments
- `entropy_nats::Float64`: Entropy in nats (natural logarithm)
- `base::Real`: Target logarithmic base (e.g., 2 for bits, 10 for dits, e for nats)

# Returns
- `Float64`: Entropy in specified base

# Example
```julia
H_nats = 2.5
H_bits = convert_to_base(H_nats, 2)  # Convert to bits
H_dits = convert_to_base(H_nats, 10)  # Convert to decimal digits
```
"""
function convert_to_base(entropy_nats::Float64, base::Real)::Float64
    return entropy_nats * log(base, e)
end
