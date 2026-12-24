#pragma once
#include "glc/expansions.hpp"
#include "glc/particle_grading.hpp"
#include <optional>

namespace glc {
// An unordered pair of flavor indices, anchored at the lexicographically first site.
// The second site is in cell 'relative' with respect to this anchor.
// Equal sites denote the normalized grade-two state of a spin >= 1.
struct PairType {
    int a = 0, b = 0;
    Cell relative{};
    auto operator<=>(const PairType &) const = default;
};

inline bool valid_pair_type(const Model &m, PairType t) {
    if (t.a < 0 || t.b < 0 || t.a >= int(m.atoms.size()) || t.b >= int(m.atoms.size()))
        return false;
    Site a{{}, t.a}, b{t.relative, t.b};
    return a < b || (a == b && m.atoms[t.a].twice_spin >= 2);
}

struct PairKey {
    PairType row, column;
    Cell displacement{}; // column anchor minus row anchor
    auto operator<=>(const PairKey &) const = default;
};

struct PairTransitionKey {
    PairType row;
    int component = 0;
    Cell displacement{}; // probe cell minus pair anchor
    auto operator<=>(const PairTransitionKey &) const = default;
};

struct PairBatchStats {
    int workers = 0, hamiltonian_workers = 0, response_workers = 0;
    std::size_t cluster_limit = 0, batches = 0, solves = 0, largest_batch = 0;
    std::size_t workspace_limit = 0, largest_job_bytes = 0, peak_batch_bytes = 0;
};

// Extra series for the experimental joint frame. The ordinary hopping
// remains the independently continued single used to lift separated pairs.
struct ConversionKey {
    PairType row;
    int single;
    Cell displacement{}; // single cell minus pair anchor
    auto operator<=>(const ConversionKey &) const = default;
};
struct CoupledKernels {
    std::map<HoppingKey, std::vector<Complex>> single;
    std::map<ConversionKey, std::vector<Complex>> conversion;
};

struct PairInteraction {
    struct Reduction {
        bool enabled = false;
        std::size_t screened_graphs = 0, zero_graphs = 0, excluded_rows = 0;
        std::size_t representatives = 0, expanded_rows = 0;
        std::size_t wave_solves = 0, skipped_columns = 0;
        bool linear = false;
    } reduction;
    std::map<PairKey, std::vector<Complex>> coefficients;
    std::size_t order = 0, clusters = 0, largest_states = 0, largest_pair_block = 0;
    Real forbidden_weight_residual = 0;
    bool double_occupancy = false;
    bool flavored_hard_core = false; // Several local levels can share one exclusion constraint.
    std::size_t compact_solves = 0, full_solves = 0, largest_pair_history = 0;
    std::size_t pruned_probe_solves = 0, factorized_probe_solves = 0, largest_probe_candidates = 0;
    std::size_t probe_batch_splits = 0;
    // Actual finite solves, excluding cache hits and analytically closed clusters.
    std::size_t one_frozen_solves = 0, two_frozen_solves = 0;
    std::size_t one_frozen_hits = 0, two_frozen_hits = 0, closed_boundaries = 0;
    std::size_t frozen_cache_bytes = 0, frozen_cache_entries = 0, largest_frozen_states = 0;
    // Disjoint certificates across both active and conditioned Ising solves.
    std::size_t ising_conserving = 0, ising_parity = 0, ising_energy = 0, compact_frozen = 0;
    std::size_t largest_source_entries = 0, largest_unpacked_source_entries = 0;
    // Same probe and component ordering as GroundResult::transitions.
    std::vector<std::map<PairTransitionKey, std::vector<Complex>>> transitions;
    PairBatchStats batching;
    std::optional<CoupledKernels> coupled;
};

struct PairResult {
    GroundResult ground; // includes vacuum-subtracted one-particle hopping
    PairInteraction pairs;
    std::vector<ParticleFrame> grading; // High-field spin pairs only.
};

// Numerical series on complete particle sectors. Independent
// finite solves run in parallel before ordered projection and subtraction.
PairResult two_particle(const Model &, const Observable &, std::size_t order, Limits = {},
                        Progress = {}, const std::vector<Observable> &probes = {});

// Explicit spin axes specify the Ising diagonal and the frozen exterior.
// HighField only: numbers overrides axial grading site by site. See
// particle_grading_warning before choosing a number operator.
PairResult two_particle(const Model &, const Observable &, const Reference &, std::size_t order,
                        Limits = {}, Progress = {}, const std::vector<Observable> &probes = {},
                        const ParticleNumbers &numbers = {});

// Formal per-spin integrated intensity, without a relative box.
// If all real-space probe amplitudes vanish below power d, their
// tensor is determined through N+d from amplitudes through N.
std::vector<Matrix> pair_weight_series(const Model &, const PairResult &, Vec3 q,
                                       bool extend_known_order = false);

struct PairSpectrumOptions {
    // Maximum Chebyshev distance in cells. The smaller open box is chosen
    // automatically, subject to the interaction and probe support.
    int cutoff = 0;
    int order = -1; // -1 uses the full saved series
    int mesh = 32;  // even, per periodic direction
    std::size_t max_dimension = 2048;
    std::vector<Real> frequencies{};
    Real eta = 0; // Lorentzian half width, required with a frequency grid
};

struct PairLevel {
    Real energy = 0, edge_distance = 0;
    Real residual = 0, leakage = 0, boundary_probability = 0;
    std::optional<Real> cutoff_shift;
    std::string location, status;
    std::size_t box_index = 0;
};

struct PairResponse {
    struct Group {
        std::size_t first, multiplicity; // contiguous indices in box_energies
        Real energy;
        Matrix tensor;
    };
    std::vector<Group> groups;
    Matrix total_tensor; // square of evaluated amplitudes
    std::vector<Matrix> total_tensor_series, structure_factor;
    Real sum_rule_residual = 0;
};

struct PairSpectrum {
    using Interval = std::array<Real, 2>;
    // Estimated continuum union and its conservative mesh enclosure.
    std::vector<Interval> continuum, enclosure;
    std::vector<PairLevel> candidates;
    std::vector<Real> box_energies;
    int order = 0, cutoff = 0, comparison_cutoff = 0, mesh = 0;
    Real mesh_change = 0;
    std::optional<PairResponse> response;
};

// Evaluate the truncated Hamiltonian in an open relative box.
// q is the total momentum in fractional reciprocal coordinates.
PairSpectrum pair_spectrum(const Model &, const PairResult &, Vec3 q, Real lambda,
                           PairSpectrumOptions options);

struct PairSeriesOptions {
    // Automatic start at -1. A positive radius is a lower bound unless fixed.
    int cutoff = -1, order = -1, mesh = 32;
    std::size_t max_dimension = 2048;
    Real tolerance = 1e-7L; // relative plus absolute, coefficient by coefficient
    int relative_parity = -1; // -1 full, 0 even or 1 odd along relative_axis
    int relative_axis = 0;
    int flavor_exchange = 0; // 0 full, +1 symmetric or -1 antisymmetric
    bool fixed_cutoff = false; // use exactly cutoff for a controlled comparison
};

struct PairPole {
    int multiplicity = 1, splitting_order = 0, vector_order = 0, amplitude_order = -1;
    std::string status; // bound, antibound or in_gap for small positive lambda
    std::vector<Real> energy;
    std::vector<Matrix> tensor; // per spin, through the last determined order
    Real isolation = 0, cutoff_error = 0, leakage = 0;
};

struct PairShell {
    Real bare_energy = 0;
    std::vector<PairSpectrum::Interval> continuum, enclosure; // leading splitting
    struct Rejection {
        Real splitting;
        std::string reason;
    };
    std::vector<Rejection> rejected;
    std::vector<PairPole> poles;
};

struct PairSeries {
    int order = 0, splitting_order = 0, cutoff = 0, comparison_cutoff = 0, mesh = 0;
    Real tolerance = 0;
    std::vector<PairShell> shells;
    std::vector<int> cutoff_history; // outer radii actually solved
    bool cutoff_limited = false;     // another radius was needed but did not fit
};

// Formal Taylor coefficients of isolated poles and multiplets, in increasing powers
// of lambda. No finite-coupling diagonalization or fit is involved.
PairSeries pair_bound_series(const Model &, const PairResult &, Vec3 q, PairSeriesOptions = {});
} // namespace glc
