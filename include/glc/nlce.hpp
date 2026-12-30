#pragma once
#include "glc/local_clusters.hpp"

namespace glc::experimental {
// Links contain absolute images inside a template. Two different placements
// of one periodic link are distinct until the entire template is translated.
using Link = std::array<Site, 2>;
using Unit = std::vector<Link>;
struct Scheme {
    enum class Kind { sites, bonds, cells, rectangles, units };
    Kind kind = Kind::sites;
    enum class Ordering { area, extent, arithmetic };
    Ordering ordering = Ordering::area;
    std::vector<Unit> units;
    bool remaining_bonds = false;
};
bool has_xdiag() noexcept;
bool has_nlce_mkl() noexcept;
bool has_nlce_cuda() noexcept;
bool nlce_cuda_available() noexcept;
enum class NLCEDenseSolver { automatic, eigen, mkl, cpu, cuda };
enum class NLCESolver { automatic, ed, xdiag };
// One conserved source, indexed into means. The field enters as H - shift * Q.
struct ChargeSweep {
    std::size_t source;
    std::vector<Real> shifts;
};
enum class time_summation { automatic, direct, recurrence, moments };
enum class kubo_summation { automatic, direct, regrouped };
struct NLCERequest {
    int order = 1;
    Scheme scheme;
    std::vector<Real> betas;
    bool ground_state = false;
    std::size_t points() const {
        return ground_state ? 1 : betas.size() * (charge_sweep ? charge_sweep->shifts.size() : 1);
    }
    // Includes declared links whose couplings are exactly zero.
    std::vector<Link> declared;
    std::vector<LocalProbe> means, correlations;
    ThermalPairs susceptibilities;
    Limits limits;
    bool spatial = true, graphs = true, automorphisms = true, pair_sectors = true;
    bool inspect = false;
    // The iterative option applies to ground-state energies, means and
    // equal-time correlations. Small sectors are still solved densely.
    NLCESolver solver = NLCESolver::automatic;
    int max_iterations = 500;
    std::size_t batch_columns = 0; // thermal measurement upper bound, zero for automatic
    bool weight_reuse = true; // false keeps the original placement-by-placement subtraction
    // One equilibrium beta. Each probe is the sum of its insertions at q=0.
    // Pairs index time_probes in the requested order, with the first adjointed.
    std::vector<LocalProbe> time_probes;
    std::vector<std::pair<std::size_t, std::size_t>> time_pairs;
    std::vector<Real> times;
    // Thermal ED only. Auto retains the component path on small jobs.
    std::optional<bool> sector_streaming;
    bool permutation_symmetry = true, plan_sectors = false;
    // Use binary64 for dense ED and projected Gibbs matrix products only.
    // Keep trace accumulation, embedding and linked subtraction in Real.
    bool double_precision = false;
    NLCEDenseSolver dense_solver = NLCEDenseSolver::automatic;
    // Serialized device workspace, separate from the host ED allowance.
    std::size_t max_device_workspace_bytes = std::size_t(8) << 30;
    std::size_t cuda_min_dimension = 0; // zero uses separate spectra and vector thresholds
    // Automatic sharing, or explicitly use the original per-image contractions.
    std::optional<bool> measurement_basis;
    std::optional<ChargeSweep> charge_sweep; // shift-major, beta varying fastest
    time_summation time_sum = time_summation::automatic;
    kubo_summation kubo_sum = kubo_summation::automatic;
    std::size_t uniform_count() const {
        return means.size() + time_probes.size();
    }
};
enum class Quantity {
    log_partition,
    energy,
    entropy,
    heat_capacity,
    mean,
    susceptibility,
    covariance,
    entanglement,
    time_correlation,
    log_negativity
};
struct Channel {
    Quantity quantity;
    int a = 0, b = 0;
    Cell delta{};
    auto operator<=>(const Channel &) const = default;
};
// Per cell. Time correlations use request.times, all other equilibrium rows
// use temperature order or a single column at zero temperature.
using Values = std::map<Channel, std::vector<Complex>>;
struct NLCEOrder {
    int order = 0;
    std::size_t translated = 0, representatives = 0, solves = 0, children = 0;
    std::size_t largest_sites = 0, largest_spins = 0, dimension = 0;
    std::size_t largest_sector = 0, sectors = 0, projected = 0, label_solves = 0;
    std::size_t label_responses = 0, batched_solves = 0, batch_columns = 0;
    std::size_t streamed_solves = 0, largest_streamed_component = 0;
    std::optional<Real> min_cluster_gap;
    std::size_t workspace = 0;
    std::size_t max_generators = 0, reused_components = 0, reused_states = 0;
    std::map<std::size_t, std::size_t> dense_blocks, iterative_blocks;
    std::size_t iterative_candidates = 0, iterative_solves = 0;
    std::size_t max_iterations = 0, dense_retries = 0, restarts = 0;
    Real max_relative_residual = 0;
    // Multiplicity before spatial reduction at this grade, by model-site count.
    std::map<std::size_t, std::size_t> sizes;
    Values increments;
    std::size_t weights = 0, subtractions = 0;
    std::size_t basis_solves = 0, basis_inputs = 0, basis_rank = 0;
    std::size_t sector_streams = 0, density_solves = 0, permutation_solves = 0, max_permutation_sites = 0;
    std::map<std::size_t, std::size_t> planned_blocks;
    // Subset of dense_blocks actually solved by oneMKL, with counts by routine.
    std::map<std::size_t, std::size_t> mkl_blocks;
    std::map<std::string, std::size_t> mkl_routines;
    std::map<std::size_t, std::size_t> cuda_blocks;
    std::map<std::string, std::size_t> cuda_routines, cuda_fallbacks;
    std::size_t cuda_workspace = 0;
    // Actual non-scalar traces, counted once per measurement signature and pair.
    std::size_t time_direct_sums = 0, time_recurrence_sums = 0, time_moment_sums = 0;
    std::size_t kubo_direct_sums = 0, kubo_regrouped_sums = 0;
    std::size_t kubo_direct_terms = 0, kubo_regrouped_terms = 0;
};
struct NLCEResult {
    std::optional<int> physical_spins;
    std::vector<NLCEOrder> orders;
    std::vector<std::size_t> unit_incidence;
    std::vector<Unit> units;
    std::size_t residual = 0, spatial_operations = 1, peak_workspace = 0;
    std::size_t factored_operators = 0, operator_cache_bytes = 0;
    std::string spatial_note;
    std::size_t antiunitary_operations = 0;
    double planning_seconds = 0, solve_seconds = 0, subtraction_seconds = 0;
};
NLCEResult nlce(const OperatorModel &, const NLCERequest &, Progress = {});
} // namespace glc::experimental

// Public NLCE interface. Keep the original C++ symbols and type identities
// so previously compiled callers and source using glc::experimental still work.
namespace glc {
using experimental::has_xdiag;
using experimental::has_nlce_mkl;
using experimental::has_nlce_cuda;
using experimental::nlce_cuda_available;
using experimental::NLCEDenseSolver;
using experimental::nlce;
using experimental::time_summation;
using experimental::kubo_summation;
using experimental::NLCEOrder;
using experimental::NLCERequest;
using experimental::NLCEResult;
using experimental::NLCESolver;
using NLCELink = experimental::Link;
using NLCEUnit = experimental::Unit;
using NLCEScheme = experimental::Scheme;
using NLCEQuantity = experimental::Quantity;
using NLCEChannel = experimental::Channel;
using NLCEValues = experimental::Values;
} // namespace glc
