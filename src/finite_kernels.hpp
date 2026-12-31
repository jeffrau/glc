#pragma once
#include "glc/expansions.hpp"
#include "product_layout.hpp"
#include <functional>
namespace glc {
namespace pair_detail { struct Target; }
bool bounded_vacuum_supported(const Model &, const Reference &);
// The backing model must outlive the returned Prepared object.
Prepared bounded_spin_sites(const Model &, const Reference &, std::size_t order, bool excitations,
                            Model &indexing);
struct RetainedState {
    Site site;
    int level = 1, state = 0, flavor = 0;
};
std::vector<RetainedState> retained_states(const Basis &, const ExcitationSpace & = {});

// Intermediate-normalized Bloch series. Only the requested bare rows of the
// full waveoperator are retained after the metric has been formed.
// The sum table must cover every gap that can be skipped in either recursion.
inline constexpr Real representation_window = 1e-11L;
struct SectorFrame {
    Real peak_forbidden_rhs = 0;
    std::vector<Matrix> overlap, effective, metric_delta;
    // Omega^dagger times the normalized source columns, before the PCAT rotation.
    std::vector<Matrix> transitions;
};
SectorFrame finite_sector_frame(const std::vector<Real> &, const Sparse &,
                                const std::vector<int> &retained, const std::vector<int> &projected,
                                std::size_t order, const std::vector<Matrix> &sources = {},
                                const std::vector<int> &distance = {},
                                const std::vector<int> &domain = {},
                                const std::vector<int> &source_index = {},
                                std::vector<Vector> *vacuum_on_domain = nullptr,
                                bool protected_shells = false, std::size_t *skipped = nullptr);
std::vector<Matrix> hermitian_sector(const std::vector<Matrix> &effective,
                                     const std::vector<Matrix> &metric_delta,
                                     std::vector<Matrix> *inverse_root = nullptr);
void subtract_lift(Matrix &, const Matrix &, const std::vector<std::pair<int, int>> &);
struct FinitePair {
    std::vector<std::pair<int, int>> pairs; // Indices into Basis::sites in lexicographic order.
    std::vector<Matrix> hopping, interaction;
    std::vector<Matrix> single_block, conversion; // experimental joint frame
    std::vector<Matrix> single_transitions, pair_transitions, vacuum_transitions;
    Series vacuum;
    Real perturbation_norm = 0;
    Real peak_forbidden_rhs = 0;
    // Only a maximal coupled spin cluster can publish a cached linked weight.
    // Its matrix tables then have just one element, the requested power.
    enum class Stage { finite, capture_last, linked_last };
    Stage stage = Stage::finite;
};
FinitePair finite_pair(const Basis &, const std::vector<Real> &, const Sparse &, std::size_t,
                       std::vector<Sparse> probes = {}, std::size_t *skipped = nullptr);
// Retain only the active grades allowed by the fixed exterior occupation.
FinitePair conditioned_pair(const Basis &, const std::vector<Real> &, const Sparse &,
                            std::size_t order, int frozen_grade);
struct FiniteResponse {
    std::vector<Matrix> hopping, transitions;
};
// transitions[n](retained state, probe) = <T1|Q_probe|ground>_n.
FiniteResponse finite_response(const Basis &, const std::vector<Real> &, const Sparse &,
                               const Series &, std::size_t, const std::vector<Sparse> &,
                               const ExcitationSpace & = {});
std::vector<Vector> finite_vacuum_state(const std::vector<Real> &, const Sparse &, std::size_t,
                                        bool require_ground = true);
// Already projected onto order-relevant, nonresonant vacuum paths.
Series projected_ground_energy(const std::vector<Real> &, const Sparse &, std::size_t, std::size_t);
Series projected_ground_energy(const std::vector<Real> &, const Eigen::SparseMatrix<Real> &,
                               std::size_t, std::size_t);
std::pair<Series, Series> finite_ground(const std::vector<Real> &, const Sparse &, const Sparse &,
                                        std::size_t, bool, bool sector_blocks = true,
                                        std::size_t support_bytes = Limits::default_workspace_bytes,
                                        bool compact = false);
HoppingMethod hopping_method(const Prepared &, const Limits &);
std::vector<Matrix> finite_hopping(const Basis &, const std::vector<Real> &, const Sparse &,
                                   const Series &, std::size_t, const Limits &, HoppingMethod);
struct site_steps {
    // Only linked entries whose incident vertices are proven unreachable.
    unsigned exclude = 0;
    bool exact_adjoint = false;
    std::size_t packed = 0, omitted = 0, metric_saved = 0;
    std::size_t tiled = 0, gathered = 0, scratch_bytes = 0;
    bool indexed = false, reused = false;
    std::vector<int> components;
};
std::vector<Matrix> finite_hopping_restricted(const product_layout &, const std::vector<product_id> &,
                                              const std::vector<Real> &, const Sparse &,
                                              const Series &, std::size_t, const Limits &,
                                              HoppingMethod, site_steps * = nullptr);
struct PairInteraction;
// A joint solve contributes both the Hamiltonian and every translated probe.
// Extra supports introduced by bond probes only contribute to the response.
struct PairPass {
    const std::vector<Cluster> &clusters;
    std::function<void(const Cluster &, const std::vector<Site> &, FinitePair &)> reduce;
};
struct LocalPairProbe {
    std::vector<Site> sites;
    const Matrix *op;
};
// Exact connected components of the interaction in the retained tuple
// basis. Column indices address the *original* retained-sector order.
struct InvariantPart {
    std::vector<int> rows;
    std::array<std::vector<int>, 3> columns;
};
// A distance array is a support bound, never a proof of separation.
enum class Separation { exhaustive, spin, interval, sums, charges, representations };
struct PairBasis {
    std::size_t *skipped = nullptr; // opt in to exact endpoint support propagation
    Separation separation = Separation::exhaustive;
    // A full-domain representation proof is independent of distance cuts.
    bool protected_shells = false;
    bool certified() const {
        if ((separation == Separation::representations) != (protected_shells && !distance.empty()))
            throw std::logic_error("inconsistent representation separation certificate");
        if (distance.empty() != (separation == Separation::exhaustive))
            throw std::logic_error("inconsistent sector separation certificate");
        return protected_shells || separation != Separation::exhaustive;
    }
    std::array<std::vector<int>, 3> states;
    std::vector<std::pair<int, int>> pairs;
    std::vector<int> distance; // empty for an exhaustive solve
    // A vacuum-to-sector probe can require different rows on the two sides.
    std::vector<int> vacuum_distance;
    std::vector<InvariantPart> parts;
    // Full product index -> packed row of Q|vacuum>. -1 means exactly zero.
    std::vector<int> source_index;
    int source_count = 0;
    // With certified distances rows are sorted by radius and source
    // histories store just the contributing prefix at each power.
    std::vector<int> source_height;
};
// A provider computes the same intermediate-normalized sectors with
// a different wave storage. Finite-pair projection, lifting and subtraction
// remain shared. The vacuum transitions are normalized on both sides.
struct SectorProvider {
    int probes = 0;
    Real perturbation_norm = 0;
    virtual SectorFrame solve(int sector, const std::vector<int> &retained,
                              const std::vector<int> &projected,
                              const std::vector<int> &domain) = 0;
    virtual ~SectorProvider() = default;
};
using VisitEdges = std::function<void(int, const std::function<void(int)> &)>;
FinitePair conditioned_pair(const PairBasis &, const std::vector<Real> &, const Sparse &,
                            std::size_t order, int frozen_grade);
void partition_sectors(PairBasis &, int dimension, const VisitEdges &);
void partition_sectors(PairBasis &, const Sparse &);
FinitePair finite_pair(const PairBasis &, const std::vector<Real> &, const Sparse &, std::size_t,
                       std::vector<Sparse>, SectorProvider *provider = nullptr);
FinitePair pair_cluster_kernel(const Prepared &, const Cluster &, const std::vector<Site> &,
                               std::size_t, const std::vector<LocalPairProbe> &, const Limits &,
                               PairInteraction &, bool response_only,
                               const pair_detail::Target * = nullptr);
void rooted_probe_response(const Prepared &, const std::vector<Prepared> &,
                           const std::vector<std::string> &, std::size_t, const Limits &,
                           GroundResult &, const ExcitationSpace & = {}, bool hopping = false,
                           PairInteraction *pairs = nullptr, const PairPass *joint = nullptr,
                           bool final_probe_is_static = false,
                           const pair_detail::Target * = nullptr);
struct SiteMeasurements;
GroundResult induced_site_graphs(const Prepared &, const Prepared &, std::size_t, const Limits &,
                                 bool, bool, Progress, SiteMeasurements * = nullptr,
                                 const std::vector<Prepared> &probes = {}, bool automatic = false);
} // namespace glc
