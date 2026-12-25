#pragma once
#include "glc/clusters.hpp"
#include <optional>
namespace glc {
using IntegerRotation = std::array<Cell, 3>;
struct SymmetryLocalMap {
    std::vector<Tensor> spins;
    Matrix U;
};
struct SymmetryGenerator {
    std::string name;
    IntegerRotation rotation{};
    Vec3 translation = Vec3::Zero();
    bool antiunitary = false;
    std::vector<int> basis_map;
    std::vector<Cell> basis_shift;
    std::vector<std::vector<int>> constituent_map;
    std::vector<SymmetryLocalMap> local;
    std::optional<Tensor> spin;
};
struct SymmetryRequest {
    enum class Mode { Fixed, Axial, SignedPermutations, Explicit, SpinSpace };
    Mode mode = Mode::Fixed;
    bool antiunitary = false, covariant = true, require_reduction = false;
    bool inspect_only = false;
    std::vector<SymmetryGenerator> generators;
    std::size_t max_operations = 4096, max_bytes = std::size_t{256} << 20;
    std::function<void(const std::string &, const SymmetryInfo &)> report;
    std::function<void(const std::string &, std::size_t)> reuse;
    // Optional local-to-Cartesian spin frames, by block and constituent.
    // The identity frame is implicit when all spin axes are global.
    std::vector<std::vector<Tensor>> axial_frames;
};
struct SymmetryAction;
struct PermutationSymmetry {
    IntegerRotation rotation{}, inverse{};
    Vec3 translation = Vec3::Zero();
    std::vector<int> basis_map, term_map;
    std::vector<Cell> basis_shift, term_shift;
    std::shared_ptr<const SymmetryAction> action;
};
struct SymmetryInfo {
    bool available = false;
    std::size_t candidates = 0;
    std::vector<PermutationSymmetry> operations;
    std::map<std::string, std::size_t> rejected;
    std::size_t internal_actions = 0, hamiltonian_actions = 0, bytes = 0;
    std::map<std::string, std::string> details;
    std::size_t lattice_maps = 0;
    // The inferred spin action is determined on the span of these data.
    // -1 indicates a different discovery policy.
    int reference_rank = -1, vector_rank = -1, axis_count = 0;
    std::size_t spatial_candidates = 0, free_circles = 0, fixed_circles = 0;
    std::size_t added_components = 0, onsite_circles = 0;
    bool onsite_axis = false;
    double seconds = 0;
};
struct SymmetryStats {
    std::size_t candidates = 0, operations = 1, clusters_reused = 0;
};
struct SymmetryCanonical {
    Cluster cluster;
    std::size_t operation = 0;
    Cell shift{};
};
bool spglib_available();
// Geometry only. Atom type codes distinguish the supplied site labels.
std::vector<PermutationSymmetry> spatial_operations(const Model &, Real tolerance);
SymmetryInfo infer_permutation_symmetries(const Prepared &, Real geometry_tolerance = 1e-6L,
                                          Real tensor_tolerance = 1e-12L);
void restrict_to_local_probes(SymmetryInfo &, const std::vector<Prepared> &, Real tensor_tolerance);
SymmetryCanonical canonicalize_symmetry(const Prepared &, const Cluster &, const SymmetryInfo &);
Cluster transform_cluster(const PermutationSymmetry &, const Cluster &);
Site transform_site(const PermutationSymmetry &, Site);
Site inverse_transform_site(const PermutationSymmetry &, Site, Cell canonical_shift);
} // namespace glc
