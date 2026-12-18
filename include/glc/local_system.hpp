#pragma once
#include "glc/expansions.hpp"
#include <memory>
#include <optional>
#include <span>

namespace glc {
// The basis of a block is a product with the first constituent varying fastest.
struct BlockReference {
    Vec3 field = Vec3::Zero();
    Real mu_b = 1;
    std::vector<Bond> bonds;
    std::vector<Bond> weak_bonds{};
};
struct LocalSystem {
    Vec3 position = Vec3::Zero();
    Matrix h0, v;
    std::map<std::string, Matrix> operators;
    std::map<std::string, Vec3> offsets;
    std::vector<Atom> spins;
    std::optional<int> physical_spins;
    // Recheck the construction against h0 before using any rotation symmetry.
    std::optional<BlockReference> reference;
    int dimension() const {
        return int(h0.rows());
    }
    static std::string spin_name(int index, int axis);
};
struct Block {
    std::vector<Atom> spins;
    std::vector<Bond> internal_bonds, weak_bonds;
    LocalSystem compile(const Vec3 &field = Vec3::Zero(), Real mu_b = 1,
                        std::size_t max_dimension = 4096) const;
};
struct LocalProduct {
    int a, b;
    Cell delta;
    std::string left, right;
    Complex coefficient;
    std::string id;
};
struct OperatorModel {
    int dimension = 1;
    Tensor lattice = Tensor::Identity();
    std::vector<LocalSystem> sites;
    std::vector<LocalProduct> products;
    void exchange(int a, int left_spin, int b, int right_spin, Cell delta, const Tensor &,
                  std::string id = {});
    static OperatorModel from_spins(const Model &);
};
// Each generator acts simultaneously at every translated block. The local
// entries refer to the original physical basis, before H0 diagonalization.
namespace local_detail {
struct RepresentationPlan;
}
struct InternalAction {
    enum class Kind { identity, constituents, permutation, charges, unitary };
    Kind kind = Kind::identity;
    std::vector<int> values;
    Matrix unitary{};
};
struct InternalGenerator {
    std::string name;
    int modulus = 0; // 0 for additive charges, inferred for permutations
    std::vector<InternalAction> local;
};
struct InternalSymmetry {
    enum class Mode { off, automatic, supplied, intertwiner, su2, characters };
    Mode mode = Mode::off;
    std::vector<InternalGenerator> generators;
};
struct InternalSector {
    std::string name;
    int modulus = 0;
    std::vector<std::vector<int>> charges; // per block in the reported energy basis
    std::vector<InternalAction> local{};   // actions in the original basis
};
struct LocalInvolution {
    std::string name;
    std::vector<int> permutation; // In the original product basis.
    std::vector<int> signs;       // In energy order.
};
struct LocalFrame {
    Vector energies;
    Matrix rotation;
    std::vector<int> retained;
    // Integer labels for the original equal-spin dimer formula.
    std::vector<int> total_spin, magnetic_number;
    // Doubled angular momenta keep half-integers exact internally. Each row
    // of coupled_spins labels one level, -1 denotes an unconserved prefix.
    std::vector<std::vector<int>> coupled_spins;
    std::vector<int> twice_m, parity;
    Vec3 quantization_axis = Vec3::UnitZ();
    std::vector<LocalInvolution> involutions;
};
struct Factor {
    Complex c;
    Matrix left, right;
};
// The one-site case has an empty right matrix. Terms on a single support
// share one cluster instance, even if several physical links contribute.
struct FactoredOperator {
    std::vector<Site> sites;
    std::vector<Factor> factors;
    std::vector<std::string> links;
    // Selection on the SUM of the factors. Probes carry no Hamiltonian filters.
    struct Filter {
        int modulus;
        std::vector<int> left, right;
        bool allows(int row, int col) const;
    };
    std::vector<Filter> filters{};
    Real leakage_bound = 0;
    int left_dimension() const;
    std::vector<std::pair<int, Complex>> column(int input) const;
    Matrix dense(std::size_t max_bytes) const;
    void validate() const;
};
struct CompiledModel {
    OperatorModel model;
    std::vector<LocalFrame> frames;
    std::vector<FactoredOperator> terms;
    std::optional<int> physical_spins;
    bool thermal = false; // h0 is included in terms, in the physical frame
    std::vector<InternalSector> internal_sectors;
    std::shared_ptr<const local_detail::RepresentationPlan> representations;
    std::map<std::string, std::size_t> rejected_internal;
    Model geometry() const;
    Matrix rotate(int site, const Matrix &op) const;
};
// An empty outer selection retains all levels in the lowest excited multiplet.
// For a thermal trace keep the physical frame and include h0 among the terms.
CompiledModel compile_local(OperatorModel, const ExcitationSpace &selection = {},
                            bool thermal = false, bool selection_rules = true,
                            const InternalSymmetry &internal = {}, int sectors = 2,
                            std::size_t verification_bytes = Limits::default_workspace_bytes);
} // namespace glc
