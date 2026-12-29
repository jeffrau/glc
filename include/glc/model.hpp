#pragma once
#include "glc/series.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <array>
#include <compare>
#include <complex>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#ifdef GLC_QUAD
// The generic Eigen trait returns zero for types it does not recognize.
template <> struct Eigen::NumTraits<std::float128_t> : Eigen::GenericNumTraits<std::float128_t> {
    static constexpr std::float128_t dummy_precision() { return 1e-30f128; }
};
#endif
namespace glc {
using Complex = std::complex<Real>;
using Matrix = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic>;
using Vector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;
using Sparse = Eigen::SparseMatrix<Complex>;
using Vec3 = Eigen::Matrix<Real, 3, 1>;
using Tensor = Eigen::Matrix<Real, 3, 3>;
using Cell = std::array<int, 3>;
Cell operator+(Cell, Cell);
Cell operator-(Cell, Cell);
struct Site {
    Cell cell{};
    int basis = 0;
    auto operator<=>(const Site &) const = default;
};
struct Atom {
    int twice_spin = 1;
    Vec3 position = Vec3::Zero();
    Tensor g = Tensor::Identity();
    Matrix onsite;
    // Keep a physical site override separate from arbitrary onsite matrices.
    // A Zeeman term changes the local spin level by at most one in any frame.
    std::optional<Vec3> field{};
    Vec3 spin_field(const Vec3 &uniform, Real mu_b) const {
        return mu_b * g.transpose() * (field ? *field : uniform);
    }
};
struct Bond {
    int a = 0, b = 0;
    Cell displacement{};
    Tensor exchange = Tensor::Zero();
};
struct Model {
    std::string name = "model";
    int dimension = 1;
    Tensor lattice = Tensor::Identity(); // Rows are primitive vectors; positions are fractional.
    Vec3 field = Vec3::Zero();
    Real mu_b = 1;
    std::vector<Atom> atoms;
    std::vector<Bond> bonds; // One orientation per physical bond.
    void validate() const;
    // Structural validation before a certified reduction to reachable levels.
    void validate_site_input() const;
};
struct Observable {
    std::string name = "none";
    std::vector<Matrix> onsite;
    std::vector<Matrix> bonds;
    bool enabled = false;
    void validate(const Model &) const;
};
std::array<Matrix, 3> spin_matrices(int twice_spin);
std::array<Matrix, 3> spin_matrices(int twice_spin, int max_level);
Matrix onsite_hamiltonian(const Model &, int);
Matrix exchange_matrix(const std::array<Matrix, 3> &, const std::array<Matrix, 3> &,
                       const Tensor &);
Observable spin_observable(const Model &, Vec3 direction, const std::vector<Real> &weights = {},
                           bool magnetic_moment = false);
Observable bond_observable(const Model &, const std::vector<int> &ids, const Tensor &);
struct Term {
    int model_bond = -1; // -1 is onsite.
    std::vector<Site> sites;
    Matrix h, q;
};
struct Reference {
    enum class Kind { HighField, Ising } kind = Kind::HighField;
    std::vector<Vec3> axes; // Ising reference: maximally polarized along each axis.
    // Optional high-field H0 = -sum_i fields[i].S_i. Effective spin fields
    // have energy units. All physical onsite terms then enter V along with -H0.
    std::vector<Vec3> fields{};
    // Ising only. One energy per basis site, along its reference axis.
    // The empty vector leaves the physical diagonal splitting unchanged.
    std::vector<Real> auxiliary_field{};
    bool has_auxiliary_field() const;
    Matrix split_ising_onsite(Matrix &h, std::size_t site, int twice_spin) const;
    Matrix high_field_onsite(const Model &, int site) const;
};
struct Prepared {
    const Model *model = nullptr;
    std::vector<Term> terms;
    std::vector<Matrix> onsite, bond_h, q_onsite, q_bonds;
    std::vector<std::array<Matrix, 3>> spins;
    std::vector<bool> diagonal_links;
    // Columns of the physical frame used to prepare the spin matrices.
    std::vector<Matrix> frames;
    // Physical frames and spin labels before reducing the product indices.
    std::vector<Tensor> bounded_frames;
    std::vector<int> physical_twice_spin;
    // Physical H0 projections for the omitted levels of a bilinear Ising vacuum.
    // Never extrapolate the first few entries of a truncated diagonal.
    std::vector<Real> longitudinal_fields, longitudinal_exchange;
    Real background_energy = 0, background_observable = 0;
    bool ising = false, has_observable = false;
    // Upper bound on 2S over the physical multiplets in a bounded reference.
    int full_ferromagnetic_twice_spin = 0;
};
Prepared prepare_high_temperature(const Model &, const Observable &);
Prepared prepare_zero_temperature(const Model &, const Observable &, const Reference &);
struct Limits;
struct Basis {
    std::vector<Site> sites;
    std::vector<int> dims, strides;
    int size = 1;
    bool binary = true;
    std::size_t support_bytes = std::numeric_limits<std::size_t>::max();
    Basis(const Model &, std::vector<Site>, std::optional<std::size_t> max_states);
    Basis(const Model &, std::vector<Site>, const Limits &);
    int index(Site) const;
    int digit(int state, int site) const {
        return binary ? int((state & strides[site]) != 0) : (state / strides[site]) % dims[site];
    }
};
void add_embedded(Matrix &, const Basis &, const std::vector<Site> &, const Matrix &);
void add_embedded(std::vector<Eigen::Triplet<Complex>> &, const Basis &, const std::vector<Site> &,
                  const Matrix &);
Matrix embed(const Basis &, const std::vector<Site> &, const Matrix &);
Matrix support_observable(const Prepared &, const Basis &);
Sparse sparse_support_observable(const Prepared &, const Basis &);
std::vector<Real> reference_energies(const Prepared &, const Basis &,
                                     const Site *frozen_excitation = nullptr,
                                     bool binary_fast = true);
Real checked_real(Complex, const std::string &context);
} // namespace glc
