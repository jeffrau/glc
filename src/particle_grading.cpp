#include "particle_grading.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace glc {
namespace {
// Dimensionless tests on H0 with a scalar shift removed, independent of the
// energy origin. Always check the actual rotated H0 after finding an axis.
constexpr Real tolerance = 1e-12L;

void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::invalid_argument(why);
}

Matrix diagonalize(const Matrix &op) {
    Eigen::SelfAdjointEigenSolver<Matrix> es(op);
    require(es.info() == Eigen::Success, "local eigensolver failed");
    return es.eigenvectors();
}

Vec3 conserved_direction(const Matrix &h, const std::array<Matrix, 3> &spin) {
    std::array<Matrix, 3> comm;
    Tensor gram;
    for (int i = 0; i < 3; ++i) {
        comm[i] = h * spin[i] - spin[i] * h;
        for (int j = 0; j <= i; ++j)
            gram(i, j) = gram(j, i) = (comm[i].conjugate().cwiseProduct(comm[j])).sum().real();
    }
    Eigen::SelfAdjointEigenSolver<Tensor> es(gram);
    require(es.info() == Eigen::Success && es.eigenvalues()[1] > tolerance * es.eigenvalues()[2],
            "no unique local spin axis, specify particle_grading explicitly");
    Vec3 axis = es.eigenvectors().col(0);
    // The eigenvalue of a nearly singular Gram matrix loses precision.
    // Test the unsquared residual directly.
    require((axis[0] * comm[0] + axis[1] * comm[1] + axis[2] * comm[2]).norm() <= tolerance,
            "no conserved spin projection of the full onsite Hamiltonian, "
            "specify particle_grading explicitly");
    return axis;
}

ParticleFrame resolve(const Model &model, int site, const Matrix &number, const Reference &ref) {
    const auto &atom = model.atoms[site];
    const int d = atom.twice_spin + 1;
    const Matrix h = ref.high_field_onsite(model, site);
    Matrix centered = h;
    centered.diagonal().array() -= h(0, 0).real();
    const Real scale = centered.norm();
    require(std::isfinite(scale) && scale > 0, "degenerate local ground state");
    centered /= scale;
    require((centered - centered.adjoint()).norm() <= tolerance,
            "onsite Hamiltonian must be Hermitian on the excitation scale");
    Eigen::SelfAdjointEigenSolver<Matrix> spectrum(centered);
    require(spectrum.info() == Eigen::Success, "onsite eigensolver failed");
    require(spectrum.eigenvalues()[1] - spectrum.eigenvalues()[0] > tolerance,
            "degenerate or unresolved local ground state");
    ParticleFrame frame;
    frame.explicit_number = number.rows() != 0 || number.cols() != 0;
    if (frame.explicit_number) {
        require(number.rows() == d && number.cols() == d && number.allFinite(),
                "particle_grading needs a finite (2S+1) square number operator");
        require((number - number.adjoint()).norm() <= tolerance,
                "particle_grading number operator must be Hermitian");
        Eigen::SelfAdjointEigenSolver<Matrix> es(number);
        require(es.info() == Eigen::Success, "particle_grading eigensolver failed");
        for (int n = 0; n < d; ++n)
            require(std::abs(es.eigenvalues()[n] - n) <= tolerance,
                    "particle_grading needs each integer 0 through 2S exactly once");
        frame.basis = es.eigenvectors();
    } else {
        const auto spin = spin_matrices(atom.twice_spin);
        frame.axis = conserved_direction(centered, spin);
        Matrix projection = Matrix::Zero(d, d);
        for (int i = 0; i < 3; ++i)
            projection += frame.axis[i] * spin[i];
        const auto vacuum = spectrum.eigenvectors().col(0);
        Real m = vacuum.dot(projection * vacuum).real();
        require(std::abs(std::abs(m) - atom.twice_spin / Real(2)) <= tolerance,
                "axial onsite vacuum is not fully polarized, specify particle_grading "
                "explicitly or use the local_product multiplet solver");
        if (m < 0) {
            frame.axis *= -1;
            projection *= -1;
        }
        // Preserve the existing Zeeman eigenvector phases when possible.
        // In particular no energy sorting is used to infer particle number.
        frame.basis = diagonalize(h);
        Matrix residual = projection * frame.basis;
        for (int n = 0; n < d; ++n)
            residual.col(n) -= (atom.twice_spin / Real(2) - n) * frame.basis.col(n);
        if (residual.norm() > tolerance)
            frame.basis = diagonalize(-projection);
    }
    Matrix levels = frame.basis.adjoint() * centered * frame.basis;
    const auto diagonal = levels.diagonal().real().eval();
    levels.diagonal().setZero();
    frame.relative_residual = levels.norm();
    require(frame.relative_residual <= tolerance,
            "particle_grading mixes distinct onsite energies, [H0,N] must vanish");
    frame.vacuum_energy = h(0, 0).real() + scale * diagonal[0];
    for (int n = 0; n < d; ++n) {
        require(!n || diagonal[n] - diagonal[0] > tolerance,
                "particle_grading grade zero must be the unique onsite ground state");
        frame.gaps.push_back(scale * (diagonal[n] - diagonal[0]));
    }
    if (d >= 3) {
        const Real u = frame.gaps[2] - 2 * frame.gaps[1];
        // A purely Zeeman ladder must keep its exact zero interaction.
        if (std::abs(u) > 128 * std::numeric_limits<Real>::epsilon() * scale)
            frame.double_interaction = u;
    }
    return frame;
}
} // namespace

std::vector<ParticleFrame> resolve_particle_grading(const Model &m,
                                                    const ParticleNumbers &numbers,
                                                    const Reference &ref) {
    m.validate();
    require(numbers.empty() || numbers.size() == m.atoms.size(),
            "particle_grading requires one entry per basis site");
    std::vector<ParticleFrame> frames;
    for (int i = 0; i < int(m.atoms.size()); ++i) {
        try {
            frames.push_back(resolve(m, i, numbers.empty() ? Matrix{} : numbers[i], ref));
        } catch (const std::invalid_argument &e) {
            throw std::invalid_argument("two_particle site " + std::to_string(i) + ": " + e.what());
        }
    }
    return frames;
}
} // namespace glc
