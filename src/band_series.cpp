#include "formal_subspace.hpp"
#include <limits>
#include <numbers>
#include <stdexcept>
namespace glc {
namespace {
// Jet[n][r] is the ordinary coefficient of lambda^n t^r at momentum q+t u.
using Jet = std::vector<std::array<Matrix, 3>>;
Jet fourier(const Model &m, const GroundResult &r, Vec3 q, std::optional<Vec3> u) {
    if (r.hopping.empty() || !q.allFinite() || (u && !u->allFinite()))
        throw std::invalid_argument(
            "band series requires hopping and a finite momentum and direction");
    auto flavors = r.flavors.empty() ? excitation_flavors(m) : r.flavors;
    int d = flavors.size();
    Jet h(r.hopping.begin()->second.size());
    if (h.empty())
        throw std::invalid_argument("empty hopping series");
    for (auto &row : h)
        for (int b = 0; b <= (u ? 2 : 0); ++b)
            row[b] = Matrix::Zero(d, d);
    for (const auto &[k, c] : r.hopping) {
        if (c.size() != h.size())
            throw std::invalid_argument("inconsistent hopping order");
        // Hermiticity is a condition on each real-space partner, before
        // cancellations. In particular a slope can vanish identically
        // after summing very large terms of opposite sign.
        for (int x : k.displacement)
            if (x == std::numeric_limits<int>::min())
                throw std::invalid_argument("invalid hopping displacement");
        HoppingKey reverse{k.b, k.a, Cell{} - k.displacement};
        auto partner = r.hopping.find(reverse);
        if (partner != r.hopping.end() && reverse < k)
            continue;
        if (partner != r.hopping.end() && partner->second.size() != h.size())
            throw std::invalid_argument("inconsistent hopping order");
        Vec3 x =
            m.atoms.at(flavors.at(k.b).basis).position - m.atoms.at(flavors.at(k.a).basis).position;
        for (int i = 0; i < 3; ++i)
            x[i] += k.displacement[i];
        Real turns = std::remainder(q.dot(x), Real(1));
        Complex phase;
        if (turns == 0)
            phase = 1;
        else if (std::abs(turns) == Real(.5))
            phase = -1;
        else if (std::abs(turns) == Real(.25))
            phase = Complex(0, 4 * turns);
        else
            phase = std::polar(Real(1), 2 * std::numbers::pi_v<Real> * turns);
        Complex derivative(0, u ? 2 * std::numbers::pi_v<Real> * u->dot(x) : 0);
        for (std::size_t n = 0; n < h.size(); ++n) {
            Complex b = partner == r.hopping.end() ? Complex{} : std::conj(partner->second[n]);
            if (std::abs(c[n] - b) > 1e-9L * (1 + std::max(std::abs(c[n]), std::abs(b))))
                throw std::runtime_error("non-Hermitian real-space hopping partners");
            Complex a = (c[n] + b) * Real(.5) * phase;
            auto add = [&](int power, Complex z) {
                auto &matrix = h[n][power];
                if (k.a == k.b)
                    matrix(k.a, k.a) += (k == reverse ? Real(1) : Real(2)) * z.real();
                else {
                    matrix(k.a, k.b) += z;
                    matrix(k.b, k.a) += std::conj(z);
                }
            };
            add(0, a);
            if (u) {
                add(1, a * derivative);
                add(2, a * derivative * derivative / Real(2));
            }
        }
    }
    for (auto &row : h)
        for (auto &v : row)
            if (v.size()) {
                if (!v.allFinite() || (v - v.adjoint()).norm() > 1e-9L * (1 + v.norm()))
                    throw std::runtime_error("non-Hermitian hopping coefficient");
                v = ((v + v.adjoint()) * Real(.5)).eval();
            }
    return h;
}
bool scalar(const Matrix &h, Real tolerance) {
    Matrix residual = h;
    residual.diagonal().array() -= h.trace() / Real(h.rows());
    return residual.norm() <= tolerance * (1 + h.norm());
}
// Apply exp(-x S) H exp(x S) in descending monomial order. At every
// destination the previously added commutators are already complete.
void transform(Jet &h, int offset, int dn, int dr, int derivatives, const Matrix &S) {
    for (int n = int(h.size()) - 1 - dn; n >= offset; --n)
        for (int r = derivatives - dr; r >= 0; --r) {
            Matrix x = h[n][r];
            for (int k = 1; n + k * dn < int(h.size()) && r + k * dr <= derivatives; ++k) {
                x = ((x * S - S * x) / Real(k)).eval();
                h[n + k * dn][r + k * dr] += x;
            }
        }
}
// The eigenvectors transform on the right by the same unitary used on H.
// At a splitting of order s only powers through N-s are determined.
void transform_frame(formal::Frame &frame, int step, const Matrix &S) {
    if (step <= 0)
        throw std::logic_error("invalid frame rotation order");
    for (int n = int(frame.size()) - 1 - step; n >= 0; --n) {
        Matrix term = frame[n];
        for (int j = 1; n + j * step < int(frame.size()); ++j) {
            term = (term * S / Real(j)).eval();
            frame[n + j * step] += term;
        }
    }
}
void split(Jet h, int start, int last, bool derivatives, Real tol, std::vector<BandBranch> &out,
           formal::Frame frame = {}, std::vector<formal::Frame> *frames = nullptr) {
    const int d = h[0][0].rows(), N = int(h.size()) - 1;
    int s = start;
    while (s <= N && scalar(h[s][0], tol)) {
        // A lower order change of splitting with direction would require
        // a singular expansion. Keep energies and withhold such derivatives.
        if (derivatives && (!scalar(h[s][1], tol) || !scalar(h[s][2], tol)))
            derivatives = false;
        ++s;
    }
    if (s > N) {
        BandBranch b;
        b.energy = Series(N);
        b.multiplicity = d;
        b.splitting_order = last;
        if (derivatives) {
            b.slope.emplace(N);
            b.curvature.emplace(N);
        }
        for (int n = 0; n <= N; ++n) {
            b.energy.c[n] = checked_real(h[n][0].trace() / Real(d), "branch energy");
            if (derivatives) {
                b.slope->c[n] = checked_real(h[n][1].trace() / Real(d), "band slope");
                b.curvature->c[n] = checked_real(Real(2) * h[n][2].trace() / Real(d), "band curvature");
            }
        }
        if (frames)
            frames->push_back(std::move(frame));
        out.push_back(std::move(b));
        return;
    }
    Eigen::SelfAdjointEigenSolver<Matrix> eig(h[s][0]);
    if (eig.info() != Eigen::Success)
        throw std::runtime_error("leading branch eigensolver failed");
    auto &e = eig.eigenvalues();
    int deg = derivatives ? 2 : 0;
    std::vector<int> groups{0}, label(d);
    for (int i = 1; i < d; ++i) {
        if (e[i] - e[groups.back()] >
            tol * (1 + std::max(std::abs(e[i]), std::abs(e[groups.back()]))))
            groups.push_back(i);
        label[i] = int(groups.size()) - 1;
    }
    if (groups.size() == 1) {
        if (derivatives && (!scalar(h[s][1], tol) || !scalar(h[s][2], tol)))
            derivatives = false;
        return split(std::move(h), s + 1, last, derivatives, tol, out, std::move(frame), frames);
    }
    groups.push_back(d);
    if (frames) {
        frame.resize(N - s + 1);
        for (auto &v : frame)
            v = (v * eig.eigenvectors()).eval();
    }
    for (auto &row : h)
        for (int r = 0; r <= deg; ++r)
            row[r] = (eig.eigenvectors().adjoint() * row[r] * eig.eigenvectors()).eval();
    h[s][0] = e.cast<Complex>().asDiagonal();
    for (int n = s; n <= N; ++n)
        for (int r = 0; r <= deg; ++r) {
            if (n == s && r == 0)
                continue;
            Matrix S = Matrix::Zero(d, d);
            for (int i = 0; i < d; ++i)
                for (int j = i + 1; j < d; ++j)
                    if (label[i] != label[j]) {
                        S(i, j) = -h[n][r](i, j) / (e[i] - e[j]);
                        S(j, i) = -std::conj(S(i, j));
                    }
            if (!S.isZero(0)) {
                transform(h, s, n - s, r, deg, S);
                if (frames)
                    transform_frame(frame, n - s, S);
            }
        }
    for (int a = 1; a < int(groups.size()); ++a) {
        int i = groups[a - 1], count = groups[a] - i;
        Jet block(h.size());
        for (int n = 0; n <= N; ++n)
            for (int r = 0; r <= deg; ++r)
                block[n][r] = h[n][r].block(i, i, count, count);
        bool regular = derivatives && scalar(block[s][1], tol) && scalar(block[s][2], tol);
        formal::Frame subspace;
        for (const auto &v : frame)
            subspace.push_back(v.middleCols(i, count));
        split(std::move(block), s + 1, s, regular, tol, out, std::move(subspace), frames);
    }
}
} // namespace
std::vector<formal::Subspace> formal::resolve(std::vector<Matrix> h, Frame frame, Real tol) {
    if (h.empty() || frame.size() != h.size())
        throw std::logic_error("inconsistent subspace order");
    Jet jet(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) {
        if (!h[i].allFinite() || (h[i] - h[i].adjoint()).norm() > 1e-9L * (1 + h[i].norm()))
            throw std::runtime_error("non-Hermitian effective multiplet");
        jet[i][0] = Real(.5) * (h[i] + h[i].adjoint());
    }
    std::vector<BandBranch> spectra;
    std::vector<Frame> frames;
    split(std::move(jet), 0, -1, false, tol, spectra, std::move(frame), &frames);
    std::vector<Subspace> result;
    for (std::size_t i = 0; i < spectra.size(); ++i)
        result.push_back({std::move(spectra[i]), std::move(frames[i])});
    return result;
}
std::vector<Matrix> hopping_matrix_series(const Model &m, const GroundResult &r, Vec3 q) {
    auto h = fourier(m, r, q, {});
    std::vector<Matrix> out;
    for (auto &row : h)
        out.push_back(std::move(row[0]));
    return out;
}
std::vector<BandBranch> band_branches(const Model &m, const GroundResult &r, Vec3 q,
                                      std::optional<Vec3> direction, Real tol) {
    if (!(tol > 0 && tol < 1))
        throw std::invalid_argument("invalid branch tolerance");
    auto h = fourier(m, r, q, direction);
    std::vector<BandBranch> out;
    split(h, 0, -1, direction.has_value(), tol, out);
    for (int n = 0; n < int(h.size()); ++n) {
        Real sum = 0, scale = 1;
        for (const auto &b : out) {
            Real x = b.multiplicity * b.energy.c[n];
            sum += x;
            scale += std::abs(x);
        }
        if (!std::isfinite(sum) || std::abs(sum - h[n][0].trace().real()) > 1e-9L * scale)
            throw std::runtime_error("formal band trace check failed");
    }
    return out;
}
} // namespace glc
