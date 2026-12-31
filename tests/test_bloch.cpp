#include "bloch_products.hpp"
#include "finite_kernels.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace glc;
using namespace glc::bloch_detail;

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

// Reference implementation of the old per-power sparse product, using
// parent indices directly so that the view's index mapping is also tested.
template <class Scalar> void product() {
    const std::vector<int> states{7, 2, 4, 0, 5};
    std::vector<int> local(8, -1);
    for (int i = 0; i < int(states.size()); ++i)
        local[states[i]] = i;
    const bool real = std::is_same_v<Scalar, Real>;
    const Complex z(.25L, real ? 0 : -.375L);
    std::vector<Eigen::Triplet<Complex>> entries{
        {4, 7, z}, {7, 4, std::conj(z)}, {0, 7, -1},     {0, 7, 1},     {2, 4, 1e-32L},
        {0, 2, z}, {4, 2, .5L},          {4, 2, -.125L}, {5, 4, -.25L}, {3, 2, {2, 1}}};
    Sparse parent(8, 8);
    parent.setFromTriplets(entries.begin(), entries.end());
    const Operator op{parent, states, local};
    const std::vector<int> input{2, 0, 1}, output{1, 4, 3, 2, 0};
    std::vector<int> index(states.size());
    for (int i = 0; i < int(output.size()); ++i)
        index[output[i]] = i;
    for (int height : {0, 1, 3})
        for (int rows : {0, 1, 3, 5})
            for (int width : {1, 4}) {
                Wave<Scalar> x(height, width);
                for (int i = 0; i < height; ++i)
                    for (int j = 0; j < width; ++j)
                        x(i, j) = Scalar(2 * i - j + 1);
                std::vector<Eigen::Triplet<Scalar>> triplets;
                for (int j = 0; j < height; ++j)
                    for (int i = 0; i < rows; ++i) {
                        Complex a = parent.coeff(states[output[i]], states[input[j]]);
                        if constexpr (std::is_same_v<Scalar, Real>)
                            triplets.emplace_back(i, j, a.real());
                        else
                            triplets.emplace_back(i, j, a);
                    }
                Eigen::SparseMatrix<Scalar> transition(rows, height);
                transition.setFromTriplets(triplets.begin(), triplets.end());
                Wave<Scalar> expected = transition * x;
                auto y = apply_wave(op, input, index, rows, x);
                check(apply_wave<true>(op, input, index, rows, x) == expected,
                      "assembled comparison product");
                check(y.rows() == rows && y.cols() == width && y == expected,
                      "restricted sparse wave product");
                if (height && rows)
                    check(y(0, 0) == Scalar(1e-32L), "tiny matrix element was discarded");
            }
}

// Distinct retained energies. Two retained columns have one parity and a
// third has the opposite parity. An additional edge makes an odd cycle.
void recurrence(bool complex, bool cycle) {
    constexpr int n = 7, d = 8;
    const std::vector<Real> e{1, 1.125L, 1.25L, 3, 4, 5, 6, 7};
    const std::vector<int> number{1, 1, 1, 3, 3, 3, 5, 5}, retained{0, 1, 2};
    Matrix v = Matrix::Zero(d, d);
    auto link = [&](int i, int j) {
        v(i, j) = Complex((i + 1) / 32.L, complex ? (j + 1) / 64.L : 0);
        v(j, i) = std::conj(v(i, j));
    };
    link(0, 3);
    link(1, 3);
    link(3, 4);
    link(2, 4);
    link(4, 5);
    link(5, 6);
    link(6, 7);
    if (cycle)
        link(3, 5);
    Sparse sparse = v.sparseView();
    std::vector<int> all(d);
    std::iota(all.begin(), all.end(), 0);
    const auto frame = finite_sector_frame(e, sparse, retained, all, n);
    const auto full = finite_bloch_block(e, {sparse}, number, n, false, false);
    const auto compact = finite_bloch_block(e, {sparse}, number, n, true, false);

    // Dense, untruncated intermediate-normalization recurrence. Check every
    // wave, effective block and overlap before the Hermitian transformation.
    std::vector<Matrix> psi{Matrix::Identity(d, 3)}, k{Matrix::Zero(3, 3)};
    for (int a = 0; a < 3; ++a)
        k[0](a, a) = e[a];
    for (int r = 1; r <= n; ++r) {
        Matrix rhs = v * psi[r - 1];
        k.push_back(rhs.topRows(3));
        for (int j = 1; j < r; ++j)
            rhs -= psi[r - j] * k[j];
        rhs.topRows(3).setZero();
        for (int i = 3; i < d; ++i)
            for (int a = 0; a < 3; ++a)
                rhs(i, a) /= e[a] - e[i];
        psi.push_back(rhs);
    }
    for (int r = 0; r <= n; ++r) {
        Matrix metric = Matrix::Zero(3, 3);
        for (int j = 1; j < r; ++j)
            metric += psi[j].adjoint() * psi[r - j];
        check((psi[r] - frame.overlap[r]).norm() < 1e-15L, "wave coefficient");
        check((k[r] - frame.effective[r]).norm() < 1e-15L, "effective coefficient");
        check((metric - frame.metric_delta[r]).norm() < 1e-15L, "overlap coefficient");
        check((compact[r] - full[r]).norm() < 1e-15L, "normalized hopping coefficient");
    }
}
// Independently solve S^2=G and H S = S B instead of expanding either
// binomial. A scalar bare block does not imply a scalar higher-order band.
std::vector<Matrix> similarity(const SectorFrame &frame, int cutoff) {
    int n = int(frame.effective.size()) - 1, d = frame.effective[0].rows();
    std::vector<Matrix> s(n + 1, Matrix::Zero(d, d)), h = s;
    s[0].setIdentity();
    for (int i = 0; i <= n; ++i) {
        if (i) {
            if (i <= cutoff)
                s[i] = frame.metric_delta[i];
            for (int j = 1; j < i; ++j)
                s[i] -= s[j] * s[i - j];
            s[i] *= Real(.5);
        }
        h[i] = frame.effective[i];
        for (int j = 1; j <= i; ++j)
            h[i] += s[j] * frame.effective[i - j] - h[i - j] * s[j];
    }
    return h;
}

void metric_cut(bool cycle, bool split, bool direct, bool certified) {
    constexpr int d = 7;
    std::vector<Real> e{1, 1, 1, 2, 2.5, 3, 3.25};
    if (split)
        e[1] += 1.L / 128;
    const std::vector<int> number{1, 1, 1, 3, 3, 3, 5}, retained{0, 1, 2};
    Matrix v = Matrix::Zero(d, d);
    auto link = [&](int i, int j, Complex z) {
        v(i, j) = z;
        v(j, i) = std::conj(z);
    };
    link(0, 3, {.375, .125});
    link(1, 3, {-.25, .3125});
    link(1, 4, {.5, -.25});
    link(2, 4, {.25, .125});
    link(0, 5, {-.375, .25});
    link(5, 6, {.1875, .125});
    link(3, 6, {.25, .125});
    if (cycle)
        link(3, 4, {.125, .25});
    if (direct)
        link(0, 1, {0, .125});
    Sparse op = v.sparseView();
    std::vector<int> all(d);
    std::iota(all.begin(), all.end(), 0);
    auto frame = finite_sector_frame(e, op, retained, all, 16);
    auto reference = similarity(frame, 16);
    if (cycle)
        check(reference[3].norm() > 1e-4L, "missing odd coefficient");
    for (int n : {0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16}) {
        site_steps steps;
        steps.exact_adjoint = certified;
        auto h = finite_bloch_block(e, {op, {}, {}, &steps}, number, n, true, false);
        auto full = finite_bloch_block(e, {op}, number, n, false, false);
        for (int i = 0; i <= n; ++i) {
            const auto scale = 1 + full[i].norm();
            check((reference[i] - full[i]).norm() < 1e-14L * scale, "dense reference");
            check((h[i] - full[i]).norm() < 1e-14L * scale, "compact metric");
            check((h[i] - h[i].adjoint()).norm() < 1e-14L * scale, "Hermitian hopping");
        }
#ifndef GLC_BLOCH_REFERENCE
        int saved = split ? 0 : direct ? 1 : certified ? 4 : 2;
        check(steps.metric_saved == std::size_t(std::min(n, saved)), "metric dispatch");
#endif
        if (!direct && !split && certified && (n == 14 || n == 16)) {
            const auto short_h = similarity(frame, n - 4);
            const auto shorter = similarity(frame, n - 6);
            auto sym = [](const Matrix &m) { return ((m + m.adjoint()) * Real(.5)).eval(); };
            check((sym(short_h[n]) - reference[n]).norm() < 1e-14L, "projected similarity");
            check((short_h[n] - reference[n]).norm() > 1e-9L, "projection must matter");
            check((sym(shorter[n]) - reference[n]).norm() > 1e-9L, "N-6 must fail");
        }
    }
}
// Exercise the selector on arbitrary finite operators rather than on an
// assumed site or spin. The dense comparison retains every wave and metric.
void short_products(int width, int neighbours, bool complex, bool split, bool diagonal,
                    bool certified, std::size_t bytes) {
    const int dim = width + neighbours;
    std::vector<Real> energies(dim);
    std::vector<int> number(dim, 3);
    Matrix v = Matrix::Zero(dim, dim);
    for (int i = 0; i < width; ++i) {
        number[i] = 1;
        energies[i] = 1 + (split ? Real(i) / 128 : 0);
        for (int j = width; j < dim; ++j) {
            energies[j] = 3 + Real(j) / 64;
            Complex z{Real((i * 5 + j * 7) % 11 + 1) / 512, complex ? Real(i - j) / 1024 : 0};
            v(i, j) = z;
            v(j, i) = std::conj(z);
        }
    }
    if (diagonal)
        v(width, width) = Real(1) / 16; // no graph parity
    const int n = 8;
    Sparse a = v.sparseView();
    site_steps steps;
    steps.exact_adjoint = certified;
    steps.scratch_bytes = bytes;
    auto h = finite_bloch_block(energies, {a, {}, {}, &steps}, number, n, true, false);
    auto full = finite_bloch_block(energies, {a}, number, n, false, false);
    for (int k = 0; k <= n; ++k) {
        check((h[k] - full[k]).norm() < 1e-14L * (1 + full[k].norm()),
              "short product or gather mismatch");
        check((h[k] - h[k].adjoint()).norm() < 1e-14L, "short products lost Hermiticity");
    }
#ifndef GLC_BLOCH_REFERENCE
    check(steps.packed == std::size_t(!diagonal), "parity selector");
    const bool tile = !complex && width >= 2 && width <= tile_width_limit;
    const bool gather =
        tile && width >= 4 && certified &&
        std::max(width + int(diagonal), neighbours) <= gather_degree_limit &&
        std::size_t(std::max(width + int(diagonal), neighbours)) <= bytes / sizeof(incoming);
    check(steps.tiled == std::size_t(tile), "small matrix selector");
    check(steps.gathered == std::size_t(gather), "transition selector");
#endif
}
} // namespace

int main() {
    try {
        for (bool cycle : {false, true}) {
            metric_cut(cycle, false, false, true);
            metric_cut(cycle, false, false, false);
            metric_cut(cycle, true, false, true);
            metric_cut(cycle, false, true, true);
        }
        for (bool diagonal : {false, true}) {
            for (int width : {1, 2, 3, 4, 5, 7, 8, 9, 12, tile_width_limit, tile_width_limit + 1})
                short_products(width, 9, false, width % 2, diagonal, true, 4096);
            short_products(7, 9, true, false, diagonal, true, 4096);
            short_products(7, 9, false, true, diagonal, false, 4096);
            short_products(7, 9, false, false, diagonal, true, 9 * sizeof(incoming) - 1);
            short_products(7, 9, false, false, diagonal, true, 9 * sizeof(incoming));
            short_products(7, gather_degree_limit, false, false, diagonal, true, 4096);
            short_products(7, gather_degree_limit + 1, false, false, diagonal, true, 4096);
        }
        product<Real>();
        product<Complex>();
        for (bool complex : {false, true})
            for (bool cycle : {false, true})
                recurrence(complex, cycle);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
