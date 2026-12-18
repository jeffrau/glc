#include "bloch_operator.hpp"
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
} // namespace

int main() {
    try {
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
