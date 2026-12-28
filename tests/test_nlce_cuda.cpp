// Test the optional device kernels before thermodynamic sums and subtraction.
#include "nlce_cuda.hpp"
#include <iostream>

using namespace glc;
using namespace glc::experimental::nlce_detail;

template <class T> void verify(int n, bool repeated) {
    constexpr bool complex = !std::is_same_v<T, double>;
    using Dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    Dense h = Dense::Random(n, n);
    h = ((h + h.adjoint()) / 2).eval();
    if (repeated) {
        const int k = n / 2;
        h.bottomRightCorner(k, k) = h.topLeftCorner(k, k);
        h.bottomLeftCorner(k, k).setZero();
        h.topRightCorner(k, k).setZero();
    }
    Dense v(n, n), rho(n, n);
    Eigen::VectorXd e(n), bare(n);
    NLCERequest r;
    r.double_precision = true;
    r.dense_solver = NLCEDenseSolver::cuda;
    Job job;
    CudaBlock bare_block;
    check(bare_block.solve(r, job, n, complex, h.data(), bare.data(), nullptr, false),
          "CUDA spectrum");
    {
        CudaBlock gpu;
        check(gpu.solve(r, job, n, complex, h.data(), e.data(), v.data(), true), "CUDA vectors");
        check((bare - e).norm() < 1e-12 * n, "inconsistent spectra");
        check((h * v - v * e.asDiagonal()).norm() < 1e-12 * n, "eigenpair residual");
        check((v.adjoint() * v - Dense::Identity(n, n)).norm() < 1e-12 * n, "orthogonality");
        for (Real beta : {0.L, .71L, 40.L}) {
            Eigen::VectorX<Real> w = (-beta * (e.cast<Real>().array() - e[0])).exp();
            check(gpu.density(w.data(), rho.data()), "CUDA density");
            Dense ref = v * w.cast<double>().asDiagonal() * v.adjoint();
            check((ref - rho).norm() < 1e-13 * n, "Gibbs matrix");
        }
    }
    CudaBlock transitions;
    job.batch_columns = std::min(n, 7);
    Matrix u = v.template cast<Complex>();
    transitions.prepare(r, job, u);
    for (int width : {int(job.batch_columns), 1}) {
        Matrix op = Matrix::Random(n, width);
        Matrix ref = u.adjoint() * op;
        check(transitions.transform(op) && (ref - op).norm() < 1e-13 * n, "complex transition");
    }
    check(job.cuda_blocks.at(n) == 2 && job.cuda_fallbacks.empty(), "CUDA diagnostics");
}

int main() {
    if (!nlce_cuda_available())
        return 77;
    for (int n : {1, 2, 7, 16, 67, 128, 257}) {
        verify<double>(n, n % 2 == 0);
        verify<std::complex<double>>(n, n % 2 == 0);
    }
    std::cout << "CUDA residuals, orthogonality, densities and transitions passed\n";
}
