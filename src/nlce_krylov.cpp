#include "nlce_space.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>

namespace glc::experimental::nlce_detail {
namespace {
using Ket = StateVector;
using Tridiagonal = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;

// One restarted Hermitian Lanczos window. Only the small projected matrix
// is diagonalized. Every requested time in this window shares one basis.
struct Window {
    Matrix q;
    Eigen::SelfAdjointEigenSolver<Tridiagonal> eig;
    Real span;
    explicit Window(int d, int n) : q(d, n) {}

    int build(const Space &s, const Ket &v, Real horizon, Real rate) {
        q.col(0) = v.normalized();
        Eigen::Matrix<Real, Eigen::Dynamic, 1> diagonal(q.cols()), off(q.cols());
        Ket w(s.d);
        Real log_product = 0, defect = 0;
        for (int j = 0; j < q.cols(); ++j) {
            w.setZero();
            for (const auto &op : s.h.terms)
                for (int x = 0; x < s.d; ++x)
                    if (q(x, j) != Complex{})
                        s.column(op, x, [&](int y, Complex z) { w[y] += z * q(x, j); });
            if (j)
                w -= off[j - 1] * q.col(j - 1);
            diagonal[j] = q.col(j).dot(w).real();
            w -= diagonal[j] * q.col(j);
            // Keep the correction to H Q = Q T + residual in the
            // accumulated defect, including an imaginary diagonal residual.
            Real correction = 0;
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i <= j; ++i) {
                    Complex z = q.col(i).dot(w);
                    correction += std::abs(z);
                    w -= z * q.col(i);
                }
            defect = std::hypot(defect, correction);
            check(defect <= rate / 2, "Krylov reorthogonalization exceeds the error budget");
            const Real beta = w.norm();
            check(std::isfinite(beta), "nonfinite Lanczos residual");
            const int k = j + 1;

            // Unitarity bounds the first component by one. Integrating
            // the flux through each successive tridiagonal link bounds
            // |(exp(-itT))_{k,1}| by prod(beta_1..beta_{k-1}) t^(k-1)/(k-1)!.
            // Integrate the last residual beta_k once more and budget the
            // resulting error proportionally to elapsed time across restarts.
            if (beta > 0)
                log_product += std::log(beta) - std::log(Real(k));
            bool small =
                beta <= rate / 2 || log_product + j * std::log(horizon) <= std::log(rate / 2);
            if (small || k == q.cols()) {
                check(small || j, "insufficient Krylov dimension");
                span = small ? horizon : std::exp((std::log(rate / 2) - log_product) / j);
                check(span > 0 && std::isfinite(span), "unresolved Krylov time step");
                eig.computeFromTridiagonal(diagonal.head(k), off.head(k - 1));
                check(eig.info() == Eigen::Success, "Krylov projection failed");
                return k;
            }
            off[j] = beta;
            q.col(k) = w / beta;
        }
        throw std::logic_error("empty Krylov projection");
    }

    Ket at(Real dt) const {
        const auto &u = eig.eigenvectors();
        const auto &e = eig.eigenvalues();
        Ket c(e.size());
        for (int i = 0; i < e.size(); ++i)
            c[i] = u(0, i) * std::polar(Real(1), -(e[i] - e[0]) * dt);
        Ket result = q.leftCols(e.size()) * (u * c).eval();
        check(std::abs(result.squaredNorm() - 1) < 1e-10L, "Krylov propagation lost normalization");
        return result;
    }
};
} // namespace

void propagate(Job &job, const StateVector &initial,
               const std::function<void(Size, const StateVector &)> &sample) {
    const State &state = *job.state;
    const auto &t = state.times;
    Space s(job.h);
    Window window(s.d, std::min(s.d, state.vectors));
    for (Size i = 0; i < t.size(); ++i)
        if (!t[i])
            sample(i, initial);
    Size steps = 0;
    for (int sign : {1, -1}) {
        std::vector<Size> order;
        for (Size i = 0; i < t.size(); ++i)
            if (sign * t[i] > 0)
                order.push_back(i);
        if (order.empty())
            continue;
        std::sort(order.begin(), order.end(),
                  [&](Size i, Size j) { return sign * t[i] < sign * t[j]; });
        const Real end = sign * t[order.back()], rate = state.tolerance / end;
        Real now = 0;
        Size next = 0;
        Ket v = initial;
        while (next < order.size()) {
            check(++steps <= Size(state.max_steps),
                  "Krylov max_steps exceeded, increase krylov_dimension or max_steps");
            const int k = window.build(s, v, end - now, rate);
            job.state_stats.max_vectors = std::max(job.state_stats.max_vectors, Size(k));
            const Real until = window.span >= end - now ? end : now + window.span;
            check(until > now, "Krylov time resolution exhausted");
            while (next < order.size() && sign * t[order[next]] <= until) {
                Size i = order[next++];
                sample(i, window.at(t[i] - sign * now));
            }
            if (next < order.size())
                v = window.at(sign * (until - now));
            now = until;
        }
    }
    job.state_stats.max_steps = std::max(job.state_stats.max_steps, steps);
}
} // namespace glc::experimental::nlce_detail
