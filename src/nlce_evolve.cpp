#include "nlce_space.hpp"
#include <algorithm>

namespace glc::experimental::nlce_detail {
namespace {
using Energies = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
using Ket = StateVector;

Ket prepare(const Space &s, const State &state, const Measurement &m) {
    Ket v(s.d);
    v[0] = 1;
    int size = 1;
    for (int i : m.basis_sites) {
        const auto &factor = state.kets.at(i);
        // Copy the higher digits before scaling the zero digit.
        for (int j = int(factor.size()) - 1; j >= 0; --j)
            v.segment(j * size, size) = factor[j] * v.head(size);
        size *= int(factor.size());
    }
    check(size == s.d && v.allFinite(), "invalid product state");
    return v;
}

// Direct contractions in physical coordinates, with all sectors present.
// For diagonal H the labels optionally impose exact energy dephasing.
Real expectation(const Space &s, const Entry &op, const Ket &v,
                 const std::vector<int> *labels = nullptr) {
    Real total = 0, error = 0;
    for (int x = 0; x < s.d; ++x)
        if (v[x] != Complex{})
            s.column(op, x, [&](int y, Complex z) {
                if (!labels || (*labels)[x] == (*labels)[y])
                    detail::add_compensated(total, error, (std::conj(v[y]) * z * v[x]).real());
            });
    return total + error;
}

struct Readout {
    const Space &space;
    std::vector<Real> sum, error;
    explicit Readout(const Space &s, Size width) : space(s), sum(width + 1), error(width + 1) {}

    void add(const Measurement &m, const Ket &v, const std::vector<int> *labels = nullptr) {
        for (const auto &op : space.h.terms)
            detail::add_compensated(sum[0], error[0], expectation(space, op, v, labels));
        for (const auto &op : m.ops)
            detail::add_compensated(sum[op.channel + 1], error[op.channel + 1],
                                    expectation(space, op, v, labels));
    }

    void save(Measurement &m, Size point, Size count) {
        for (int i = 0; i < int(sum.size()); ++i) {
            Channel channel = i ? Channel{Quantity::mean, i - 1} : Channel{Quantity::energy};
            Real value = sum[i] + error[i];
            check(std::isfinite(value), "nonfinite state measurement");
            auto &row = m.raw[channel];
            row.resize(count);
            row[point] = value;
            sum[i] = error[i] = 0;
        }
    }
};

// Sort energies across *all* symmetry blocks. Never connect a chain of
// near-equalities into a multiplet wider than the energy resolution.
struct Eigenspaces {
    std::vector<int> order, labels;
    Eigenspaces(const Energies &e, Job &job) : order(e.size()), labels(e.size()) {
        const Real tol = job.state->energy_tolerance.value_or(
            64 * std::numeric_limits<Real>::epsilon() * std::max<Size>(1, job.largest) *
            e.cwiseAbs().maxCoeff());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int i, int j) { return e[i] < e[j]; });
        job.state_stats.max_tolerance = tol;
        int start = 0;
        for (int k = 1; k < int(order.size()); ++k) {
            if (e[order[k]] - e[order[start]] > tol) {
                check(e[order[k]] - e[order[k - 1]] > tol,
                      "ambiguous energy multiplet, set energy_tolerance");
                start = k;
            }
            labels[order[k]] = start;
            job.state_stats.max_spread =
                std::max(job.state_stats.max_spread, e[order[k]] - e[order[start]]);
        }
    }
};
} // namespace

void evolve(Job &job, const Energies &energies, const Matrix &basis) {
    const State &state = *job.state;
    Space s(job.h);
    const bool diagonal = !basis.size();
    check(state.krylov || !diagonal || job.h.diagonal, "missing quench basis");
    std::optional<Eigenspaces> groups;
    if (state.kind == State::Kind::ensemble)
        groups.emplace(energies, job);
    Readout readout(s, job.width);
    for (auto &m : job.measurements) {
        Ket initial = prepare(s, state, m);
        if (state.krylov) {
            propagate(job, initial, [&](Size i, const Ket &v) {
                readout.add(m, v);
                readout.save(m, i, state.points());
            });
            continue;
        }
        Ket c = diagonal ? initial : Ket(basis.adjoint() * initial);
        Ket psi(s.d);
        if (groups) {
            if (diagonal) {
                readout.add(m, initial, &groups->labels);
            } else {
                // P_E |initial> is deliberately unnormalized. Its squared
                // norm supplies the ensemble probability exactly once.
                Real norm = 0;
                for (int i = 0; i < s.d;) {
                    psi.setZero();
                    const int start = i;
                    do {
                        int j = groups->order[i++];
                        psi.noalias() += c[j] * basis.col(j);
                    } while (i < s.d && groups->labels[groups->order[i]] == start);
                    norm += psi.squaredNorm();
                    readout.add(m, psi);
                }
                check(std::abs(norm - 1) < 1e-10L, "diagonal ensemble lost normalization");
            }
            readout.save(m, 0, 1);
            continue;
        }
        Ket evolved(s.d);
        Size point = 0;
        for (Real t : state.times) {
            if (t == 0)
                psi = initial;
            else {
                for (int j = 0; j < s.d; ++j)
                    evolved[j] = c[j] * std::polar(Real(1), -(energies[j] - energies[0]) * t);
                if (diagonal)
                    psi = evolved;
                else
                    psi.noalias() = basis * evolved;
            }
            check(std::abs(psi.squaredNorm() - 1) < 1e-10L, "quench lost normalization");
            readout.add(m, psi);
            readout.save(m, point++, state.points());
        }
    }
}
} // namespace glc::experimental::nlce_detail
