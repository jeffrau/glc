#pragma once
#include "nlce_detail.hpp"
#include <numeric>

namespace glc::experimental::nlce_detail {
// Apply one or two local indices at a time. Never build the full many-site
// Hamiltonian merely to discover its invariant components.
struct Space {
    const Problem &h;
    std::vector<int> stride;
    int d;
    explicit Space(const Problem &x) : h(x), d(int(x.size)) {
        int s = 1;
        for (int v : x.dims) {
            stride.push_back(s);
            s *= v;
        }
    }
    template <class F> void column(const Entry &a, int x, F emit) const {
        int dx = h.dims[a.i], sx = stride[a.i], i = x / sx % dx;
        int sy = a.j < 0 ? 0 : stride[a.j];
        int j = sy ? x / sy % h.dims[a.j] : 0;
        int base = x - i * sx - j * sy;
        a.op->column(i + dx * j, [&](int k, Complex z) {
            emit(base + (k % dx) * sx + (k / dx) * sy, z);
        });
    }
    std::vector<std::vector<int>> components(bool split) const {
        std::vector<int> parents(d);
        std::iota(parents.begin(), parents.end(), 0);
        auto root = [&](int x) {
            while (parents[x] != x) {
                parents[x] = parents[parents[x]];
                x = parents[x];
            }
            return x;
        };
        if (split) {
            for (auto &a : h.terms)
                for (int x = 0; x < d; ++x)
                    column(a, x, [&](int y, Complex) {
                        if (x != y)
                            parents[root(x)] = root(y);
                    });
        } else
            std::fill(parents.begin(), parents.end(), 0);
        std::vector<std::vector<int>> groups;
        std::vector<int> ids(d, -1);
        for (int x = 0; x < d; ++x) {
            int r = root(x);
            if (ids[r] < 0) {
                ids[r] = int(groups.size());
                groups.emplace_back();
            }
            groups[ids[r]].push_back(x);
        }
        return groups;
    }
};

Values charge_trace(const Space &, const Real *energy, const std::vector<int> &origin,
                    const Measurement &, const NLCERequest &);
Size charge_workspace(Size dimension, Size probes);

struct GroundPair {
    std::array<Real, 2> levels{};
    Eigen::Matrix<Complex, Eigen::Dynamic, 1> ground;
    Real relative_residual = 0, uncertainty = 0;
    Size iterations = 0;
    bool restarted = false;
};
struct Projection {
    const Space &space;
    const std::vector<int> &indices, &label;
    const std::vector<Real> &amplitude;
    int dimension;
};
struct IterationFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};
GroundPair xdiag_lowest(const Projection &, bool real, int max_iterations);
} // namespace glc::experimental::nlce_detail
