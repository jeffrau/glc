#pragma once
#include "linked_graphs.hpp"
#include "glc/symmetry.hpp"
#include <algorithm>
#include <array>
#include <unordered_map>

// Induced supports. Colours describe the entire finite Hamiltonian and its
// insertions. An edge colour determines the colour of its reverse. Placement orbits
// must preserve those exact colours without a change of spin basis.
namespace glc::topology {
using Sites = std::vector<Site>;
struct Arc {
    Site step;
    int color, reverse;
};
struct Lattice {
    std::vector<int> colors;
    std::vector<std::vector<Arc>> links;
    explicit Lattice(std::vector<int> v) : colors(std::move(v)), links(colors.size()) {}
    // A measured edge has a fixed orientation and physical origin. Distinguish
    // it even if the interaction is absent or matches an unmeasured neighbour.
    void mark(const Sites &);
    void link(int a, int b, Cell d, int forward, int reverse);
};
// A canonical child vertex maps to one of at most 23 parent vertices.
struct deletion {
    std::size_t index;
    std::array<unsigned char, 23> into;
    unsigned char removed;
};
struct Node {
    Graph graph; // in canonical order
    Sites sites; // a single representative, in canonical order
    std::vector<int> sequence;
    std::vector<unsigned> less;
    std::vector<deletion> deletions;
};
struct Child {
    std::size_t index;
    // Map a canonical child vertex to the parent vertex.
    std::vector<int> into;
};
// The catalogue is in increasing order of support size. All smaller
// weights can be children. The largest size only lives for one batch.
struct weight_window {
    std::size_t retained, final_batch;
};
inline std::size_t batch_capacity(const Limits &limits) {
    const auto cap = limits.worker_batch_size ? limits.worker_batch_size
                                              : std::max<std::size_t>(2, limits.threads * 2);
    if (cap > 65536)
        throw std::invalid_argument("worker_batch_size must be <=65536");
    return cap;
}
class Catalogue {
    Lattice lattice;
    std::unordered_map<GraphKey, std::size_t, GraphHash> index;
    std::size_t remaining;
    std::size_t workers_for_maps = 1;
    std::vector<const PermutationSymmetry *> actions;

  public:
    std::vector<Node> nodes;
    std::size_t candidates = 0, batches = 0, largest_batch = 0, batch_limit = 0;
    int workers = 1;
    std::size_t deletion_maps = 0, parallel_parents = 0;
    void prepare_deletions(const Limits &);
    Catalogue(Lattice, int size, const Limits &, Progress, ClusterFilter = {},
              const SymmetryInfo *symmetry = nullptr);
    void visit(const Node &, const std::function<void(const Sites &)> &, bool extending = false,
               std::size_t *restored = nullptr) const;
    // True when the direct-deletion cache was used.
    bool children(const Node &, const std::function<void(const Child &)> &) const;
    weight_window weights(const Limits &) const;
    void charge(std::size_t bytes, std::size_t copies = 1);
    std::size_t available() const {
        return remaining;
    }
};
// The finite kernels work in sorted physical order. Every saved reduced
// table is indexed by canonical vertices. Only preceding levels are visible.
template <class Job, class Make, class Solve, class Emit>
void execute(Catalogue &cat, const Limits &limits, Make make, Solve solve, Emit emit) {
    const auto cap = batch_capacity(limits);
    cat.batch_limit = cap;
    if (limits.induced_optimizations && !limits.thermal_products)
        cat.prepare_deletions(limits);
    for (std::size_t i = 0; i < cat.nodes.size();) {
        std::vector<Job> jobs;
        while (jobs.size() < cap && i + jobs.size() < cat.nodes.size() &&
               cat.nodes[i + jobs.size()].sites.size() == cat.nodes[i].sites.size()) {
            jobs.push_back(make(i + jobs.size()));
        }
        ++cat.batches;
        cat.largest_batch = std::max(cat.largest_batch, jobs.size());
        cat.workers = std::max(cat.workers, std::min<int>(limits.threads, jobs.size()));
        evaluate_jobs(jobs, limits, solve);
        for (auto &j : jobs)
            if (j.error)
                std::rethrow_exception(j.error);
        for (auto &j : jobs) {
            auto id = i++;
            emit(j, id);
        }
    }
}
template <class Row> Real largest(const Row &row) {
    Real x = 0;
    for (auto &v : row) {
        Real a = std::abs(v);
        if (!std::isfinite(a))
            throw std::runtime_error("nonfinite linked-cluster coefficient");
        x = std::max(x, a);
    }
    return x;
}
// Subtraction must cancel every power too small for this support. Verify that
// before discarding the roundoff. Otherwise a wrong subgraph map stays hidden.
template <class Row> Real forbid_powers(Row &row, std::size_t minimum, Real scale) {
    Real residual = 0;
    for (std::size_t k = 0; k < std::min(minimum, row.size()); ++k) {
        Real a = std::abs(row[k]);
        residual = std::max(residual, a);
        if (!std::isfinite(a) || !std::isfinite(scale) || !(residual <= 1e-9L * (1 + scale)))
            throw std::runtime_error("linked subtraction left a forbidden coefficient");
        row[k] = 0;
    }
    return residual;
}
Lattice spin_lattice(const Prepared &);
Cluster internal(const Prepared &, const Sites &);
std::vector<int> sorted_indices(const Sites &);
} // namespace glc::topology
