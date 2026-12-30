#pragma once
#include "glc/expansions.hpp"
#include "glc/symmetry.hpp"
#include <gmpxx.h>

namespace glc::exact {
using Q = mpq_class;
using Z = mpz_class;
using Poly = std::vector<Q>;
using XYZ = std::array<Q, 3>;
struct Vertex {
    int sign = 1;
    XYZ g{};
    std::array<Q, 4> h{}, q{}; // laboratory basis, row-major
    Q cost, probe;             // static changes including the frozen exterior
};
struct Edge {
    XYZ h{}, q{};
    Q correction, probe;
    std::array<Q, 2> flip{}, insert{}; // same or opposite flip bits
};
struct Plan {
    Model model;
    std::vector<Vertex> vertices;
    std::vector<Edge> edges;
    Limits limits;
    bool excitations = false, thermal = false, source = false, transverse = false, direct = false,
         force_gmp = false;
    size_t order = 0, workspace_bytes = size_t(2) << 30, retained_bytes = Limits::default_workspace_bytes;
    size_t field_order = 2;
    Q energy, probe;
    std::vector<XYZ> momenta;
    Q evaluate_at = 1;
};
struct Weight {
    std::vector<Poly> c;
    explicit Weight(size_t n = 0, size_t field_order = 2) : c(field_order + 1, Poly(n + 1)) {}
};
struct WorkspaceExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Stats {
    bool serial_retry = false, bridge_response = false;
    size_t states = 0, block = 0, integer_bits = 0, workspace = 0;
    size_t trace_bound_bits = 0;
    bool xx_path = false, proven_zero = false, fixed_width = false, wide_sum = false;
};
struct Result {
    EnumerationStats enumeration;
    Weight sum;
    std::map<HoppingKey, Poly> hopping;
    Stats stats;
    size_t retries = 0, path_kernels = 0, zero_proofs = 0, fixed_width = 0, wide_sums = 0;
    size_t bridge_response_kernels = 0;
    size_t embeddings = 0, orbits = 0, operations = 1, candidates = 0, solves = 0, hits = 0,
           cache_bytes = 0, retained_bytes = 0;
    bool pruned = false;
    std::map<std::string, double> seconds;
};
inline size_t bits(const Z &v) {
    return mpz_sizeinbase(v.get_mpz_t(), 2);
}
inline void include_denominator(Z &a, const Q &v) {
    mpz_lcm(a.get_mpz_t(), a.get_mpz_t(), v.get_den_mpz_t());
}
inline Z scaled(const Q &q, const Z &a) {
    return q.get_num() * (a / q.get_den());
}
inline Q ratio(const Z &num, const Z &den) {
    if (!den)
        throw std::logic_error("zero scaling denominator");
    Q q(num, den);
    q.canonicalize();
    return q;
}
inline void reserve_workspace(const Plan &p, Stats &s, size_t count, size_t bytes) {
    auto limit = p.workspace_bytes / (s.serial_retry ? 1 : p.limits.threads);
    if (!bytes || count > (limit - s.workspace) / bytes)
        throw WorkspaceExceeded("exact_workspace_bytes exceeded at order " +
                                std::to_string(p.order) + ", per-worker limit " +
                                std::to_string(limit));
    s.workspace += count * bytes;
}
// Row-major matrix at each power r, indexed by (r * sites + i) * sites + j.
Poly one_particle(const Plan &, const std::vector<Site> &, const Poly &vacuum, Stats &);
Weight ground(const Plan &, const std::vector<Site> &, Stats &);
template <class T> struct Hop {
    int col;
    T a, b;
};
using Step = Hop<Z>;
using Rows = std::vector<std::vector<Step>>;

Rows thermal_rows(const Plan &, const Prepared &, const Cluster &, const Basis &, Z &, Stats &);
Weight thermal(const Plan &, const Prepared &, const Cluster &, Stats &);
Result calculate(const Plan &, Progress);
std::map<std::string, Poly> observables(const Plan &, const Weight &);

} // namespace glc::exact
