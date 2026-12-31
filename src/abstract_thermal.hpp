#pragma once
#include "abstract_graph.hpp"
#include "glc/expansions.hpp"
#include <boost/multiprecision/cpp_int.hpp>
namespace glc::abstract_ht {
using Integer = boost::multiprecision::cpp_int;
using Row = std::vector<Integer>;
using Exchange = std::array<int, 3>;
// One local trace costs at most a factor d in a denominator. Every
// contributing site must see at least two spin matrices. Thus n exchanges
// and one pair of marks touch at most n+1 sites. A Kubo pair uses two
// single marks. Preserve the smaller existing spin-half and spin-one units.
struct Units {
    int exchange, single, pair;
    explicit Units(int twice_spin)
        : exchange(twice_spin == 1   ? 4
                   : twice_spin == 2 ? 3
                                     : 4 * (twice_spin + 1)),
          single(twice_spin == 1   ? 2
                 : twice_spin == 2 ? 3
                                   : 2 * (twice_spin + 1)),
          pair(exchange) {}
};
inline int integer_order_limit(int twice_spin) {
    return twice_spin == 1 ? 16 : 12;
}
struct Request {
    int order = 0, field = 0;
    bool equal = false, kubo = false, coincident = false, qfi = false;
    // Positive powers of ad_H. Power zero uses the equal-time table.
    std::vector<int> powers;
    int total() const {
        return order + (powers.empty() ? 0 : powers.back());
    }
    std::vector<Exchange> exchange;
    Limits limits;
};
// Use a wide intermediate even on wasm32. Automatic selection uses the
// largest possible support, while the solver charges the actual trace.
inline std::uint64_t sector_bytes(int spin, std::uint64_t states, int edges, int depth,
                                  int order, std::uint64_t pairs, int powers, bool qfi) {
    auto bytes = states * (160 + 64 * edges + 16 * (depth + 1)) + 65536;
    if (spin > 2)
        bytes += states * (160 * edges + 16 * (depth + 1));
    bytes += powers * (64 + pairs * capacity * sizeof(__int128_t));
    if (qfi)
        bytes += (order + 1) * (order + 1) * (sizeof(__int128_t) * pairs + 2 * sizeof(int));
    return bytes;
}
inline std::uint64_t word_bytes(int spin, int order, bool equal) {
    return (std::uint64_t(1) << (order + equal)) * (spin > 2 ? 320 : 64) + 65536;
}
using Rows = std::map<HoppingKey, Row>;
struct Summary {
    std::map<int, Rows> moments;
    // Derivatives in the integer units above, before division by factorials.
    std::vector<Row> uniform;
    std::map<HoppingKey, Row> equal, kubo, qfi;
    std::size_t graphs = 0, hits = 0, cache_bytes = 0, active = 0, fits = 0, traces = 0, words = 0,
                children = 0, states = 0, workspace = 0;
    std::vector<std::size_t> levels, solved;
    std::vector<Integer> embeddings;
    std::map<std::string, double> seconds;
    int threads = 1;
    bool bipartite = false;
};
Summary solve(const Model &, const Request &, Progress);
inline std::int64_t factorial(int n) {
    std::int64_t t = 1;
    for (int i = 2; i <= n; ++i)
        t *= i;
    return t;
}
inline std::int64_t choose(int a, int b) {
    return factorial(a) / factorial(b) / factorial(a - b);
}
} // namespace glc::abstract_ht
