#pragma once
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
