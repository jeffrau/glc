#pragma once
#include "colored_graph.hpp"
#include "compensated_sum.hpp"
#include "glc/model.hpp"
#include <array>
#include <bit>
#include <map>
#include <unordered_map>

namespace glc::cumulant_detail {
// In a connected contribution on N+1 sites at beta^N every edge of a
// spanning tree occurs exactly once. Give each edge its own uniform time
// in [0,1]. Integration reproduces all operator orderings with weight 1/N!.
// A branch carries the connected response at its parent edge, conditional
// on that edge's time. Its two variables are time u and source t.
class Trees {
    using Key = std::tuple<int, int, int>;
    using Vec = std::array<Complex, 3>;
    using Message = std::vector<Vec>;
    using Poly = std::vector<Matrix>;
    struct Branch {
        int vertex, size, leaves;
        std::vector<std::pair<int, int>> children; // oriented tensor, branch ID
    };
    using Neighbors = std::array<unsigned, 11>;
    int N, K;
    const std::vector<Tensor> &tensors;
    std::size_t budget, workspace;
    std::vector<Branch> nodes;
    std::unordered_map<GraphKey, int, GraphHash> ids;
    std::map<Key, std::size_t> pairs;

    void charge(std::size_t bytes) {
        if (bytes > budget)
            throw std::length_error("cumulant tree cache exceeds max_support_workspace_bytes");
        budget -= bytes;
    }
    int branch(const Graph &g, const Neighbors &tree, int i, int parent) {
        Branch node{g.vertices[i], 1, 0, {}};
        for (unsigned c = tree[i] & ~(1u << parent); c; c &= c - 1) {
            int j = std::countr_zero(c);
            int child = branch(g, tree, j, i);
            node.size += nodes[child].size;
            node.leaves += nodes[child].leaves;
            node.children.emplace_back(g.edges[i][j], child);
        }
        if (node.children.empty())
            node.leaves = 1;
        std::sort(node.children.begin(), node.children.end());
        GraphKey key{node.vertex};
        for (auto [e, b] : node.children) {
            key.push_back(e);
            key.push_back(b);
        }
        auto [it, fresh] = ids.try_emplace(std::move(key), nodes.size());
        if (fresh) {
            charge(256 + 32 * node.children.size() + sizeof(Vec) * node.size * K);
            nodes.push_back(std::move(node));
        }
        return it->second;
    }
    void record(const Graph &g, const Neighbors &tree, std::size_t multiplicity) {
        // Each leaf needs at least one source power because spins are traceless.
        int leaves = 0;
        for (auto nb : tree)
            leaves += std::has_single_bit(nb);
        if (leaves > K)
            return;
        // Cut as close to the center as possible to share small subtrees.
        int left = -1, right = -1, best = 0;
        auto visit = [&](auto &&self, int i, int parent) -> int {
            int size = 1;
            for (unsigned mask = tree[i]; mask; mask &= mask - 1) {
                int j = std::countr_zero(mask);
                if (j == parent)
                    continue;
                int d = self(self, j, i);
                if (std::min(d, N + 1 - d) > best) {
                    best = std::min(d, N + 1 - d);
                    left = i;
                    right = j;
                }
                size += d;
            }
            return size;
        };
        visit(visit, 0, -1);
        int a = branch(g, tree, left, right), b = branch(g, tree, right, left);
        Key key = std::min(Key{a, b, g.edges[left][right]}, Key{b, a, g.edges[right][left]});
        auto [it, fresh] = pairs.try_emplace(key, 0);
        if (fresh)
            charge(96);
        it->second += multiplicity;
    }

    // Flatten polynomial coefficients by u power first. No terms of degree
    // K in t are needed on a branch because the opposite branch needs one.
    int at(int u, int k) const {
        return u * K + k;
    }
    Poly zero(int width, int d) const {
        return Poly(width * K, Matrix::Zero(d, d));
    }
    // Integrate F'=F B for the ordered propagator and W'=[W,B] for
    // the trace with a spin inserted at time u. Each child edge carries
    // its own square-free marker, so the next child must be absent in a.
    void integrate(Poly &dest, const Poly &a, const Poly &b, int low_a, int low_b,
                   bool commutator) const {
        for (int i = 0; i < int(a.size()) / K; i++)
            for (int j = 0; j < int(b.size()) / K; j++) {
                Real w = Real(1) / (i + j + 1);
                for (int t = low_a; t < K - low_b; t++)
                    for (int k = low_b; k < K - t; k++) {
                        const auto &x = a[at(i, t)], &y = b[at(j, k)];
                        auto &v = dest[at(i + j + 1, t + k)];
                        v.noalias() += w * (x * y);
                        if (commutator)
                            v.noalias() -= w * (y * x);
                    }
            }
    }

    Message message(const Branch &node, const Prepared &p, const Observable &probe,
                    const std::vector<Message> &computed) const {
        const auto &spin = p.spins[node.vertex];
        const auto &m = probe.onsite[node.vertex];
        int d = m.rows();
        const unsigned total = 1u << node.children.size();
        // Bound all subset polynomials before allocating the first one.
        std::size_t need = (2 * total + node.children.size() + 4) * node.size * std::size_t(K) *
                           (sizeof(Matrix) + 64 + sizeof(Complex) * d * d);
        if (need > workspace)
            throw std::length_error("cumulant tree exceeds max_local_workspace_bytes");
        std::vector<Poly> field;
        for (auto [e, c] : node.children) {
            const auto &child = computed[c];
            auto &y = field.emplace_back(zero(nodes[c].size, d));
            for (int i = 0; i < int(child.size()); i++)
                for (int a = 0; a < 3; a++) {
                    Complex coefficient = 0;
                    for (int b = 0; b < 3; b++)
                        coefficient -= tensors[e](a, b) * child[i][b];
                    y[i] += coefficient * spin[a];
                }
        }
        std::vector<Poly> f(total), w(total);
        std::vector<std::vector<Complex>> z(total, std::vector<Complex>(K));
        std::vector<int> low(total), width(total, 1);
        f[0] = zero(1, d);
        f[0][0].setIdentity();
        // The scalar part of M cancels out of a normalized local expectation.
        Matrix centered = m;
        centered.diagonal().array() -= m.trace() / Real(d);
        auto rho = zero(1, d);
        rho[0] = f[0][0] / Real(d);
        for (int k = 1; k < K; k++)
            rho[k] = (rho[k - 1] * centered) / Real(k);
        for (unsigned s = 0; s < total; s++) {
            if (s) {
                for (unsigned bits = s; bits; bits &= bits - 1) {
                    auto id = node.children[std::countr_zero(bits)].second;
                    width[s] += nodes[id].size;
                    low[s] += nodes[id].leaves;
                }
                f[s] = zero(width[s], d);
                for (unsigned bits = s; bits; bits &= bits - 1) {
                    int i = std::countr_zero(bits);
                    unsigned rest = s ^ (1u << i);
                    integrate(f[s], f[rest], field[i], low[rest],
                              nodes[node.children[i].second].leaves, false);
                }
            }
            // At the insertion boundary W(0)=F(1) exp(t M) / Tr[F(1) exp(t M)].
            // Divide in the child markers and in t before integrating W.
            w[s] = zero(width[s], d);
            for (int i = 0; i < width[s]; i++)
                for (int a = low[s]; a < K; a++)
                    for (int k = a; k < K; k++)
                        w[s][k].noalias() += f[s][at(i, a)] * rho[k - a];
            for (int k = low[s]; k < K; k++)
                z[s][k] = w[s][k].trace();
            if (!s)
                z[0][0] = 1;
            for (unsigned sub = s;; sub = (sub - 1) & s) {
                unsigned rest = s ^ sub;
                for (int k = low[s]; k < K; k++)
                    for (int a = std::max(low[sub], int(sub == 0)); a <= k - low[rest]; a++)
                        if (z[sub][a] != Complex{})
                            w[s][k] -= z[sub][a] * w[rest][k - a];
                if (!sub)
                    break;
            }
            for (unsigned bits = s; bits; bits &= bits - 1) {
                int i = std::countr_zero(bits);
                unsigned rest = s ^ (1u << i);
                integrate(w[s], w[rest], field[i], low[rest], nodes[node.children[i].second].leaves,
                          true);
            }
        }
        Message out(node.size * K);
        for (int u = 0; u < node.size; u++)
            for (int k = node.leaves; k < K; k++)
                for (int a = 0; a < 3; a++)
                    out[at(u, k)][a] = (w.back()[at(u, k)] * spin[a]).trace();
        return out;
    }

  public:
    Trees(int n, int k, const std::vector<Tensor> &j, std::size_t support, std::size_t local)
        : N(n), K(k), tensors(j), budget(support), workspace(local) {
        if (N < 2 || N > 10)
            throw std::logic_error("invalid cumulant tree size");
    }
    std::size_t count() const {
        return pairs.size();
    }
    std::size_t branches() const {
        return nodes.size();
    }
    void insert(const Graph &g, std::size_t multiplicity) {
        if (K < 2)
            return;
        std::vector<std::pair<int, int>> edges;
        for (int i = 0; i <= N; i++)
            for (int j = 0; j < i; j++)
                if (g.edges[i][j])
                    edges.emplace_back(i, j);
        Neighbors tree{}, components{};
        for (int i = 0; i <= N; i++)
            components[i] = 1u << i;
        // Include each acyclic N-edge subset exactly once, even in a
        // support with incidental extra bonds.
        auto add = [&](auto &&self, int start, int need, Neighbors labels) -> void {
            if (!need) {
                record(g, tree, multiplicity);
                return;
            }
            for (int k = start; k <= int(edges.size()) - need; ++k) {
                auto [i, j] = edges[k];
                if (labels[i] == labels[j])
                    continue;
                auto next = labels;
                unsigned merged = labels[i] | labels[j];
                for (auto bits = merged; bits; bits &= bits - 1)
                    next[std::countr_zero(bits)] = merged;
                tree[i] |= 1u << j;
                tree[j] |= 1u << i;
                self(self, k + 1, need - 1, next);
                tree[i] ^= 1u << j;
                tree[j] ^= 1u << i;
            }
        };
        add(add, 0, N, components);
    }
    std::vector<Real> evaluate(const Prepared &p, const Observable &probe) const {
        std::vector<Message> done;
        done.reserve(nodes.size());
        for (auto &node : nodes)
            done.push_back(message(node, p, probe, done));
        std::vector<Real> sum(K + 1), error(K + 1);
        // Join the two normalized responses on a single common time
        // variable. Integrating u^(i+j) contributes 1/(i+j+1).
        for (auto &[key, mult] : pairs) {
            auto [a, b, e] = key;
            for (int i = 0; i < nodes[a].size; i++)
                for (int j = 0; j < nodes[b].size; j++)
                    for (int t = nodes[a].leaves; t <= K - nodes[b].leaves; t++) {
                        Vec v{};
                        for (int x = 0; x < 3; x++)
                            for (int y = 0; y < 3; y++)
                                v[y] -= done[a][at(i, t)][x] * tensors[e](x, y);
                        for (int k = nodes[b].leaves; k <= K - t; k++) {
                            Complex z{};
                            for (int y = 0; y < 3; y++)
                                z += v[y] * done[b][at(j, k)][y];
                            detail::add_compensated(sum[t + k], error[t + k],
                                                    Real(mult) * z.real() / (i + j + 1));
                        }
                    }
        }
        for (int k = 0; k <= K; k++)
            sum[k] += error[k];
        return sum;
    }
};
} // namespace glc::cumulant_detail
