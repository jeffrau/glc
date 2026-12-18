#pragma once
#include "glc/local_clusters.hpp"

namespace glc {
using ChannelKey = std::pair<int, int>;
struct ChannelImage {
    ChannelKey key;
    Cell shift{};
    Complex factor = 1;
};
struct SymmetryAction {
    bool anti = false;
    std::optional<Tensor> inferred_spin;
    std::vector<Matrix> frame, sector;
    std::vector<Complex> doubles;
    std::vector<std::vector<int>> constituents;
    std::map<ChannelKey, std::vector<ChannelImage>> channels, inverse_channels;
    // Global flavor index -> target flavors and relative amplitudes.
    std::vector<std::vector<std::pair<int, Complex>>> flavors;
};
namespace symmetry_detail {
struct Source {
    ChannelKey key;
    std::vector<Site> sites;
    Vec3 center = Vec3::Zero();
    Matrix matrix;
    // A derivative or a separately rooted component can carry a graph marker.
    int marker = -1;
    bool scalar = false, staggered = false;
};
// A product action with one exact nonzero per column. Restrict phases
// to fourth roots of unity: applying the action then needs only index
// permutations, conjugation and sign changes, with no tolerance.
struct TraceSigns {
    bool even = true, odd = true;
    TraceSigns &operator&=(TraceSigns b) {
        even &= b.even;
        odd &= b.odd;
        return *this;
    }
    bool is_odd() const { return odd; }
    bool odd_product(TraceSigns b) const {
        return (even && b.odd) || (odd && b.even);
    }
};
class TraceAction {
    struct Image {
        int index;
        Complex phase;
    };
    bool anti;
    std::vector<std::vector<Image>> sites;
    explicit TraceAction(bool conjugate) : anti(conjugate) {}

  public:
    static TraceAction reversal(const Prepared &, bool anti);
    static std::optional<TraceAction> exact(const SymmetryAction &);
    TraceSigns signs(const Term &, const Matrix &) const;
};

struct Candidate;
struct Input {
    const Prepared &graph;
    // Optional physical vectors for spin-space candidate discovery without
    // any quantum representation or finite-dimensional spin operators.
    const std::vector<Vec3> *classical_fields = nullptr;
    const CompiledModel *local = nullptr;
    int interactions = -1;
    bool thermal = false, pairs = false;
    std::vector<std::vector<int>> levels;
    std::vector<Source> sources;
    std::function<void(Source &, const Source &, const Candidate &, bool)> append;
    // Before source filtering, internal actions can also constrain traces
    // of observables that change sign. They need not preserve a source.
    std::function<void(const SymmetryAction &)> internal;
    Cell parity{};
    explicit Input(const Prepared &p) : graph(p) {}
};
using Mode = SymmetryRequest::Mode;
inline bool enabled(const Limits &l) {
    return l.use_symmetry && bool(l.symmetry);
}
inline Complex conjugate(Complex z, bool anti) {
    return anti ? std::conj(z) : z;
}
inline Matrix conjugate(const Matrix &z, bool anti) {
    return anti ? Matrix(z.conjugate()) : z;
}
inline Complex phase(const SymmetryAction &a, int site) {
    return a.sector.at(site)(0, 0);
}
inline Complex transfer(const PermutationSymmetry &op, int a, int b, Complex z,
                        bool inverse = false, bool scalar = false) {
    if (!op.action)
        return z;
    auto &u = *op.action;
    Complex f = scalar ? Complex(1) : phase(u, a) * std::conj(phase(u, b));
    return inverse ? conjugate(std::conj(f) * z, u.anti) : f * conjugate(z, u.anti);
}
inline void reused(const Limits &l, const std::string &name, std::size_t count) {
    if (enabled(l) && l.symmetry->reuse)
        l.symmetry->reuse(name, count);
}
struct Rejection {
    std::string reason, detail;
};
inline void require(bool v, const std::string &why, const std::string &detail = "") {
    if (!v)
        throw Rejection{why, detail};
}
inline Tensor tensor(const IntegerRotation &r) {
    Tensor m;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            m(i, j) = r[i][j];
    return m;
}
inline Vec3 vec(Cell r) {
    return Vec3(r[0], r[1], r[2]);
}
struct Candidate {
    PermutationSymmetry op;
    SymmetryAction action;
};
Model geometry(const Input &);
using RotationCache = std::map<std::tuple<int, bool, std::array<Real, 9>>, Matrix>;
Candidate map_geometry(const Input &, const Model &, const SymmetryGenerator &, const Limits &,
                       bool identity = false);
std::vector<SymmetryGenerator> candidates(const Input &, const Model &, const Limits &,
                                          SymmetryInfo &);
std::vector<SymmetryGenerator> spin_space_candidates(const Input &, const Model &, const Limits &,
                                                     const std::vector<SymmetryGenerator> &,
                                                     SymmetryInfo &);
Candidate make_action(const Input &, const Model &, const SymmetryGenerator &, const Limits &,
                      bool identity = false, RotationCache *cache = nullptr);
Cell rotate(const IntegerRotation &, Cell);
// The first operation is the identity. Identify actions modulo a common
// cell translation, since all supports are already translation reduced.
// Return the number of distinct induced maps, or zero if not closed.
std::size_t closed_term_group_size(const SymmetryInfo &, int dimension);
std::vector<SymmetryGenerator> discover(const Model &, Real);
Matrix spin_rotation(int, const Tensor &, bool, Real);
Matrix product(const Matrix &, const Matrix &);
Matrix operate(const Matrix &, const std::vector<Site> &, const SymmetryAction &,
               bool reverse = false);
void verify_supports(Candidate &, const Input &, const Limits &);
void verify_sources(Candidate &, const Input &, const Limits &);
void complete_sources(Input &, const std::vector<Candidate> &, const Limits &, SymmetryInfo &);
SymmetryInfo verify(Input &, const Limits &, const std::string &);
SymmetryInfo spin_plan(const Prepared &, const Limits &, const std::string &, bool excitations,
                       const std::vector<Prepared> &probes = {}, const ExcitationSpace &space = {},
                       bool pairs = false, bool last_static = false,
                       std::vector<Prepared> *extras = nullptr);
SymmetryInfo local_plan(const CompiledModel &, const LocalRequest &,
                        std::vector<LocalProbe> *extras = nullptr);
struct BatchReuse {
    std::size_t parent = 0, op = 0;
    Cell shift{};
};
std::vector<BatchReuse> group(const Prepared &, const SymmetryInfo &, const std::vector<Cluster> &,
                              std::size_t, std::size_t);
void collate_orbits(const Prepared &, const SymmetryInfo &, std::vector<Cluster> &,
                    std::size_t budget);
} // namespace symmetry_detail
} // namespace glc
