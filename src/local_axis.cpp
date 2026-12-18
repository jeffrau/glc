#include "local_symmetry.hpp"
#include "symmetry_internal.hpp"
#include <boost/multiprecision/cpp_int.hpp>

namespace glc::local_detail {
namespace {
// Three unknowns. Use the exact stored binary values for all homogeneous
// equations. In particular, no singular-value threshold can turn a small
// anisotropy into a symmetry. Only the final unit vector is rounded.
using Rational = boost::multiprecision::cpp_rational;
using Row = std::array<Rational, 3>;
struct Axis {
    Row first{}, normal{};
    bool constrain(const Row &r) {
        if (r == Row{})
            return true;
        if (first == Row{}) {
            first = r;
            return true;
        }
        if (normal == Row{}) {
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3, k = (i + 2) % 3;
                normal[i] = first[j] * r[k] - first[k] * r[j];
            }
            return true;
        }
        return normal[0] * r[0] + normal[1] * r[1] + normal[2] * r[2] == 0;
    }
    // n x field = 0
    bool field(const Vec3 &v) {
        return constrain({0, v[2], -v[1]}) && constrain({-v[2], 0, v[0]}) &&
               constrain({v[1], -v[0], 0});
    }
    // [n x, J] = 0, including antisymmetric exchange.
    bool tensor(const Tensor &j) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                Row r{};
                r[(a + 1) % 3] += Rational(j((a + 2) % 3, b));
                r[(a + 2) % 3] -= Rational(j((a + 1) % 3, b));
                r[(b + 1) % 3] += Rational(j(a, (b + 2) % 3));
                r[(b + 2) % 3] -= Rational(j(a, (b + 1) % 3));
                if (!constrain(r))
                    return false;
            }
        return true;
    }
    bool direction(Vec3 &n) const {
        if (normal == Row{})
            return false;
        int pivot = 0;
        for (int k = 1; k < 3; ++k)
            if (abs(normal[k]) > abs(normal[pivot]))
                pivot = k;
        for (int k = 0; k < 3; ++k) {
            n[k] = (normal[k] / normal[pivot]).convert_to<Real>();
            if (!n[k] && normal[k] != 0)
                return false;
        }
        n.normalize();
        return n.allFinite();
    }
};

// Site-specific fields can arrive as onsite matrices. Only use a proposal
// if a scalar and a vector reproduce every entry of that matrix exactly.
bool linear_field(const Matrix &h, Vec3 &v) {
    int t = int(h.rows()) - 1;
    auto spin = spin_matrices(t);
    Real constant = (h(0, 0).real() + h(t, t).real()) / 2;
    v = Vec3(-h(0, 1).real() / spin[0](0, 1).real(), h(0, 1).imag() / spin[0](0, 1).real(),
             (h(t, t).real() - h(0, 0).real()) / t);
    Matrix rebuilt = constant * Matrix::Identity(t + 1, t + 1);
    for (int k = 0; k < 3; ++k)
        rebuilt -= v[k] * spin[k];
    return rebuilt == h;
}
} // namespace

bool tilted_frame(const LocalSystem &s, const std::vector<int> &charge, LocalFrame &f) {
    if (!s.reference)
        return false;
    Axis equations;
    const auto &ref = *s.reference;
    for (const auto &b : ref.bonds)
        if (!equations.tensor(b.exchange))
            return false;
    for (const auto &a : s.spins) {
        Vec3 v = a.spin_field(ref.field, ref.mu_b);
        if (!equations.field(v))
            return false;
        if (a.onsite.size() && (!linear_field(a.onsite, v) || !equations.field(v)))
            return false;
    }
    Vec3 axis;
    if (!equations.direction(axis) || (axis[0] == 0 && axis[1] == 0) || !reference_matches(s))
        return false;

    Tensor axes;
    axes.col(2) = axis;
    axes.col(0) = axis.unitOrthogonal();
    axes.col(1) = axis.cross(axes.col(0));
    Matrix u = Matrix::Ones(1, 1);
    for (const auto &a : s.spins)
        u = symmetry_detail::product(
            u, symmetry_detail::spin_rotation(a.twice_spin, axes, false, 1e-13L));
    Matrix h = u.adjoint() * s.h0 * u;
    for (int j = 0; j < s.dimension(); ++j)
        for (int i = 0; i < s.dimension(); ++i)
            if (charge[i] != charge[j])
                h(i, j) = 0;
    diagonalize(h, f);
    f.quantization_axis = axis;
    for (int i = 0; i < s.dimension(); ++i) {
        Eigen::Index row;
        f.rotation.col(i).cwiseAbs().maxCoeff(&row);
        f.twice_m.push_back(charge[row]);
    }
    f.rotation = (u * f.rotation).eval();
    return true;
}
} // namespace glc::local_detail
