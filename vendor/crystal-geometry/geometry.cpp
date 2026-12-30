#include <crystal_geometry/geometry.hpp>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace crystal_geometry {

cell::cell(std::vector<point> vectors, std::vector<point> sites)
  : vectors(std::move(vectors)), sites(std::move(sites)) {}

bond reverse(const bond &b) {
  auto shift = b.shift;
  for (int &x : shift) {
    if (x == std::numeric_limits<int>::min())
      throw std::overflow_error("Cannot reverse minimum integer shift");
    x = -x;
  }
  return {b.j, b.i, shift};
}

namespace {
using vec = Eigen::Matrix<long double,3,1>;
using basis = Eigen::Matrix<long double,3,3>;
vec cartesian(const point &p) { return {p[0], p[1], p[2]}; }

bool earlier(const bond &a, const bond &b) {
  return std::tie(a.i,a.j,a.shift) < std::tie(b.i,b.j,b.shift);
}

struct candidate {
  bond link;
  double distance;
};

// QR sphere search. The unused translations
// in chains and layers must never generate neighbours.
struct lattice_search {
  const cell &lattice;
  const int dim;
  basis axes = basis::Zero(), q = basis::Zero();
  int perm[3] = {0,1,2};
  vec diagonal = vec::Zero();

  explicit lattice_search(const cell &c) : lattice(c), dim(c.vectors.size()) {
    if (dim < 1 || dim > 3)
      throw std::invalid_argument("Expected one to three periodic vectors");
    if (c.sites.size() > std::numeric_limits<int>::max())
      throw std::overflow_error("Too many site indices");
    for (int k=0; k<dim; ++k) axes.col(k) = cartesian(c.vectors[k]);
    for (const auto &r : c.sites)
      if (!cartesian(r).allFinite()) throw std::invalid_argument("Nonfinite site position");
    // Put short vectors first. In particular, an arbitrarily large shear
    // along a shorter vector then shifts the centre of an interval only.
    for (int k=0; k<dim; ++k) {
      for (int j=k+1; j<dim; ++j)
        if (axes.col(perm[j]).norm() < axes.col(perm[k]).norm())
          std::swap(perm[j],perm[k]);
      vec v = axes.col(perm[k]);
      for (int pass=0; pass<2; ++pass)
        for (int j=0; j<k; ++j) v -= q.col(j).dot(v) * q.col(j);
      diagonal[k] = v.norm();
      if (!std::isfinite(diagonal[k]) ||
          diagonal[k] <= 16*std::numeric_limits<long double>::epsilon()*axes.col(perm[k]).norm())
        throw std::invalid_argument("Expected independent finite lattice vectors");
      q.col(k) = v / diagonal[k];
    }
  }

  std::vector<candidate> within(double radius) const {
    std::vector<candidate> found;
    const int n = lattice.sites.size();
    for (int a=0; a<n; ++a) for (int b=a; b<n; ++b) {
      const vec offset = cartesian(lattice.sites[b]) - cartesian(lattice.sites[a]);
      std::array<int,3> shift{};
      auto visit = [&](auto &self, int k, const vec &u) -> void {
        if (k < 0) {
          const bond link{a,b,shift};
          if (a == b && !earlier(link,reverse(link))) return;
          // The actual length includes nonperiodic components of the offset.
          const double d = (offset + axes*Eigen::Map<const Eigen::Vector3i>(shift.data()).cast<long double>()).norm();
          if (d > 0. && d <= radius) found.push_back({link,d});
          return;
        }
        // Earlier columns cannot change the projection along q_k. Bounding
        // by the full radius at each level avoids losing tangent points to
        // cancellation in a remaining squared radius. Pad only this bound.
        const int axis = perm[k];
        const long double center = -q.col(k).dot(u) / diagonal[k];
        const long double span = radius / diagonal[k];
        const long double pad = 32*std::numeric_limits<double>::epsilon() *
                                (1 + span + u.norm()/diagonal[k]);
        const auto lo = std::ceil(center-span-pad), hi = std::floor(center+span+pad);
        if (lo > hi) return;
        if (lo <= -std::numeric_limits<int>::max() || hi >= std::numeric_limits<int>::max())
          throw std::overflow_error("Neighbour shift exceeds the supported integer range");
        for (int i=int(lo); i<=int(hi); ++i) {
          shift[axis] = i;
          self(self,k-1,u + i*axes.col(axis));
        }
      };
      visit(visit,dim-1,offset);
    }
    return found;
  }
};

} // namespace

point displacement(const cell &c, const bond &b) {
  const lattice_search search(c);
  vec d = cartesian(c.sites.at(b.j)) - cartesian(c.sites.at(b.i));
  for (int k=0; k<3; ++k) {
    if (k >= search.dim && b.shift[k])
      throw std::invalid_argument("Shift along a nonperiodic direction");
    d += b.shift[k]*search.axes.col(k);
  }
  return {double(d[0]),double(d[1]),double(d[2])};
}

std::vector<bond> within(const cell &c, double cutoff) {
  if (!std::isfinite(cutoff) || cutoff < 0.)
    throw std::invalid_argument("Expected a finite nonnegative neighbour cutoff");
  std::vector<bond> links;
  for (const auto &t : lattice_search(c).within(cutoff)) links.push_back(t.link);
  std::sort(links.begin(),links.end(),earlier);
  return links;
}

std::vector<bond> neighbours(const cell &c, int shell, double tolerance, boundary ties) {
  if (shell < 1 || c.sites.empty())
    throw std::invalid_argument("Expected a populated cell and a positive shell number");
  if (!std::isfinite(tolerance) || tolerance < 0.)
    throw std::invalid_argument("Expected a finite nonnegative shell tolerance");
  const lattice_search search(c);
  double radius = search.diagonal.head(search.dim).minCoeff();
  auto tied = [&](double gap) {
    return gap == 0. || (ties == boundary::inclusive ? gap <= tolerance : gap < tolerance);
  };
  for (int i=0; i<search.dim; ++i)
    if (tied(search.axes.col(i).norm()))
      throw std::invalid_argument("Lattice spacing below the neighbour shell tolerance");
  for (;;) {
    if (!std::isfinite(radius + 2*tolerance) || radius <= 0.)
      throw std::overflow_error("Neighbour radius out of range");
    auto terms = search.within(radius + 2*tolerance);
    std::sort(terms.begin(),terms.end(),[](const candidate &a, const candidate &b) {
      return a.distance < b.distance;
    });
    int group = 0;
    double first = 0.;
    std::vector<bond> links;
    for (const auto &t : terms) {
      if (!tied(t.distance-first)) {
        if (++group > shell) break;
        first = t.distance;
      }
      if (group == shell) links.push_back(t.link);
    }
    // Ties refer to the first member. Finish its entire tolerance band.
    if (!links.empty() && first <= radius + tolerance) {
      std::sort(links.begin(),links.end(),earlier);
      return links;
    }
    radius *= 2.;
  }
}
} // namespace crystal_geometry
