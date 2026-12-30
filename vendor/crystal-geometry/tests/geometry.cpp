#include <crystal_geometry/geometry.hpp>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

using namespace crystal_geometry;
using key = std::array<int,5>;
using keys = std::set<key>;

void check(bool pass) {
  if (!pass) throw std::runtime_error("Incorrect lattice geometry");
}

template<typename F>
void invalid(F f) {
  try { f(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("Invalid input accepted");
}

keys collect(const std::vector<bond> &links) {
  keys out;
  for (const auto &b : links) {
    key k{b.i,b.j,b.shift[0],b.shift[1],b.shift[2]};
    check(out.empty() || *out.rbegin() < k);
    out.insert(k);
  }
  return out;
}

// Independent rectangular enumeration on small, well-conditioned lattices.
keys brute(const cell &c, double cutoff) {
  keys found;
  for (int i=0; i<int(c.sites.size()); ++i)
    for (int j=i; j<int(c.sites.size()); ++j)
      for (int x=-8; x<=8; ++x) for (int y=-8; y<=8; ++y) for (int z=-8; z<=8; ++z) {
        if (c.vectors.size()<3 && z) continue;
        if (c.vectors.size()<2 && y) continue;
        key k{i,j,x,y,z};
        if (k >= key{j,i,-x,-y,-z}) continue;
        double squared=0;
        for (int d=0; d<3; ++d) {
          double u=c.sites[j][d]-c.sites[i][d];
          for (int a=0; a<int(c.vectors.size()); ++a) u += k[2+a]*c.vectors[a][d];
          squared += u*u;
        }
        if (squared>0 && std::sqrt(squared)<=cutoff) found.insert(k);
      }
  return found;
}

int main() {
  const point o{};
  const cell skew({{1,1000000,0},{0,1,0}}, {o});
  check(collect(neighbours(skew)) == keys{{0,0,-1,1000000,0},{0,0,0,-1,0}});
  check(collect(within(skew,1.)) == collect(neighbours(skew)));
  check(within(skew,std::nextafter(1.,0.)).empty());
  const cell chain({{0,0,1}}, {o,{.25,0,17}});
  auto b = neighbours(chain).at(0);
  check(b.shift == std::array<int,3>{-17,0,0});
  check(displacement(chain,b) == point{.25,0,0});
  check(displacement(chain,reverse(b)) == point{-.25,0,0});
  const cell layer({{1,0,0},{0,1,0}}, {o,{0,0,1.25}});
  check(neighbours(layer).size()==4 && within(layer,1.).size()==4);
  check(collect(neighbours(layer,2))==keys{{0,1,0,0,0}});
  const cell band({{1,0,0},{0,1.125,0},{0,0,1.1875}}, {o});
  check(neighbours(band,1,.125).size()==2);
  check(neighbours(band,1,.125,boundary::exclusive).size()==1);
  check(neighbours(band,2,.125).size()==1);
  check(neighbours(band,1,0).size()==1);
  cell c({{.25,1,0}}, {o,{.375,.125,.25},{1.25,0,-.5}});
  for (int d=1; d<=3; ++d) {
    if (d==2) c.vectors.push_back({1,.125,.125});
    if (d==3) c.vectors.push_back({-.25,0,1});
    keys all;
    for (int n=1; ; ++n) {
      auto shell=neighbours(c,n);
      check(!shell.empty());
      auto v=displacement(c,shell.front());
      if (std::hypot(v[0],v[1],v[2])>1.62) break;
      for (auto k:collect(shell)) check(all.insert(k).second);
    }
    check(all == brute(c,1.62));
    check(all == collect(within(c,1.62)));
  }
  invalid([&]{ neighbours(c,0); });
  invalid([&]{ neighbours(c,1,-.01); });
  invalid([&]{ within(c,-1.); });
  invalid([&]{ neighbours(cell({{1,2,0},{2,4,0}}, {o})); });
  invalid([&]{ neighbours(cell({o},{o})); });
  invalid([&]{ neighbours(cell({{1,0,0}},{})); });
  invalid([&]{ neighbours(cell({{1,0,0}},{{NAN,0,0}})); });
  invalid([&]{ displacement(chain,{0,0,{0,1,0}}); });
}
