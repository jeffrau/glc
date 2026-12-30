#pragma once

#include <array>
#include <vector>

namespace crystal_geometry {

using point = std::array<double, 3>;

// Periodic vectors are rows. Sites are unwrapped Cartesian positions.
struct cell {
  std::vector<point> vectors, sites;
  cell(std::vector<point> vectors, std::vector<point> sites);
};

struct bond {
  int i, j;
  std::array<int, 3> shift;
};

point displacement(const cell &, const bond &);
bond reverse(const bond &);

// Canonical order by (i, j, shift), one representative of each reverse pair.
std::vector<bond> within(const cell &, double cutoff);
enum class boundary { inclusive, exclusive };
std::vector<bond> neighbours(const cell &, int shell = 1, double tolerance = 1.e-8,
                             boundary ties = boundary::inclusive);

} // namespace crystal_geometry
