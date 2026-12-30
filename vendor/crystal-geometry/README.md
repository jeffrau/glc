# Crystal Geometry

Find periodic neighbours in one, two or three dimensions. The library uses
C++17 and Eigen. The public interface uses standard containers so that each
consumer can keep its own cell types, bindings and spin conventions.

```cpp
#include <crystal_geometry/geometry.hpp>

namespace cg = crystal_geometry;
cg::cell square({{1,7,0}, {0,1,0}}, {{0,0,0}});
auto first = cg::neighbours(square, 1);
auto inside = cg::within(square, 1.);
auto delta = cg::displacement(square, first.front());
auto back = cg::reverse(first.front());
```

Each vector is one row of three Cartesian components. Supply only the
periodic vectors. Sites are unwrapped Cartesian points in the same units,
including heights. A link goes from site i to j in the cell at shift t.
Its displacement is r[j] − r[i] + Σ t[k] a[k]. Indices start at zero.
Unused shift entries are zero. Each result contains one representative per
reverse pair, sorted by (i,j,shift). The smaller of (i,j,t) and (j,i,−t)
wins. Here the two shifts are (−1,7,0) and (0,−1,0).

`within` includes every distance in (0, cutoff]. `neighbours` starts at
shell 1. It groups distances relative to the **first** member of each
shell. The default absolute tolerance is 1e−8. A gap less than or equal to
the tolerance is a tie, including the gap from zero. Pass
`boundary::exclusive` as the fourth argument for strict inequality.
A zero tolerance groups exact ties. Choose a tolerance smaller than the
lengths of the periodic vectors. Distances and cutoffs use the model's
length unit.

A QR search bounds integer translations by Cartesian distance. It expands
until the requested shell and its tolerance band are complete. It uses
extended intermediates where available and compares binary64 distances.
Finite independent vectors and representable integer shifts are required.
Near-dependent bases can be expensive or numerically unresolved. Each
consumer decides how to orient directed couplings and store reverse bonds.

## Build and test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Use an offline snapshot

Make changes upstream and run the tests here. Export the same full Git
commit into a fresh directory in each consumer. Keep the manifest with
the sources. The check compares every listed file and rejects extra files.

```sh
revision=$(git rev-parse HEAD)
python3 tools/snapshot.py export "$revision" /path/to/consumer/vendor/crystal-geometry
python3 tools/snapshot.py check "$revision" /path/to/consumer/vendor/crystal-geometry
```

In the consumer's CMake project use

```cmake
include(vendor/crystal-geometry/cmake/use.cmake)
target_link_libraries(my_target PRIVATE crystal_geometry::core)
```

Set `-DCRYSTAL_GEOMETRY_SOURCE_DIR=/path/to/crystal-geometry` for local
development. The default build needs no network or separate installation.
