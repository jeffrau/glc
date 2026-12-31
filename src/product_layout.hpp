#pragma once
#include "glc/model.hpp"
#include <cstdint>

namespace glc {
// Mixed-radix addresses are not matrix rows. Only a compact solver may
// consume this layout without first constructing a checked full Basis.
using product_id = std::int64_t;

struct product_layout {
    std::vector<Site> sites;
    std::vector<int> dims;
    std::vector<product_id> strides;
    product_id size = 1;
    bool binary = true;
    std::size_t support_bytes = std::numeric_limits<std::size_t>::max();

    product_layout(const Model &, std::vector<Site>, const Limits &);
    int index(Site) const;
    int digit(product_id state, int site) const {
        return binary ? int((state & strides[site]) != 0)
                      : int((state / strides[site]) % dims[site]);
    }
};
} // namespace glc
