#include "finite_kernels.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>
namespace glc {
ExcitationSpace resolve_excitation_space(const Model &model, const ExcitationSpace &input) {
    ExcitationSpace space = input;
    if (space.levels.empty())
        space.levels.assign(model.atoms.size(), {1});
    if (space.levels.size() != model.atoms.size())
        throw std::invalid_argument("excitation_levels must have one list per sublattice");
    std::size_t count = 0;
    for (std::size_t a = 0; a < space.levels.size(); ++a) {
        auto &levels = space.levels[a];
        std::sort(levels.begin(), levels.end());
        if (std::adjacent_find(levels.begin(), levels.end()) != levels.end())
            throw std::invalid_argument("duplicate retained local excitation level");
        for (int level : levels)
            if (level < 1 || level > model.atoms[a].twice_spin)
                throw std::invalid_argument("retained local level must be between 1 and 2S");
        count += levels.size();
    }
    if (!count)
        throw std::invalid_argument("at least one local excitation level must be retained");
    return space;
}
ExcitationSpace all_local_excitations(const Model &model) {
    ExcitationSpace space;
    for (const auto &atom : model.atoms) {
        std::vector<int> levels(atom.twice_spin);
        std::iota(levels.begin(), levels.end(), 1);
        space.levels.push_back(std::move(levels));
    }
    return resolve_excitation_space(model, space);
}
std::vector<ExcitationFlavor> excitation_flavors(const Model &model, const ExcitationSpace &input) {
    auto space = resolve_excitation_space(model, input);
    std::vector<ExcitationFlavor> flavors;
    for (std::size_t a = 0; a < space.levels.size(); ++a)
        for (int level : space.levels[a])
            flavors.push_back({int(a), level});
    return flavors;
}
std::vector<RetainedState> retained_states(const Basis &basis, const ExcitationSpace &space) {
    std::vector<int> offset(space.levels.size() + 1);
    for (std::size_t a = 0; a < space.levels.size(); ++a)
        offset[a + 1] = offset[a] + space.levels[a].size();
    std::vector<RetainedState> result;
    for (std::size_t i = 0; i < basis.sites.size(); ++i) {
        auto site = basis.sites[i];
        auto levels = space.levels.empty() ? std::vector<int>{1} : space.levels.at(site.basis);
        for (std::size_t j = 0; j < levels.size(); ++j) {
            int level = levels[j];
            if (level <= 0 || level >= basis.dims[i] || (j && level <= levels[j - 1]))
                throw std::invalid_argument(
                    "local excitation levels must be valid, unique, sorted");
            result.push_back({site, level, level * basis.strides[i],
                              space.levels.empty() ? site.basis : offset[site.basis] + int(j)});
        }
    }
    return result;
}
} // namespace glc
