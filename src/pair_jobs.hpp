#pragma once
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"
#include "spin_graph.hpp"
#include <exception>
#include <functional>
#include <optional>

namespace glc::pair_detail {
std::size_t workspace_estimate(const Prepared &, const Cluster &, const std::vector<Site> &,
                               const std::vector<LocalPairProbe> &, std::size_t, const Limits &,
                               bool direct = false, bool coupled = false);
void merge_support(PairInteraction &, const PairInteraction &);
std::optional<FinitePair> compact_ising(const Prepared &, const Cluster &,
                                        const std::vector<Site> &, int order,
                                        const std::vector<LocalPairProbe> &, const Limits &,
                                        PairInteraction &, const std::vector<Site> &frozen = {},
                                        Real offset = 0, const Target *target = nullptr,
                                        const std::vector<int> *partners = nullptr);

// One independent finite problem per representative. The cluster and all
// referenced operators must outlive flush(). Publication is always ordered.
class Jobs {
  public:
    using Publish = std::function<void(const std::vector<Site> &, FinitePair &)>;
    Jobs(const Prepared &, const Limits &, GroundResult &, PairInteraction &,
         const Target * = nullptr);
    void submit(const Cluster &, std::vector<Site>, std::vector<LocalPairProbe>, bool hamiltonian,
                Publish);
    void flush();
    void complete_onsite(const std::vector<std::size_t> &counts) {
        graphs.complete_onsite(counts);
    }

  private:
    struct Job {
        const Cluster *cluster;
        std::vector<Site> sites;
        std::vector<LocalPairProbe> probes;
        bool hamiltonian;
        Publish publish;
        spin_graph::Cache<FinitePair>::Use graph;
        PairInteraction stats;
        FinitePair result;
        std::exception_ptr error;
        double seconds = 0;
        int worker = 0;
    };
    const Prepared &prepared;
    const Limits &limits;
    GroundResult &ground;
    PairInteraction &pairs;
    const Target *target;
    spin_graph::Cache<FinitePair> graphs;
    std::size_t bytes = 0, queued_solves = 0;
    std::vector<Job> pending;
};
} // namespace glc::pair_detail
