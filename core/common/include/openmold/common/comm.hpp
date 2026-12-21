#pragma once

#include <openmold/common/types.hpp>
#include <vector>

#ifdef OPENMOLD_HAS_MPI
#include <mpi.h>
#endif

namespace openmold {

/**
 * Lightweight communicator & halo-exchange abstraction.
 * Compiles cleanly in both single-rank (no MPI) and multi-GPU MPI builds.
 */
class Communicator {
 public:
  Communicator() {
#ifdef OPENMOLD_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
      MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
      MPI_Comm_size(MPI_COMM_WORLD, &size_);
    }
#endif
  }

  int rank() const { return rank_; }
  int size() const { return size_; }
  bool is_root() const { return rank_ == 0; }

  Real allreduce_sum(Real local_val) const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      Real global_val = 0.0;
      MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      return global_val;
    }
#endif
    return local_val;
  }

  Real allreduce_max(Real local_val) const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      Real global_val = 0.0;
      MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      return global_val;
    }
#endif
    return local_val;
  }

  void barrier() const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      MPI_Barrier(MPI_COMM_WORLD);
    }
#endif
  }

 private:
  int rank_{0};
  int size_{1};
};

struct HaloExchangePlan {
  std::vector<int> neighbor_ranks;
  std::vector<std::vector<Index>> send_indices;
  std::vector<std::vector<Index>> recv_indices;
};

}  // namespace openmold
