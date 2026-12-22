#pragma once

#include <openmold/common/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef OPENMOLD_HAS_MPI
#include <mpi.h>
#endif

namespace openmold {

#ifdef OPENMOLD_HAS_MPI
template <typename Scalar>
inline MPI_Datatype mpi_datatype() {
  if constexpr (std::is_same_v<Scalar, double>) {
    return MPI_DOUBLE;
  } else if constexpr (std::is_same_v<Scalar, float>) {
    return MPI_FLOAT;
  } else if constexpr (std::is_same_v<Scalar, int32_t>) {
    return MPI_INT32_T;
  } else if constexpr (std::is_same_v<Scalar, int64_t>) {
    return MPI_INT64_T;
  } else if constexpr (std::is_same_v<Scalar, uint8_t>) {
    return MPI_UINT8_T;
  } else {
    static_assert(!std::is_same_v<Scalar, Scalar>, "Unsupported Scalar type for MPI");
    return MPI_BYTE;
  }
}
#endif

/**
 * Ghost-halo communication plan for a single MPI rank / subdomain.
 * Owned DOFs occupy [0, num_owned), and received ghost DOFs occupy [num_owned, num_total).
 * For neighbor k (rank neighbor_ranks[k]):
 *   - send_indices[k] lists local owned indices packed and sent to neighbor_ranks[k].
 *   - recv_indices[k] lists local ghost indices unpacked from neighbor_ranks[k].
 */
struct HaloExchangePlan {
  std::vector<int> neighbor_ranks;
  std::vector<std::vector<Index>> send_indices;
  std::vector<std::vector<Index>> recv_indices;
  Index num_owned{0};
  Index num_total{0};
};

class Communicator;

/**
 * Non-blocking MPI ghost-halo exchanger on Kokkos device Views (`View1D<Scalar>`).
 * Uses `Kokkos::parallel_for` device pack/unpack kernels and `MPI_Isend`/`MPI_Irecv`
 * + `MPI_Waitall` when `OPENMOLD_HAS_MPI` is defined and `comm.size() > 1`.
 * Supports split `exchange_begin` / `exchange_end` for compute-communication overlap.
 */
template <typename Scalar>
class HaloExchanger {
 public:
  HaloExchanger() = default;

  HaloExchanger(const Communicator& comm, const HaloExchangePlan& plan, int tag = 100);

  // Pack send buffers on device and post non-blocking MPI_Irecv / MPI_Isend.
  void exchange_begin(const View1D<Scalar>& vec) const;

  // Wait for MPI completion and unpack received ghost entries on device.
  void exchange_end(View1D<Scalar>& vec) const;

  // Blocking convenience wrapper: begin + end.
  void exchange(View1D<Scalar>& vec) const {
    exchange_begin(vec);
    exchange_end(vec);
  }

  int num_neighbors() const { return static_cast<int>(neighbor_ranks_.size()); }

 private:
  int rank_{0};
  int size_{1};
  int tag_{100};
  std::vector<int> neighbor_ranks_;
  std::vector<View1D<Index>> d_send_idx_;
  std::vector<View1D<Index>> d_recv_idx_;
  mutable std::vector<View1D<Scalar>> d_send_buf_;
  mutable std::vector<View1D<Scalar>> d_recv_buf_;
  mutable std::vector<typename View1D<Scalar>::host_mirror_type> h_send_buf_;
  mutable std::vector<typename View1D<Scalar>::host_mirror_type> h_recv_buf_;
#ifdef OPENMOLD_HAS_MPI
  MPI_Comm mpi_comm_{MPI_COMM_WORLD};
  mutable std::vector<MPI_Request> requests_;
#endif
};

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

#ifdef OPENMOLD_HAS_MPI
  explicit Communicator(MPI_Comm comm) : mpi_comm_(comm) {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
      MPI_Comm_rank(mpi_comm_, &rank_);
      MPI_Comm_size(mpi_comm_, &size_);
    }
  }

  MPI_Comm raw() const { return mpi_comm_; }
#endif

  int rank() const { return rank_; }
  int size() const { return size_; }
  bool is_root() const { return rank_ == 0; }

  Real allreduce_sum(Real local_val) const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      Real global_val = 0.0;
      MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, mpi_comm_);
      return global_val;
    }
#endif
    return local_val;
  }

  Real allreduce_max(Real local_val) const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      Real global_val = 0.0;
      MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MAX, mpi_comm_);
      return global_val;
    }
#endif
    return local_val;
  }

  Real allreduce_min(Real local_val) const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      Real global_val = 0.0;
      MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MIN, mpi_comm_);
      return global_val;
    }
#endif
    return local_val;
  }

  void barrier() const {
#ifdef OPENMOLD_HAS_MPI
    if (size_ > 1) {
      MPI_Barrier(mpi_comm_);
    }
#endif
  }

  // One-shot non-blocking ghost-halo exchange on a Kokkos device View.
  template <typename Scalar>
  void exchange_halo(const HaloExchangePlan& plan, View1D<Scalar>& vec, int tag = 100) const {
    if (size_ <= 1 || plan.neighbor_ranks.empty()) return;
    HaloExchanger<Scalar> exchanger(*this, plan, tag);
    exchanger.exchange(vec);
  }

 private:
  int rank_{0};
  int size_{1};
#ifdef OPENMOLD_HAS_MPI
  MPI_Comm mpi_comm_{MPI_COMM_WORLD};
#endif
};

template <typename Scalar>
HaloExchanger<Scalar>::HaloExchanger(
    const Communicator& comm, const HaloExchangePlan& plan, int tag)
    : rank_(comm.rank()),
      size_(comm.size()),
      tag_(tag),
      neighbor_ranks_(plan.neighbor_ranks) {
#ifdef OPENMOLD_HAS_MPI
  mpi_comm_ = comm.raw();
#endif
  const size_t n_nbr = neighbor_ranks_.size();
  if (plan.send_indices.size() != n_nbr || plan.recv_indices.size() != n_nbr) {
    throw std::invalid_argument("HaloExchanger: send/recv index lists must match neighbor_ranks");
  }
  d_send_idx_.resize(n_nbr);
  d_recv_idx_.resize(n_nbr);
  d_send_buf_.resize(n_nbr);
  d_recv_buf_.resize(n_nbr);
  h_send_buf_.resize(n_nbr);
  h_recv_buf_.resize(n_nbr);

  for (size_t p = 0; p < n_nbr; ++p) {
    const size_t ns = plan.send_indices[p].size();
    const size_t nr = plan.recv_indices[p].size();
    d_send_idx_[p] = View1D<Index>("halo_send_idx", ns);
    d_recv_idx_[p] = View1D<Index>("halo_recv_idx", nr);
    d_send_buf_[p] = View1D<Scalar>("halo_send_buf", ns);
    d_recv_buf_[p] = View1D<Scalar>("halo_recv_buf", nr);
    h_send_buf_[p] = Kokkos::create_mirror_view(d_send_buf_[p]);
    h_recv_buf_[p] = Kokkos::create_mirror_view(d_recv_buf_[p]);

    auto s_m = Kokkos::create_mirror_view(d_send_idx_[p]);
    for (size_t k = 0; k < ns; ++k) s_m(k) = plan.send_indices[p][k];
    Kokkos::deep_copy(d_send_idx_[p], s_m);

    auto r_m = Kokkos::create_mirror_view(d_recv_idx_[p]);
    for (size_t k = 0; k < nr; ++k) r_m(k) = plan.recv_indices[p][k];
    Kokkos::deep_copy(d_recv_idx_[p], r_m);
  }
}

template <typename Scalar>
void HaloExchanger<Scalar>::exchange_begin(const View1D<Scalar>& vec) const {
  if (size_ <= 1 || neighbor_ranks_.empty()) return;
  const size_t n_nbr = neighbor_ranks_.size();

  // Pack all outgoing halo entries on device.
  for (size_t p = 0; p < n_nbr; ++p) {
    const size_t ns = d_send_idx_[p].extent(0);
    if (ns == 0) continue;
    auto idx = d_send_idx_[p];
    auto buf = d_send_buf_[p];
    Kokkos::parallel_for(
        "halo::pack", ns, KOKKOS_LAMBDA(const Index k) { buf(k) = vec(idx(k)); });
  }
  Kokkos::fence();

#ifdef OPENMOLD_HAS_MPI
  requests_.clear();
  requests_.reserve(2 * n_nbr);
  const MPI_Datatype dtype = mpi_datatype<Scalar>();

  // Post all non-blocking receives first.
  for (size_t p = 0; p < n_nbr; ++p) {
    const int nr = static_cast<int>(d_recv_buf_[p].extent(0));
    if (nr == 0) continue;
    MPI_Request req = MPI_REQUEST_NULL;
    MPI_Irecv(h_recv_buf_[p].data(), nr, dtype, neighbor_ranks_[p], tag_, mpi_comm_, &req);
    requests_.push_back(req);
  }

  // Copy packed device send buffers to host mirror (zero-copy on HostSpace) and post sends.
  for (size_t p = 0; p < n_nbr; ++p) {
    const int ns = static_cast<int>(d_send_buf_[p].extent(0));
    if (ns == 0) continue;
    Kokkos::deep_copy(h_send_buf_[p], d_send_buf_[p]);
    MPI_Request req = MPI_REQUEST_NULL;
    MPI_Isend(h_send_buf_[p].data(), ns, dtype, neighbor_ranks_[p], tag_, mpi_comm_, &req);
    requests_.push_back(req);
  }
#else
  (void)rank_;
  (void)tag_;
#endif
}

template <typename Scalar>
void HaloExchanger<Scalar>::exchange_end(View1D<Scalar>& vec) const {
  if (size_ <= 1 || neighbor_ranks_.empty()) return;
#ifdef OPENMOLD_HAS_MPI
  if (!requests_.empty()) {
    MPI_Waitall(static_cast<int>(requests_.size()), requests_.data(), MPI_STATUSES_IGNORE);
    requests_.clear();
  }
  const size_t n_nbr = neighbor_ranks_.size();
  for (size_t p = 0; p < n_nbr; ++p) {
    const size_t nr = d_recv_idx_[p].extent(0);
    if (nr == 0) continue;
    Kokkos::deep_copy(d_recv_buf_[p], h_recv_buf_[p]);
    auto idx = d_recv_idx_[p];
    auto buf = d_recv_buf_[p];
    Kokkos::parallel_for(
        "halo::unpack", nr, KOKKOS_LAMBDA(const Index k) { vec(idx(k)) = buf(k); });
  }
  Kokkos::fence();
#else
  (void)vec;
#endif
}

/**
 * Multi-domain ghost-halo simulator for single-rank CI verification of distributed
 * domain decomposition, halo pack/unpack exchange, distributed SpMV, and distributed PCG.
 *
 * Partitions a global CSR system into `num_partitions` virtual MPI ranks with exact
 * owned + 1-ring ghost local numbering and symmetric matched send/recv halo plans.
 */
class LocalPartitionedHalo {
 public:
  struct Domain {
    int rank{0};
    Index num_owned{0};
    Index num_ghost{0};
    Index num_total{0};
    std::vector<Index> local_to_global;  // [0..num_owned) owned, [num_owned..num_total) ghost
    HaloExchangePlan plan;

    // Device-cached halo index lists & pack/unpack buffers.
    std::vector<View1D<Index>> d_send_idx;
    std::vector<View1D<Index>> d_recv_idx;
    mutable std::vector<View1D<Real>> d_send_buf;

    // Partition-local CSR matrix (num_owned rows x num_total cols).
    View1D<Offset> row_ptr;
    View1D<Index> col_idx;
    View1D<Real> values;
    View1D<Real> diag;
  };

  LocalPartitionedHalo() = default;

  static LocalPartitionedHalo build_from_host_csr(
      Index global_rows,
      const std::vector<Offset>& global_rp,
      const std::vector<Index>& global_ci,
      const std::vector<Real>& global_val,
      int num_partitions,
      const std::vector<int>& explicit_owner = {}) {
    if (global_rows <= 0 || num_partitions <= 0) {
      throw std::invalid_argument("LocalPartitionedHalo: global_rows and num_partitions must be > 0");
    }
    if (static_cast<Index>(global_rp.size()) != global_rows + 1) {
      throw std::invalid_argument("LocalPartitionedHalo: global_rp size mismatch");
    }

    LocalPartitionedHalo halo;
    halo.global_rows_ = global_rows;
    halo.num_partitions_ = num_partitions;
    halo.global_owner_.resize(static_cast<size_t>(global_rows));
    halo.global_to_owned_local_.assign(static_cast<size_t>(global_rows), -1);

    if (!explicit_owner.empty()) {
      if (static_cast<Index>(explicit_owner.size()) != global_rows) {
        throw std::invalid_argument("LocalPartitionedHalo: explicit_owner size mismatch");
      }
      for (Index i = 0; i < global_rows; ++i) {
        if (explicit_owner[static_cast<size_t>(i)] < 0 ||
            explicit_owner[static_cast<size_t>(i)] >= num_partitions) {
          throw std::out_of_range("LocalPartitionedHalo: invalid partition owner ID");
        }
        halo.global_owner_[static_cast<size_t>(i)] = explicit_owner[static_cast<size_t>(i)];
      }
    } else {
      for (Index i = 0; i < global_rows; ++i) {
        halo.global_owner_[static_cast<size_t>(i)] =
            static_cast<int>((static_cast<int64_t>(i) * num_partitions) / global_rows);
      }
    }

    halo.domains_.resize(static_cast<size_t>(num_partitions));
    for (int p = 0; p < num_partitions; ++p) {
      halo.domains_[static_cast<size_t>(p)].rank = p;
    }

    // 1. Assign owned local indices per partition.
    for (Index g = 0; g < global_rows; ++g) {
      const int p = halo.global_owner_[static_cast<size_t>(g)];
      Domain& dom = halo.domains_[static_cast<size_t>(p)];
      const Index lid = static_cast<Index>(dom.local_to_global.size());
      halo.global_to_owned_local_[static_cast<size_t>(g)] = lid;
      dom.local_to_global.push_back(g);
    }
    for (int p = 0; p < num_partitions; ++p) {
      Domain& dom = halo.domains_[static_cast<size_t>(p)];
      dom.num_owned = static_cast<Index>(dom.local_to_global.size());
    }

    // 2. Discover 1-ring ghost dependencies grouped by owning neighbor rank (sorted by global ID).
    // recv_globals[p][q] = sorted unique global indices owned by q needed as ghosts on p.
    std::vector<std::map<int, std::vector<Index>>> recv_globals(
        static_cast<size_t>(num_partitions));

    for (int p = 0; p < num_partitions; ++p) {
      const Domain& dom = halo.domains_[static_cast<size_t>(p)];
      auto& rg = recv_globals[static_cast<size_t>(p)];
      for (Index lid = 0; lid < dom.num_owned; ++lid) {
        const Index g_row = dom.local_to_global[static_cast<size_t>(lid)];
        for (Offset k = global_rp[static_cast<size_t>(g_row)];
             k < global_rp[static_cast<size_t>(g_row) + 1];
             ++k) {
          const Index g_col = global_ci[static_cast<size_t>(k)];
          const int q = halo.global_owner_[static_cast<size_t>(g_col)];
          if (q != p) {
            rg[q].push_back(g_col);
          }
        }
      }
      for (auto& [q, vec] : rg) {
        std::sort(vec.begin(), vec.end());
        vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
      }
    }

    // Collect symmetric neighbor sets so send/recv pairs align identically across ranks.
    std::vector<std::map<int, std::vector<Index>>> send_globals(
        static_cast<size_t>(num_partitions));
    for (int p = 0; p < num_partitions; ++p) {
      for (const auto& [q, g_list] : recv_globals[static_cast<size_t>(p)]) {
        send_globals[static_cast<size_t>(q)][p] = g_list;
      }
    }

    // 3. Assign ghost local indices and build HaloExchangePlan + local CSR per domain.
    for (int p = 0; p < num_partitions; ++p) {
      Domain& dom = halo.domains_[static_cast<size_t>(p)];
      std::unordered_map<Index, Index> g2l;
      g2l.reserve(static_cast<size_t>(dom.num_owned) * 2 + 16);
      for (Index lid = 0; lid < dom.num_owned; ++lid) {
        g2l[dom.local_to_global[static_cast<size_t>(lid)]] = lid;
      }

      // Union of neighbor ranks we either send to or receive from.
      std::vector<int> nbrs;
      for (const auto& [q, _] : recv_globals[static_cast<size_t>(p)]) nbrs.push_back(q);
      for (const auto& [q, _] : send_globals[static_cast<size_t>(p)]) nbrs.push_back(q);
      std::sort(nbrs.begin(), nbrs.end());
      nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());

      dom.plan.neighbor_ranks = nbrs;
      dom.plan.send_indices.resize(nbrs.size());
      dom.plan.recv_indices.resize(nbrs.size());

      for (size_t ni = 0; ni < nbrs.size(); ++ni) {
        const int q = nbrs[ni];
        auto it_r = recv_globals[static_cast<size_t>(p)].find(q);
        if (it_r != recv_globals[static_cast<size_t>(p)].end()) {
          for (Index g : it_r->second) {
            const Index ghost_lid = static_cast<Index>(dom.local_to_global.size());
            dom.local_to_global.push_back(g);
            g2l[g] = ghost_lid;
            dom.plan.recv_indices[ni].push_back(ghost_lid);
          }
        }
        auto it_s = send_globals[static_cast<size_t>(p)].find(q);
        if (it_s != send_globals[static_cast<size_t>(p)].end()) {
          for (Index g : it_s->second) {
            dom.plan.send_indices[ni].push_back(halo.global_to_owned_local_[static_cast<size_t>(g)]);
          }
        }
      }

      dom.num_total = static_cast<Index>(dom.local_to_global.size());
      dom.num_ghost = dom.num_total - dom.num_owned;
      dom.plan.num_owned = dom.num_owned;
      dom.plan.num_total = dom.num_total;

      // Upload halo pack/unpack index views to device.
      dom.d_send_idx.resize(nbrs.size());
      dom.d_recv_idx.resize(nbrs.size());
      dom.d_send_buf.resize(nbrs.size());
      for (size_t ni = 0; ni < nbrs.size(); ++ni) {
        const size_t ns = dom.plan.send_indices[ni].size();
        const size_t nr = dom.plan.recv_indices[ni].size();
        dom.d_send_idx[ni] = View1D<Index>("sim_halo_sidx", ns);
        dom.d_recv_idx[ni] = View1D<Index>("sim_halo_ridx", nr);
        dom.d_send_buf[ni] = View1D<Real>("sim_halo_sbuf", ns);
        auto sm = Kokkos::create_mirror_view(dom.d_send_idx[ni]);
        for (size_t k = 0; k < ns; ++k) sm(k) = dom.plan.send_indices[ni][k];
        Kokkos::deep_copy(dom.d_send_idx[ni], sm);
        auto rm = Kokkos::create_mirror_view(dom.d_recv_idx[ni]);
        for (size_t k = 0; k < nr; ++k) rm(k) = dom.plan.recv_indices[ni][k];
        Kokkos::deep_copy(dom.d_recv_idx[ni], rm);
      }

      // Build partition-local CSR (owned rows, local+ghost column indices).
      std::vector<Offset> l_rp(static_cast<size_t>(dom.num_owned) + 1, 0);
      std::vector<Index> l_ci;
      std::vector<Real> l_val;
      std::vector<Real> l_diag(static_cast<size_t>(dom.num_owned), 0.0);
      for (Index lid = 0; lid < dom.num_owned; ++lid) {
        const Index g_row = dom.local_to_global[static_cast<size_t>(lid)];
        for (Offset k = global_rp[static_cast<size_t>(g_row)];
             k < global_rp[static_cast<size_t>(g_row) + 1];
             ++k) {
          const Index g_col = global_ci[static_cast<size_t>(k)];
          const Real v = global_val[static_cast<size_t>(k)];
          const Index l_col = g2l.at(g_col);
          l_ci.push_back(l_col);
          l_val.push_back(v);
          if (l_col == lid) l_diag[static_cast<size_t>(lid)] = v;
        }
        l_rp[static_cast<size_t>(lid) + 1] = static_cast<Offset>(l_ci.size());
      }

      dom.row_ptr = View1D<Offset>("part_rp", l_rp.size());
      dom.col_idx = View1D<Index>("part_ci", l_ci.size());
      dom.values = View1D<Real>("part_val", l_val.size());
      dom.diag = View1D<Real>("part_diag", l_diag.size());

      auto rpm = Kokkos::create_mirror_view(dom.row_ptr);
      for (size_t i = 0; i < l_rp.size(); ++i) rpm(i) = l_rp[i];
      Kokkos::deep_copy(dom.row_ptr, rpm);

      auto cim = Kokkos::create_mirror_view(dom.col_idx);
      auto valm = Kokkos::create_mirror_view(dom.values);
      for (size_t i = 0; i < l_ci.size(); ++i) {
        cim(i) = l_ci[i];
        valm(i) = l_val[i];
      }
      Kokkos::deep_copy(dom.col_idx, cim);
      Kokkos::deep_copy(dom.values, valm);

      auto dm = Kokkos::create_mirror_view(dom.diag);
      for (size_t i = 0; i < l_diag.size(); ++i) dm(i) = l_diag[i];
      Kokkos::deep_copy(dom.diag, dm);
    }

    return halo;
  }

  int num_partitions() const { return num_partitions_; }
  Index global_rows() const { return global_rows_; }
  const Domain& domain(int p) const { return domains_.at(static_cast<size_t>(p)); }
  const std::vector<int>& global_owner() const { return global_owner_; }

  std::vector<View1D<Real>> allocate_vectors(const std::string& label = "part_vec") const {
    std::vector<View1D<Real>> vecs(static_cast<size_t>(num_partitions_));
    for (int p = 0; p < num_partitions_; ++p) {
      vecs[static_cast<size_t>(p)] =
          View1D<Real>(label + "_p" + std::to_string(p), domains_[static_cast<size_t>(p)].num_total);
    }
    return vecs;
  }

  void scatter_from_global(
      const View1D<Real>& global_vec, std::vector<View1D<Real>>& domain_vecs) const {
    auto g_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, global_vec);
    for (int p = 0; p < num_partitions_; ++p) {
      const Domain& dom = domains_[static_cast<size_t>(p)];
      auto d_h = Kokkos::create_mirror_view(domain_vecs[static_cast<size_t>(p)]);
      for (Index lid = 0; lid < dom.num_owned; ++lid) {
        d_h(lid) = g_h(dom.local_to_global[static_cast<size_t>(lid)]);
      }
      for (Index lid = dom.num_owned; lid < dom.num_total; ++lid) {
        d_h(lid) = 0.0;
      }
      Kokkos::deep_copy(domain_vecs[static_cast<size_t>(p)], d_h);
    }
  }

  void gather_to_global(
      const std::vector<View1D<Real>>& domain_vecs, View1D<Real>& global_vec) const {
    auto g_h = Kokkos::create_mirror_view(global_vec);
    for (int p = 0; p < num_partitions_; ++p) {
      const Domain& dom = domains_[static_cast<size_t>(p)];
      auto d_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, domain_vecs[static_cast<size_t>(p)]);
      for (Index lid = 0; lid < dom.num_owned; ++lid) {
        g_h(dom.local_to_global[static_cast<size_t>(lid)]) = d_h(lid);
      }
    }
    Kokkos::deep_copy(global_vec, g_h);
  }

  // Simulated non-blocking halo exchange across all partitions using device pack/unpack kernels.
  void exchange_halo(std::vector<View1D<Real>>& domain_vecs) const {
    // Phase 1: Every rank packs outgoing owned values into its per-neighbor send buffers.
    for (int p = 0; p < num_partitions_; ++p) {
      const Domain& dom = domains_[static_cast<size_t>(p)];
      const auto& vec = domain_vecs[static_cast<size_t>(p)];
      for (size_t ni = 0; ni < dom.plan.neighbor_ranks.size(); ++ni) {
        const size_t ns = dom.d_send_idx[ni].extent(0);
        if (ns == 0) continue;
        auto idx = dom.d_send_idx[ni];
        auto buf = dom.d_send_buf[ni];
        Kokkos::parallel_for(
            "sim_halo::pack", ns, KOKKOS_LAMBDA(const Index k) { buf(k) = vec(idx(k)); });
      }
    }
    Kokkos::fence();

    // Phase 2: Every rank unpacks received buffers from neighbor q into its ghost slots.
    for (int p = 0; p < num_partitions_; ++p) {
      const Domain& dom = domains_[static_cast<size_t>(p)];
      auto& vec = domain_vecs[static_cast<size_t>(p)];
      for (size_t ni = 0; ni < dom.plan.neighbor_ranks.size(); ++ni) {
        const size_t nr = dom.d_recv_idx[ni].extent(0);
        if (nr == 0) continue;
        const int q = dom.plan.neighbor_ranks[ni];
        const Domain& q_dom = domains_[static_cast<size_t>(q)];
        // Find neighbor slot for p in q_dom.
        size_t q_slot = 0;
        while (q_slot < q_dom.plan.neighbor_ranks.size() &&
               q_dom.plan.neighbor_ranks[q_slot] != p) {
          ++q_slot;
        }
        auto r_idx = dom.d_recv_idx[ni];
        auto s_buf = q_dom.d_send_buf[q_slot];
        Kokkos::parallel_for(
            "sim_halo::unpack", nr, KOKKOS_LAMBDA(const Index k) { vec(r_idx(k)) = s_buf(k); });
      }
    }
    Kokkos::fence();
  }

  // Distributed ghost-halo SpMV: y_p = A_p * x_p (owned rows) after exchanging x_p halos.
  void spmv(std::vector<View1D<Real>>& x_domains, std::vector<View1D<Real>>& y_domains) const {
    exchange_halo(x_domains);
    for (int p = 0; p < num_partitions_; ++p) {
      const Domain& dom = domains_[static_cast<size_t>(p)];
      auto rp = dom.row_ptr;
      auto ci = dom.col_idx;
      auto val = dom.values;
      auto x = x_domains[static_cast<size_t>(p)];
      auto y = y_domains[static_cast<size_t>(p)];
      Kokkos::parallel_for(
          "sim_halo::spmv", dom.num_owned, KOKKOS_LAMBDA(const Index i) {
            Real sum = 0.0;
            for (Offset k = rp(i); k < rp(i + 1); ++k) {
              sum += val(k) * x(ci(k));
            }
            y(i) = sum;
          });
    }
    Kokkos::fence();
  }

  // Distributed owned-only inner product (simulating MPI_Allreduce(MPI_SUM)).
  Real dot_product(
      const std::vector<View1D<Real>>& x_domains,
      const std::vector<View1D<Real>>& y_domains) const {
    Real global_sum = 0.0;
    for (int p = 0; p < num_partitions_; ++p) {
      const Domain& dom = domains_[static_cast<size_t>(p)];
      auto x = x_domains[static_cast<size_t>(p)];
      auto y = y_domains[static_cast<size_t>(p)];
      Real local_sum = 0.0;
      Kokkos::parallel_reduce(
          "sim_halo::dot",
          dom.num_owned,
          KOKKOS_LAMBDA(const Index i, Real& acc) { acc += x(i) * y(i); },
          local_sum);
      global_sum += local_sum;
    }
    return global_sum;
  }

  Real l2_norm(const std::vector<View1D<Real>>& x_domains) const {
    return std::sqrt(std::max(0.0, dot_product(x_domains, x_domains)));
  }

  // Distributed Jacobi-preconditioned Conjugate Gradient using halo SpMV + global reductions.
  int solve_pcg_jacobi(
      const std::vector<View1D<Real>>& b_domains,
      std::vector<View1D<Real>>& x_domains,
      Real rel_tol = 1e-12,
      int max_iters = 500,
      Real* out_rel_res = nullptr) const {
    auto r = allocate_vectors("dpcg_r");
    auto z = allocate_vectors("dpcg_z");
    auto p = allocate_vectors("dpcg_p");
    auto Ap = allocate_vectors("dpcg_Ap");

    // r = b - A*x
    spmv(x_domains, Ap);
    for (int d = 0; d < num_partitions_; ++d) {
      const Index n = domains_[static_cast<size_t>(d)].num_owned;
      auto rd = r[static_cast<size_t>(d)];
      auto bd = b_domains[static_cast<size_t>(d)];
      auto apd = Ap[static_cast<size_t>(d)];
      Kokkos::parallel_for(
          "dpcg::r0", n, KOKKOS_LAMBDA(const Index i) { rd(i) = bd(i) - apd(i); });
    }

    const Real b_norm = std::max(l2_norm(b_domains), 1e-300);
    Real rn = l2_norm(r);
    if (rn / b_norm <= rel_tol) {
      if (out_rel_res) *out_rel_res = rn / b_norm;
      return 0;
    }

    auto apply_diag_precond = [&](const std::vector<View1D<Real>>& in,
                                  std::vector<View1D<Real>>& out) {
      for (int d = 0; d < num_partitions_; ++d) {
        const Domain& dom = domains_[static_cast<size_t>(d)];
        auto diag = dom.diag;
        auto iv = in[static_cast<size_t>(d)];
        auto ov = out[static_cast<size_t>(d)];
        Kokkos::parallel_for(
            "dpcg::jacobi", dom.num_owned, KOKKOS_LAMBDA(const Index i) {
              const Real di = diag(i);
              ov(i) = (Kokkos::abs(di) > 1e-30) ? (iv(i) / di) : 0.0;
            });
      }
    };

    apply_diag_precond(r, z);
    for (int d = 0; d < num_partitions_; ++d) {
      Kokkos::deep_copy(p[static_cast<size_t>(d)], z[static_cast<size_t>(d)]);
    }
    Real rz = dot_product(r, z);

    int it = 0;
    for (it = 1; it <= max_iters; ++it) {
      spmv(p, Ap);
      const Real pAp = dot_product(p, Ap);
      if (std::abs(pAp) <= 1e-300) break;

      const Real alpha = rz / pAp;
      for (int d = 0; d < num_partitions_; ++d) {
        const Index n = domains_[static_cast<size_t>(d)].num_owned;
        auto xd = x_domains[static_cast<size_t>(d)];
        auto pd = p[static_cast<size_t>(d)];
        auto rd = r[static_cast<size_t>(d)];
        auto apd = Ap[static_cast<size_t>(d)];
        Kokkos::parallel_for(
            "dpcg::xr", n, KOKKOS_LAMBDA(const Index i) {
              xd(i) += alpha * pd(i);
              rd(i) -= alpha * apd(i);
            });
      }

      rn = l2_norm(r);
      if (rn / b_norm <= rel_tol) {
        if (out_rel_res) *out_rel_res = rn / b_norm;
        return it;
      }

      apply_diag_precond(r, z);
      const Real rz_new = dot_product(r, z);
      const Real beta = (std::abs(rz) > 1e-300) ? (rz_new / rz) : 0.0;
      for (int d = 0; d < num_partitions_; ++d) {
        const Index n = domains_[static_cast<size_t>(d)].num_owned;
        auto pd = p[static_cast<size_t>(d)];
        auto zd = z[static_cast<size_t>(d)];
        Kokkos::parallel_for(
            "dpcg::p", n, KOKKOS_LAMBDA(const Index i) { pd(i) = zd(i) + beta * pd(i); });
      }
      rz = rz_new;
    }

    if (out_rel_res) *out_rel_res = rn / b_norm;
    return it;
  }

 private:
  Index global_rows_{0};
  int num_partitions_{0};
  std::vector<int> global_owner_;
  std::vector<Index> global_to_owned_local_;
  std::vector<Domain> domains_;
};

}  // namespace openmold
