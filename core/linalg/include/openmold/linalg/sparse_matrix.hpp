#pragma once

#include <openmold/common/comm.hpp>
#include <openmold/common/types.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace openmold::linalg {

// --- Device Vector Primitives (Kokkos portable) ---

template <typename Scalar>
void fill(View1D<Scalar>& x, Scalar val) {
  Kokkos::parallel_for(
      "linalg::fill", x.extent(0), KOKKOS_LAMBDA(const Index i) { x(i) = val; });
}

template <typename Scalar>
void copy(const View1D<Scalar>& src, View1D<Scalar>& dst) {
  Kokkos::deep_copy(dst, src);
}

template <typename DstScalar, typename SrcScalar>
void cast_vector(const View1D<SrcScalar>& src, View1D<DstScalar>& dst) {
  Kokkos::parallel_for(
      "linalg::cast_vector",
      src.extent(0),
      KOKKOS_LAMBDA(const Index i) { dst(i) = static_cast<DstScalar>(src(i)); });
}

template <typename Scalar>
Real dot_product(
    const View1D<Scalar>& x, const View1D<Scalar>& y, const Communicator& comm = {}) {
  Real local_sum = 0.0;
  Kokkos::parallel_reduce(
      "linalg::dot",
      x.extent(0),
      KOKKOS_LAMBDA(const Index i, Real& acc) {
        acc += static_cast<Real>(x(i)) * static_cast<Real>(y(i));
      },
      local_sum);
  return comm.allreduce_sum(local_sum);
}

template <typename Scalar>
Real l2_norm(const View1D<Scalar>& x, const Communicator& comm = {}) {
  return std::sqrt(std::max(0.0, dot_product(x, x, comm)));
}

// y = alpha * x + beta * y
template <typename Scalar>
void axpby(Scalar alpha, const View1D<Scalar>& x, Scalar beta, View1D<Scalar>& y) {
  Kokkos::parallel_for(
      "linalg::axpby",
      y.extent(0),
      KOKKOS_LAMBDA(const Index i) { y(i) = alpha * x(i) + beta * y(i); });
}

// y += alpha * x
template <typename Scalar>
void axpy(Scalar alpha, const View1D<Scalar>& x, View1D<Scalar>& y) {
  Kokkos::parallel_for(
      "linalg::axpy", y.extent(0), KOKKOS_LAMBDA(const Index i) { y(i) += alpha * x(i); });
}

// z = a * x + b * y
template <typename Scalar>
void waxpby(
    Scalar a, const View1D<Scalar>& x, Scalar b, const View1D<Scalar>& y, View1D<Scalar>& z) {
  Kokkos::parallel_for(
      "linalg::waxpby",
      z.extent(0),
      KOKKOS_LAMBDA(const Index i) { z(i) = a * x(i) + b * y(i); });
}

/**
 * Compressed Sparse Row (CSR) matrix stored in Kokkos device Views.
 * Supports FP64 and FP32 instantiations and zero-copy host/device construction.
 */
template <typename Scalar>
struct CSRMatrix {
  Index num_rows{0};
  Index num_cols{0};
  Offset nnz{0};

  View1D<Offset> row_ptr;
  View1D<Index> col_idx;
  View1D<Scalar> values;
  View1D<Scalar> diag;

  static CSRMatrix<Scalar> from_host(
      Index rows,
      Index cols,
      const std::vector<Offset>& h_rp,
      const std::vector<Index>& h_ci,
      const std::vector<Scalar>& h_val) {
    CSRMatrix<Scalar> A;
    A.num_rows = rows;
    A.num_cols = cols;
    A.nnz = static_cast<Offset>(h_ci.size());

    A.row_ptr = View1D<Offset>("csr_row_ptr", h_rp.size());
    A.col_idx = View1D<Index>("csr_col_idx", h_ci.size());
    A.values = View1D<Scalar>("csr_values", h_val.size());

    auto rp_m = Kokkos::create_mirror_view(A.row_ptr);
    auto ci_m = Kokkos::create_mirror_view(A.col_idx);
    auto val_m = Kokkos::create_mirror_view(A.values);
    for (size_t i = 0; i < h_rp.size(); ++i) rp_m(i) = h_rp[i];
    for (size_t i = 0; i < h_ci.size(); ++i) {
      ci_m(i) = h_ci[i];
      val_m(i) = h_val[i];
    }
    Kokkos::deep_copy(A.row_ptr, rp_m);
    Kokkos::deep_copy(A.col_idx, ci_m);
    Kokkos::deep_copy(A.values, val_m);
    A.extract_diagonal();
    return A;
  }

  void extract_diagonal() {
    diag = View1D<Scalar>("csr_diag", num_rows);
    auto rp = row_ptr;
    auto ci = col_idx;
    auto val = values;
    auto d = diag;
    Kokkos::parallel_for(
        "csr::extract_diag", num_rows, KOKKOS_LAMBDA(const Index i) {
          Scalar di = Scalar(0);
          for (Offset k = rp(i); k < rp(i + 1); ++k) {
            if (ci(k) == i) {
              di = val(k);
              break;
            }
          }
          d(i) = di;
        });
  }

  // y = A * x
  void spmv(const View1D<Scalar>& x, View1D<Scalar>& y) const {
    auto rp = row_ptr;
    auto ci = col_idx;
    auto val = values;
    Kokkos::parallel_for(
        "csr::spmv", num_rows, KOKKOS_LAMBDA(const Index i) {
          Scalar sum = Scalar(0);
          const Offset b = rp(i);
          const Offset e = rp(i + 1);
          for (Offset k = b; k < e; ++k) {
            sum += val(k) * x(ci(k));
          }
          y(i) = sum;
        });
  }

  // r = b - A * x
  void residual(const View1D<Scalar>& x, const View1D<Scalar>& b, View1D<Scalar>& r) const {
    auto rp = row_ptr;
    auto ci = col_idx;
    auto val = values;
    Kokkos::parallel_for(
        "csr::residual", num_rows, KOKKOS_LAMBDA(const Index i) {
          Scalar sum = Scalar(0);
          const Offset beg = rp(i);
          const Offset end = rp(i + 1);
          for (Offset k = beg; k < end; ++k) {
            sum += val(k) * x(ci(k));
          }
          r(i) = b(i) - sum;
        });
  }

  template <typename TargetScalar>
  CSRMatrix<TargetScalar> cast() const {
    CSRMatrix<TargetScalar> out;
    out.num_rows = num_rows;
    out.num_cols = num_cols;
    out.nnz = nnz;
    out.row_ptr = View1D<Offset>("csr_cast_rp", row_ptr.extent(0));
    out.col_idx = View1D<Index>("csr_cast_ci", col_idx.extent(0));
    out.values = View1D<TargetScalar>("csr_cast_val", values.extent(0));
    Kokkos::deep_copy(out.row_ptr, row_ptr);
    Kokkos::deep_copy(out.col_idx, col_idx);
    cast_vector(values, out.values);
    out.extract_diagonal();
    return out;
  }
};

/**
 * Block Compressed Sparse Row (BSR) matrix for coupled vector PDEs (e.g. 3x3 momentum
 * and 3x3 anisotropic structural FEM elasticity).
 */
template <typename Scalar, int BlockSize>
struct BSRMatrix {
  static constexpr int B = BlockSize;
  static constexpr int B2 = BlockSize * BlockSize;

  Index num_block_rows{0};
  Index num_block_cols{0};
  Offset num_blocks{0};

  View1D<Offset> row_ptr;
  View1D<Index> col_idx;
  // Block values stored contiguously: block k entry (bi, bj) at k * B2 + bi * B + bj
  View1D<Scalar> values;

  static BSRMatrix<Scalar, BlockSize> from_host(
      Index block_rows,
      Index block_cols,
      const std::vector<Offset>& h_rp,
      const std::vector<Index>& h_ci,
      const std::vector<Scalar>& h_val) {
    BSRMatrix<Scalar, BlockSize> A;
    A.num_block_rows = block_rows;
    A.num_block_cols = block_cols;
    A.num_blocks = static_cast<Offset>(h_ci.size());
    A.row_ptr = View1D<Offset>("bsr_rp", h_rp.size());
    A.col_idx = View1D<Index>("bsr_ci", h_ci.size());
    A.values = View1D<Scalar>("bsr_val", h_val.size());

    auto rp_m = Kokkos::create_mirror_view(A.row_ptr);
    auto ci_m = Kokkos::create_mirror_view(A.col_idx);
    auto val_m = Kokkos::create_mirror_view(A.values);
    for (size_t i = 0; i < h_rp.size(); ++i) rp_m(i) = h_rp[i];
    for (size_t i = 0; i < h_ci.size(); ++i) ci_m(i) = h_ci[i];
    for (size_t i = 0; i < h_val.size(); ++i) val_m(i) = h_val[i];
    Kokkos::deep_copy(A.row_ptr, rp_m);
    Kokkos::deep_copy(A.col_idx, ci_m);
    Kokkos::deep_copy(A.values, val_m);
    return A;
  }

  // y = A * x where x and y have length num_block_rows * B.
  void spmv(const View1D<Scalar>& x, View1D<Scalar>& y) const {
    auto rp = row_ptr;
    auto ci = col_idx;
    auto val = values;
    Kokkos::parallel_for(
        "bsr::spmv", num_block_rows, KOKKOS_LAMBDA(const Index br) {
          Scalar sum[B];
          for (int bi = 0; bi < B; ++bi) sum[bi] = Scalar(0);
          for (Offset k = rp(br); k < rp(br + 1); ++k) {
            const Index bc = ci(k);
            const Offset base = k * B2;
            const Index xbase = bc * B;
            for (int bi = 0; bi < B; ++bi) {
              Scalar row_acc = Scalar(0);
              for (int bj = 0; bj < B; ++bj) {
                row_acc += val(base + bi * B + bj) * x(xbase + bj);
              }
              sum[bi] += row_acc;
            }
          }
          const Index ybase = br * B;
          for (int bi = 0; bi < B; ++bi) y(ybase + bi) = sum[bi];
        });
  }
};

}  // namespace openmold::linalg
