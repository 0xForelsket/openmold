#pragma once

#include <openmold/linalg/sparse_matrix.hpp>
#include <algorithm>
#include <cmath>
#include <memory>

namespace openmold::linalg {

template <typename Scalar>
class Preconditioner {
 public:
  virtual ~Preconditioner() = default;
  // Solve M * z = r (approximating A * z = r).
  virtual void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const = 0;
};

template <typename Scalar>
class IdentityPreconditioner final : public Preconditioner<Scalar> {
 public:
  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override {
    Kokkos::deep_copy(z, r);
  }
};

/**
 * L1-Jacobi smoother: unconditionally convergent for SPD matrices and 100% GPU-parallel.
 */
template <typename Scalar>
class L1JacobiSmoother final : public Preconditioner<Scalar> {
 public:
  L1JacobiSmoother(const CSRMatrix<Scalar>& A, int sweeps = 2, Scalar omega = Scalar(1.0))
      : A_(A), sweeps_(sweeps), omega_(omega) {
    inv_l1_diag_ = View1D<Scalar>("l1_inv_diag", A.num_rows);
    auto rp = A.row_ptr;
    auto ci = A.col_idx;
    auto val = A.values;
    auto invd = inv_l1_diag_;
    Kokkos::parallel_for(
        "l1_jacobi::setup", A.num_rows, KOKKOS_LAMBDA(const Index i) {
          Scalar d = Scalar(0);
          Scalar off_sum = Scalar(0);
          for (Offset k = rp(i); k < rp(i + 1); ++k) {
            const Scalar a = val(k);
            if (ci(k) == i) {
              d = Kokkos::abs(a);
            } else {
              off_sum += Kokkos::abs(a);
            }
          }
          const Scalar l1 = (d > off_sum) ? d : (Scalar(0.5) * (d + off_sum));
          invd(i) = (l1 > Scalar(1e-30)) ? (Scalar(1) / l1) : Scalar(0);
        });
    tmp_ = View1D<Scalar>("l1_tmp", A.num_rows);
  }

  void smooth(const View1D<Scalar>& rhs, View1D<Scalar>& x, bool zero_initial_guess) const {
    auto invd = inv_l1_diag_;
    const Scalar om = omega_;
    if (zero_initial_guess) {
      Kokkos::parallel_for(
          "l1_jacobi::first", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            x(i) = om * invd(i) * rhs(i);
          });
      for (int s = 1; s < sweeps_; ++s) {
        A_.spmv(x, tmp_);
        auto t = tmp_;
        Kokkos::parallel_for(
            "l1_jacobi::sweep", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
              x(i) += om * invd(i) * (rhs(i) - t(i));
            });
      }
    } else {
      for (int s = 0; s < sweeps_; ++s) {
        A_.spmv(x, tmp_);
        auto t = tmp_;
        Kokkos::parallel_for(
            "l1_jacobi::sweep", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
              x(i) += om * invd(i) * (rhs(i) - t(i));
            });
      }
    }
  }

  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override {
    smooth(r, z, true);
  }

 private:
  CSRMatrix<Scalar> A_;
  int sweeps_{2};
  Scalar omega_{1.0};
  View1D<Scalar> inv_l1_diag_;
  mutable View1D<Scalar> tmp_;
};

/**
 * Polynomial Chebyshev smoother (1st kind) for D^{-1} A.
 * 100% GPU-parallel, symmetric (preserving SPD for PCG), and highly effective on
 * unstructured and anisotropic BLM meshes.
 */
template <typename Scalar>
class ChebyshevSmoother final : public Preconditioner<Scalar> {
 public:
  ChebyshevSmoother(
      const CSRMatrix<Scalar>& A,
      int degree = 2,
      Scalar eig_ratio = Scalar(0.25),
      int power_iters = 15)
      : A_(A), degree_(degree) {
    inv_diag_ = View1D<Scalar>("cheb_inv_diag", A.num_rows);
    auto d = A.diag;
    auto invd = inv_diag_;
    Kokkos::parallel_for(
        "cheb::inv_diag", A.num_rows, KOKKOS_LAMBDA(const Index i) {
          invd(i) = (Kokkos::abs(d(i)) > Scalar(1e-30)) ? (Scalar(1) / d(i)) : Scalar(0);
        });

    // Estimate lambda_max(D^{-1} A) via deterministic power iteration on device.
    View1D<Scalar> v("cheb_v", A.num_rows);
    View1D<Scalar> w("cheb_w", A.num_rows);
    Kokkos::parallel_for(
        "cheb::init_v", A.num_rows, KOKKOS_LAMBDA(const Index i) {
          // Deterministic pseudo-random sign/amplitude pattern to excite high modes.
          const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ 0x5bd1e995u;
          v(i) = Scalar(((h & 1023u) / 511.5) - 1.0);
        });
    Real nrm = l2_norm(v);
    if (nrm > 0.0) {
      const Scalar inv_nrm = static_cast<Scalar>(1.0 / nrm);
      Kokkos::parallel_for(
          "cheb::norm0", A.num_rows, KOKKOS_LAMBDA(const Index i) { v(i) *= inv_nrm; });
    }

    Real lam_est = 2.0;
    for (int it = 0; it < power_iters; ++it) {
      A_.spmv(v, w);
      Kokkos::parallel_for(
          "cheb::scale_invd", A.num_rows, KOKKOS_LAMBDA(const Index i) { w(i) *= invd(i); });
      const Real vw = dot_product(v, w);
      const Real wn = l2_norm(w);
      if (wn <= 1e-30) break;
      lam_est = std::max(std::abs(vw), 0.1);
      const Scalar inv_wn = static_cast<Scalar>(1.0 / wn);
      Kokkos::parallel_for(
          "cheb::next_v", A.num_rows, KOKKOS_LAMBDA(const Index i) { v(i) = w(i) * inv_wn; });
    }

    lambda_max_ = static_cast<Scalar>(1.1 * lam_est);
    lambda_min_ = eig_ratio * lambda_max_;
    r_buf_ = View1D<Scalar>("cheb_r", A.num_rows);
    p_buf_ = View1D<Scalar>("cheb_p", A.num_rows);
  }

  void smooth(const View1D<Scalar>& rhs, View1D<Scalar>& x, bool zero_initial_guess) const {
    const Scalar theta = Scalar(0.5) * (lambda_max_ + lambda_min_);
    const Scalar delta = Scalar(0.5) * (lambda_max_ - lambda_min_);
    const Scalar inv_theta = Scalar(1) / theta;
    const Scalar sigma1 = theta / delta;
    auto invd = inv_diag_;
    auto r = r_buf_;
    auto p = p_buf_;

    if (zero_initial_guess) {
      // k = 0: x_1 = (1/theta) D^{-1} rhs
      Kokkos::parallel_for(
          "cheb::step0_zero", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            const Scalar z = invd(i) * rhs(i);
            p(i) = inv_theta * z;
            x(i) = p(i);
          });
    } else {
      A_.residual(x, rhs, r);
      Kokkos::parallel_for(
          "cheb::step0", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            const Scalar z = invd(i) * r(i);
            p(i) = inv_theta * z;
            x(i) += p(i);
          });
    }

    Scalar rho = Scalar(1) / sigma1;
    for (int k = 1; k < degree_; ++k) {
      A_.residual(x, rhs, r);
      const Scalar rho_next = Scalar(1) / (Scalar(2) * sigma1 - rho);
      const Scalar c1 = rho_next * rho;
      const Scalar c2 = Scalar(2) * rho_next / delta;
      Kokkos::parallel_for(
          "cheb::stepk", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            p(i) = c1 * p(i) + c2 * invd(i) * r(i);
            x(i) += p(i);
          });
      rho = rho_next;
    }
  }

  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override {
    smooth(r, z, true);
  }

  Scalar lambda_max() const { return lambda_max_; }

 private:
  CSRMatrix<Scalar> A_;
  int degree_{2};
  Scalar lambda_min_{0.1};
  Scalar lambda_max_{2.0};
  View1D<Scalar> inv_diag_;
  mutable View1D<Scalar> r_buf_;
  mutable View1D<Scalar> p_buf_;
};

}  // namespace openmold::linalg
