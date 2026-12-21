#pragma once

#include <openmold/common/types.hpp>

#include <cstdint>
#include <functional>
#include <vector>

namespace openmold::cooling {

enum class CycleAccelerationMethod : uint8_t {
  Picard = 0,    ///< Baseline cycle-by-cycle fixed-point iteration: T^{k+1} = (1-b)*T^k + b*G(T^k).
  Aitken = 1,    ///< Vector Dynamic Aitken Delta^2 relaxation (Irons & Tuck 1969).
  Anderson = 2,  ///< Filtered Anderson Acceleration AA(m) with Pollock-Rebholz QR filtering.
};

struct MultiCycleOptions {
  CycleAccelerationMethod method{CycleAccelerationMethod::Anderson};
  int anderson_depth{2};          ///< History depth m for AA(m) (default AA(2) per spec).
  Real damping{1.0};              ///< Mixing/damping factor beta in (0, 1] (1.0 = undamped).
  Real max_cond{1e10};            ///< Pollock-Rebholz QR condition-number safeguard.
  Real min_angle_sin{1e-6};       ///< Minimum sine of column angle before dropping oldest column.
  Real aitken_omega_min{0.2};     ///< Lower safeguard for dynamic Aitken relaxation factor.
  Real aitken_omega_max{15.0};    ///< Upper safeguard for dynamic Aitken relaxation factor.

  Real tol_linf_K{0.5};           ///< Periodic convergence criterion max_i |G(T)_i - T_i| < tol [K].
  Real tol_l2_K{0.0};             ///< Optional RMS convergence tolerance (0 = disabled).
  int max_cycles{60};

  Real min_temp_K{200.0};         ///< Physical lower safety clamp [K].
  Real max_temp_K{1200.0};        ///< Physical upper safety clamp [K].
};

struct CycleDiagnostics {
  int cycle{0};                   ///< 1-indexed cycle number.
  Real residual_linf_K{0.0};      ///< ||G(T^k) - T^k||_inf [K].
  Real residual_l2_K{0.0};        ///< ||G(T^k) - T^k||_2 / sqrt(N) [K].
  Real gain_factor{1.0};          ///< AA optimization gain theta_k in [0,1], or Aitken omega_k.
  int active_depth{0};            ///< Active retained AA columns after QR filtering.
};

struct MultiCycleResult {
  bool converged{false};
  int cycles_run{0};
  Real final_residual_linf_K{0.0};
  Real final_residual_l2_K{0.0};
  std::vector<Real> converged_temp_K;
  std::vector<CycleDiagnostics> history;
};

/**
 * Multi-Cycle Mold Thermal Convergence Controller.
 *
 * Accelerates the cycle-to-cycle periodic mold temperature fixed-point operator
 *   T^{k+1} = G(T^k)
 * (where G runs one complete Fill + Pack + Cool + Mold-Open cycle) using:
 *   1. Baseline Picard iteration
 *   2. Vector Dynamic Aitken Delta^2 relaxation
 *   3. Filtered Anderson Acceleration AA(m) (default AA(2)) with Pollock-Rebholz
 *      QR angle & condition-number filtering (per research/math/FUNDAMENTAL_SPEEDUPS.md §4.1).
 *
 * Eliminates the 1-3 dominant slow bulk-steel thermal eigenmodes in 2-4 cycles instead of
 * 10-30 Picard cycles with zero approximation error (converges to the exact periodic fixed point).
 */
class MultiCycleController {
 public:
  explicit MultiCycleController(MultiCycleOptions opts = {});

  /// Reset internal acceleration history before starting a new multi-cycle solve.
  void reset();

  /// Compute the next cycle-start temperature iterate T^{k+1} from current input x_k
  /// and one-cycle output g_k = G(x_k). Populates optional diagnostics for this step.
  std::vector<Real> next_iterate(const std::vector<Real>& x_k,
                                 const std::vector<Real>& g_k,
                                 CycleDiagnostics* diag_out = nullptr);

  /// Drive full multi-cycle convergence until ||G(T) - T||_inf < tol_linf_K (and optional L2 tol)
  /// or max_cycles is reached.
  MultiCycleResult solve(
      const std::vector<Real>& initial_temp_K,
      const std::function<std::vector<Real>(const std::vector<Real>&)>& cycle_map);

  /// Convenience overload accepting a Kokkos device View1D<Real> for initial temperature.
  MultiCycleResult solve(
      const View1D<Real>& initial_temp_K,
      const std::function<std::vector<Real>(const std::vector<Real>&)>& cycle_map);

  const MultiCycleOptions& options() const noexcept { return opts_; }

 private:
  MultiCycleOptions opts_;
  int step_count_{0};

  // Dynamic Aitken state.
  Real aitken_omega_{1.0};
  std::vector<Real> prev_residual_;

  // Anderson Acceleration AA(m) rolling history of (g_j, f_j).
  std::vector<std::vector<Real>> g_hist_;
  std::vector<std::vector<Real>> f_hist_;
};

}  // namespace openmold::cooling
