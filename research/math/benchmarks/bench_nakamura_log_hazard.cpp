// Benchmark 5 (Bonus from @math-literature): Exact Analytic Log-Hazard Reduction for
// Nakamura Semi-Crystalline Kinetics vs Forward Euler, Heun RK2, and Backward Euler.
//
// Nakamura ODE (PA66 / PP spherulitic crystallization, Avrami index n_A = 3):
//   d(chi)/dt = n_A * K(T) * (1 - chi) * [-ln(1 - chi)]^((n_A - 1) / n_A)
// Exact Log-Hazard Transformation:
//   u := [-ln(1 - chi)]^(1 / n_A)  ==>  du/dt = K(T),  chi = 1 - exp(-u^n_A).
// Eliminates the chi -> 0^+ derivative blowup, guarantees chi in [0, 1) unconditionally,
// and achieves 2nd-order (midpoint/trapezoidal) accuracy on K(T) with ZERO sub-stepping!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

// Representative non-isothermal PA66 crystallization rate K(T) [1/s] (Hoffman-Lauritzen bell curve)
// Peaks around T_peak = 455 K (~182 C) with K_max = 1.2 s^-1, zero above T_m = 535 K or below Tg = 323 K.
double nakamura_K(double T) {
  if (T <= 325.0 || T >= 530.0) return 0.0;
  const double dT = (T - 455.0) / 28.0;
  return 1.2 * std::exp(-0.5 * dT * dT);
}

// Realistic injection-molded cooling curve: 540 K -> 350 K over 12 s
double cooling_T(double t) {
  return 350.0 + 190.0 * std::exp(-0.18 * t);
}

double nakamura_rhs(double chi, double T, double nA) {
  const double c = std::clamp(chi, 0.0, 1.0 - 1e-15);
  const double ml = std::max(-std::log(1.0 - c), 0.0);
  if (ml <= 0.0) return 0.0;
  return nA * nakamura_K(T) * (1.0 - c) * std::pow(ml, (nA - 1.0) / nA);
}

struct KinRes {
  std::vector<double> chi_1s;
  bool overshot{false};
  bool stalled_at_zero{false};
};

// Reference via Exact Log-Hazard quadrature at dt = 1e-5 s
KinRes run_log_hazard(double T_end, double dt, double nA) {
  const int n = static_cast<int>(std::llround(T_end / dt));
  double u = 0.0;
  KinRes r;
  int next_s = 1;
  for (int i = 1; i <= n; ++i) {
    const double t0 = (i - 1) * dt;
    const double t1 = i * dt;
    // Trapezoidal rule on du/dt = K(T(t)) -> O(dt^2), zero singularity, exact for constant T!
    u += 0.5 * dt * (nakamura_K(cooling_T(t0)) + nakamura_K(cooling_T(t1)));
    const double chi = 1.0 - std::exp(-std::pow(u, nA));
    if (chi < 0.0 || chi > 1.0) r.overshot = true;
    if (t1 >= next_s - 1e-9 && next_s <= 12) {
      r.chi_1s.push_back(chi);
      next_s++;
    }
  }
  return r;
}

KinRes run_rk2_direct(double T_end, double dt, double nA, double chi_seed = 1e-6) {
  const int n = static_cast<int>(std::llround(T_end / dt));
  double chi = chi_seed;  // Direct ODE MUST be seeded with arbitrary eps > 0 or it stalls at chi=0!
  KinRes r;
  int next_s = 1;
  for (int i = 1; i <= n; ++i) {
    const double t0 = (i - 1) * dt;
    const double t1 = i * dt;
    const double k1 = nakamura_rhs(chi, cooling_T(t0), nA);
    const double chi_p = chi + dt * k1;
    if (chi_p > 1.0 || chi_p < 0.0) r.overshot = true;
    const double k2 = nakamura_rhs(std::clamp(chi_p, 0.0, 1.0 - 1e-15), cooling_T(t1), nA);
    chi = chi + 0.5 * dt * (k1 + k2);
    if (chi > 1.0 || chi < 0.0) {
      r.overshot = true;
      chi = std::clamp(chi, 0.0, 1.0 - 1e-15);
    }
    if (t1 >= next_s - 1e-9 && next_s <= 12) {
      r.chi_1s.push_back(chi);
      next_s++;
    }
  }
  if (chi < 1e-3) r.stalled_at_zero = true;
  return r;
}

KinRes run_be_direct(double T_end, double dt, double nA, double chi_seed = 1e-6) {
  const int n = static_cast<int>(std::llround(T_end / dt));
  double chi = chi_seed;
  KinRes r;
  int next_s = 1;
  for (int i = 1; i <= n; ++i) {
    const double t1 = i * dt;
    const double T1 = cooling_T(t1);
    // Fixed-point / damped Newton solve of chi_new - dt * f(chi_new, T1) = chi
    double x = chi;
    for (int it = 0; it < 30; ++it) {
      const double fx = x - dt * nakamura_rhs(x, T1, nA) - chi;
      const double eps = 1e-8;
      const double xp = std::min(x + eps, 1.0 - 1e-14);
      const double dfx = (xp - dt * nakamura_rhs(xp, T1, nA) - chi - fx) / std::max(xp - x, 1e-15);
      if (std::abs(dfx) < 1e-12) break;
      const double dx = std::clamp(-fx / dfx, -0.2, 0.2);
      x = std::clamp(x + dx, 0.0, 1.0 - 1e-15);
      if (std::abs(fx) < 1e-12) break;
    }
    chi = x;
    if (t1 >= next_s - 1e-9 && next_s <= 12) {
      r.chi_1s.push_back(chi);
      next_s++;
    }
  }
  return r;
}

double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
  double n = 0.0, d = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    n += (a[i] - b[i]) * (a[i] - b[i]);
    d += a[i] * a[i];
  }
  return std::sqrt(n) / std::max(std::sqrt(d), 1e-30);
}

}  // namespace

int main() {
  std::cout << "==============================================================================\n";
  std::cout << "BENCHMARK 5 (Bonus): Exact Nakamura Log-Hazard Reduction (PA66, n_A = 3)\n";
  std::cout << "==============================================================================\n\n";

  const double T_end = 12.0;
  const double nA = 3.0;
  const auto ref = run_log_hazard(T_end, 1e-5, nA);

  // Check unseeded chi(0)=0 behavior of direct RK2
  const auto rk_unseeded = run_rk2_direct(T_end, 0.01, nA, 0.0);
  std::cout << "Exact final crystallinity chi_r(12 s) = " << std::fixed << std::setprecision(6)
            << ref.chi_1s.back() << "\n";
  std::cout << "Unseeded Direct RK2 (chi_0 = 0, dt=0.01s): final chi_r = "
            << rk_unseeded.chi_1s.back() << " (STALLED AT ZERO due to f(0)=0 singularity!)\n\n";

  std::cout << "  dt (s) | RK2 (seed=1e-6)  | Overshoot | BackEuler (1e-6) | Exact Log-Hazard | ErrorRatio\n";
  std::cout << "  -------+------------------+-----------+------------------+------------------+-----------\n";
  for (double dt : {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}) {
    const auto r_rk = run_rk2_direct(T_end, dt, nA, 1e-6);
    const auto r_be = run_be_direct(T_end, dt, nA, 1e-6);
    const auto r_lh = run_log_hazard(T_end, dt, nA);
    const double e_rk = rel_l2(ref.chi_1s, r_rk.chi_1s);
    const double e_be = rel_l2(ref.chi_1s, r_be.chi_1s);
    const double e_lh = rel_l2(ref.chi_1s, r_lh.chi_1s);
    std::cout << "  " << std::fixed << std::setprecision(2) << std::setw(6) << dt << " | "
              << std::scientific << std::setprecision(2) << std::setw(16) << e_rk << " | "
              << (r_rk.overshot ? "   YES   " : "    NO   ") << " | "
              << std::setw(16) << e_be << " | "
              << std::setw(16) << e_lh << " | "
              << std::fixed << std::setprecision(1) << std::setw(8)
              << (std::min(e_rk, e_be) / std::max(e_lh, 1e-16)) << "x\n";
  }
  return 0;
}
