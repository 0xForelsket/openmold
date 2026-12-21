// Benchmark 4: Exact O(1)-Memory Exponential Prony Viscoelastic Integrator
// + Positive-Residue Rational Pole Compression vs Backward-Euler, Crank-Nicolson,
// and Direct O(N^2) Volterra Convolution.
//
// Models 15-branch generalized Maxwell (Prony) thermoviscoelastic stress relaxation
// (polycarbonate, tau_k in [1e-4, 1e3] s) during injection-molding packing-to-cooling
// with WLF time-temperature superposition a_T(T) and a realistic packing-pressure
// release / gate freeze-off strain step, plus a 100,000-Gauss-point 3D FEM warpage
// throughput & VRAM benchmark!

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct PronyModel {
  double E_inf{1.2e8};     // rubbery equilibrium modulus (Pa)
  double E_0{2.4e9};       // glassy instantaneous modulus (Pa)
  double T_ref{418.15};    // WLF reference temp (PC Tg ~ 145 C)
  double C1{17.44};
  double C2{51.6};
  std::vector<double> g;   // Prony weight fractions (sum + E_inf/E_0 = 1)
  std::vector<double> tau; // relaxation times (s)

  double wlf_shift(double T) const {
    const double dT = std::max(T - T_ref, -C2 + 8.0);
    const double log10_aT = -C1 * dT / (C2 + dT);
    return std::pow(10.0, std::clamp(log10_aT, -6.0, 12.0));
  }

  double modulus(double xi) const {
    double val = E_inf;
    for (size_t k = 0; k < g.size(); ++k) {
      val += E_0 * g[k] * std::exp(-xi / tau[k]);
    }
    return val;
  }
};

// Realistic 15-branch polycarbonate Prony spectrum spanning 7 decades: tau in [1e-4, 1e3] s
PronyModel make_15branch_pc() {
  PronyModel m;
  const int M = 15;
  m.tau.resize(M);
  m.g.resize(M);
  double sum_w = 0.0;
  for (int k = 0; k < M; ++k) {
    const double log_t = -4.0 + 0.5 * k;
    m.tau[k] = std::pow(10.0, log_t);
    const double z = (log_t - (-0.8)) / 1.9;
    m.g[k] = std::exp(-0.5 * z * z) + 0.08;
    sum_w += m.g[k];
  }
  const double g_tot = 1.0 - m.E_inf / m.E_0;  // 0.95
  for (int k = 0; k < M; ++k) m.g[k] *= (g_tot / sum_w);
  return m;
}

// Relative-weighted Nonnegative Least Squares (guarantees g_k' >= 0, thermodynamic positivity!)
std::vector<double> solve_weighted_nnls(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>& b,
    const std::vector<double>& w) {
  const int nrows = static_cast<int>(A.size());
  const int ncols = static_cast<int>(A[0].size());
  std::vector<double> AtA(ncols * ncols, 0.0), Atb(ncols, 0.0);
  for (int r = 0; r < nrows; ++r) {
    const double wr = w[r] * w[r];
    for (int i = 0; i < ncols; ++i) {
      Atb[i] += wr * A[r][i] * b[r];
      for (int j = 0; j < ncols; ++j) AtA[i * ncols + j] += wr * A[r][i] * A[r][j];
    }
  }
  std::vector<double> x(ncols, 0.0);
  for (int iter = 0; iter < 8000; ++iter) {
    double max_chg = 0.0;
    for (int i = 0; i < ncols; ++i) {
      double s = Atb[i];
      for (int j = 0; j < ncols; ++j)
        if (j != i) s -= AtA[i * ncols + j] * x[j];
      const double diag = AtA[i * ncols + i];
      const double xnew = (diag > 1e-30) ? std::max(0.0, s / diag) : 0.0;
      max_chg = std::max(max_chg, std::abs(xnew - x[i]));
      x[i] = xnew;
    }
    if (max_chg < 1e-14) break;
  }
  return x;
}

// Compress 15-branch Prony spectrum into M_red optimal positive-residue poles
// minimizing relative modulus error max |G_red(xi) - G_full(xi)| / G_full(xi) over 9 decades.
PronyModel compress_prony_poles(const PronyModel& full, int M_red, double& max_rel_err) {
  const int n_samp = 140;
  std::vector<double> xi_grid(n_samp), y_target(n_samp), weight(n_samp), G_full(n_samp);
  for (int i = 0; i < n_samp; ++i) {
    const double lt = -5.0 + 9.0 * static_cast<double>(i) / (n_samp - 1);
    xi_grid[i] = std::pow(10.0, lt);
    G_full[i] = full.modulus(xi_grid[i]);
    y_target[i] = (G_full[i] - full.E_inf) / full.E_0;
    weight[i] = full.E_0 / G_full[i];  // relative error weighting!
  }

  // Initialize poles log-uniformly across [-4.0, 3.0] decades
  std::vector<double> log_tau(M_red);
  for (int j = 0; j < M_red; ++j) {
    log_tau[j] = -4.0 + 7.0 * static_cast<double>(j) / std::max(M_red - 1, 1);
  }

  std::vector<std::vector<double>> A(n_samp, std::vector<double>(M_red));
  auto fill_col = [&](int j, double lt) {
    const double tj = std::pow(10.0, lt);
    for (int i = 0; i < n_samp; ++i) A[i][j] = std::exp(-xi_grid[i] / tj);
  };
  for (int j = 0; j < M_red; ++j) fill_col(j, log_tau[j]);
  std::vector<double> g_opt = solve_weighted_nnls(A, y_target, weight);

  auto eval_max_rel = [&](const std::vector<double>& g_vec) {
    double me = 0.0;
    for (int i = 0; i < n_samp; ++i) {
      double pred = full.E_inf;
      for (int j = 0; j < M_red; ++j) pred += full.E_0 * g_vec[j] * A[i][j];
      me = std::max(me, std::abs(pred - G_full[i]) / G_full[i]);
    }
    return me;
  };

  // Multi-scale coordinate optimization of pole locations + relative-weighted NNLS
  for (double step : {0.35, 0.18, 0.09, 0.04, 0.015, 0.005}) {
    for (int sweep = 0; sweep < 3; ++sweep) {
      for (int j = 0; j < M_red; ++j) {
        double best_lt = log_tau[j];
        double best_e = eval_max_rel(g_opt);
        for (int dir : {-1, 1}) {
          const double try_lt = std::clamp(best_lt + dir * step, -4.3, 3.3);
          fill_col(j, try_lt);
          auto g_try = solve_weighted_nnls(A, y_target, weight);
          const double e = eval_max_rel(g_try);
          if (e < best_e) {
            best_e = e;
            best_lt = try_lt;
            g_opt = g_try;
          }
        }
        log_tau[j] = best_lt;
        fill_col(j, best_lt);
      }
    }
  }

  PronyModel red = full;
  red.tau.resize(M_red);
  for (int j = 0; j < M_red; ++j) red.tau[j] = std::pow(10.0, log_tau[j]);
  red.g = g_opt;
  max_rel_err = eval_max_rel(g_opt);
  return red;
}

// Cooling through glass transition (438 K -> 378 K over 10 s: crosses Tg = 418.15 K cleanly)
double temp_history(double t) {
  return 378.15 + 60.0 * std::exp(-0.18 * t);
}

// Effective thermal + packing-release strain history (smooth cooling + packing drop at t=2s)
double strain_history(double t) {
  const double alpha = 7.0e-5;
  const double eps_th = -alpha * (temp_history(t) - temp_history(0.0));
  const double eps_pack = (t >= 2.0) ? 0.003 : (0.003 * t / 2.0);  // ramp then hold
  return eps_th + eps_pack;
}

// Exact 4-point Gauss-Legendre quadrature for reduced-time increment dxi = int_{t0}^{t1} dt/a_T(T(t))
// (Eliminates reduced-time quadrature error so we measure pure viscoelastic integrator error!)
double exact_dxi(const PronyModel& m, double t0, double t1) {
  static constexpr double gx[4] = {-0.8611363115940526, -0.3399810435848563,
                                    0.3399810435848563,  0.8611363115940526};
  static constexpr double gw[4] = {0.3478548451374538, 0.6521451548625461,
                                   0.6521451548625461, 0.3478548451374538};
  const double mid = 0.5 * (t0 + t1);
  const double half = 0.5 * (t1 - t0);
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    s += gw[i] / m.wlf_shift(temp_history(mid + half * gx[i]));
  }
  return half * s;
}

inline double prony_beta(double z) {
  if (z < 1e-5) {
    return 1.0 - z * (0.5 - z * (1.0 / 6.0 - z / 24.0));
  }
  return -std::expm1(-z) / z;
}

enum class Scheme { BackwardEuler, CrankNicolson, ExactExponential };

struct StressResult {
  std::vector<double> sigma_at_1s;
  double final_sigma{0.0};
  double max_z{0.0};
  double min_decay_factor{1.0};
};

StressResult integrate_prony(const PronyModel& m, double T_end, double dt, Scheme scheme) {
  const int n_steps = static_cast<int>(std::llround(T_end / dt));
  const int M = static_cast<int>(m.g.size());
  std::vector<double> q(M, 0.0);

  StressResult res;
  res.sigma_at_1s.reserve(10);
  int next_sec = 1;

  double eps_prev = strain_history(0.0);
  double t_prev = 0.0;

  for (int step = 1; step <= n_steps; ++step) {
    const double t_curr = step * dt;
    const double dxi = exact_dxi(m, t_prev, t_curr);
    const double eps_curr = strain_history(t_curr);
    const double deps = eps_curr - eps_prev;

    double sigma = m.E_inf * eps_curr;
    for (int k = 0; k < M; ++k) {
      const double z = dxi / m.tau[k];
      res.max_z = std::max(res.max_z, z);
      const double d_el = m.E_0 * m.g[k] * deps;
      if (scheme == Scheme::BackwardEuler) {
        const double decay = 1.0 / (1.0 + z);
        res.min_decay_factor = std::min(res.min_decay_factor, decay);
        q[k] = decay * (q[k] + d_el);
      } else if (scheme == Scheme::CrankNicolson) {
        const double decay = (1.0 - 0.5 * z) / (1.0 + 0.5 * z);
        res.min_decay_factor = std::min(res.min_decay_factor, decay);
        q[k] = decay * q[k] + d_el / (1.0 + 0.5 * z);
      } else {
        const double alpha = std::exp(-z);
        const double beta = prony_beta(z);
        res.min_decay_factor = std::min(res.min_decay_factor, alpha);
        q[k] = alpha * q[k] + beta * d_el;
      }
      sigma += q[k];
    }

    if (t_curr >= next_sec - 1e-9 && next_sec <= 10) {
      res.sigma_at_1s.push_back(sigma);
      next_sec++;
    }
    res.final_sigma = sigma;
    t_prev = t_curr;
    eps_prev = eps_curr;
  }
  return res;
}

// Step-strain relaxation test (ejection / sudden clamp release at t=0, zero strain afterward)
// Demonstrates Crank-Nicolson catastrophic negative oscillation vs Exact Exponential machine-exactness!
void run_step_relaxation_check(const PronyModel& m) {
  const double eps0 = 0.01;
  const double dt = 0.5;  // z = dt/tau_min = 5000 >> 2!
  const int M = static_cast<int>(m.g.size());
  std::vector<double> q_be(M), q_cn(M), q_ex(M);
  for (int k = 0; k < M; ++k) q_be[k] = q_cn[k] = q_ex[k] = m.E_0 * m.g[k] * eps0;

  std::cout << "--- PART 4B-0: Step-Strain Stress Relaxation at dt = 0.5 s (Isothermal T=Tg, max z = 5000) ---\n";
  std::cout << "  Step |  t (s) | Exact(MPa) | BackEuler(MPa) | BE RelErr | CrankNic(MPa) | CN RelErr | ExactExp(MPa) | Exp RelErr\n";
  std::cout << "  -----+--------+------------+----------------+-----------+---------------+-----------+---------------+-----------\n";
  for (int s = 1; s <= 5; ++s) {
    const double t = s * dt;
    double sig_be = m.E_inf * eps0, sig_cn = m.E_inf * eps0, sig_ex = m.E_inf * eps0;
    for (int k = 0; k < M; ++k) {
      const double z = dt / m.tau[k];
      q_be[k] /= (1.0 + z);
      q_cn[k] *= (1.0 - 0.5 * z) / (1.0 + 0.5 * z);
      q_ex[k] *= std::exp(-z);
      sig_be += q_be[k];
      sig_cn += q_cn[k];
      sig_ex += q_ex[k];
    }
    const double sig_exact = m.modulus(t) * eps0;
    std::cout << "  " << std::setw(4) << s << " | " << std::setw(6) << std::setprecision(2) << t
              << " | " << std::setw(10) << std::setprecision(4) << (sig_exact / 1e6)
              << " | " << std::setw(14) << (sig_be / 1e6)
              << " | " << std::scientific << std::setprecision(2) << std::setw(9)
              << (std::abs(sig_be - sig_exact) / sig_exact)
              << " | " << std::fixed << std::setprecision(4) << std::setw(13) << (sig_cn / 1e6)
              << " | " << std::scientific << std::setprecision(2) << std::setw(9)
              << (std::abs(sig_cn - sig_exact) / sig_exact)
              << " | " << std::fixed << std::setprecision(4) << std::setw(13) << (sig_ex / 1e6)
              << " | " << std::scientific << std::setprecision(2) << std::setw(10)
              << (std::abs(sig_ex - sig_exact) / sig_exact) << std::fixed << "\n";
  }
  std::cout << "\n";
}

StressResult integrate_volterra_direct(const PronyModel& m, double T_end, double dt) {
  const int n_steps = static_cast<int>(std::llround(T_end / dt));
  std::vector<double> xi(n_steps + 1, 0.0);
  std::vector<double> deps(n_steps, 0.0);
  for (int s = 0; s < n_steps; ++s) {
    const double t0 = s * dt;
    const double t1 = (s + 1) * dt;
    xi[s + 1] = xi[s] + exact_dxi(m, t0, t1);
    deps[s] = strain_history(t1) - strain_history(t0);
  }
  StressResult res;
  int next_sec = 1;
  for (int n = 1; n <= n_steps; ++n) {
    const double t_curr = n * dt;
    double sigma = m.E_inf * strain_history(t_curr);
    for (int j = 0; j < n; ++j) {
      const double xi_mid = 0.5 * (xi[j] + xi[j + 1]);
      const double G_visc = m.modulus(xi[n] - xi_mid) - m.E_inf;
      sigma += G_visc * deps[j];
    }
    if (t_curr >= next_sec - 1e-9 && next_sec <= 10) {
      res.sigma_at_1s.push_back(sigma);
      next_sec++;
    }
    res.final_sigma = sigma;
  }
  return res;
}

double rel_l2(const std::vector<double>& ref, const std::vector<double>& x) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = ref[i] - x[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

}  // namespace

int main() {
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "==============================================================================\n";
  std::cout << "BENCHMARK 4: Exact O(1) Exponential Prony Integrator + Pole Compression\n";
  std::cout << "==============================================================================\n\n";

  const PronyModel full15 = make_15branch_pc();
  const double T_end = 10.0;

  // Ultra-fine reference (dt = 1e-4 s, 100,000 steps)
  const auto ref = integrate_prony(full15, T_end, 1e-4, Scheme::ExactExponential);
  std::cout << "Reference final residual stress at t=10 s (dt=1e-4 s): "
            << std::setprecision(4) << (ref.final_sigma / 1e6) << " MPa\n\n";

  // --------------------------------------------------------------------------
  // PART 4A: Relative-Weighted Positive-Residue Pole Compression
  // --------------------------------------------------------------------------
  std::cout << "--- PART 4A: Positive-Residue Prony Pole Compression (15 -> M' branches) ---\n";
  double err5 = 0.0, err6 = 0.0, err7 = 0.0, err8 = 0.0;
  const PronyModel red5 = compress_prony_poles(full15, 5, err5);
  const PronyModel red6 = compress_prony_poles(full15, 6, err6);
  const PronyModel red7 = compress_prony_poles(full15, 7, err7);
  const PronyModel red8 = compress_prony_poles(full15, 8, err8);
  std::cout << "  Full 15-branch: 90 FP64 scalars/GP (reference)\n";
  std::cout << "  Compressed 5-branch: 30 scalars/GP (3.00x VRAM cut) | max |dG|/G (9 decades) = "
            << std::scientific << std::setprecision(2) << err5 << "\n";
  std::cout << "  Compressed 6-branch: 36 scalars/GP (2.50x VRAM cut) | max |dG|/G (9 decades) = "
            << err6 << "\n";
  std::cout << "  Compressed 7-branch: 42 scalars/GP (2.14x VRAM cut) | max |dG|/G (9 decades) = "
            << err7 << "\n";
  std::cout << "  Compressed 8-branch: 48 scalars/GP (1.88x VRAM cut) | max |dG|/G (9 decades) = "
            << err8 << std::fixed << "\n\n";

  // Step-strain relaxation test (shows CN catastrophic oscillation vs ExactExp 1e-16!)
  run_step_relaxation_check(full15);

  // --------------------------------------------------------------------------
  // PART 4B: Non-Isothermal Cooling + Packing Release Accuracy Across dt
  // --------------------------------------------------------------------------
  std::cout << "--- PART 4B-1: Non-Isothermal WLF Cooling + Packing Ramp (Exact dxi, T_end=10 s) ---\n";
  std::cout << "  dt (s) | Steps |  max(z)   | BackEuler | CrankNic  | ExactExp(15) | ExactExp(7-pole) | CN minDecay\n";
  std::cout << "  -------+-------+-----------+-----------+-----------+--------------+------------------+------------\n";
  for (double dt : {0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}) {
    const int nsteps = static_cast<int>(std::llround(T_end / dt));
    const auto r_be = integrate_prony(full15, T_end, dt, Scheme::BackwardEuler);
    const auto r_cn = integrate_prony(full15, T_end, dt, Scheme::CrankNicolson);
    const auto r_ex = integrate_prony(full15, T_end, dt, Scheme::ExactExponential);
    const auto r_c7 = integrate_prony(red7, T_end, dt, Scheme::ExactExponential);

    std::cout << "  " << std::setw(6) << std::setprecision(3) << dt << " | "
              << std::setw(5) << nsteps << " | "
              << std::scientific << std::setprecision(2)
              << std::setw(9) << r_ex.max_z << " | "
              << std::setw(9) << rel_l2(ref.sigma_at_1s, r_be.sigma_at_1s) << " | "
              << std::setw(9) << rel_l2(ref.sigma_at_1s, r_cn.sigma_at_1s) << " | "
              << std::setw(12) << rel_l2(ref.sigma_at_1s, r_ex.sigma_at_1s) << " | "
              << std::setw(16) << rel_l2(ref.sigma_at_1s, r_c7.sigma_at_1s) << " | "
              << std::fixed << std::setprecision(3) << std::setw(10) << r_cn.min_decay_factor << "\n";
  }

  // Direct Volterra O(N^2) vs Exact Exponential O(1)
  std::cout << "\n--- PART 4C: Direct O(N^2) Volterra vs O(1) Exact Exponential (dt = 0.01 s, N=1000) ---\n";
  auto tv0 = Clock::now();
  const auto r_vol = integrate_volterra_direct(full15, T_end, 0.01);
  auto tv1 = Clock::now();
  auto te0 = Clock::now();
  const auto r_ex01 = integrate_prony(full15, T_end, 0.01, Scheme::ExactExponential);
  auto te1 = Clock::now();
  const double ms_vol = elapsed_ms(tv0, tv1);
  const double ms_ex = elapsed_ms(te0, te1);
  std::cout << "  Direct Volterra O(N^2): " << std::setprecision(3) << ms_vol
            << " ms | RelL2Err = " << std::scientific << std::setprecision(2)
            << rel_l2(ref.sigma_at_1s, r_vol.sigma_at_1s)
            << " | Memory = 48,000 B/GP\n";
  std::cout << "  Exact Exponential O(1): " << std::fixed << std::setprecision(3) << ms_ex
            << " ms | RelL2Err = " << std::scientific << std::setprecision(2)
            << rel_l2(ref.sigma_at_1s, r_ex01.sigma_at_1s)
            << " | Memory =    720 B/GP (66.7x less) | Speedup = "
            << std::fixed << std::setprecision(1) << (ms_vol / std::max(ms_ex, 1e-6)) << "x\n";

  // --------------------------------------------------------------------------
  // PART 4D: 100,000 Gauss-Point 3D FEM Warpage Update at <= 0.1% Stress Error
  // --------------------------------------------------------------------------
  std::cout << "\n--- PART 4D: 100,000 Gauss-Point 3D FEM Warpage Update (<= 0.1% Stress Error) ---\n";
  auto find_max_dt = [&](const PronyModel& m, Scheme sc, double tol) {
    double best = 0.005;
    for (double dt : {0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}) {
      auto r = integrate_prony(m, T_end, dt, sc);
      if (rel_l2(ref.sigma_at_1s, r.sigma_at_1s) <= tol) best = dt;
    }
    return best;
  };

  const double dt_be = find_max_dt(full15, Scheme::BackwardEuler, 1e-3);
  const double dt_ex15 = find_max_dt(full15, Scheme::ExactExponential, 1e-3);
  const double dt_ex7 = find_max_dt(red7, Scheme::ExactExponential, 1e-3);

  auto run_3d_warpage = [&](const PronyModel& m, Scheme sc, double dt) -> std::pair<double, double> {
    const int N_gp = 100000;
    const int M = static_cast<int>(m.g.size());
    const int n_steps = static_cast<int>(std::llround(T_end / dt));
    std::vector<double> q(static_cast<size_t>(N_gp) * M * 6, 0.0);
    std::vector<double> sigma_out(static_cast<size_t>(N_gp) * 6, 0.0);
    const double vram_mb = static_cast<double>(q.size() * sizeof(double)) / (1024.0 * 1024.0);

    auto t0 = Clock::now();
    for (int step = 1; step <= n_steps; ++step) {
      const double t0_s = (step - 1) * dt;
      const double t1_s = step * dt;
      const double dxi = exact_dxi(m, t0_s, t1_s);
      const double eps_curr = strain_history(t1_s);
      const double deps = eps_curr - strain_history(t0_s);

      double a_c[16], b_c[16];
      for (int k = 0; k < M; ++k) {
        const double z = dxi / m.tau[k];
        if (sc == Scheme::BackwardEuler) {
          a_c[k] = 1.0 / (1.0 + z);
          b_c[k] = m.E_0 * m.g[k] / (1.0 + z);
        } else {
          a_c[k] = std::exp(-z);
          b_c[k] = m.E_0 * m.g[k] * prony_beta(z);
        }
      }

#pragma omp parallel for schedule(static)
      for (int gp = 0; gp < N_gp; ++gp) {
        const double scale = 1.0 + 1e-6 * (gp & 255);
        const double d0 = deps * scale;
        double s0 = m.E_inf * eps_curr * scale;
        double s1 = s0, s2 = s0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
        double* q_gp = &q[static_cast<size_t>(gp) * M * 6];
        for (int k = 0; k < M; ++k) {
          double* qk = q_gp + k * 6;
          const double ak = a_c[k];
          const double bk_d = b_c[k] * d0;
          qk[0] = ak * qk[0] + bk_d;
          qk[1] = ak * qk[1] + bk_d;
          qk[2] = ak * qk[2] + bk_d;
          qk[3] = ak * qk[3] + 0.2 * bk_d;
          qk[4] = ak * qk[4] + 0.2 * bk_d;
          qk[5] = ak * qk[5] + 0.2 * bk_d;
          s0 += qk[0]; s1 += qk[1]; s2 += qk[2];
          s3 += qk[3]; s4 += qk[4]; s5 += qk[5];
        }
        double* so = &sigma_out[static_cast<size_t>(gp) * 6];
        so[0] = s0; so[1] = s1; so[2] = s2; so[3] = s3; so[4] = s4; so[5] = s5;
      }
    }
    auto t1 = Clock::now();
    volatile double sink = sigma_out[0];
    (void)sink;
    return {elapsed_ms(t0, t1), vram_mb};
  };

  auto [ms_be, mem_be] = run_3d_warpage(full15, Scheme::BackwardEuler, dt_be);
  auto [ms_ex15, mem_ex15] = run_3d_warpage(full15, Scheme::ExactExponential, dt_ex15);
  auto [ms_ex7, mem_ex7] = run_3d_warpage(red7, Scheme::ExactExponential, dt_ex7);

  std::cout << "  Method (at <= 0.1% RelL2 Error)     | Max dt(s) | Steps | State(MB) | Wall(ms) | Speedup\n";
  std::cout << "  ------------------------------------+-----------+-------+-----------+----------+--------\n";
  std::cout << "  Backward Euler (15-branch)          | " << std::setw(9) << std::setprecision(3) << dt_be
            << " | " << std::setw(5) << static_cast<int>(std::llround(T_end / dt_be))
            << " | " << std::setw(9) << std::setprecision(1) << mem_be
            << " | " << std::setw(8) << ms_be << " |   1.00x\n";
  std::cout << "  Exact Exponential (15-branch)       | " << std::setw(9) << std::setprecision(3) << dt_ex15
            << " | " << std::setw(5) << static_cast<int>(std::llround(T_end / dt_ex15))
            << " | " << std::setw(9) << std::setprecision(1) << mem_ex15
            << " | " << std::setw(8) << ms_ex15
            << " | " << std::setw(6) << std::setprecision(2) << (ms_be / std::max(ms_ex15, 1e-6)) << "x\n";
  std::cout << "  Exact Exponential (7-pole Compress) | " << std::setw(9) << std::setprecision(3) << dt_ex7
            << " | " << std::setw(5) << static_cast<int>(std::llround(T_end / dt_ex7))
            << " | " << std::setw(9) << std::setprecision(1) << mem_ex7
            << " | " << std::setw(8) << ms_ex7
            << " | " << std::setw(6) << std::setprecision(2) << (ms_be / std::max(ms_ex7, 1e-6)) << "x\n";

  return 0;
}
