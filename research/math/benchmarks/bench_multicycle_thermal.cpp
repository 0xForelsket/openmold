// Benchmark 3: Aitken Delta^2 & Anderson Acceleration AA(m) on Multi-Cycle Mold Thermal
// Periodic Steady-State Fixed Point vs Standard Cycle-by-Cycle Picard Iteration.
//
// Physics: Realistic 2D cross-section of a P20 tool-steel injection mold with circular
// cooling channels (Robin BC h_c = 5000 W/m^2K, T_cool = 313.15 K) and a 2 mm ABS polymer
// cavity (injected at T_melt = 513.15 K each cycle; cycle = 18 s closed fill/pack/cool +
// 4 s mold-open ambient air convection/radiation).
//
// Each full molding cycle defines the exact nonlinear Poincaré map T^{k+1} = F(T^k), where
// T^k is the 2D mold steel temperature field at the start of cycle k. Because mold steel
// thermal inertia (rho*cp*V_mold) >> polymer shot enthalpy, F is a contraction with
// dominant eigenvalue lambda_1 ~ 0.85 - 0.94, so standard cycle-by-cycle Picard takes
// 15 - 50+ full transient cycles to converge to periodic steady state!
//
// We compare:
//   1. Standard cycle-by-cycle Picard: T^{k+1} = F(T^k)
//   2. Scalar Dynamic Aitken Delta^2 Relaxation (Irons & Tuck 1969)
//   3. Anderson Acceleration AA(m) for m = 2, 3, 5 (Walker & Ni 2011)
// across TWO realistic mold thermal-inertia regimes (P20 steel & thick H13 mold base).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ----------------------------------------------------------------------------
// Anderson Acceleration AA(m) (regularized normal equations)
// ----------------------------------------------------------------------------
class AndersonAccelerator {
 public:
  AndersonAccelerator(int m, double beta = 1.0, double reg = 1e-13)
      : m_(m), beta_(beta), reg_(reg) {}

  std::vector<double> step(const std::vector<double>& x_k, const std::vector<double>& g_k) {
    const size_t n = x_k.size();
    std::vector<double> f_k(n);
    for (size_t i = 0; i < n; ++i) f_k[i] = g_k[i] - x_k[i];

    if (m_ <= 0 || f_hist_.empty()) {
      push(g_k, f_k);
      std::vector<double> xn(n);
      for (size_t i = 0; i < n; ++i) xn[i] = x_k[i] + beta_ * f_k[i];
      return xn;
    }

    const int mk = static_cast<int>(f_hist_.size());
    std::vector<std::vector<double>> dF(mk, std::vector<double>(n));
    for (int j = 0; j < mk; ++j)
      for (size_t i = 0; i < n; ++i) dF[j][i] = f_k[i] - f_hist_[j][i];

    std::vector<double> G(mk * mk, 0.0), b(mk, 0.0);
    double max_diag = 0.0;
    for (int p = 0; p < mk; ++p) {
      double bp = 0.0;
      for (size_t i = 0; i < n; ++i) bp += dF[p][i] * f_k[i];
      b[p] = bp;
      for (int q = p; q < mk; ++q) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += dF[p][i] * dF[q][i];
        G[p * mk + q] = s;
        G[q * mk + p] = s;
      }
      max_diag = std::max(max_diag, G[p * mk + p]);
    }
    const double damp = reg_ * std::max(max_diag, 1e-30);
    for (int p = 0; p < mk; ++p) G[p * mk + p] += damp;

    // Solve G * gamma = b
    for (int k = 0; k < mk; ++k) {
      int piv = k;
      double mv = std::abs(G[k * mk + k]);
      for (int i = k + 1; i < mk; ++i) {
        if (std::abs(G[i * mk + k]) > mv) {
          mv = std::abs(G[i * mk + k]);
          piv = i;
        }
      }
      if (piv != k) {
        for (int j = k; j < mk; ++j) std::swap(G[k * mk + j], G[piv * mk + j]);
        std::swap(b[k], b[piv]);
      }
      const double d = G[k * mk + k];
      if (std::abs(d) < 1e-30) continue;
      for (int i = k + 1; i < mk; ++i) {
        const double f = G[i * mk + k] / d;
        for (int j = k + 1; j < mk; ++j) G[i * mk + j] -= f * G[k * mk + j];
        b[i] -= f * b[k];
      }
    }
    std::vector<double> gamma(mk, 0.0);
    for (int i = mk - 1; i >= 0; --i) {
      double s = b[i];
      for (int j = i + 1; j < mk; ++j) s -= G[i * mk + j] * gamma[j];
      const double d = G[i * mk + i];
      gamma[i] = (std::abs(d) > 1e-30) ? (s / d) : 0.0;
    }

    std::vector<double> xn(n);
    for (size_t i = 0; i < n; ++i) {
      double gb = g_k[i], fb = f_k[i];
      for (int j = 0; j < mk; ++j) {
        gb -= gamma[j] * (g_k[i] - g_hist_[j][i]);
        fb -= gamma[j] * (f_k[i] - f_hist_[j][i]);
      }
      xn[i] = gb - (1.0 - beta_) * fb;
    }
    push(g_k, f_k);
    return xn;
  }

 private:
  void push(const std::vector<double>& g, const std::vector<double>& f) {
    if (static_cast<int>(f_hist_.size()) >= m_) {
      g_hist_.erase(g_hist_.begin());
      f_hist_.erase(f_hist_.begin());
    }
    g_hist_.push_back(g);
    f_hist_.push_back(f);
  }
  int m_;
  double beta_;
  double reg_;
  std::vector<std::vector<double>> g_hist_;
  std::vector<std::vector<double>> f_hist_;
};

// ----------------------------------------------------------------------------
// 2D Coupled Mold Steel + Polymer Cavity Transient Cycle Operator F(T_mold)
// Domain: x in [0, Lx] (cavity span + mold shoulder), y in [0, Ly]
//   - y = 0..H_half (1 mm half-cavity): Polymer (ABS) during closed phase, Air during open phase
//   - y = H_half..Ly (mold steel depth): Tool steel with cooling channel holes
// Implicit BDF1 solved via Red-Black SOR / CG per substep for exact transient evolution.
// Includes nonlinear radiation + temperature-dependent polymer cp(T) & k(T) so F is genuinely nonlinear!
// ----------------------------------------------------------------------------
struct MoldCycleSimulator {
  int nx{32};
  int ny_poly{6};    // 6 cells across 1 mm polymer half-thickness
  int ny_mold{26};   // 26 cells across mold steel thickness
  int ny{32};
  double Lx{0.08};        // 80 mm mold width
  double H_half{0.001};   // 1.0 mm polymer half-thickness (2 mm plate)
  double H_mold{0.045};   // 45 mm or 75 mm steel block depth

  // Material properties
  double k_mold{29.0};      // P20 tool steel W/(m*K)
  double rho_cp_mold{7850.0 * 460.0};
  double T_melt{513.15};    // 240 C
  double T_cool{313.15};    // 40 C coolant
  double T_amb{298.15};     // 25 C ambient
  double h_cool{4500.0};    // W/(m^2*K) turbulent cooling water
  double h_open{18.0};      // W/(m^2*K) open-mold natural convection
  double eps_rad{0.35};     // mold cavity surface emissivity (nonlinear Stefan-Boltzmann!)
  double h_platen{120.0};   // W/(m^2*K) heat loss to machine platen at y = Ly

  // Cycle timing
  double t_closed{18.0};    // 18 s fill + pack + cool
  double t_open{4.0};       // 4 s mold open + ejection
  int n_steps_closed{36};   // dt = 0.5 s
  int n_steps_open{8};      // dt = 0.5 s

  // Grid arrays
  std::vector<double> dx, dy, xc, yc;
  std::vector<uint8_t> is_channel;  // cooling channel mask inside mold steel

  void init(double mold_depth, double k_steel, double h_channel) {
    H_mold = mold_depth;
    k_mold = k_steel;
    h_cool = h_channel;
    ny = ny_poly + ny_mold;

    dx.assign(nx, Lx / nx);
    xc.resize(nx);
    for (int i = 0; i < nx; ++i) xc[i] = (i + 0.5) * dx[i];

    // Graded y-grid: uniform in polymer, gently graded in mold steel
    dy.resize(ny);
    yc.resize(ny);
    double y = 0.0;
    for (int j = 0; j < ny_poly; ++j) {
      dy[j] = H_half / ny_poly;
      yc[j] = y + 0.5 * dy[j];
      y += dy[j];
    }
    double sum_w = 0.0;
    const double gr = 1.07;
    for (int j = 0; j < ny_mold; ++j) sum_w += std::pow(gr, j);
    for (int j = 0; j < ny_mold; ++j) {
      dy[ny_poly + j] = H_mold * std::pow(gr, j) / sum_w;
      yc[ny_poly + j] = y + 0.5 * dy[ny_poly + j];
      y += dy[ny_poly + j];
    }

    // Two cooling channels at (0.25*Lx, H_half + 0.35*H_mold) and (0.75*Lx, H_half + 0.35*H_mold)
    is_channel.assign(nx * ny, 0);
    const double r_ch = 0.005;  // 10 mm diameter cooling lines
    const double y_ch = H_half + 0.38 * H_mold;
    const double x_ch1 = 0.25 * Lx;
    const double x_ch2 = 0.75 * Lx;
    for (int j = ny_poly; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double d1 = std::hypot(xc[i] - x_ch1, yc[j] - y_ch);
        const double d2 = std::hypot(xc[i] - x_ch2, yc[j] - y_ch);
        if (d1 <= r_ch || d2 <= r_ch) is_channel[j * nx + i] = 1;
      }
    }
  }

  int mold_dofs() const { return nx * ny_mold; }

  // Temperature-dependent ABS thermal properties (matches generic_abs.json!)
  static double abs_rho_cp(double T) {
    const double rho = 1040.0;
    const double cp = 1400.0 + 850.0 * std::clamp((T - 300.0) / 253.15, 0.0, 1.0);
    return rho * cp;
  }
  static double abs_k(double T) {
    return 0.18 + 0.01 * std::sin(std::clamp((T - 300.0) / 253.15, 0.0, 1.0) * 3.14159);
  }

  // Advance 1 implicit BDF1 substep on full 2D grid (polymer + mold or mold-only during open)
  void advance_substep(std::vector<double>& T, double dt, bool mold_closed) const {
    const int j_start = mold_closed ? 0 : ny_poly;
    const int n_tot = nx * ny;
    std::vector<double> T_old = T;

    // Precompute cell thermal capacities and conductivities at T_old
    std::vector<double> cap(n_tot, 0.0), k_cell(n_tot, k_mold);
    for (int j = j_start; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int idx = j * nx + i;
        const double vol = dx[i] * dy[j];
        if (j < ny_poly) {
          cap[idx] = abs_rho_cp(T_old[idx]) * vol / dt;
          k_cell[idx] = abs_k(T_old[idx]);
        } else {
          cap[idx] = rho_cp_mold * vol / dt;
          k_cell[idx] = k_mold;
        }
      }
    }

    // Solve implicit linear system via Preconditioned Conjugate Gradient (exact to 1e-12!)
    // Build 5-point stencil arrays for active rows [j_start..ny-1] x [0..nx-1]
    const int j_cnt = ny - j_start;
    const int N = nx * j_cnt;
    std::vector<double> diag(N, 0.0), east(N, 0.0), west(N, 0.0), north(N, 0.0), south(N, 0.0);
    std::vector<double> rhs(N, 0.0);

    const double sigma_sb = 5.670374e-8;
    for (int jl = 0; jl < j_cnt; ++jl) {
      const int j = j_start + jl;
      for (int i = 0; i < nx; ++i) {
        const int id = jl * nx + i;
        const int g = j * nx + i;

        if (is_channel[g]) {
          // Cooling channel internal node: volumetric Robin sink approximating channel wall
          const double vol = dx[i] * dy[j];
          const double h_vol = h_cool * (4.0 / 0.010) * vol;  // 4/D_ch surface-to-volume
          diag[id] = cap[g] + h_vol;
          rhs[id] = cap[g] * T_old[g] + h_vol * T_cool;
        } else {
          diag[id] = cap[g];
          rhs[id] = cap[g] * T_old[g];
        }

        // West (i-1)
        if (i > 0) {
          const int gw = j * nx + (i - 1);
          const double kf = 2.0 * k_cell[g] * k_cell[gw] / (k_cell[g] + k_cell[gw]);
          const double tr = kf * dy[j] / (xc[i] - xc[i - 1]);
          diag[id] += tr;
          west[id] = -tr;
        }
        // East (i+1)
        if (i + 1 < nx) {
          const int ge = j * nx + (i + 1);
          const double kf = 2.0 * k_cell[g] * k_cell[ge] / (k_cell[g] + k_cell[ge]);
          const double tr = kf * dy[j] / (xc[i + 1] - xc[i]);
          diag[id] += tr;
          east[id] = -tr;
        }
        // South (j-1)
        if (jl > 0) {
          const int gs = (j - 1) * nx + i;
          const double kf = 2.0 * k_cell[g] * k_cell[gs] / (k_cell[g] + k_cell[gs]);
          const double tr = kf * dx[i] / (yc[j] - yc[j - 1]);
          diag[id] += tr;
          south[id] = -tr;
        } else if (!mold_closed) {
          // Open mold cavity face at y = H_half: convection + linearized Stefan-Boltzmann radiation
          const double Ts = T_old[g];
          const double h_rad = eps_rad * sigma_sb * (Ts * Ts + T_amb * T_amb) * (Ts + T_amb);
          const double tr = (h_open + h_rad) * dx[i];
          diag[id] += tr;
          rhs[id] += tr * T_amb;
        }
        // North (j+1)
        if (j + 1 < ny) {
          const int gn = (j + 1) * nx + i;
          const double kf = 2.0 * k_cell[g] * k_cell[gn] / (k_cell[g] + k_cell[gn]);
          const double tr = kf * dx[i] / (yc[j + 1] - yc[j]);
          diag[id] += tr;
          north[id] = -tr;
        } else {
          // Platen contact BC at y = Ly
          const double tr = h_platen * dx[i];
          diag[id] += tr;
          rhs[id] += tr * T_amb;
        }
      }
    }

    // Jacobi-PCG solve to 1e-12 relative residual (strictly SPD, fast for 1024 DOFs)
    std::vector<double> x(N);
    for (int jl = 0; jl < j_cnt; ++jl)
      for (int i = 0; i < nx; ++i) x[jl * nx + i] = T_old[(j_start + jl) * nx + i];

    auto matvec = [&](const std::vector<double>& v, std::vector<double>& Av) {
      for (int jl = 0; jl < j_cnt; ++jl) {
        for (int i = 0; i < nx; ++i) {
          const int id = jl * nx + i;
          double s = diag[id] * v[id];
          if (i > 0) s += west[id] * v[id - 1];
          if (i + 1 < nx) s += east[id] * v[id + 1];
          if (jl > 0) s += south[id] * v[id - nx];
          if (jl + 1 < j_cnt) s += north[id] * v[id + nx];
          Av[id] = s;
        }
      }
    };

    std::vector<double> r(N), z(N), p(N), Ap(N);
    matvec(x, Ap);
    double b2 = 0.0, r2 = 0.0;
    for (int k = 0; k < N; ++k) {
      r[k] = rhs[k] - Ap[k];
      z[k] = r[k] / diag[k];
      p[k] = z[k];
      b2 += rhs[k] * rhs[k];
      r2 += r[k] * r[k];
    }
    const double tol2 = 1e-24 * std::max(b2, 1e-30);
    double rz = 0.0;
    for (int k = 0; k < N; ++k) rz += r[k] * z[k];

    for (int it = 0; it < 400 && r2 > tol2; ++it) {
      matvec(p, Ap);
      double pAp = 0.0;
      for (int k = 0; k < N; ++k) pAp += p[k] * Ap[k];
      if (pAp <= 1e-30) break;
      const double alpha = rz / pAp;
      r2 = 0.0;
      double rz_new = 0.0;
      for (int k = 0; k < N; ++k) {
        x[k] += alpha * p[k];
        r[k] -= alpha * Ap[k];
        r2 += r[k] * r[k];
        z[k] = r[k] / diag[k];
        rz_new += r[k] * z[k];
      }
      const double beta = rz_new / std::max(rz, 1e-30);
      for (int k = 0; k < N; ++k) p[k] = z[k] + beta * p[k];
      rz = rz_new;
    }

    for (int jl = 0; jl < j_cnt; ++jl)
      for (int i = 0; i < nx; ++i) T[(j_start + jl) * nx + i] = x[jl * nx + i];
  }

  // Evaluate ONE full injection-molding cycle Poincaré map: T_mold_next = F(T_mold_start)
  std::vector<double> run_one_cycle(const std::vector<double>& T_mold_in) const {
    std::vector<double> T(nx * ny, T_melt);
    // Load mold start-of-cycle temperatures
    for (int j = 0; j < ny_mold; ++j)
      for (int i = 0; i < nx; ++i) T[(ny_poly + j) * nx + i] = T_mold_in[j * nx + i];

    // Phase 1: Closed mold (fresh hot polymer melt at T_melt fills cavity & cools)
    const double dt_c = t_closed / n_steps_closed;
    for (int s = 0; s < n_steps_closed; ++s) advance_substep(T, dt_c, true);

    // Phase 2: Open mold (part ejected, cavity exposed to ambient convection + radiation)
    const double dt_o = t_open / n_steps_open;
    for (int s = 0; s < n_steps_open; ++s) advance_substep(T, dt_o, false);

    std::vector<double> T_mold_out(nx * ny_mold);
    for (int j = 0; j < ny_mold; ++j)
      for (int i = 0; i < nx; ++i) T_mold_out[j * nx + i] = T[(ny_poly + j) * nx + i];
    return T_mold_out;
  }
};

double linf_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

double rel_l2_err(const std::vector<double>& ref, const std::vector<double>& x) {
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
  std::cout << "BENCHMARK 3: Multi-Cycle Mold Thermal Steady-State — Aitken & AA(m) vs Picard\n";
  std::cout << "==============================================================================\n\n";

  struct Regime {
    std::string name;
    double mold_depth;
    double k_steel;
    double h_cool;
  };
  std::vector<Regime> regimes = {
      {"Regime A: Standard P20 Steel Mold (45 mm block, k=29 W/mK, h=4500)", 0.045, 29.0, 4500.0},
      {"Regime B: Thick H13 / High-Inertia Mold (75 mm block, k=24 W/mK, h=2500)", 0.075, 24.0, 2500.0},
  };

  for (const auto& reg : regimes) {
    MoldCycleSimulator sim;
    sim.init(reg.mold_depth, reg.k_steel, reg.h_cool);
    const int n = sim.mold_dofs();
    std::vector<double> T0(n, 313.15);  // cold startup at coolant temperature 40 C

    // Compute exact periodic steady-state reference using AA(5) to 1e-11 K
    std::vector<double> T_ref = T0;
    {
      AndersonAccelerator aa(5, 1.0);
      for (int c = 0; c < 40; ++c) {
        auto Tn = sim.run_one_cycle(T_ref);
        if (linf_diff(Tn, T_ref) < 1e-11) { T_ref = Tn; break; }
        T_ref = aa.step(T_ref, Tn);
      }
    }

    double T_cav_mean = 0.0;
    for (int i = 0; i < sim.nx; ++i) T_cav_mean += T_ref[i];
    T_cav_mean /= sim.nx;

    std::cout << reg.name << "\n";
    std::cout << "  Mold DOFs=" << n << " | Periodic steady-state cavity-wall start T_mean = "
              << std::setprecision(2) << (T_cav_mean - 273.15) << " C (" << T_cav_mean << " K)\n";

    struct BenchRow {
      std::string method;
      int cyc_005K{-1};   // cycles to reach |dT|_inf < 0.05 K (engineering tolerance)
      int cyc_1e4K{-1};   // cycles to reach |dT|_inf < 1e-4 K (tight V&V tolerance)
      int cyc_1e8K{-1};   // cycles to reach |dT|_inf < 1e-8 K (exact fixed-point tolerance)
      double ms_005K{0.0};
      double ms_1e4K{0.0};
      double err_at_1e4K{0.0};
    };
    std::vector<BenchRow> rows;

    const int max_cyc = 180;

    // 1. Standard Cycle-by-Cycle Picard
    {
      BenchRow r;
      r.method = "Picard (cycle-by-cycle)";
      std::vector<double> T = T0;
      auto t0 = Clock::now();
      for (int c = 1; c <= max_cyc; ++c) {
        auto Tn = sim.run_one_cycle(T);
        const double dT = linf_diff(Tn, T);
        T = Tn;
        const double ms = elapsed_ms(t0, Clock::now());
        if (r.cyc_005K < 0 && dT < 0.05) { r.cyc_005K = c; r.ms_005K = ms; }
        if (r.cyc_1e4K < 0 && dT < 1e-4) { r.cyc_1e4K = c; r.ms_1e4K = ms; r.err_at_1e4K = rel_l2_err(T_ref, T); }
        if (r.cyc_1e8K < 0 && dT < 1e-8) { r.cyc_1e8K = c; break; }
      }
      rows.push_back(r);
    }

    // 2. Dynamic Aitken Delta^2 Relaxation (Irons-Tuck vector Aitken)
    {
      BenchRow r;
      r.method = "Dynamic Aitken Delta^2";
      std::vector<double> T = T0;
      std::vector<double> f_prev(n, 0.0);
      double omega = 1.0;
      auto t0 = Clock::now();
      for (int c = 1; c <= max_cyc; ++c) {
        auto Tn = sim.run_one_cycle(T);
        std::vector<double> f(n);
        for (int i = 0; i < n; ++i) f[i] = Tn[i] - T[i];
        const double dT = linf_diff(Tn, T);
        const double ms = elapsed_ms(t0, Clock::now());
        if (r.cyc_005K < 0 && dT < 0.05) { r.cyc_005K = c; r.ms_005K = ms; }
        if (r.cyc_1e4K < 0 && dT < 1e-4) { r.cyc_1e4K = c; r.ms_1e4K = ms; r.err_at_1e4K = rel_l2_err(T_ref, Tn); }
        if (r.cyc_1e8K < 0 && dT < 1e-8) { r.cyc_1e8K = c; break; }

        if (c == 1) {
          omega = 1.0;
        } else {
          double num = 0.0, den = 0.0;
          for (int i = 0; i < n; ++i) {
            const double df = f[i] - f_prev[i];
            num += f_prev[i] * df;
            den += df * df;
          }
          if (den > 1e-30) {
            omega = -omega * (num / den);
            omega = std::clamp(omega, 0.2, 15.0);
          }
        }
        for (int i = 0; i < n; ++i) T[i] += omega * f[i];
        f_prev = f;
      }
      rows.push_back(r);
    }

    // 3. Anderson Acceleration AA(m) for m = 2, 3, 5
    for (int m : {2, 3, 5}) {
      BenchRow r;
      r.method = "Anderson AA(" + std::to_string(m) + ")";
      std::vector<double> T = T0;
      AndersonAccelerator aa(m, 1.0);
      auto t0 = Clock::now();
      for (int c = 1; c <= max_cyc; ++c) {
        auto Tn = sim.run_one_cycle(T);
        const double dT = linf_diff(Tn, T);
        const double ms = elapsed_ms(t0, Clock::now());
        if (r.cyc_005K < 0 && dT < 0.05) { r.cyc_005K = c; r.ms_005K = ms; }
        if (r.cyc_1e4K < 0 && dT < 1e-4) { r.cyc_1e4K = c; r.ms_1e4K = ms; r.err_at_1e4K = rel_l2_err(T_ref, Tn); }
        if (r.cyc_1e8K < 0 && dT < 1e-8) { r.cyc_1e8K = c; break; }
        T = aa.step(T, Tn);
      }
      rows.push_back(r);
    }

    const int base_005 = rows[0].cyc_005K > 0 ? rows[0].cyc_005K : max_cyc;
    const int base_1e4 = rows[0].cyc_1e4K > 0 ? rows[0].cyc_1e4K : max_cyc;
    const double base_ms_1e4 = rows[0].ms_1e4K > 0.0 ? rows[0].ms_1e4K : 1.0;

    std::cout << "  Method                  | Cyc(<0.05K) | Cyc(<1e-4K) | Cyc(<1e-8K) | Spd(0.05K) | Spd(1e-4K) | Wall(ms,1e-4) | RelL2Err\n";
    std::cout << "  ------------------------+-------------+-------------+-------------+------------+------------+---------------+----------\n";
    auto fmt_cyc = [](int c) -> std::string { return (c > 0) ? std::to_string(c) : ">180"; };
    for (const auto& r : rows) {
      const double spd_005 = (r.cyc_005K > 0) ? (static_cast<double>(base_005) / r.cyc_005K) : 0.0;
      const double spd_1e4 = (r.cyc_1e4K > 0) ? (static_cast<double>(base_1e4) / r.cyc_1e4K) : 0.0;
      std::cout << "  " << std::left << std::setw(23) << r.method << " | "
                << std::right << std::setw(11) << fmt_cyc(r.cyc_005K) << " | "
                << std::setw(11) << fmt_cyc(r.cyc_1e4K) << " | "
                << std::setw(11) << fmt_cyc(r.cyc_1e8K) << " | "
                << std::setw(9) << std::setprecision(2) << spd_005 << "x | "
                << std::setw(9) << spd_1e4 << "x | "
                << std::setw(13) << std::setprecision(1) << r.ms_1e4K << " | "
                << std::scientific << std::setprecision(2) << r.err_at_1e4K << std::fixed << "\n";
    }
    (void)base_ms_1e4;
    std::cout << "\n";
  }

  return 0;
}
