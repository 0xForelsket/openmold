#include <Kokkos_Core.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <openmold/cad/surface_mesh.hpp>
#include <openmold/cad/usd_brep_adapter.hpp>
#include <openmold/cooling/bem_solver.hpp>
#include <openmold/cooling/cht_solver.hpp>
#include <openmold/cooling/multi_cycle.hpp>
#include <openmold/cooling/pipe_network.hpp>
#include <openmold/fem/crims.hpp>
#include <openmold/fem/elements.hpp>
#include <openmold/fem/viscoelastic.hpp>
#include <openmold/fem/warpage_solver.hpp>
#include <openmold/fibers/micromechanics.hpp>
#include <openmold/fibers/orientation_solver.hpp>
#include <openmold/fvm/fields.hpp>
#include <openmold/fvm/fill_pack_solver.hpp>
#include <openmold/fvm/moldflow_physics.hpp>
#include <openmold/io/vtk_xdmf_writer.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/block_amg.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesh/mesh.hpp>
#include <openmold/mesher/blm_mesher.hpp>
#include <openmold/mesher/external_importers.hpp>
#include <openmold/pipeline/mold_pipeline.hpp>
#include <openmold/process/controller.hpp>
#include <openmold/runners/runner_solver.hpp>
#include <openmold/specialty/gas_assist.hpp>
#include <openmold/specialty/kinetics.hpp>
#include <openmold/specialty/multishot.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace nb = nanobind;
using namespace openmold;

namespace {

void ensure_kokkos_initialized() {
  if (!Kokkos::is_initialized()) {
    Kokkos::initialize();
    std::atexit([]() {
      if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
        Kokkos::finalize();
      }
    });
  }
}

nb::ndarray<nb::numpy, double, nb::ndim<1>> vec_to_numpy(const std::vector<double>& v) {
  auto* data = new double[v.size()];
  if (!v.empty()) {
    std::memcpy(data, v.data(), v.size() * sizeof(double));
  }
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  size_t shape[1] = {v.size()};
  return nb::ndarray<nb::numpy, double, nb::ndim<1>>(data, 1, shape, owner);
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>> vec_u8_to_numpy(const std::vector<uint8_t>& v) {
  auto* data = new uint8_t[v.size()];
  if (!v.empty()) {
    std::memcpy(data, v.data(), v.size() * sizeof(uint8_t));
  }
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
  size_t shape[1] = {v.size()};
  return nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(data, 1, shape, owner);
}

}  // namespace

NB_MODULE(_openmold_core, m) {
  ensure_kokkos_initialized();

  m.doc() =
      "OpenMold Kokkos C++20 core (HybridMesh, AnisotropicAMG, OPMS Materials, ProcessController, "
      "3D FVM FillPackSolver, VTU/XDMF)";

  m.def("kokkos_backend", []() -> std::string { return ExecSpace::name(); });

  // =========================================================================
  // Common Types
  // =========================================================================
  nb::class_<Vec3>(m, "Vec3")
      .def(nb::init<>())
      .def(nb::init<Real, Real, Real>(), nb::arg("x"), nb::arg("y"), nb::arg("z"))
      .def_rw("x", &Vec3::x)
      .def_rw("y", &Vec3::y)
      .def_rw("z", &Vec3::z)
      .def("__repr__", [](const Vec3& v) {
        std::ostringstream oss;
        oss << "Vec3(" << v.x << ", " << v.y << ", " << v.z << ")";
        return oss.str();
      });

  // =========================================================================
  // Mesh (Phase 0)
  // =========================================================================
  nb::class_<mesh::HybridMesh>(m, "HybridMesh")
      .def("num_nodes", &mesh::HybridMesh::num_nodes)
      .def("num_cells", &mesh::HybridMesh::num_cells)
      .def("num_faces", &mesh::HybridMesh::num_faces)
      .def("num_interior_faces", &mesh::HybridMesh::num_interior_faces)
      .def("num_boundary_faces", &mesh::HybridMesh::num_boundary_faces)
      .def("num_patches", &mesh::HybridMesh::num_patches)
      .def("total_volume", &mesh::HybridMesh::total_volume)
      .def("min_cell_volume", &mesh::HybridMesh::min_cell_volume)
      .def("max_divergence_closure_error", &mesh::HybridMesh::max_divergence_closure_error)
      .def("patch_id", &mesh::HybridMesh::patch_id)
      .def("cell_volumes", [](const mesh::HybridMesh& self) {
        return vec_to_numpy(self.host_cell_volumes());
      })
      .def("cell_centroids", [](const mesh::HybridMesh& self) {
        const size_t n = static_cast<size_t>(self.num_cells());
        auto* data = new double[n * 3];
        const auto& cx = self.host_cell_cx();
        const auto& cy = self.host_cell_cy();
        const auto& cz = self.host_cell_cz();
        for (size_t i = 0; i < n; ++i) {
          data[3 * i + 0] = cx[i];
          data[3 * i + 1] = cy[i];
          data[3 * i + 2] = cz[i];
        }
        nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        size_t shape[2] = {n, 3};
        return nb::ndarray<nb::numpy, double, nb::ndim<2>>(data, 2, shape, owner);
      });

  m.def(
      "make_box_hex_mesh",
      &mesh::make_box_hex_mesh,
      nb::arg("nx"),
      nb::arg("ny"),
      nb::arg("nz"),
      nb::arg("lx"),
      nb::arg("ly"),
      nb::arg("lz"));

  m.def(
      "make_box_tet_mesh",
      &mesh::make_box_tet_mesh,
      nb::arg("nx"),
      nb::arg("ny"),
      nb::arg("nz"),
      nb::arg("lx"),
      nb::arg("ly"),
      nb::arg("lz"));

  m.def(
      "make_thin_wall_blm_prism_mesh",
      &mesh::make_thin_wall_blm_prism_mesh,
      nb::arg("nx"),
      nb::arg("ny"),
      nb::arg("blm_layers_per_wall"),
      nb::arg("core_layers"),
      nb::arg("lx"),
      nb::arg("ly"),
      nb::arg("thickness"),
      nb::arg("growth_ratio") = 1.25);

  m.def(
      "make_hybrid_blm_prism_tet_mesh",
      &mesh::make_hybrid_blm_prism_tet_mesh,
      nb::arg("nx"),
      nb::arg("ny"),
      nb::arg("blm_layers_per_wall"),
      nb::arg("core_layers"),
      nb::arg("lx"),
      nb::arg("ly"),
      nb::arg("thickness"),
      nb::arg("growth_ratio") = 1.25);

  // =========================================================================
  // Linear Algebra (Phase 0 + Linalg Upgrade)
  // =========================================================================
  nb::enum_<linalg::CycleType>(m, "CycleType")
      .value("VCycle", linalg::CycleType::VCycle)
      .value("KCycle", linalg::CycleType::KCycle);

  nb::class_<linalg::AMGOptions>(m, "AMGOptions")
      .def(nb::init<>())
      .def_rw("strength_threshold", &linalg::AMGOptions::strength_threshold)
      .def_rw("double_pairwise", &linalg::AMGOptions::double_pairwise)
      .def_rw("smooth_prolongation", &linalg::AMGOptions::smooth_prolongation)
      .def_rw("prolong_omega", &linalg::AMGOptions::prolong_omega)
      .def_rw("smoother_degree", &linalg::AMGOptions::smoother_degree)
      .def_rw("max_levels", &linalg::AMGOptions::max_levels)
      .def_rw("max_coarse_size", &linalg::AMGOptions::max_coarse_size)
      .def_rw("cycle_type", &linalg::AMGOptions::cycle_type)
      .def_rw("use_lottes_chebyshev", &linalg::AMGOptions::use_lottes_chebyshev)
      .def_rw("kcycle_tol", &linalg::AMGOptions::kcycle_tol);

  nb::class_<linalg::BlockAMGOptions>(m, "BlockAMGOptions")
      .def(nb::init<>())
      .def_rw("strength_threshold", &linalg::BlockAMGOptions::strength_threshold)
      .def_rw("smoother_degree", &linalg::BlockAMGOptions::smoother_degree)
      .def_rw("max_levels", &linalg::BlockAMGOptions::max_levels)
      .def_rw("max_coarse_nodes", &linalg::BlockAMGOptions::max_coarse_nodes)
      .def_rw("smooth_prolongation", &linalg::BlockAMGOptions::smooth_prolongation)
      .def_rw("prolong_omega", &linalg::BlockAMGOptions::prolong_omega);

  nb::class_<linalg::SolverOptions>(m, "SolverOptions")
      .def(nb::init<>())
      .def_rw("max_iters", &linalg::SolverOptions::max_iters)
      .def_rw("rel_tol", &linalg::SolverOptions::rel_tol)
      .def_rw("abs_tol", &linalg::SolverOptions::abs_tol)
      .def_rw("restart", &linalg::SolverOptions::restart);

  nb::class_<linalg::SolveResult>(m, "SolveResult")
      .def_ro("converged", &linalg::SolveResult::converged)
      .def_ro("iterations", &linalg::SolveResult::iterations)
      .def_ro("initial_residual", &linalg::SolveResult::initial_residual)
      .def_ro("final_residual", &linalg::SolveResult::final_residual)
      .def_ro("relative_residual", &linalg::SolveResult::relative_residual);

  // Solve 3D FVM Poisson equation -div(k grad(phi)) = S_const with Dirichlet on z_min=T_wall0, z_max=T_wall1.
  m.def(
      "solve_thin_wall_conduction",
      [](const mesh::HybridMesh& mesh,
         double diffusivity,
         double t_zmin,
         double t_zmax,
         double source_const,
         bool mixed_precision,
         const linalg::AMGOptions& amg_opts,
         const linalg::SolverOptions& solver_opts) {
        const int32_t pid_zmin = mesh.patch_id("z_min");
        const int32_t pid_zmax = mesh.patch_id("z_max");

        auto prob = linalg::assemble_fvm_poisson(
            mesh,
            diffusivity,
            [&](int32_t pid) { return pid == pid_zmin || pid == pid_zmax; },
            [&](const Vec3&, int32_t pid) { return (pid == pid_zmin) ? t_zmin : t_zmax; },
            [&](const Vec3&) { return source_const; });

        View1D<Real> x("py_sol", mesh.num_cells());
        linalg::fill(x, 0.0);

        linalg::SolveResult res;
        if (mixed_precision) {
          linalg::MixedPrecisionAMG amg(prob.A, amg_opts);
          res = linalg::solve_fgmres(prob.A, prob.rhs, x, amg, solver_opts);
        } else {
          linalg::AnisotropicAMG<Real> amg(prob.A, amg_opts);
          res = linalg::solve_pcg(prob.A, prob.rhs, x, amg, solver_opts);
        }

        auto x_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, x);
        std::vector<double> out(mesh.num_cells());
        for (Index i = 0; i < mesh.num_cells(); ++i) out[i] = x_h(i);
        return std::make_pair(vec_to_numpy(out), res);
      },
      nb::arg("mesh"),
      nb::arg("diffusivity") = 0.25,
      nb::arg("t_zmin") = 353.15,
      nb::arg("t_zmax") = 353.15,
      nb::arg("source_const") = 1.0e5,
      nb::arg("mixed_precision") = false,
      nb::arg("amg_opts") = linalg::AMGOptions{},
      nb::arg("solver_opts") = linalg::SolverOptions{});

  // =========================================================================
  // I/O (Phase 0)
  // =========================================================================
  m.def(
      "write_vtu",
      [](const std::string& path,
         const mesh::HybridMesh& mesh,
         const std::vector<std::pair<std::string, nb::ndarray<const double, nb::ndim<1>>>>&
             fields) {
        std::vector<io::CellField> cfs;
        cfs.reserve(fields.size());
        for (const auto& [name, arr] : fields) {
          std::vector<Real> vals(arr.size());
          for (size_t i = 0; i < arr.size(); ++i) vals[i] = arr(i);
          cfs.push_back(io::CellField{name, std::move(vals)});
        }
        io::write_vtu(path, mesh, cfs);
      },
      nb::arg("path"),
      nb::arg("mesh"),
      nb::arg("fields") =
          std::vector<std::pair<std::string, nb::ndarray<const double, nb::ndim<1>>>>{});

  m.def(
      "write_xdmf_binary",
      [](const std::string& prefix,
         const mesh::HybridMesh& mesh,
         const std::vector<std::pair<std::string, nb::ndarray<const double, nb::ndim<1>>>>&
             fields) {
        std::vector<io::CellField> cfs;
        cfs.reserve(fields.size());
        for (const auto& [name, arr] : fields) {
          std::vector<Real> vals(arr.size());
          for (size_t i = 0; i < arr.size(); ++i) vals[i] = arr(i);
          cfs.push_back(io::CellField{name, std::move(vals)});
        }
        io::write_xdmf_binary(prefix, mesh, cfs);
      },
      nb::arg("prefix"),
      nb::arg("mesh"),
      nb::arg("fields") =
          std::vector<std::pair<std::string, nb::ndarray<const double, nb::ndim<1>>>>{});

  // =========================================================================
  // Materials & OPMS v1 Runtime (Phase 1)
  // =========================================================================
  nb::class_<materials::CrossWLFParams>(m, "CrossWLFParams")
      .def(nb::init<>())
      .def_rw("n", &materials::CrossWLFParams::n)
      .def_rw("tau_star", &materials::CrossWLFParams::tau_star)
      .def_rw("D1", &materials::CrossWLFParams::D1)
      .def_rw("D2", &materials::CrossWLFParams::D2)
      .def_rw("D3", &materials::CrossWLFParams::D3)
      .def_rw("A1", &materials::CrossWLFParams::A1)
      .def_rw("A2_tilde", &materials::CrossWLFParams::A2_tilde)
      .def_rw("T_no_flow", &materials::CrossWLFParams::T_no_flow)
      .def_rw("eta_max", &materials::CrossWLFParams::eta_max);

  nb::class_<materials::CastroMacoskoParams>(m, "CastroMacoskoParams")
      .def(nb::init<>())
      .def_rw("n", &materials::CastroMacoskoParams::n)
      .def_rw("tau_star", &materials::CastroMacoskoParams::tau_star)
      .def_rw("B", &materials::CastroMacoskoParams::B)
      .def_rw("Tb", &materials::CastroMacoskoParams::Tb)
      .def_rw("alpha_g", &materials::CastroMacoskoParams::alpha_g)
      .def_rw("C1", &materials::CastroMacoskoParams::C1)
      .def_rw("C2", &materials::CastroMacoskoParams::C2)
      .def_rw("eta_max", &materials::CastroMacoskoParams::eta_max);

  nb::class_<materials::Tait2DomainParams>(m, "Tait2DomainParams")
      .def(nb::init<>())
      .def_rw("b5", &materials::Tait2DomainParams::b5)
      .def_rw("b6", &materials::Tait2DomainParams::b6)
      .def_rw("b1m", &materials::Tait2DomainParams::b1m)
      .def_rw("b2m", &materials::Tait2DomainParams::b2m)
      .def_rw("b3m", &materials::Tait2DomainParams::b3m)
      .def_rw("b4m", &materials::Tait2DomainParams::b4m)
      .def_rw("b1s", &materials::Tait2DomainParams::b1s)
      .def_rw("b2s", &materials::Tait2DomainParams::b2s)
      .def_rw("b3s", &materials::Tait2DomainParams::b3s)
      .def_rw("b4s", &materials::Tait2DomainParams::b4s)
      .def_rw("b7", &materials::Tait2DomainParams::b7)
      .def_rw("b8", &materials::Tait2DomainParams::b8)
      .def_rw("b9", &materials::Tait2DomainParams::b9);

  nb::class_<materials::PolymerMaterial>(m, "PolymerMaterial")
      .def(nb::init<>())
      .def_rw("cross_wlf", &materials::PolymerMaterial::cross_wlf)
      .def_rw("castro_macosko", &materials::PolymerMaterial::castro_macosko)
      .def_rw("tait", &materials::PolymerMaterial::tait)
      .def_rw("T_melt_ref", &materials::PolymerMaterial::T_melt_ref)
      .def_rw("T_mold_ref", &materials::PolymerMaterial::T_mold_ref)
      .def_rw("T_eject", &materials::PolymerMaterial::T_eject)
      .def_rw("use_power_law", &materials::PolymerMaterial::use_power_law)
      .def_rw("pl_K", &materials::PolymerMaterial::pl_K)
      .def_rw("pl_n", &materials::PolymerMaterial::pl_n)
      .def_rw("use_castro_macosko", &materials::PolymerMaterial::use_castro_macosko)
      .def(
          "viscosity",
          &materials::PolymerMaterial::viscosity,
          nb::arg("shear_rate"),
          nb::arg("T"),
          nb::arg("p"),
          nb::arg("cure_alpha") = 0.0)
      .def(
          "specific_volume",
          &materials::PolymerMaterial::specific_volume,
          nb::arg("T"),
          nb::arg("p"))
      .def("density", &materials::PolymerMaterial::density, nb::arg("T"), nb::arg("p"))
      .def(
          "compressibility_drho_dp",
          &materials::PolymerMaterial::compressibility_drho_dp,
          nb::arg("T"),
          nb::arg("p"))
      .def(
          "thermal_expansion_beta",
          &materials::PolymerMaterial::thermal_expansion_beta,
          nb::arg("T"),
          nb::arg("p"))
      .def("cp", &materials::PolymerMaterial::cp, nb::arg("T"))
      .def(
          "thermal_conductivity",
          &materials::PolymerMaterial::thermal_conductivity,
          nb::arg("T"));

  m.def("load_opms_json", &materials::load_opms_json, nb::arg("filepath"));
  m.def("make_generic_abs", &materials::make_generic_abs);
  m.def("make_generic_pp", &materials::make_generic_pp);
  m.def(
      "make_power_law_fluid",
      &materials::make_power_law_fluid,
      nb::arg("K"),
      nb::arg("n"),
      nb::arg("rho"),
      nb::arg("cp_val"),
      nb::arg("k_val"));

  // =========================================================================
  // Process Controller (Phase 1)
  // =========================================================================
  nb::enum_<process::MachineStage>(m, "MachineStage")
      .value("Filling", process::MachineStage::Filling)
      .value("Packing", process::MachineStage::Packing)
      .value("Cooling", process::MachineStage::Cooling)
      .value("Complete", process::MachineStage::Complete);

  nb::enum_<process::VPSwitchReason>(m, "VPSwitchReason")
      .value("None_", process::VPSwitchReason::None)
      .value("VolumeFraction", process::VPSwitchReason::VolumeFraction)
      .value("MaxInjectionPressure", process::VPSwitchReason::MaxInjectionPressure)
      .value("CavityPressureSensor", process::VPSwitchReason::CavityPressureSensor)
      .value("MaxFillTime", process::VPSwitchReason::MaxFillTime);

  nb::enum_<process::ValveTrigger>(m, "ValveTrigger")
      .value("AlwaysOpen", process::ValveTrigger::AlwaysOpen)
      .value("Time", process::ValveTrigger::Time)
      .value("MeltFrontSensor", process::ValveTrigger::MeltFrontSensor)
      .value("CavityPressure", process::ValveTrigger::CavityPressure);

  nb::class_<process::ProfilePoint>(m, "ProfilePoint")
      .def(nb::init<>())
      .def(nb::init<Real, Real>(), nb::arg("x"), nb::arg("value"))
      .def_rw("x", &process::ProfilePoint::x)
      .def_rw("value", &process::ProfilePoint::value);

  nb::class_<process::PiecewiseProfile>(m, "PiecewiseProfile")
      .def(nb::init<>())
      .def(
          "__init__",
          [](process::PiecewiseProfile* self, const std::vector<std::pair<Real, Real>>& pts) {
            new (self) process::PiecewiseProfile();
            self->points.reserve(pts.size());
            for (const auto& [x, val] : pts) {
              self->points.push_back(process::ProfilePoint{x, val});
            }
          },
          nb::arg("points"))
      .def_rw("points", &process::PiecewiseProfile::points)
      .def("eval", &process::PiecewiseProfile::eval, nb::arg("x"));

  nb::class_<process::ValveGateSpec>(m, "ValveGateSpec")
      .def(nb::init<>())
      .def_rw("patch_name", &process::ValveGateSpec::patch_name)
      .def_rw("patch_id", &process::ValveGateSpec::patch_id)
      .def_rw("trigger", &process::ValveGateSpec::trigger)
      .def_rw("open_threshold", &process::ValveGateSpec::open_threshold)
      .def_rw("close_time", &process::ValveGateSpec::close_time)
      .def_rw("sensor_cell", &process::ValveGateSpec::sensor_cell)
      .def_rw("is_open", &process::ValveGateSpec::is_open);

  nb::class_<process::VPSwitchoverSpec>(m, "VPSwitchoverSpec")
      .def(nb::init<>())
      .def_rw("volume_fraction", &process::VPSwitchoverSpec::volume_fraction)
      .def_rw("max_inj_pressure", &process::VPSwitchoverSpec::max_inj_pressure)
      .def_rw("cavity_sensor_pressure", &process::VPSwitchoverSpec::cavity_sensor_pressure)
      .def_rw("cavity_sensor_cell", &process::VPSwitchoverSpec::cavity_sensor_cell)
      .def_rw("max_fill_time", &process::VPSwitchoverSpec::max_fill_time);

  nb::class_<process::MachineLimits>(m, "MachineLimits")
      .def(nb::init<>())
      .def_rw("max_injection_pressure", &process::MachineLimits::max_injection_pressure)
      .def_rw("max_clamp_force", &process::MachineLimits::max_clamp_force);

  nb::class_<process::ProcessRecipe>(m, "ProcessRecipe")
      .def(nb::init<>())
      .def_rw("velocity_profile", &process::ProcessRecipe::velocity_profile)
      .def_rw("packing_pressure_profile", &process::ProcessRecipe::packing_pressure_profile)
      .def_rw("vp_switchover", &process::ProcessRecipe::vp_switchover)
      .def_rw("limits", &process::ProcessRecipe::limits)
      .def_rw("valve_gates", &process::ProcessRecipe::valve_gates)
      .def_rw("melt_temp_K", &process::ProcessRecipe::melt_temp_K)
      .def_rw("mold_wall_temp_K", &process::ProcessRecipe::mold_wall_temp_K)
      .def_rw("packing_duration", &process::ProcessRecipe::packing_duration)
      .def_rw("cooling_duration", &process::ProcessRecipe::cooling_duration)
      .def_rw("target_fill_time", &process::ProcessRecipe::target_fill_time);

  nb::class_<process::GateCommand>(m, "GateCommand")
      .def(nb::init<>())
      .def_ro("patch_id", &process::GateCommand::patch_id)
      .def_ro("is_open", &process::GateCommand::is_open)
      .def_ro("pressure_controlled", &process::GateCommand::pressure_controlled)
      .def_ro("target_velocity", &process::GateCommand::target_velocity)
      .def_ro("target_pressure", &process::GateCommand::target_pressure);

  nb::class_<process::TelemetrySnapshot>(m, "TelemetrySnapshot")
      .def_ro("time", &process::TelemetrySnapshot::time)
      .def_ro("stage", &process::TelemetrySnapshot::stage)
      .def_ro("fill_fraction", &process::TelemetrySnapshot::fill_fraction)
      .def_ro("inj_pressure", &process::TelemetrySnapshot::inj_pressure)
      .def_ro("clamp_force", &process::TelemetrySnapshot::clamp_force)
      .def_ro("flow_rate", &process::TelemetrySnapshot::flow_rate)
      .def_ro("max_temp", &process::TelemetrySnapshot::max_temp)
      .def_ro("frozen_fraction", &process::TelemetrySnapshot::frozen_fraction)
      .def_ro("pressure_limited", &process::TelemetrySnapshot::pressure_limited)
      .def_ro("clamp_limit_exceeded", &process::TelemetrySnapshot::clamp_limit_exceeded);

  nb::class_<process::ProcessController>(m, "ProcessController")
      .def(nb::init<process::ProcessRecipe>(), nb::arg("recipe"))
      .def(
          "step",
          &process::ProcessController::step,
          nb::arg("time"),
          nb::arg("fill_fraction"),
          nb::arg("current_inj_pressure"),
          nb::arg("clamp_force"),
          nb::arg("flow_rate"),
          nb::arg("max_temp"),
          nb::arg("frozen_fraction"),
          nb::arg("gate_sensor_phi") = std::vector<Real>{},
          nb::arg("gate_sensor_p") = std::vector<Real>{},
          nb::arg("vp_sensor_p") = 0.0)
      .def("stage", &process::ProcessController::stage)
      .def("vp_reason", &process::ProcessController::vp_reason)
      .def("vp_switch_time", &process::ProcessController::vp_switch_time)
      .def(
          "recipe",
          &process::ProcessController::recipe,
          nb::rv_policy::reference_internal)
      .def(
          "telemetry",
          &process::ProcessController::telemetry,
          nb::rv_policy::reference_internal)
      .def(
          "write_telemetry_csv",
          &process::ProcessController::write_telemetry_csv,
          nb::arg("path"));

  // =========================================================================
  // 3D FVM Fill & Pack Solver (Phase 1)
  // =========================================================================
  nb::enum_<fvm::PatchBCType>(m, "PatchBCType")
      .value("Wall", fvm::PatchBCType::Wall)
      .value("Inlet", fvm::PatchBCType::Inlet)
      .value("Outlet", fvm::PatchBCType::Outlet)
      .value("Symmetry", fvm::PatchBCType::Symmetry)
      .value("Vent", fvm::PatchBCType::Vent);

  nb::class_<fvm::PatchBC>(m, "PatchBC")
      .def(nb::init<>())
      .def_rw("type", &fvm::PatchBC::type)
      .def_rw("fixed_pressure", &fvm::PatchBC::fixed_pressure)
      .def_rw("pressure", &fvm::PatchBC::pressure)
      .def_rw("velocity", &fvm::PatchBC::velocity)
      .def_rw("fixed_temp", &fvm::PatchBC::fixed_temp)
      .def_rw("temperature", &fvm::PatchBC::temperature)
      .def_rw("h_conv", &fvm::PatchBC::h_conv)
      .def_rw("phi_inlet", &fvm::PatchBC::phi_inlet);

  // Moldflow FVM Parity Physics (Bagley, Wall Slip, Sink Marks, Jetting, Core Shift FSI)
  nb::enum_<fvm::BagleyModelType>(m, "BagleyModelType")
      .value("BagleyPowerLaw", fvm::BagleyModelType::BagleyPowerLaw)
      .value("Cogswell", fvm::BagleyModelType::Cogswell)
      .value("EnvelopeMax", fvm::BagleyModelType::EnvelopeMax);

  nb::class_<fvm::BagleyJunctionConfig>(m, "BagleyJunctionConfig")
      .def(nb::init<>())
      .def_rw("model", &fvm::BagleyJunctionConfig::model)
      .def_rw("c1", &fvm::BagleyJunctionConfig::c1)
      .def_rw("c2", &fvm::BagleyJunctionConfig::c2)
      .def_rw("upstream_diameter", &fvm::BagleyJunctionConfig::upstream_diameter)
      .def_rw("downstream_diameter", &fvm::BagleyJunctionConfig::downstream_diameter)
      .def_rw("is_slit", &fvm::BagleyJunctionConfig::is_slit)
      .def_rw("slit_width", &fvm::BagleyJunctionConfig::slit_width)
      .def_rw("trouton_ratio", &fvm::BagleyJunctionConfig::trouton_ratio)
      .def_rw("extensional_viscosity", &fvm::BagleyJunctionConfig::extensional_viscosity)
      .def_rw("apply_finite_contraction_factor", &fvm::BagleyJunctionConfig::apply_finite_contraction_factor);

  nb::class_<fvm::BagleyJunctionResult>(m, "BagleyJunctionResult")
      .def_ro("dp_entrance", &fvm::BagleyJunctionResult::dp_entrance)
      .def_ro("dp_bagley", &fvm::BagleyJunctionResult::dp_bagley)
      .def_ro("dp_cogswell", &fvm::BagleyJunctionResult::dp_cogswell)
      .def_ro("dp_shear_entry", &fvm::BagleyJunctionResult::dp_shear_entry)
      .def_ro("dp_extensional_entry", &fvm::BagleyJunctionResult::dp_extensional_entry)
      .def_ro("apparent_shear_rate", &fvm::BagleyJunctionResult::apparent_shear_rate)
      .def_ro("wall_shear_rate", &fvm::BagleyJunctionResult::wall_shear_rate)
      .def_ro("wall_shear_stress", &fvm::BagleyJunctionResult::wall_shear_stress)
      .def_ro("shear_viscosity", &fvm::BagleyJunctionResult::shear_viscosity)
      .def_ro("extensional_viscosity", &fvm::BagleyJunctionResult::extensional_viscosity)
      .def_ro("local_power_law_index", &fvm::BagleyJunctionResult::local_power_law_index)
      .def_ro("contraction_ratio", &fvm::BagleyJunctionResult::contraction_ratio)
      .def_ro("bagley_end_correction", &fvm::BagleyJunctionResult::bagley_end_correction);

  nb::class_<fvm::BagleyJunctionModel>(m, "BagleyJunctionModel")
      .def(nb::init<fvm::BagleyJunctionConfig>(), nb::arg("config") = fvm::BagleyJunctionConfig{})
      .def("config", &fvm::BagleyJunctionModel::config, nb::rv_policy::reference_internal)
      .def("set_config", &fvm::BagleyJunctionModel::set_config, nb::arg("config"))
      .def(
          "evaluate_circular",
          &fvm::BagleyJunctionModel::evaluate_circular,
          nb::arg("mat"),
          nb::arg("Q"),
          nb::arg("D0"),
          nb::arg("D1"),
          nb::arg("T"),
          nb::arg("p"))
      .def(
          "evaluate_slit",
          &fvm::BagleyJunctionModel::evaluate_slit,
          nb::arg("mat"),
          nb::arg("Q"),
          nb::arg("W"),
          nb::arg("H0"),
          nb::arg("H1"),
          nb::arg("T"),
          nb::arg("p"))
      .def(
          "evaluate_gate",
          &fvm::BagleyJunctionModel::evaluate_gate,
          nb::arg("mat"),
          nb::arg("Q"),
          nb::arg("T"),
          nb::arg("p"))
      .def(
          "upstream_gate_pressure",
          &fvm::BagleyJunctionModel::upstream_gate_pressure,
          nb::arg("mat"),
          nb::arg("Q"),
          nb::arg("T"),
          nb::arg("p_cavity_gate"))
      .def(
          "cavity_effective_gate_pressure",
          &fvm::BagleyJunctionModel::cavity_effective_gate_pressure,
          nb::arg("mat"),
          nb::arg("Q"),
          nb::arg("T"),
          nb::arg("p_upstream"),
          nb::arg("p_ambient") = 101325.0)
      .def_static(
          "eval_bagley_power_law",
          &fvm::BagleyJunctionModel::eval_bagley_power_law,
          nb::arg("tau_w"),
          nb::arg("c1"),
          nb::arg("c2"),
          nb::arg("contraction_ratio") = 1e9,
          nb::arg("apply_finite_factor") = false)
      .def_static(
          "eval_cogswell_analytical",
          &fvm::BagleyJunctionModel::eval_cogswell_analytical,
          nb::arg("gamma_a"),
          nb::arg("eta_s"),
          nb::arg("eta_e"),
          nb::arg("n"),
          nb::arg("contraction_ratio") = 1e9);

  nb::class_<fvm::WallSlipConfig>(m, "WallSlipConfig")
      .def(nb::init<>())
      .def_rw("beta_s", &fvm::WallSlipConfig::beta_s)
      .def_rw("tau_c", &fvm::WallSlipConfig::tau_c)
      .def_rw("m", &fvm::WallSlipConfig::m)
      .def_rw("max_slip_velocity", &fvm::WallSlipConfig::max_slip_velocity);

  nb::class_<fvm::WallSlipFaceState>(m, "WallSlipFaceState")
      .def_ro("tau_w", &fvm::WallSlipFaceState::tau_w)
      .def_ro("u_slip", &fvm::WallSlipFaceState::u_slip)
      .def_ro("gamma_dot_wall", &fvm::WallSlipFaceState::gamma_dot_wall)
      .def_ro("slip_length_eff", &fvm::WallSlipFaceState::slip_length_eff)
      .def_ro("tangential_conductance", &fvm::WallSlipFaceState::tangential_conductance)
      .def_ro("is_slipping", &fvm::WallSlipFaceState::is_slipping);

  nb::class_<fvm::SlipPoiseuilleReference>(m, "SlipPoiseuilleReference")
      .def_ro("tau_w", &fvm::SlipPoiseuilleReference::tau_w)
      .def_ro("u_slip", &fvm::SlipPoiseuilleReference::u_slip)
      .def_ro("u_max", &fvm::SlipPoiseuilleReference::u_max)
      .def_ro("u_avg_noslip", &fvm::SlipPoiseuilleReference::u_avg_noslip)
      .def_ro("u_avg_slip", &fvm::SlipPoiseuilleReference::u_avg_slip)
      .def_ro("flow_rate_boost_ratio", &fvm::SlipPoiseuilleReference::flow_rate_boost_ratio)
      .def("z", [](const fvm::SlipPoiseuilleReference& r) { return vec_to_numpy(r.z); })
      .def("u", [](const fvm::SlipPoiseuilleReference& r) { return vec_to_numpy(r.u); });

  nb::class_<fvm::WallSlipModel>(m, "WallSlipModel")
      .def(nb::init<fvm::WallSlipConfig>(), nb::arg("config") = fvm::WallSlipConfig{})
      .def("config", &fvm::WallSlipModel::config, nb::rv_policy::reference_internal)
      .def("set_config", &fvm::WallSlipModel::set_config, nb::arg("config"))
      .def("slip_velocity", &fvm::WallSlipModel::slip_velocity, nb::arg("tau_w"))
      .def(
          "solve_wall_face",
          &fvm::WallSlipModel::solve_wall_face,
          nb::arg("u_tan_mag"),
          nb::arg("eta_f"),
          nb::arg("d_wall"),
          nb::arg("delta_mag"))
      .def(
          "analytical_slit_poiseuille",
          &fvm::WallSlipModel::analytical_slit_poiseuille,
          nb::arg("H"),
          nb::arg("G"),
          nb::arg("K"),
          nb::arg("n"),
          nb::arg("num_points") = 101);

  nb::enum_<fvm::SinkFeatureType>(m, "SinkFeatureType")
      .value("Rib", fvm::SinkFeatureType::Rib)
      .value("Boss", fvm::SinkFeatureType::Boss);

  nb::class_<fvm::SinkMarkFeature>(m, "SinkMarkFeature")
      .def(nb::init<>())
      .def_rw("type", &fvm::SinkMarkFeature::type)
      .def_rw("wall_thickness", &fvm::SinkMarkFeature::wall_thickness)
      .def_rw("rib_thickness", &fvm::SinkMarkFeature::rib_thickness)
      .def_rw("root_fillet_radius", &fvm::SinkMarkFeature::root_fillet_radius)
      .def_rw("gate_distance", &fvm::SinkMarkFeature::gate_distance)
      .def_rw("local_pressure_Pa", &fvm::SinkMarkFeature::local_pressure_Pa)
      .def_rw("core_temperature_K", &fvm::SinkMarkFeature::core_temperature_K)
      .def_rw("frozen_layer_thickness", &fvm::SinkMarkFeature::frozen_layer_thickness)
      .def_rw("frozen_layer_fraction", &fvm::SinkMarkFeature::frozen_layer_fraction)
      .def_rw("apply_gate_distance_loss", &fvm::SinkMarkFeature::apply_gate_distance_loss)
      .def_rw("pressure_decay_l_over_h", &fvm::SinkMarkFeature::pressure_decay_l_over_h);

  nb::class_<fvm::SinkMarkConfig>(m, "SinkMarkConfig")
      .def(nb::init<>())
      .def_rw("T_ambient_K", &fvm::SinkMarkConfig::T_ambient_K)
      .def_rw("p_ambient_Pa", &fvm::SinkMarkConfig::p_ambient_Pa)
      .def_rw("skin_stiffness_coeff", &fvm::SinkMarkConfig::skin_stiffness_coeff)
      .def_rw("default_rib_ratio", &fvm::SinkMarkConfig::default_rib_ratio)
      .def_rw("default_fillet_ratio", &fvm::SinkMarkConfig::default_fillet_ratio)
      .def_rw("nominal_wall_thickness", &fvm::SinkMarkConfig::nominal_wall_thickness)
      .def_rw("features", &fvm::SinkMarkConfig::features);

  nb::class_<fvm::SinkMarkResult>(m, "SinkMarkResult")
      .def_ro("sink_depth_m", &fvm::SinkMarkResult::sink_depth_m)
      .def_ro("sink_depth_um", &fvm::SinkMarkResult::sink_depth_um)
      .def_ro("sink_index_pct", &fvm::SinkMarkResult::sink_index_pct)
      .def_ro("hot_spot_diameter_m", &fvm::SinkMarkResult::hot_spot_diameter_m)
      .def_ro("molten_core_diameter_m", &fvm::SinkMarkResult::molten_core_diameter_m)
      .def_ro("volumetric_shrinkage", &fvm::SinkMarkResult::volumetric_shrinkage)
      .def_ro("effective_packing_pressure_Pa", &fvm::SinkMarkResult::effective_packing_pressure_Pa)
      .def_ro("visible_on_glossy_surface", &fvm::SinkMarkResult::visible_on_glossy_surface)
      .def_ro("severe_defect", &fvm::SinkMarkResult::severe_defect);

  nb::class_<fvm::CavitySinkSummary>(m, "CavitySinkSummary")
      .def_ro("max_sink_depth_um", &fvm::CavitySinkSummary::max_sink_depth_um)
      .def_ro("max_sink_index_pct", &fvm::CavitySinkSummary::max_sink_index_pct)
      .def_ro("mean_sink_depth_um", &fvm::CavitySinkSummary::mean_sink_depth_um)
      .def_ro("feature_results", &fvm::CavitySinkSummary::feature_results);

  nb::class_<fvm::SinkMarkPredictor>(m, "SinkMarkPredictor")
      .def(nb::init<fvm::SinkMarkConfig>(), nb::arg("config") = fvm::SinkMarkConfig{})
      .def("config", &fvm::SinkMarkPredictor::config, nb::rv_policy::reference_internal)
      .def("set_config", &fvm::SinkMarkPredictor::set_config, nb::arg("config"))
      .def("predict", &fvm::SinkMarkPredictor::predict, nb::arg("mat"), nb::arg("feature"))
      .def(
          "analyze_cavity_state",
          &fvm::SinkMarkPredictor::analyze_cavity_state,
          nb::arg("mesh"),
          nb::arg("state"),
          nb::arg("mat"));

  nb::enum_<fvm::GateGeometryType>(m, "GateGeometryType")
      .value("PinGate", fvm::GateGeometryType::PinGate)
      .value("EdgeGate", fvm::GateGeometryType::EdgeGate)
      .value("FanGate", fvm::GateGeometryType::FanGate)
      .value("TabGate", fvm::GateGeometryType::TabGate)
      .value("SubmarineGate", fvm::GateGeometryType::SubmarineGate);

  nb::enum_<fvm::JettingRiskLevel>(m, "JettingRiskLevel")
      .value("Low", fvm::JettingRiskLevel::Low)
      .value("Moderate", fvm::JettingRiskLevel::Moderate)
      .value("High", fvm::JettingRiskLevel::High)
      .value("Severe", fvm::JettingRiskLevel::Severe);

  nb::class_<fvm::JettingInput>(m, "JettingInput")
      .def(nb::init<>())
      .def_rw("gate_type", &fvm::JettingInput::gate_type)
      .def_rw("volume_flow_rate", &fvm::JettingInput::volume_flow_rate)
      .def_rw("gate_diameter", &fvm::JettingInput::gate_diameter)
      .def_rw("gate_width", &fvm::JettingInput::gate_width)
      .def_rw("gate_land_length", &fvm::JettingInput::gate_land_length)
      .def_rw("cavity_thickness", &fvm::JettingInput::cavity_thickness)
      .def_rw("wall_impingement_distance", &fvm::JettingInput::wall_impingement_distance)
      .def_rw("melt_temp_K", &fvm::JettingInput::melt_temp_K)
      .def_rw("pressure_Pa", &fvm::JettingInput::pressure_Pa)
      .def_rw("relaxation_time_s", &fvm::JettingInput::relaxation_time_s);

  nb::class_<fvm::JettingResult>(m, "JettingResult")
      .def_ro("gate_velocity", &fvm::JettingResult::gate_velocity)
      .def_ro("gate_hydraulic_diameter", &fvm::JettingResult::gate_hydraulic_diameter)
      .def_ro("gate_shear_rate", &fvm::JettingResult::gate_shear_rate)
      .def_ro("gate_viscosity", &fvm::JettingResult::gate_viscosity)
      .def_ro("gate_reynolds_number", &fvm::JettingResult::gate_reynolds_number)
      .def_ro("weissenberg_number", &fvm::JettingResult::weissenberg_number)
      .def_ro("deborah_number", &fvm::JettingResult::deborah_number)
      .def_ro("die_swell_ratio", &fvm::JettingResult::die_swell_ratio)
      .def_ro("clearance_ratio", &fvm::JettingResult::clearance_ratio)
      .def_ro("impingement_ratio", &fvm::JettingResult::impingement_ratio)
      .def_ro("momentum_inertia_index", &fvm::JettingResult::momentum_inertia_index)
      .def_ro("jetting_risk_index", &fvm::JettingResult::jetting_risk_index)
      .def_ro("risk_level", &fvm::JettingResult::risk_level)
      .def_ro("is_jetting_prone", &fvm::JettingResult::is_jetting_prone)
      .def_ro("recommendation", &fvm::JettingResult::recommendation);

  nb::class_<fvm::JettingAnalyzer>(m, "JettingAnalyzer")
      .def_static("analyze", &fvm::JettingAnalyzer::analyze, nb::arg("mat"), nb::arg("input"));

  nb::enum_<fvm::CoreSupportType>(m, "CoreSupportType")
      .value("Cantilever", fvm::CoreSupportType::Cantilever)
      .value("ClampedPinned", fvm::CoreSupportType::ClampedPinned)
      .value("ClampedClamped", fvm::CoreSupportType::ClampedClamped)
      .value("PinnedPinned", fvm::CoreSupportType::PinnedPinned);

  nb::enum_<fvm::CoreGateLocation>(m, "CoreGateLocation")
      .value("TipGated", fvm::CoreGateLocation::TipGated)
      .value("BaseGated", fvm::CoreGateLocation::BaseGated);

  nb::class_<fvm::CorePinSpec>(m, "CorePinSpec")
      .def(nb::init<>())
      .def_rw("length", &fvm::CorePinSpec::length)
      .def_rw("outer_diameter_base", &fvm::CorePinSpec::outer_diameter_base)
      .def_rw("outer_diameter_tip", &fvm::CorePinSpec::outer_diameter_tip)
      .def_rw("inner_diameter", &fvm::CorePinSpec::inner_diameter)
      .def_rw("youngs_modulus", &fvm::CorePinSpec::youngs_modulus)
      .def_rw("poissons_ratio", &fvm::CorePinSpec::poissons_ratio)
      .def_rw("nominal_wall_thickness", &fvm::CorePinSpec::nominal_wall_thickness)
      .def_rw("support", &fvm::CorePinSpec::support)
      .def_rw("use_timoshenko_shear", &fvm::CorePinSpec::use_timoshenko_shear)
      .def_rw("num_elements", &fvm::CorePinSpec::num_elements)
      .def_rw("base_origin", &fvm::CorePinSpec::base_origin)
      .def_rw("axis_dir", &fvm::CorePinSpec::axis_dir);

  nb::class_<fvm::CoreShiftFSIConfig>(m, "CoreShiftFSIConfig")
      .def(nb::init<>())
      .def_rw("max_fsi_iters", &fvm::CoreShiftFSIConfig::max_fsi_iters)
      .def_rw("fsi_rel_tol", &fvm::CoreShiftFSIConfig::fsi_rel_tol)
      .def_rw("initial_relaxation", &fvm::CoreShiftFSIConfig::initial_relaxation)
      .def_rw("use_aitken_relaxation", &fvm::CoreShiftFSIConfig::use_aitken_relaxation)
      .def_rw("min_wall_gap_ratio", &fvm::CoreShiftFSIConfig::min_wall_gap_ratio)
      .def_rw("gate_location", &fvm::CoreShiftFSIConfig::gate_location)
      .def_rw("inlet_pressure_Pa", &fvm::CoreShiftFSIConfig::inlet_pressure_Pa)
      .def_rw("outlet_pressure_Pa", &fvm::CoreShiftFSIConfig::outlet_pressure_Pa)
      .def_rw("power_law_index", &fvm::CoreShiftFSIConfig::power_law_index)
      .def_rw("initial_eccentricity_x", &fvm::CoreShiftFSIConfig::initial_eccentricity_x)
      .def_rw("initial_eccentricity_y", &fvm::CoreShiftFSIConfig::initial_eccentricity_y);

  nb::class_<fvm::CoreShiftResult>(m, "CoreShiftResult")
      .def_ro("converged", &fvm::CoreShiftResult::converged)
      .def_ro("fsi_iterations", &fvm::CoreShiftResult::fsi_iterations)
      .def_ro("fsi_residual", &fvm::CoreShiftResult::fsi_residual)
      .def_ro("max_deflection_m", &fvm::CoreShiftResult::max_deflection_m)
      .def_ro("tip_deflection_x_m", &fvm::CoreShiftResult::tip_deflection_x_m)
      .def_ro("tip_deflection_y_m", &fvm::CoreShiftResult::tip_deflection_y_m)
      .def_ro("tip_deflection_mag_m", &fvm::CoreShiftResult::tip_deflection_mag_m)
      .def_ro("one_way_tip_deflection_m", &fvm::CoreShiftResult::one_way_tip_deflection_m)
      .def_ro("fsi_amplification_factor", &fvm::CoreShiftResult::fsi_amplification_factor)
      .def_ro("max_bending_stress_Pa", &fvm::CoreShiftResult::max_bending_stress_Pa)
      .def_ro("min_wall_thickness_m", &fvm::CoreShiftResult::min_wall_thickness_m)
      .def_ro("max_wall_thickness_m", &fvm::CoreShiftResult::max_wall_thickness_m)
      .def_ro("wall_thickness_variation_pct", &fvm::CoreShiftResult::wall_thickness_variation_pct)
      .def("s", [](const fvm::CoreShiftResult& r) { return vec_to_numpy(r.s); })
      .def("delta_x", [](const fvm::CoreShiftResult& r) { return vec_to_numpy(r.delta_x); })
      .def("delta_y", [](const fvm::CoreShiftResult& r) { return vec_to_numpy(r.delta_y); })
      .def("wall_plus_x", [](const fvm::CoreShiftResult& r) { return vec_to_numpy(r.wall_plus_x); })
      .def("wall_minus_x", [](const fvm::CoreShiftResult& r) { return vec_to_numpy(r.wall_minus_x); });

  nb::class_<fvm::CoreShiftSolver>(m, "CoreShiftSolver")
      .def(nb::init<fvm::CorePinSpec>(), nb::arg("core"))
      .def("core", &fvm::CoreShiftSolver::core, nb::rv_policy::reference_internal)
      .def("axial_nodes", &fvm::CoreShiftSolver::axial_nodes)
      .def(
          "analytical_uniform_load_max_deflection",
          &fvm::CoreShiftSolver::analytical_uniform_load_max_deflection,
          nb::arg("q_uniform"))
      .def("solve_beam", &fvm::CoreShiftSolver::solve_beam, nb::arg("q_x"), nb::arg("q_y"))
      .def(
          "solve_fsi",
          &fvm::CoreShiftSolver::solve_fsi,
          nb::arg("fsi_cfg"),
          nb::arg("base_dp_x") = std::vector<Real>{},
          nb::arg("base_dp_y") = std::vector<Real>{});

  nb::class_<fvm::FillPackConfig>(m, "FillPackConfig")
      .def(nb::init<>())
      .def_rw("dt_init", &fvm::FillPackConfig::dt_init)
      .def_rw("dt_min", &fvm::FillPackConfig::dt_min)
      .def_rw("dt_max", &fvm::FillPackConfig::dt_max)
      .def_rw("cfl_max", &fvm::FillPackConfig::cfl_max)
      .def_rw("max_steps", &fvm::FillPackConfig::max_steps)
      .def_rw("end_time", &fvm::FillPackConfig::end_time)
      .def_rw("max_pimple_iters", &fvm::FillPackConfig::max_pimple_iters)
      .def_rw("non_ortho_correctors", &fvm::FillPackConfig::non_ortho_correctors)
      .def_rw("alpha_u", &fvm::FillPackConfig::alpha_u)
      .def_rw("alpha_p", &fvm::FillPackConfig::alpha_p)
      .def_rw("alpha_T", &fvm::FillPackConfig::alpha_T)
      .def_rw("alpha_eta", &fvm::FillPackConfig::alpha_eta)
      .def_rw("pimple_tol", &fvm::FillPackConfig::pimple_tol)
      .def_rw("mom_rel_tol", &fvm::FillPackConfig::mom_rel_tol)
      .def_rw("press_rel_tol", &fvm::FillPackConfig::press_rel_tol)
      .def_rw("energy_rel_tol", &fvm::FillPackConfig::energy_rel_tol)
      .def_rw("max_lin_iters", &fvm::FillPackConfig::max_lin_iters)
      .def_rw("use_mixed_precision_amg", &fvm::FillPackConfig::use_mixed_precision_amg)
      .def_rw("rho_air", &fvm::FillPackConfig::rho_air)
      .def_rw("eta_air", &fvm::FillPackConfig::eta_air)
      .def_rw("max_visc_ratio", &fvm::FillPackConfig::max_visc_ratio)
      .def_rw("p_ambient", &fvm::FillPackConfig::p_ambient)
      .def_rw("vof_c_alpha", &fvm::FillPackConfig::vof_c_alpha)
      .def_rw("vof_subcycles", &fvm::FillPackConfig::vof_subcycles)
      .def_rw("solve_energy", &fvm::FillPackConfig::solve_energy)
      .def_rw("include_viscous_heating", &fvm::FillPackConfig::include_viscous_heating)
      .def_rw("include_compression_heating", &fvm::FillPackConfig::include_compression_heating)
      .def_rw("compressible_packing", &fvm::FillPackConfig::compressible_packing)
      .def_rw("track_frozen_layer", &fvm::FillPackConfig::track_frozen_layer)
      .def_rw("detect_weld_lines", &fvm::FillPackConfig::detect_weld_lines)
      .def_rw("detect_air_traps", &fvm::FillPackConfig::detect_air_traps)
      .def_rw("gravity", &fvm::FillPackConfig::gravity)
      .def_rw("clamp_direction", &fvm::FillPackConfig::clamp_direction)
      .def_rw("T_init", &fvm::FillPackConfig::T_init)
      .def_rw("p_init", &fvm::FillPackConfig::p_init)
      .def_rw("phi_init", &fvm::FillPackConfig::phi_init)
      .def_rw("enable_bagley_loss", &fvm::FillPackConfig::enable_bagley_loss)
      .def_rw("bagley_config", &fvm::FillPackConfig::bagley_config)
      .def_rw("enable_wall_slip", &fvm::FillPackConfig::enable_wall_slip)
      .def_rw("wall_slip_config", &fvm::FillPackConfig::wall_slip_config)
      .def_rw("enable_sink_mark_prediction", &fvm::FillPackConfig::enable_sink_mark_prediction)
      .def_rw("sink_mark_config", &fvm::FillPackConfig::sink_mark_config);

  nb::class_<fvm::SteadySlitOptions>(m, "SteadySlitOptions")
      .def(nb::init<>())
      .def_rw("max_outer_iters", &fvm::SteadySlitOptions::max_outer_iters)
      .def_rw("tol", &fvm::SteadySlitOptions::tol)
      .def_rw("T_init", &fvm::SteadySlitOptions::T_init)
      .def_rw("p_init", &fvm::SteadySlitOptions::p_init)
      .def_rw("solve_energy", &fvm::SteadySlitOptions::solve_energy)
      .def_rw("include_viscous_heating", &fvm::SteadySlitOptions::include_viscous_heating)
      .def_rw("include_thermal_convection", &fvm::SteadySlitOptions::include_thermal_convection)
      .def_rw("include_momentum_convection", &fvm::SteadySlitOptions::include_momentum_convection);

  nb::class_<fvm::TaitPackingOptions>(m, "TaitPackingOptions")
      .def(nb::init<>())
      .def_rw("T_init", &fvm::TaitPackingOptions::T_init)
      .def_rw("p_init", &fvm::TaitPackingOptions::p_init)
      .def_rw("T_ambient", &fvm::TaitPackingOptions::T_ambient)
      .def_rw("p_ambient", &fvm::TaitPackingOptions::p_ambient)
      .def_rw("total_time", &fvm::TaitPackingOptions::total_time)
      .def_rw("dt", &fvm::TaitPackingOptions::dt)
      .def_rw("solve_energy", &fvm::TaitPackingOptions::solve_energy)
      .def_rw("include_compression_heating", &fvm::TaitPackingOptions::include_compression_heating)
      .def_rw("clamp_min_pressure", &fvm::TaitPackingOptions::clamp_min_pressure)
      .def_rw("gate_pressure_profile", &fvm::TaitPackingOptions::gate_pressure_profile);

  nb::class_<fvm::FillPackResult>(m, "FillPackResult")
      .def_ro("converged", &fvm::FillPackResult::converged)
      .def_ro("steps_taken", &fvm::FillPackResult::steps_taken)
      .def_ro("final_time", &fvm::FillPackResult::final_time)
      .def_ro("fill_fraction", &fvm::FillPackResult::fill_fraction)
      .def_ro("max_pressure", &fvm::FillPackResult::max_pressure)
      .def_ro("avg_pressure", &fvm::FillPackResult::avg_pressure)
      .def_ro("max_temperature", &fvm::FillPackResult::max_temperature)
      .def_ro("min_temperature", &fvm::FillPackResult::min_temperature)
      .def_ro("max_velocity", &fvm::FillPackResult::max_velocity)
      .def_ro("max_shear_rate", &fvm::FillPackResult::max_shear_rate)
      .def_ro("clamp_force", &fvm::FillPackResult::clamp_force)
      .def_ro("mass_in_cavity", &fvm::FillPackResult::mass_in_cavity)
      .def_ro("initial_mass_in_cavity", &fvm::FillPackResult::initial_mass_in_cavity)
      .def_ro("cumulative_mass_inflow", &fvm::FillPackResult::cumulative_mass_inflow)
      .def_ro("mass_conservation_rel_error", &fvm::FillPackResult::mass_conservation_rel_error)
      .def_ro("min_phi", &fvm::FillPackResult::min_phi)
      .def_ro("max_phi", &fvm::FillPackResult::max_phi)
      .def_ro("volumetric_shrinkage", &fvm::FillPackResult::volumetric_shrinkage)
      .def_ro("frozen_fraction", &fvm::FillPackResult::frozen_fraction)
      .def_ro("num_weld_cells", &fvm::FillPackResult::num_weld_cells)
      .def_ro("num_air_trap_cells", &fvm::FillPackResult::num_air_trap_cells)
      .def_ro("bagley_entrance_pressure_loss", &fvm::FillPackResult::bagley_entrance_pressure_loss)
      .def_ro("nozzle_pressure_with_bagley", &fvm::FillPackResult::nozzle_pressure_with_bagley)
      .def_ro("max_wall_slip_velocity", &fvm::FillPackResult::max_wall_slip_velocity)
      .def_ro("max_sink_mark_depth_um", &fvm::FillPackResult::max_sink_mark_depth_um)
      .def_ro("max_sink_mark_index_pct", &fvm::FillPackResult::max_sink_mark_index_pct);

  nb::class_<fvm::FVMState>(m, "FVMState")
      .def_ro("num_cells", &fvm::FVMState::num_cells)
      .def_ro("num_faces", &fvm::FVMState::num_faces)
      .def("ux", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_ux()); })
      .def("uy", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_uy()); })
      .def("uz", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_uz()); })
      .def("p", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_p()); })
      .def("T", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_T()); })
      .def("rho", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_rho()); })
      .def("eta", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_eta()); })
      .def("phi", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_phi()); })
      .def("gamma_dot", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_gamma_dot()); })
      .def("fill_time", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_fill_time()); })
      .def("frozen", [](const fvm::FVMState& s) { return vec_u8_to_numpy(s.host_frozen()); })
      .def("weld_angle", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_weld_angle()); })
      .def(
          "air_trap_flag",
          [](const fvm::FVMState& s) { return vec_u8_to_numpy(s.host_air_trap_flag()); })
      .def("mdot_f", [](const fvm::FVMState& s) { return vec_to_numpy(s.host_mdot_f()); });

  nb::class_<fvm::FillPackSolver>(m, "FillPackSolver")
      .def(
          nb::init<const mesh::HybridMesh&, const materials::PolymerMaterial&, const fvm::FillPackConfig&>(),
          nb::arg("mesh"),
          nb::arg("material"),
          nb::arg("config") = fvm::FillPackConfig{},
          nb::keep_alive<1, 2>())
      .def(
          "set_patch_bc",
          nb::overload_cast<const std::string&, const fvm::PatchBC&>(&fvm::FillPackSolver::set_patch_bc),
          nb::arg("patch_name"),
          nb::arg("bc"))
      .def(
          "set_patch_bc",
          nb::overload_cast<int32_t, const fvm::PatchBC&>(&fvm::FillPackSolver::set_patch_bc),
          nb::arg("patch_id"),
          nb::arg("bc"))
      .def(
          "patch_bc",
          &fvm::FillPackSolver::patch_bc,
          nb::arg("patch_id"),
          nb::rv_policy::reference_internal)
      .def(
          "state",
          nb::overload_cast<>(&fvm::FillPackSolver::state, nb::const_),
          nb::rv_policy::reference_internal)
      .def(
          "config",
          nb::overload_cast<>(&fvm::FillPackSolver::config),
          nb::rv_policy::reference_internal)
      .def(
          "solve_steady_slit_flow",
          &fvm::FillPackSolver::solve_steady_slit_flow,
          nb::arg("opts") = fvm::SteadySlitOptions{})
      .def(
          "solve_transient_conduction_solidification",
          &fvm::FillPackSolver::solve_transient_conduction_solidification,
          nb::arg("T_init"),
          nb::arg("T_wall"),
          nb::arg("total_time"),
          nb::arg("dt"),
          nb::arg("h_conv") = 0.0)
      .def(
          "solve_tait_cavity_packing",
          &fvm::FillPackSolver::solve_tait_cavity_packing,
          nb::arg("opts") = fvm::TaitPackingOptions{})
      .def(
          "run_fill_pack",
          &fvm::FillPackSolver::run_fill_pack,
          nb::arg("controller"))
      .def("compute_fill_fraction", &fvm::FillPackSolver::compute_fill_fraction)
      .def("compute_polymer_mass", &fvm::FillPackSolver::compute_polymer_mass)
      .def("compute_clamp_force", &fvm::FillPackSolver::compute_clamp_force)
      .def("compute_frozen_fraction", &fvm::FillPackSolver::compute_frozen_fraction)
      .def("detect_air_traps", &fvm::FillPackSolver::detect_air_traps);

  // =========================================================================
  // CAD, Custom BLM Mesher & External Importers (Phase 2)
  // =========================================================================
  nb::class_<cad::HealingReport>(m, "HealingReport")
      .def_ro("initial_vertices", &cad::HealingReport::initial_vertices)
      .def_ro("final_vertices", &cad::HealingReport::final_vertices)
      .def_ro("welded_vertices", &cad::HealingReport::welded_vertices)
      .def_ro("final_triangles", &cad::HealingReport::final_triangles)
      .def_ro("is_manifold", &cad::HealingReport::is_manifold)
      .def_ro("is_watertight", &cad::HealingReport::is_watertight)
      .def_ro("signed_volume", &cad::HealingReport::signed_volume);

  nb::class_<cad::SurfaceMesh>(m, "SurfaceMesh")
      .def(nb::init<>())
      .def("num_vertices", &cad::SurfaceMesh::num_vertices)
      .def("num_triangles", &cad::SurfaceMesh::num_triangles)
      .def("surface_area", &cad::SurfaceMesh::surface_area)
      .def("signed_volume", &cad::SurfaceMesh::signed_volume)
      .def("is_watertight", &cad::SurfaceMesh::is_watertight)
      .def("heal", &cad::SurfaceMesh::heal, nb::arg("weld_tolerance") = 1e-7)
      .def("estimate_wall_thickness_triangles", [](const cad::SurfaceMesh& self) {
        return vec_to_numpy(self.estimate_wall_thickness_triangles());
      })
      .def("estimate_wall_thickness_vertices", [](const cad::SurfaceMesh& self) {
        return vec_to_numpy(self.estimate_wall_thickness_vertices());
      })
      .def("write_stl_ascii", &cad::SurfaceMesh::write_stl_ascii, nb::arg("filepath"))
      .def("write_stl_binary", &cad::SurfaceMesh::write_stl_binary, nb::arg("filepath"))
      .def_static(
          "read_stl",
          &cad::SurfaceMesh::read_stl,
          nb::arg("filepath"),
          nb::arg("weld_tolerance") = 1e-9)
      .def("write_obj", &cad::SurfaceMesh::write_obj, nb::arg("filepath"))
      .def_static("read_obj", &cad::SurfaceMesh::read_obj, nb::arg("filepath"))
      .def(
          "write_usda",
          &cad::SurfaceMesh::write_usda,
          nb::arg("filepath"),
          nb::arg("prim_name") = "Part")
      .def_static("read_usda", &cad::SurfaceMesh::read_usda, nb::arg("filepath"));

  nb::class_<cad::TessellationParams>(m, "TessellationParams")
      .def(nb::init<>())
      .def_rw("max_edge_length", &cad::TessellationParams::max_edge_length)
      .def_rw("min_edge_length", &cad::TessellationParams::min_edge_length)
      .def_rw("chord_tolerance", &cad::TessellationParams::chord_tolerance)
      .def_rw("cylinder_segments", &cad::TessellationParams::cylinder_segments)
      .def_rw("heal_surface", &cad::TessellationParams::heal_surface);

  nb::class_<cad::BRepBody>(m, "BRepBody")
      .def_ro("name", &cad::BRepBody::name)
      .def_ro("source_format", &cad::BRepBody::source_format)
      .def_ro("is_exact_nurbs", &cad::BRepBody::is_exact_nurbs)
      .def("valid", &cad::BRepBody::valid);

  nb::class_<cad::UsdBRepAdapter>(m, "UsdBRepAdapter")
      .def(nb::init<>())
      .def("kernel_name", &cad::UsdBRepAdapter::kernel_name)
      .def("has_exact_nurbs", &cad::UsdBRepAdapter::has_exact_nurbs)
      .def(
          "make_box",
          &cad::UsdBRepAdapter::make_box,
          nb::arg("lx"),
          nb::arg("ly"),
          nb::arg("lz"),
          nb::arg("origin") = Vec3{0.0, 0.0, 0.0},
          nb::arg("name") = "box")
      .def(
          "make_plate",
          &cad::UsdBRepAdapter::make_plate,
          nb::arg("lx"),
          nb::arg("ly"),
          nb::arg("thickness"),
          nb::arg("name") = "plate")
      .def(
          "make_ribbed_plate",
          &cad::UsdBRepAdapter::make_ribbed_plate,
          nb::arg("lx"),
          nb::arg("ly"),
          nb::arg("base_thickness"),
          nb::arg("rib_thickness"),
          nb::arg("rib_height"),
          nb::arg("num_ribs") = 1,
          nb::arg("name") = "ribbed_plate")
      .def(
          "make_l_bracket",
          &cad::UsdBRepAdapter::make_l_bracket,
          nb::arg("leg1_length"),
          nb::arg("leg2_length"),
          nb::arg("width"),
          nb::arg("thickness"),
          nb::arg("rib_thickness") = 0.0,
          nb::arg("rib_height") = 0.0,
          nb::arg("name") = "l_bracket")
      .def(
          "make_cylinder",
          &cad::UsdBRepAdapter::make_cylinder,
          nb::arg("radius"),
          nb::arg("height"),
          nb::arg("base_center") = Vec3{0.0, 0.0, 0.0},
          nb::arg("axis") = Vec3{0.0, 0.0, 1.0},
          nb::arg("name") = "cylinder")
      .def(
          "subtract_mold_cavity",
          &cad::UsdBRepAdapter::subtract_mold_cavity,
          nb::arg("mold_block"),
          nb::arg("part_cavity"),
          nb::arg("name") = "mold_with_cavity")
      .def(
          "tessellate",
          &cad::UsdBRepAdapter::tessellate,
          nb::arg("body"),
          nb::arg("params") = cad::TessellationParams{});

  nb::class_<mesher::BLMParams>(m, "BLMParams")
      .def(nb::init<>())
      .def_rw("num_layers", &mesher::BLMParams::num_layers)
      .def_rw("growth_ratio", &mesher::BLMParams::growth_ratio)
      .def_rw("first_layer_height", &mesher::BLMParams::first_layer_height)
      .def_rw("target_total_height", &mesher::BLMParams::target_total_height)
      .def_rw("max_thickness_ratio", &mesher::BLMParams::max_thickness_ratio);

  nb::class_<mesher::BLMReport>(m, "BLMReport")
      .def_ro("num_prism_cells", &mesher::BLMReport::num_prism_cells)
      .def_ro("num_tet_cells", &mesher::BLMReport::num_tet_cells)
      .def_ro("num_inverted_elements", &mesher::BLMReport::num_inverted_elements)
      .def_ro("min_wall_thickness", &mesher::BLMReport::min_wall_thickness)
      .def_ro("max_wall_thickness", &mesher::BLMReport::max_wall_thickness)
      .def_ro("total_volume", &mesher::BLMReport::total_volume)
      .def_ro("divergence_closure_error", &mesher::BLMReport::divergence_closure_error);

  nb::class_<mesher::BLMMesher>(m, "BLMMesher")
      .def(nb::init<>())
      .def(
          "generate",
          [](const mesher::BLMMesher& self,
             const cad::SurfaceMesh& surface,
             const mesher::BLMParams& params) {
            mesher::BLMReport rep;
            auto mesh = self.generate(surface, params, &rep);
            return std::make_pair(std::move(mesh), std::move(rep));
          },
          nb::arg("surface"),
          nb::arg("params") = mesher::BLMParams{});

  m.def(
      "import_gmsh_msh",
      [](const std::string& filepath) { return mesher::import_gmsh_msh(filepath, nullptr); },
      nb::arg("filepath"));
  m.def(
      "import_vtu",
      [](const std::string& filepath) { return mesher::import_vtu(filepath, nullptr); },
      nb::arg("filepath"));

  // =========================================================================
  // 1D Radial-Shell Runner Network Solver (Phase 2)
  // =========================================================================
  nb::enum_<runners::CrossSectionType>(m, "CrossSectionType")
      .value("Circular", runners::CrossSectionType::Circular)
      .value("Trapezoidal", runners::CrossSectionType::Trapezoidal)
      .value("Annular", runners::CrossSectionType::Annular);

  nb::enum_<runners::RunnerThermalMode>(m, "RunnerThermalMode")
      .value("ColdRunner", runners::RunnerThermalMode::ColdRunner)
      .value("HotRunner", runners::RunnerThermalMode::HotRunner);

  nb::enum_<runners::SegmentRole>(m, "SegmentRole")
      .value("Generic", runners::SegmentRole::Generic)
      .value("Sprue", runners::SegmentRole::Sprue)
      .value("PrimaryRunner", runners::SegmentRole::PrimaryRunner)
      .value("SecondaryRunner", runners::SegmentRole::SecondaryRunner)
      .value("SubmarineGate", runners::SegmentRole::SubmarineGate)
      .value("PinGate", runners::SegmentRole::PinGate)
      .value("HotDrop", runners::SegmentRole::HotDrop);

  nb::enum_<runners::NodeType>(m, "NodeType")
      .value("Inlet", runners::NodeType::Inlet)
      .value("Junction", runners::NodeType::Junction)
      .value("Gate", runners::NodeType::Gate);

  nb::class_<runners::CrossSectionSpec>(m, "CrossSectionSpec")
      .def(nb::init<>())
      .def_static(
          "make_circular",
          &runners::CrossSectionSpec::make_circular,
          nb::arg("r"),
          nb::arg("r_end") = -1.0)
      .def_static(
          "make_trapezoidal",
          &runners::CrossSectionSpec::make_trapezoidal,
          nb::arg("width_top"),
          nb::arg("width_bottom"),
          nb::arg("height"))
      .def_static(
          "make_annular",
          &runners::CrossSectionSpec::make_annular,
          nb::arg("r_inner"),
          nb::arg("r_outer"))
      .def("area", &runners::CrossSectionSpec::area, nb::arg("xi") = 0.5);

  nb::class_<runners::RunnerNetwork>(m, "RunnerNetwork")
      .def(nb::init<>())
      .def(
          "add_node",
          &runners::RunnerNetwork::add_node,
          nb::arg("position"),
          nb::arg("type"),
          nb::arg("name") = "",
          nb::arg("patch_id") = -1)
      .def(
          "add_segment",
          nb::overload_cast<
              Index,
              Index,
              const runners::CrossSectionSpec&,
              runners::RunnerThermalMode,
              Real,
              runners::SegmentRole,
              int,
              int,
              const std::string&>(&runners::RunnerNetwork::add_segment),
          nb::arg("node_start"),
          nb::arg("node_end"),
          nb::arg("section"),
          nb::arg("thermal_mode") = runners::RunnerThermalMode::ColdRunner,
          nb::arg("wall_temp_K") = 333.15,
          nb::arg("role") = runners::SegmentRole::Generic,
          nb::arg("num_axial_cvs") = 8,
          nb::arg("num_radial_shells") = 12,
          nb::arg("name") = "")
      .def("num_nodes", &runners::RunnerNetwork::num_nodes)
      .def("num_segments", &runners::RunnerNetwork::num_segments)
      .def("num_gates", &runners::RunnerNetwork::num_gates);

  nb::class_<runners::GateCouplingState>(m, "GateCouplingState")
      .def(nb::init<>())
      .def_ro("gate_index", &runners::GateCouplingState::gate_index)
      .def_ro("gate_pressure", &runners::GateCouplingState::gate_pressure)
      .def_ro("gate_mass_flux", &runners::GateCouplingState::gate_mass_flux)
      .def_ro("gate_volume_flux", &runners::GateCouplingState::gate_volume_flux)
      .def_ro("gate_bulk_temp", &runners::GateCouplingState::gate_bulk_temp)
      .def_ro("frozen_fraction", &runners::GateCouplingState::frozen_fraction)
      .def_ro("is_frozen", &runners::GateCouplingState::is_frozen)
      .def_ro("freeze_time", &runners::GateCouplingState::freeze_time);

  nb::class_<runners::RunnerSolverConfig>(m, "RunnerSolverConfig")
      .def(nb::init<>())
      .def_rw("max_network_iters", &runners::RunnerSolverConfig::max_network_iters)
      .def_rw("max_coupling_iters", &runners::RunnerSolverConfig::max_coupling_iters)
      .def_rw("flow_rel_tol", &runners::RunnerSolverConfig::flow_rel_tol)
      .def_rw("temp_abs_tol", &runners::RunnerSolverConfig::temp_abs_tol)
      .def_rw("gate_freeze_threshold", &runners::RunnerSolverConfig::gate_freeze_threshold)
      .def_rw("max_inlet_pressure", &runners::RunnerSolverConfig::max_inlet_pressure)
      .def_rw("enforce_pressure_limit", &runners::RunnerSolverConfig::enforce_pressure_limit)
      .def_rw("isothermal", &runners::RunnerSolverConfig::isothermal);

  nb::class_<runners::RunnerNetworkResult>(m, "RunnerNetworkResult")
      .def_ro("time", &runners::RunnerNetworkResult::time)
      .def_ro("inlet_pressure", &runners::RunnerNetworkResult::inlet_pressure)
      .def_ro("total_volume_flow_rate", &runners::RunnerNetworkResult::total_volume_flow_rate)
      .def_ro("total_mass_flow_rate", &runners::RunnerNetworkResult::total_mass_flow_rate)
      .def_ro("mass_balance_error", &runners::RunnerNetworkResult::mass_balance_error)
      .def_ro("flow_imbalance_ratio", &runners::RunnerNetworkResult::flow_imbalance_ratio)
      .def_ro("converged", &runners::RunnerNetworkResult::converged)
      .def_ro("all_gates_frozen", &runners::RunnerNetworkResult::all_gates_frozen)
      .def_ro("gates", &runners::RunnerNetworkResult::gates);

  nb::class_<runners::RunnerNetworkSolver>(m, "RunnerNetworkSolver")
      .def(
          nb::init<runners::RunnerNetwork, materials::PolymerMaterial, runners::RunnerSolverConfig>(),
          nb::arg("network"),
          nb::arg("material"),
          nb::arg("config") = runners::RunnerSolverConfig{})
      .def(
          "set_inlet_flow_rate",
          &runners::RunnerNetworkSolver::set_inlet_flow_rate,
          nb::arg("volumetric_flow_rate_m3s"),
          nb::arg("melt_temp_K"))
      .def(
          "set_inlet_pressure",
          &runners::RunnerNetworkSolver::set_inlet_pressure,
          nb::arg("inlet_pressure_Pa"),
          nb::arg("melt_temp_K"))
      .def(
          "set_gate_pressure",
          &runners::RunnerNetworkSolver::set_gate_pressure,
          nb::arg("gate_idx"),
          nb::arg("pressure_Pa"))
      .def(
          "set_gate_valve_state",
          &runners::RunnerNetworkSolver::set_gate_valve_state,
          nb::arg("gate_idx"),
          nb::arg("open"))
      .def("solve_isothermal_steady", &runners::RunnerNetworkSolver::solve_isothermal_steady)
      .def("solve_steady", &runners::RunnerNetworkSolver::solve_steady)
      .def("step", &runners::RunnerNetworkSolver::step, nb::arg("dt"))
      .def("gate_states", &runners::RunnerNetworkSolver::gate_states);

  // =========================================================================
  // Dual Mold Cooling: PipeNetwork, 3D CHT, H-Matrix BEM, AA(2) Multi-Cycle (Phase 3)
  // =========================================================================
  nb::class_<cooling::CoolantProperties>(m, "CoolantProperties")
      .def(nb::init<>())
      .def_rw("name", &cooling::CoolantProperties::name)
      .def_rw("density", &cooling::CoolantProperties::density)
      .def_rw("viscosity", &cooling::CoolantProperties::viscosity)
      .def_rw("specific_heat", &cooling::CoolantProperties::specific_heat)
      .def_rw("conductivity", &cooling::CoolantProperties::conductivity)
      .def("prandtl", &cooling::CoolantProperties::prandtl)
      .def_static("water", &cooling::CoolantProperties::water, nb::arg("temp_K") = 313.15)
      .def_static(
          "ethylene_glycol_water",
          &cooling::CoolantProperties::ethylene_glycol_water,
          nb::arg("glycol_mass_frac") = 0.30,
          nb::arg("temp_K") = 313.15)
      .def_static("thermal_oil", &cooling::CoolantProperties::thermal_oil, nb::arg("temp_K") = 413.15);

  nb::enum_<cooling::PipeNodeBC>(m, "PipeNodeBC")
      .value("Internal", cooling::PipeNodeBC::Internal)
      .value("FixedPressure", cooling::PipeNodeBC::FixedPressure)
      .value("FixedFlow", cooling::PipeNodeBC::FixedFlow);

  nb::class_<cooling::PipeSegment>(m, "PipeSegment")
      .def(nb::init<>())
      .def_static(
          "make_pipe",
          &cooling::PipeSegment::make_pipe,
          nb::arg("start"),
          nb::arg("end"),
          nb::arg("diameter"),
          nb::arg("length") = 0.0,
          nb::arg("roughness") = 1.5e-5,
          nb::arg("minor_K") = 0.0,
          nb::arg("name") = "")
      .def_static(
          "make_baffle",
          &cooling::PipeSegment::make_baffle,
          nb::arg("start"),
          nb::arg("end"),
          nb::arg("bore_diameter"),
          nb::arg("blade_thickness"),
          nb::arg("blade_length"),
          nb::arg("roughness") = 1.5e-5,
          nb::arg("turn_loss_K") = 2.5,
          nb::arg("name") = "")
      .def_static(
          "make_bubbler",
          &cooling::PipeSegment::make_bubbler,
          nb::arg("start"),
          nb::arg("end"),
          nb::arg("bore_diameter"),
          nb::arg("inner_tube_od"),
          nb::arg("height"),
          nb::arg("roughness") = 1.5e-5,
          nb::arg("turn_loss_K") = 3.0,
          nb::arg("name") = "");

  nb::class_<cooling::SegmentResult>(m, "PipeSegmentResult")
      .def_ro("flow_rate_m3s", &cooling::SegmentResult::flow_rate_m3s)
      .def_ro("pressure_drop_Pa", &cooling::SegmentResult::pressure_drop_Pa)
      .def_ro("reynolds", &cooling::SegmentResult::reynolds)
      .def_ro("nusselt", &cooling::SegmentResult::nusselt)
      .def_ro("htc_W_m2K", &cooling::SegmentResult::htc_W_m2K)
      .def_ro("temp_in_K", &cooling::SegmentResult::temp_in_K)
      .def_ro("temp_out_K", &cooling::SegmentResult::temp_out_K)
      .def_ro("is_turbulent", &cooling::SegmentResult::is_turbulent);

  nb::class_<cooling::PipeNetworkResult>(m, "PipeNetworkResult")
      .def_ro("converged", &cooling::PipeNetworkResult::converged)
      .def_ro("newton_iterations", &cooling::PipeNetworkResult::newton_iterations)
      .def_ro("max_nodal_mass_residual_m3s", &cooling::PipeNetworkResult::max_nodal_mass_residual_m3s)
      .def_ro("total_inflow_m3s", &cooling::PipeNetworkResult::total_inflow_m3s)
      .def_ro("total_pressure_drop_Pa", &cooling::PipeNetworkResult::total_pressure_drop_Pa)
      .def_ro("total_heat_removed_W", &cooling::PipeNetworkResult::total_heat_removed_W)
      .def_ro("segments", &cooling::PipeNetworkResult::segments);

  nb::class_<cooling::PipeNetwork>(m, "PipeNetwork")
      .def(nb::init<>())
      .def(
          "add_node",
          &cooling::PipeNetwork::add_node,
          nb::arg("pos"),
          nb::arg("bc") = cooling::PipeNodeBC::Internal,
          nb::arg("bc_value") = 0.0,
          nb::arg("inlet_temp_K") = 313.15,
          nb::arg("name") = "")
      .def("add_segment", &cooling::PipeNetwork::add_segment, nb::arg("seg"))
      .def("num_nodes", &cooling::PipeNetwork::num_nodes)
      .def("num_segments", &cooling::PipeNetwork::num_segments)
      .def(
          "solve",
          [](const cooling::PipeNetwork& self, const cooling::CoolantProperties& fluid) {
            return self.solve(fluid);
          },
          nb::arg("fluid"));

  nb::class_<cooling::ThermalMaterial>(m, "ThermalMaterial")
      .def(nb::init<>())
      .def_rw("name", &cooling::ThermalMaterial::name)
      .def_rw("k", &cooling::ThermalMaterial::k)
      .def_rw("rho", &cooling::ThermalMaterial::rho)
      .def_rw("cp", &cooling::ThermalMaterial::cp)
      .def_static("p20_steel", &cooling::ThermalMaterial::p20_steel)
      .def_static("h13_steel", &cooling::ThermalMaterial::h13_steel)
      .def_static("becu_insert", &cooling::ThermalMaterial::becu_insert)
      .def_static("polymer_abs", &cooling::ThermalMaterial::polymer_abs)
      .def_static("polymer_pp", &cooling::ThermalMaterial::polymer_pp);

  nb::class_<cooling::ThermalPatchBC>(m, "ThermalPatchBC")
      .def(nb::init<>())
      .def_static("make_adiabatic", &cooling::ThermalPatchBC::make_adiabatic)
      .def_static("make_dirichlet", &cooling::ThermalPatchBC::make_dirichlet, nb::arg("T_K"))
      .def_static("make_neumann", &cooling::ThermalPatchBC::make_neumann, nb::arg("q_in_W_m2"))
      .def_static(
          "make_robin",
          &cooling::ThermalPatchBC::make_robin,
          nb::arg("h_W_m2K"),
          nb::arg("T_inf_K"),
          nb::arg("eps") = 0.0)
      .def_static("make_pipe_coupled", &cooling::ThermalPatchBC::make_pipe_coupled, nb::arg("seg_id"));

  nb::class_<cooling::CHTSolveResult>(m, "CHTSolveResult")
      .def_ro("converged", &cooling::CHTSolveResult::converged)
      .def_ro("linear_iterations", &cooling::CHTSolveResult::linear_iterations)
      .def_ro("relative_residual", &cooling::CHTSolveResult::relative_residual)
      .def_ro("min_temp_K", &cooling::CHTSolveResult::min_temp_K)
      .def_ro("max_temp_K", &cooling::CHTSolveResult::max_temp_K)
      .def("temperature", [](const cooling::CHTSolveResult& self) {
        return vec_to_numpy(self.host_temperature);
      });

  nb::class_<cooling::CHTSolver>(m, "CHTSolver")
      .def(nb::init<const mesh::HybridMesh&>(), nb::arg("mesh"), nb::keep_alive<1, 2>())
      .def("set_region_material", &cooling::CHTSolver::set_region_material, nb::arg("region_id"), nb::arg("mat"))
      .def("set_cell_regions", &cooling::CHTSolver::set_cell_regions, nb::arg("cell_region_ids"))
      .def(
          "set_interface_contact_resistance",
          &cooling::CHTSolver::set_interface_contact_resistance,
          nb::arg("region_a"),
          nb::arg("region_b"),
          nb::arg("R_c_m2K_W"))
      .def(
          "set_patch_bc",
          nb::overload_cast<const std::string&, cooling::ThermalPatchBC>(&cooling::CHTSolver::set_patch_bc),
          nb::arg("patch_name"),
          nb::arg("bc"))
      .def("solve_steady", [](const cooling::CHTSolver& self) { return self.solve_steady(); });

  nb::class_<cooling::BEMSurfaceMesh>(m, "BEMSurfaceMesh")
      .def(nb::init<>())
      .def("num_panels", &cooling::BEMSurfaceMesh::num_panels)
      .def("total_area", &cooling::BEMSurfaceMesh::total_area)
      .def_static(
          "from_hybrid_mesh_boundary",
          &cooling::BEMSurfaceMesh::from_hybrid_mesh_boundary,
          nb::arg("mesh"))
      .def_static(
          "make_box",
          &cooling::BEMSurfaceMesh::make_box,
          nb::arg("lx"),
          nb::arg("ly"),
          nb::arg("lz"),
          nb::arg("nx"),
          nb::arg("ny"),
          nb::arg("nz"));

  nb::class_<cooling::BEMPatchBC>(m, "BEMPatchBC")
      .def(nb::init<>())
      .def_static("make_dirichlet", &cooling::BEMPatchBC::make_dirichlet, nb::arg("T_K"))
      .def_static("make_neumann", &cooling::BEMPatchBC::make_neumann, nb::arg("q_in_W_m2"))
      .def_static(
          "make_robin",
          &cooling::BEMPatchBC::make_robin,
          nb::arg("h_W_m2K"),
          nb::arg("T_inf_K"));

  nb::class_<cooling::BEMOptions>(m, "BEMOptions")
      .def(nb::init<>())
      .def_rw("enable_hmatrix", &cooling::BEMOptions::enable_hmatrix)
      .def_rw("aca_tol", &cooling::BEMOptions::aca_tol)
      .def_rw("max_aca_rank", &cooling::BEMOptions::max_aca_rank);

  nb::class_<cooling::BEMSolveResult>(m, "BEMSolveResult")
      .def_ro("converged", &cooling::BEMSolveResult::converged)
      .def_ro("fgmres_iterations", &cooling::BEMSolveResult::fgmres_iterations)
      .def_ro("relative_residual", &cooling::BEMSolveResult::relative_residual)
      .def_ro("net_heat_balance_W", &cooling::BEMSolveResult::net_heat_balance_W)
      .def("panel_temp_K", [](const cooling::BEMSolveResult& self) {
        return vec_to_numpy(self.panel_temp_K);
      });

  nb::class_<cooling::BEMSolver>(m, "BEMSolver")
      .def(
          nb::init<cooling::BEMSurfaceMesh, Real, cooling::BEMOptions>(),
          nb::arg("surface"),
          nb::arg("conductivity_k"),
          nb::arg("opts") = cooling::BEMOptions{})
      .def(
          "set_patch_bc",
          nb::overload_cast<const std::string&, cooling::BEMPatchBC>(&cooling::BEMSolver::set_patch_bc),
          nb::arg("patch_name"),
          nb::arg("bc"))
      .def("solve", &cooling::BEMSolver::solve);

  nb::enum_<cooling::CycleAccelerationMethod>(m, "CycleAccelerationMethod")
      .value("Picard", cooling::CycleAccelerationMethod::Picard)
      .value("Aitken", cooling::CycleAccelerationMethod::Aitken)
      .value("Anderson", cooling::CycleAccelerationMethod::Anderson);

  nb::class_<cooling::MultiCycleOptions>(m, "MultiCycleOptions")
      .def(nb::init<>())
      .def_rw("method", &cooling::MultiCycleOptions::method)
      .def_rw("anderson_depth", &cooling::MultiCycleOptions::anderson_depth)
      .def_rw("tol_linf_K", &cooling::MultiCycleOptions::tol_linf_K)
      .def_rw("max_cycles", &cooling::MultiCycleOptions::max_cycles);

  nb::class_<cooling::MultiCycleController>(m, "MultiCycleController")
      .def(nb::init<cooling::MultiCycleOptions>(), nb::arg("opts") = cooling::MultiCycleOptions{})
      .def("reset", &cooling::MultiCycleController::reset);

  // =========================================================================
  // 3D Fiber Orientation & Micromechanics (Phase 4A)
  // =========================================================================
  nb::class_<fibers::SymTensor2>(m, "SymTensor2")
      .def(nb::init<>())
      .def(
          nb::init<Real, Real, Real, Real, Real, Real>(),
          nb::arg("a11"),
          nb::arg("a22"),
          nb::arg("a33"),
          nb::arg("a12") = 0.0,
          nb::arg("a13") = 0.0,
          nb::arg("a23") = 0.0)
      .def_rw("a11", &fibers::SymTensor2::a11)
      .def_rw("a22", &fibers::SymTensor2::a22)
      .def_rw("a33", &fibers::SymTensor2::a33)
      .def_rw("a12", &fibers::SymTensor2::a12)
      .def_rw("a13", &fibers::SymTensor2::a13)
      .def_rw("a23", &fibers::SymTensor2::a23)
      .def("trace", &fibers::SymTensor2::trace)
      .def("det", &fibers::SymTensor2::det)
      .def("is_realizable", &fibers::SymTensor2::is_realizable, nb::arg("tol") = 1e-10)
      .def("project_realizable", &fibers::SymTensor2::project_realizable)
      .def_static("isotropic", &fibers::SymTensor2::isotropic)
      .def_static("from_direction", &fibers::SymTensor2::from_direction, nb::arg("p"));

  nb::enum_<fibers::ClosureModel>(m, "ClosureModel")
      .value("Linear", fibers::ClosureModel::Linear)
      .value("Quadratic", fibers::ClosureModel::Quadratic)
      .value("Hybrid", fibers::ClosureModel::Hybrid)
      .value("IBOF", fibers::ClosureModel::IBOF);

  nb::enum_<fibers::OrientationModel>(m, "OrientationModel")
      .value("Jeffery", fibers::OrientationModel::Jeffery)
      .value("FolgarTucker", fibers::OrientationModel::FolgarTucker)
      .value("RSC", fibers::OrientationModel::RSC)
      .value("ARD_RSC", fibers::OrientationModel::ARD_RSC);

  nb::class_<fibers::OrientationParams>(m, "OrientationParams")
      .def(nb::init<>())
      .def_rw("model", &fibers::OrientationParams::model)
      .def_rw("closure", &fibers::OrientationParams::closure)
      .def_rw("aspect_ratio", &fibers::OrientationParams::aspect_ratio)
      .def_rw("ci", &fibers::OrientationParams::ci)
      .def_rw("kappa", &fibers::OrientationParams::kappa);

  nb::class_<fibers::MatrixProperties>(m, "MatrixProperties")
      .def(nb::init<>())
      .def_rw("E", &fibers::MatrixProperties::E)
      .def_rw("nu", &fibers::MatrixProperties::nu)
      .def_rw("alpha", &fibers::MatrixProperties::alpha);

  nb::class_<fibers::FiberProperties>(m, "FiberProperties")
      .def(nb::init<>())
      .def_rw("E1", &fibers::FiberProperties::E1)
      .def_rw("E2", &fibers::FiberProperties::E2)
      .def_rw("G12", &fibers::FiberProperties::G12)
      .def_rw("nu12", &fibers::FiberProperties::nu12)
      .def_rw("nu23", &fibers::FiberProperties::nu23)
      .def_rw("alpha1", &fibers::FiberProperties::alpha1)
      .def_rw("alpha2", &fibers::FiberProperties::alpha2)
      .def_rw("aspect_ratio", &fibers::FiberProperties::aspect_ratio)
      .def_rw("volume_fraction", &fibers::FiberProperties::volume_fraction)
      .def_static(
          "isotropic_glass",
          &fibers::FiberProperties::isotropic_glass,
          nb::arg("E"),
          nb::arg("nu"),
          nb::arg("alpha"),
          nb::arg("aspect_ratio"),
          nb::arg("volume_fraction"));

  nb::class_<fibers::StiffnessMatrix6x6>(m, "StiffnessMatrix6x6")
      .def(nb::init<>())
      .def("is_positive_definite", &fibers::StiffnessMatrix6x6::is_positive_definite, nb::arg("tol") = 0.0)
      .def("min_eigenvalue", &fibers::StiffnessMatrix6x6::min_eigenvalue)
      .def("to_row_major", &fibers::StiffnessMatrix6x6::to_row_major);

  nb::class_<fibers::CTEVector6>(m, "CTEVector6")
      .def(nb::init<>())
      .def("alpha_xx", &fibers::CTEVector6::alpha_xx)
      .def("alpha_yy", &fibers::CTEVector6::alpha_yy)
      .def("alpha_zz", &fibers::CTEVector6::alpha_zz)
      .def("gamma_xy", &fibers::CTEVector6::gamma_xy);

  nb::class_<fibers::EffectiveProperties>(m, "EffectiveProperties")
      .def_ro("C_eff", &fibers::EffectiveProperties::C_eff)
      .def_ro("alpha_eff", &fibers::EffectiveProperties::alpha_eff);

  m.def(
      "homogenize_fiber_composite",
      &fibers::homogenize,
      nb::arg("mat"),
      nb::arg("fib"),
      nb::arg("A"),
      nb::arg("closure") = fibers::ClosureModel::IBOF);

  nb::class_<fibers::FiberFieldState>(m, "FiberFieldState")
      .def_ro("num_cells", &fibers::FiberFieldState::num_cells)
      .def("a11", [](const fibers::FiberFieldState& s) { return vec_to_numpy(s.host_a11()); })
      .def("a22", [](const fibers::FiberFieldState& s) { return vec_to_numpy(s.host_a22()); })
      .def("a33", [](const fibers::FiberFieldState& s) { return vec_to_numpy(s.host_a33()); })
      .def("a12", [](const fibers::FiberFieldState& s) { return vec_to_numpy(s.host_a12()); })
      .def("a13", [](const fibers::FiberFieldState& s) { return vec_to_numpy(s.host_a13()); })
      .def("a23", [](const fibers::FiberFieldState& s) { return vec_to_numpy(s.host_a23()); });

  nb::class_<fibers::FiberOrientationSolver>(m, "FiberOrientationSolver")
      .def(
          nb::init<const mesh::HybridMesh&, const fibers::OrientationParams&>(),
          nb::arg("mesh"),
          nb::arg("params") = fibers::OrientationParams{},
          nb::keep_alive<1, 2>())
      .def(
          "initialize",
          &fibers::FiberOrientationSolver::initialize,
          nb::arg("A0") = fibers::SymTensor2::isotropic(),
          nb::arg("L0") = -1.0)
      .def(
          "state",
          nb::overload_cast<>(&fibers::FiberOrientationSolver::state, nb::const_),
          nb::rv_policy::reference_internal);

  // =========================================================================
  // Dual-Fidelity Structural Warpage & Buckling FEM (Phase 4B)
  // =========================================================================
  nb::class_<fem::PatchDirichletBC>(m, "PatchDirichletBC")
      .def(nb::init<>())
      .def_rw("patch_name", &fem::PatchDirichletBC::patch_name)
      .def_rw("fix_x", &fem::PatchDirichletBC::fix_x)
      .def_rw("fix_y", &fem::PatchDirichletBC::fix_y)
      .def_rw("fix_z", &fem::PatchDirichletBC::fix_z)
      .def_rw("value", &fem::PatchDirichletBC::value);

  nb::class_<fem::PatchTraction>(m, "PatchTraction")
      .def(nb::init<>())
      .def_rw("patch_name", &fem::PatchTraction::patch_name)
      .def_rw("traction", &fem::PatchTraction::traction);

  nb::enum_<fem::LinearSolverType>(m, "LinearSolverType")
      .value("Auto", fem::LinearSolverType::Auto)
      .value("BlockAMG", fem::LinearSolverType::BlockAMG)
      .value("AMG_PCG", fem::LinearSolverType::AMG_PCG)
      .value("DirectLDLT", fem::LinearSolverType::DirectLDLT)
      .value("SkylineLDLT", fem::LinearSolverType::SkylineLDLT);

  nb::class_<fem::WarpageSolverOptions>(m, "WarpageSolverOptions")
      .def(nb::init<>())
      .def_rw("linear_solver", &fem::WarpageSolverOptions::linear_solver)
      .def_rw("block_amg_opts", &fem::WarpageSolverOptions::block_amg_opts)
      .def_rw("amg_opts", &fem::WarpageSolverOptions::amg_opts)
      .def_rw("krylov_opts", &fem::WarpageSolverOptions::krylov_opts)
      .def_rw("parallel_assembly", &fem::WarpageSolverOptions::parallel_assembly)
      .def_rw("auto_321_stabilization", &fem::WarpageSolverOptions::auto_321_stabilization);

  nb::class_<fem::NonlinearSolverOptions>(m, "NonlinearSolverOptions")
      .def(nb::init<>())
      .def_rw("base", &fem::NonlinearSolverOptions::base)
      .def_rw("num_load_steps", &fem::NonlinearSolverOptions::num_load_steps)
      .def_rw("max_newton_iters", &fem::NonlinearSolverOptions::max_newton_iters)
      .def_rw("rel_force_tol", &fem::NonlinearSolverOptions::rel_force_tol)
      .def_rw("rel_disp_tol", &fem::NonlinearSolverOptions::rel_disp_tol)
      .def_rw("imperfection_force", &fem::NonlinearSolverOptions::imperfection_force);

  nb::class_<fem::BucklingOptions>(m, "BucklingOptions")
      .def(nb::init<>())
      .def_rw("base", &fem::BucklingOptions::base)
      .def_rw("num_modes", &fem::BucklingOptions::num_modes)
      .def_rw("eig_tol", &fem::BucklingOptions::eig_tol);

  nb::class_<fem::WarpageProblem>(m, "WarpageProblem")
      .def(nb::init<>())
      .def_rw("cell_C", &fem::WarpageProblem::cell_C)
      .def_rw("cell_eps0", &fem::WarpageProblem::cell_eps0)
      .def_rw("cell_sigma0", &fem::WarpageProblem::cell_sigma0)
      .def_rw("patch_bcs", &fem::WarpageProblem::patch_bcs)
      .def_rw("patch_tractions", &fem::WarpageProblem::patch_tractions)
      .def_static(
          "make_uniform_isotropic",
          &fem::WarpageProblem::make_uniform_isotropic,
          nb::arg("n_cells"),
          nb::arg("E"),
          nb::arg("nu"),
          nb::arg("eps0") = fem::zero_vec6());

  nb::class_<fem::WarpageResult>(m, "WarpageResult")
      .def_ro("converged", &fem::WarpageResult::converged)
      .def_ro("linear_iterations", &fem::WarpageResult::linear_iterations)
      .def_ro("nonlinear_iterations", &fem::WarpageResult::nonlinear_iterations)
      .def_ro("final_relative_residual", &fem::WarpageResult::final_relative_residual)
      .def_ro("solver_used", &fem::WarpageResult::solver_used)
      .def_ro("max_displacement", &fem::WarpageResult::max_displacement)
      .def_ro("max_von_mises", &fem::WarpageResult::max_von_mises)
      .def("ux", [](const fem::WarpageResult& r) { return vec_to_numpy(r.ux); })
      .def("uy", [](const fem::WarpageResult& r) { return vec_to_numpy(r.uy); })
      .def("uz", [](const fem::WarpageResult& r) { return vec_to_numpy(r.uz); })
      .def("cell_von_mises", [](const fem::WarpageResult& r) { return vec_to_numpy(r.cell_von_mises); });

  nb::class_<fem::BucklingResult>(m, "BucklingResult")
      .def_ro("converged", &fem::BucklingResult::converged)
      .def_ro("subspace_iterations", &fem::BucklingResult::subspace_iterations)
      .def_ro("load_factors", &fem::BucklingResult::load_factors)
      .def_ro("residual_norms", &fem::BucklingResult::residual_norms);

  nb::class_<fem::WarpageSolver>(m, "WarpageSolver")
      .def(nb::init<>())
      .def(
          "solve_linear",
          &fem::WarpageSolver::solve_linear,
          nb::arg("mesh"),
          nb::arg("problem"),
          nb::arg("opts") = fem::WarpageSolverOptions{})
      .def(
          "solve_nonlinear",
          &fem::WarpageSolver::solve_nonlinear,
          nb::arg("mesh"),
          nb::arg("problem"),
          nb::arg("opts") = fem::NonlinearSolverOptions{})
      .def(
          "solve_buckling",
          &fem::WarpageSolver::solve_buckling,
          nb::arg("mesh"),
          nb::arg("problem"),
          nb::arg("opts") = fem::BucklingOptions{});

  // CRIMS Anisotropic Shrinkage & Empirical-Hybrid Calibration
  nb::class_<fem::OrientationTensor3D>(m, "OrientationTensor3D")
      .def(nb::init<>())
      .def(
          nb::init<Real, Real, Real, Real, Real, Real>(),
          nb::arg("a11"),
          nb::arg("a22"),
          nb::arg("a33"),
          nb::arg("a12") = 0.0,
          nb::arg("a13") = 0.0,
          nb::arg("a23") = 0.0)
      .def_rw("a11", &fem::OrientationTensor3D::a11)
      .def_rw("a22", &fem::OrientationTensor3D::a22)
      .def_rw("a33", &fem::OrientationTensor3D::a33)
      .def_rw("a12", &fem::OrientationTensor3D::a12)
      .def_rw("a13", &fem::OrientationTensor3D::a13)
      .def_rw("a23", &fem::OrientationTensor3D::a23)
      .def("trace", &fem::OrientationTensor3D::trace)
      .def_static("isotropic", &fem::OrientationTensor3D::isotropic)
      .def_static("aligned_x", &fem::OrientationTensor3D::aligned_x)
      .def_static("from_direction", &fem::OrientationTensor3D::from_direction, nb::arg("p"));

  nb::class_<fem::PrincipalFrame>(m, "PrincipalFrame")
      .def(nb::init<>())
      .def_ro("lambda_", &fem::PrincipalFrame::lambda)
      .def_ro("Q", &fem::PrincipalFrame::Q)
      .def("axis", &fem::PrincipalFrame::axis, nb::arg("k"));

  nb::class_<fem::CRIMSCoefficients>(m, "CRIMSCoefficients")
      .def(nb::init<>())
      .def_rw("A1", &fem::CRIMSCoefficients::A1)
      .def_rw("A2", &fem::CRIMSCoefficients::A2)
      .def_rw("A3", &fem::CRIMSCoefficients::A3)
      .def_rw("A4", &fem::CRIMSCoefficients::A4)
      .def_rw("A5", &fem::CRIMSCoefficients::A5)
      .def_rw("A6", &fem::CRIMSCoefficients::A6)
      .def_rw("P_ref", &fem::CRIMSCoefficients::P_ref)
      .def_rw("Tdot_ref", &fem::CRIMSCoefficients::Tdot_ref)
      .def_rw("cool_rate_weight", &fem::CRIMSCoefficients::cool_rate_weight)
      .def("as_array", &fem::CRIMSCoefficients::as_array)
      .def_static(
          "from_array",
          &fem::CRIMSCoefficients::from_array,
          nb::arg("a"),
          nb::arg("P_ref_val") = 50.0e6,
          nb::arg("Tdot_ref_val") = 10.0,
          nb::arg("cool_weight") = 0.1)
      .def_static("pa66_gf30", &fem::CRIMSCoefficients::pa66_gf30)
      .def_static("unfilled_abs", &fem::CRIMSCoefficients::unfilled_abs)
      .def_static("pp_homopolymer", &fem::CRIMSCoefficients::pp_homopolymer);

  nb::class_<fem::CRIMSLocalState>(m, "CRIMSLocalState")
      .def(nb::init<>())
      .def_rw("volumetric_shrinkage", &fem::CRIMSLocalState::volumetric_shrinkage)
      .def_rw("crystallinity", &fem::CRIMSLocalState::crystallinity)
      .def_rw("cooling_rate", &fem::CRIMSLocalState::cooling_rate)
      .def_rw("packing_pressure", &fem::CRIMSLocalState::packing_pressure)
      .def_rw("frozen_layer_fraction", &fem::CRIMSLocalState::frozen_layer_fraction)
      .def_rw("orientation", &fem::CRIMSLocalState::orientation);

  nb::class_<fem::CRIMSEvalResult>(m, "CRIMSEvalResult")
      .def_ro("shrinkage_parallel", &fem::CRIMSEvalResult::shrinkage_parallel)
      .def_ro("shrinkage_perpendicular", &fem::CRIMSEvalResult::shrinkage_perpendicular)
      .def_ro("shrinkage_thickness", &fem::CRIMSEvalResult::shrinkage_thickness)
      .def_ro("eps_local", &fem::CRIMSEvalResult::eps_local)
      .def_ro("eps_global", &fem::CRIMSEvalResult::eps_global)
      .def_ro("sigma_residual_global", &fem::CRIMSEvalResult::sigma_residual_global)
      .def_ro("frame", &fem::CRIMSEvalResult::frame);

  nb::class_<fem::CRIMSCouponRun>(m, "CRIMSCouponRun")
      .def(nb::init<>())
      .def_rw("state", &fem::CRIMSCouponRun::state)
      .def_rw("measured_parallel_shrinkage", &fem::CRIMSCouponRun::measured_parallel_shrinkage)
      .def_rw("measured_perpendicular_shrinkage", &fem::CRIMSCouponRun::measured_perpendicular_shrinkage)
      .def_rw("has_thickness_measurement", &fem::CRIMSCouponRun::has_thickness_measurement)
      .def_rw("measured_thickness_shrinkage", &fem::CRIMSCouponRun::measured_thickness_shrinkage)
      .def_rw("weight", &fem::CRIMSCouponRun::weight);

  nb::class_<fem::CRIMSFitOptions>(m, "CRIMSFitOptions")
      .def(nb::init<>())
      .def_rw("ridge_lambda", &fem::CRIMSFitOptions::ridge_lambda)
      .def_rw("P_ref", &fem::CRIMSFitOptions::P_ref)
      .def_rw("Tdot_ref", &fem::CRIMSFitOptions::Tdot_ref)
      .def_rw("cool_rate_weight", &fem::CRIMSFitOptions::cool_rate_weight);

  nb::class_<fem::CRIMSFitResult>(m, "CRIMSFitResult")
      .def_ro("coeffs", &fem::CRIMSFitResult::coeffs)
      .def_ro("converged", &fem::CRIMSFitResult::converged)
      .def_ro("num_equations", &fem::CRIMSFitResult::num_equations)
      .def_ro("rmse_parallel", &fem::CRIMSFitResult::rmse_parallel)
      .def_ro("rmse_perpendicular", &fem::CRIMSFitResult::rmse_perpendicular)
      .def_ro("rmse_total", &fem::CRIMSFitResult::rmse_total)
      .def_ro("max_abs_error", &fem::CRIMSFitResult::max_abs_error)
      .def_ro("r_squared", &fem::CRIMSFitResult::r_squared)
      .def_ro("condition_number", &fem::CRIMSFitResult::condition_number);

  m.def("eigendecompose_orientation", &fem::eigendecompose_orientation, nb::arg("A"));
  m.def("bond_stress_matrix", &fem::bond_stress_matrix, nb::arg("Q"));
  m.def("bond_strain_matrix", &fem::bond_strain_matrix, nb::arg("Q"));
  m.def(
      "evaluate_crims",
      [](const fem::CRIMSCoefficients& coeffs, const fem::CRIMSLocalState& state) {
        return fem::evaluate_crims(coeffs, state, nullptr);
      },
      nb::arg("coeffs"),
      nb::arg("state"));
  m.def(
      "evaluate_crims_field",
      [](const fem::CRIMSCoefficients& coeffs, const std::vector<fem::CRIMSLocalState>& states) {
        std::vector<fem::Vec6> eps_out;
        fem::evaluate_crims_field(coeffs, states, eps_out, nullptr, nullptr);
        return eps_out;
      },
      nb::arg("coeffs"),
      nb::arg("states"));
  m.def(
      "fit_crims_coefficients",
      &fem::fit_crims_coefficients,
      nb::arg("runs"),
      nb::arg("opts") = fem::CRIMSFitOptions{});

  // =========================================================================
  // Specialty Physics: Cure, Crystallinity, Multi-Shot, 3-Phase Gas-Assist (Phase 5)
  // =========================================================================
  nb::class_<specialty::KamalSourourParams>(m, "KamalSourourParams")
      .def(nb::init<>())
      .def_rw("A1", &specialty::KamalSourourParams::A1)
      .def_rw("E1", &specialty::KamalSourourParams::E1)
      .def_rw("A2", &specialty::KamalSourourParams::A2)
      .def_rw("E2", &specialty::KamalSourourParams::E2)
      .def_rw("m", &specialty::KamalSourourParams::m)
      .def_rw("n", &specialty::KamalSourourParams::n)
      .def_rw("H_tot", &specialty::KamalSourourParams::H_tot)
      .def_rw("alpha_gel", &specialty::KamalSourourParams::alpha_gel)
      .def_rw("vol_shrinkage_max", &specialty::KamalSourourParams::vol_shrinkage_max)
      .def("rate", &specialty::KamalSourourParams::rate, nb::arg("T"), nb::arg("alpha"));

  nb::enum_<specialty::CureIntegrator>(m, "CureIntegrator")
      .value("Rosenbrock2", specialty::CureIntegrator::Rosenbrock2)
      .value("ExponentialRosenbrock2", specialty::CureIntegrator::ExponentialRosenbrock2);

  nb::class_<specialty::CureStepOptions>(m, "CureStepOptions")
      .def(nb::init<>())
      .def_rw("integrator", &specialty::CureStepOptions::integrator)
      .def_rw("adiabatic_coupling", &specialty::CureStepOptions::adiabatic_coupling)
      .def_rw("max_substeps", &specialty::CureStepOptions::max_substeps);

  nb::class_<specialty::CureLocalResult>(m, "CureLocalResult")
      .def_ro("T", &specialty::CureLocalResult::T)
      .def_ro("alpha", &specialty::CureLocalResult::alpha)
      .def_ro("Q_cure", &specialty::CureLocalResult::Q_cure)
      .def_ro("eps_v_cure", &specialty::CureLocalResult::eps_v_cure)
      .def_ro("substeps_used", &specialty::CureLocalResult::substeps_used);

  m.def(
      "integrate_kamal_sourour_local",
      &specialty::integrate_kamal_sourour_local,
      nb::arg("params"),
      nb::arg("T0"),
      nb::arg("alpha0"),
      nb::arg("dt"),
      nb::arg("rho"),
      nb::arg("cp"),
      nb::arg("q_ext_W_m3") = 0.0,
      nb::arg("opts") = specialty::CureStepOptions{});
  m.def("make_benchmark_epoxy_cure", &specialty::make_benchmark_epoxy_cure);

  nb::class_<specialty::NakamuraFICParams>(m, "NakamuraFICParams")
      .def(nb::init<>())
      .def_rw("n_A", &specialty::NakamuraFICParams::n_A)
      .def_rw("chi_inf", &specialty::NakamuraFICParams::chi_inf)
      .def_rw("delta_Hf", &specialty::NakamuraFICParams::delta_Hf)
      .def_rw("use_constant_K", &specialty::NakamuraFICParams::use_constant_K)
      .def_rw("K_const", &specialty::NakamuraFICParams::K_const);

  nb::class_<specialty::CrystallizationStepOptions>(m, "CrystallizationStepOptions")
      .def(nb::init<>())
      .def_rw("latent_heat_coupling", &specialty::CrystallizationStepOptions::latent_heat_coupling);

  nb::class_<specialty::CrystallizationLocalResult>(m, "CrystallizationLocalResult")
      .def_ro("u", &specialty::CrystallizationLocalResult::u)
      .def_ro("chi_r", &specialty::CrystallizationLocalResult::chi_r)
      .def_ro("chi", &specialty::CrystallizationLocalResult::chi)
      .def_ro("T", &specialty::CrystallizationLocalResult::T)
      .def_ro("E_mod", &specialty::CrystallizationLocalResult::E_mod)
      .def_ro("eps_v_cryst", &specialty::CrystallizationLocalResult::eps_v_cryst);

  m.def(
      "integrate_nakamura_fic_local",
      &specialty::integrate_nakamura_fic_local,
      nb::arg("params"),
      nb::arg("T0"),
      nb::arg("u0"),
      nb::arg("psi_fic0"),
      nb::arg("gamma_dot"),
      nb::arg("dt"),
      nb::arg("rho"),
      nb::arg("cp"),
      nb::arg("q_ext_W_m3") = 0.0,
      nb::arg("opts") = specialty::CrystallizationStepOptions{});
  m.def("make_benchmark_pa66_cryst", &specialty::make_benchmark_pa66_cryst);
  m.def("make_benchmark_pp_cryst", &specialty::make_benchmark_pp_cryst);

  nb::enum_<specialty::DomainRole>(m, "DomainRole")
      .value("Insert", specialty::DomainRole::Insert)
      .value("PolymerShot", specialty::DomainRole::PolymerShot);

  nb::class_<specialty::ShotDomainSpec>(m, "ShotDomainSpec")
      .def(nb::init<>())
      .def_rw("domain_id", &specialty::ShotDomainSpec::domain_id)
      .def_rw("name", &specialty::ShotDomainSpec::name)
      .def_rw("role", &specialty::ShotDomainSpec::role)
      .def_rw("injection_order", &specialty::ShotDomainSpec::injection_order)
      .def_rw("material", &specialty::ShotDomainSpec::material)
      .def_rw("T_init", &specialty::ShotDomainSpec::T_init)
      .def_rw("T_melt_remelt", &specialty::ShotDomainSpec::T_melt_remelt)
      .def_rw("T_mold_wall", &specialty::ShotDomainSpec::T_mold_wall)
      .def_rw("t_fill_pack", &specialty::ShotDomainSpec::t_fill_pack)
      .def_rw("t_transfer_after", &specialty::ShotDomainSpec::t_transfer_after);

  nb::class_<specialty::InterfacialRemeltMetrics>(m, "InterfacialRemeltMetrics")
      .def_ro("substrate_domain_id", &specialty::InterfacialRemeltMetrics::substrate_domain_id)
      .def_ro("overmold_domain_id", &specialty::InterfacialRemeltMetrics::overmold_domain_id)
      .def_ro("volume_avg_remelt_depth_m", &specialty::InterfacialRemeltMetrics::volume_avg_remelt_depth_m)
      .def_ro("isotherm_remelt_depth_m", &specialty::InterfacialRemeltMetrics::isotherm_remelt_depth_m)
      .def_ro("peak_interface_T_K", &specialty::InterfacialRemeltMetrics::peak_interface_T_K)
      .def_ro("bonding_index", &specialty::InterfacialRemeltMetrics::bonding_index);

  nb::class_<specialty::MultiShotSolverOptions>(m, "MultiShotSolverOptions")
      .def(nb::init<>())
      .def_rw("dt_fill_pack", &specialty::MultiShotSolverOptions::dt_fill_pack)
      .def_rw("dt_transfer", &specialty::MultiShotSolverOptions::dt_transfer);

  nb::class_<specialty::MultiShotResult>(m, "MultiShotResult")
      .def_ro("converged", &specialty::MultiShotResult::converged)
      .def_ro("total_cycle_time_s", &specialty::MultiShotResult::total_cycle_time_s)
      .def_ro("interface_metrics", &specialty::MultiShotResult::interface_metrics);

  nb::class_<specialty::MultiShotOrchestrator>(m, "MultiShotOrchestrator")
      .def(
          nb::init<const mesh::HybridMesh&, std::vector<int32_t>, std::vector<specialty::ShotDomainSpec>>(),
          nb::arg("mesh"),
          nb::arg("cell_domain_ids"),
          nb::arg("domains"),
          nb::keep_alive<1, 2>())
      .def(
          "run",
          &specialty::MultiShotOrchestrator::run,
          nb::arg("opts") = specialty::MultiShotSolverOptions{});

  nb::enum_<specialty::AssistFluidType>(m, "AssistFluidType")
      .value("NitrogenGas", specialty::AssistFluidType::NitrogenGas)
      .value("Water", specialty::AssistFluidType::Water);

  nb::class_<specialty::ThreePhaseCLSVOFState>(m, "ThreePhaseCLSVOFState")
      .def(nb::init<const mesh::HybridMesh&>(), nb::arg("mesh"))
      .def("phi_p", [](const specialty::ThreePhaseCLSVOFState& s) { return vec_to_numpy(s.host_phi_p()); })
      .def("phi_g", [](const specialty::ThreePhaseCLSVOFState& s) { return vec_to_numpy(s.host_phi_g()); })
      .def("phi_a", [](const specialty::ThreePhaseCLSVOFState& s) { return vec_to_numpy(s.host_phi_a()); })
      .def("psi_ls", [](const specialty::ThreePhaseCLSVOFState& s) { return vec_to_numpy(s.host_psi_ls()); })
      .def("kappa", [](const specialty::ThreePhaseCLSVOFState& s) { return vec_to_numpy(s.host_kappa()); });

  nb::class_<specialty::GasAssistConfig>(m, "GasAssistConfig")
      .def(nb::init<>())
      .def_rw("assist_type", &specialty::GasAssistConfig::assist_type)
      .def_rw("short_shot_fill_fraction", &specialty::GasAssistConfig::short_shot_fill_fraction)
      .def_rw("t_short_shot_delay", &specialty::GasAssistConfig::t_short_shot_delay)
      .def_rw("P_assist_pin", &specialty::GasAssistConfig::P_assist_pin)
      .def_rw("t_assist_duration", &specialty::GasAssistConfig::t_assist_duration)
      .def_rw("dt", &specialty::GasAssistConfig::dt);

  nb::class_<specialty::GasAssistResult>(m, "GasAssistResult")
      .def_ro("converged", &specialty::GasAssistResult::converged)
      .def_ro("total_steps", &specialty::GasAssistResult::total_steps)
      .def_ro("max_partition_unity_error", &specialty::GasAssistResult::max_partition_unity_error)
      .def_ro("max_mass_error", &specialty::GasAssistResult::max_mass_error)
      .def_ro("gas_penetration_fraction", &specialty::GasAssistResult::gas_penetration_fraction)
      .def_ro("mean_rwt_radial", &specialty::GasAssistResult::mean_rwt_radial);

  nb::class_<specialty::GasAssistSolver>(m, "GasAssistSolver")
      .def(nb::init<const mesh::HybridMesh&>(), nb::arg("mesh"), nb::keep_alive<1, 2>())
      .def(
          "run_core_out",
          &specialty::GasAssistSolver::run_core_out,
          nb::arg("polymer_mat"),
          nb::arg("cfg"),
          nb::arg("state"));

  // =========================================================================
  // Unified End-to-End Coupled MoldSimulationPipeline (F+P+C+W)
  // =========================================================================
  nb::enum_<pipeline::CoolingEngineMode>(m, "CoolingEngineMode")
      .value("None_", pipeline::CoolingEngineMode::None)
      .value("CHT", pipeline::CoolingEngineMode::CHT)
      .value("BEM", pipeline::CoolingEngineMode::BEM);

  nb::enum_<pipeline::KineticsMode>(m, "KineticsMode")
      .value("None_", pipeline::KineticsMode::None)
      .value("SemiCrystallineNakamura", pipeline::KineticsMode::SemiCrystallineNakamura)
      .value("ThermosetKamalSourour", pipeline::KineticsMode::ThermosetKamalSourour);

  nb::enum_<pipeline::WarpageFidelity>(m, "WarpageFidelity")
      .value("ModeA_LinearThermoElastic", pipeline::WarpageFidelity::ModeA_LinearThermoElastic)
      .value("ModeB_ViscoelasticNonlinear", pipeline::WarpageFidelity::ModeB_ViscoelasticNonlinear);

  nb::class_<pipeline::RunnerCouplingConfig>(m, "RunnerCouplingConfig")
      .def(nb::init<>())
      .def_rw("enabled", &pipeline::RunnerCouplingConfig::enabled)
      .def_rw("network", &pipeline::RunnerCouplingConfig::network)
      .def_rw("solver_config", &pipeline::RunnerCouplingConfig::solver_config)
      .def_rw("inlet_vol_flow_m3s", &pipeline::RunnerCouplingConfig::inlet_vol_flow_m3s)
      .def_rw("packing_pressure_Pa", &pipeline::RunnerCouplingConfig::packing_pressure_Pa)
      .def_rw("gate_freeze_dt_s", &pipeline::RunnerCouplingConfig::gate_freeze_dt_s)
      .def_rw("max_packing_freeze_time_s", &pipeline::RunnerCouplingConfig::max_packing_freeze_time_s);

  nb::class_<pipeline::CoolingCouplingConfig>(m, "CoolingCouplingConfig")
      .def(nb::init<>())
      .def_rw("mode", &pipeline::CoolingCouplingConfig::mode)
      .def_rw("coolant", &pipeline::CoolingCouplingConfig::coolant)
      .def_rw("pipe_network", &pipeline::CoolingCouplingConfig::pipe_network)
      .def_rw("mold_material", &pipeline::CoolingCouplingConfig::mold_material)
      .def_rw("bem_opts", &pipeline::CoolingCouplingConfig::bem_opts)
      .def_rw("multi_cycle_opts", &pipeline::CoolingCouplingConfig::multi_cycle_opts)
      .def_rw("mold_wall_thickness_m", &pipeline::CoolingCouplingConfig::mold_wall_thickness_m)
      .def_rw("mold_open_time_s", &pipeline::CoolingCouplingConfig::mold_open_time_s)
      .def_rw("ambient_temp_K", &pipeline::CoolingCouplingConfig::ambient_temp_K)
      .def_rw("ambient_htc_W_m2K", &pipeline::CoolingCouplingConfig::ambient_htc_W_m2K)
      .def_rw("wall_contact_htc_W_m2K", &pipeline::CoolingCouplingConfig::wall_contact_htc_W_m2K)
      .def_rw("top_coolant_temp_offset_K", &pipeline::CoolingCouplingConfig::top_coolant_temp_offset_K)
      .def_rw("bottom_coolant_temp_offset_K", &pipeline::CoolingCouplingConfig::bottom_coolant_temp_offset_K)
      .def_rw("coolant_flow_rate_m3s", &pipeline::CoolingCouplingConfig::coolant_flow_rate_m3s)
      .def_rw("cooling_channel_diameter_m", &pipeline::CoolingCouplingConfig::cooling_channel_diameter_m)
      .def_rw("wall_patch_names", &pipeline::CoolingCouplingConfig::wall_patch_names);

  nb::class_<pipeline::FiberCouplingConfig>(m, "FiberCouplingConfig")
      .def(nb::init<>())
      .def_rw("enabled", &pipeline::FiberCouplingConfig::enabled)
      .def_rw("orientation_params", &pipeline::FiberCouplingConfig::orientation_params)
      .def_rw("matrix_props", &pipeline::FiberCouplingConfig::matrix_props)
      .def_rw("fiber_props", &pipeline::FiberCouplingConfig::fiber_props)
      .def_rw("inlet_A", &pipeline::FiberCouplingConfig::inlet_A)
      .def_rw("advection_time_s", &pipeline::FiberCouplingConfig::advection_time_s)
      .def_rw("min_advection_steps", &pipeline::FiberCouplingConfig::min_advection_steps)
      .def_rw("max_advection_steps", &pipeline::FiberCouplingConfig::max_advection_steps)
      .def_rw("cfl", &pipeline::FiberCouplingConfig::cfl)
      .def_rw("use_local_fiber_length", &pipeline::FiberCouplingConfig::use_local_fiber_length);

  nb::class_<pipeline::KineticsCouplingConfig>(m, "KineticsCouplingConfig")
      .def(nb::init<>())
      .def_rw("mode", &pipeline::KineticsCouplingConfig::mode)
      .def_rw("nakamura_params", &pipeline::KineticsCouplingConfig::nakamura_params)
      .def_rw("cryst_opts", &pipeline::KineticsCouplingConfig::cryst_opts)
      .def_rw("kamal_params", &pipeline::KineticsCouplingConfig::kamal_params)
      .def_rw("cure_opts", &pipeline::KineticsCouplingConfig::cure_opts)
      .def_rw("hold_cool_time_s", &pipeline::KineticsCouplingConfig::hold_cool_time_s)
      .def_rw("num_steps", &pipeline::KineticsCouplingConfig::num_steps);

  nb::class_<pipeline::WarpageCouplingConfig>(m, "WarpageCouplingConfig")
      .def(nb::init<>())
      .def_rw("enabled", &pipeline::WarpageCouplingConfig::enabled)
      .def_rw("fidelity", &pipeline::WarpageCouplingConfig::fidelity)
      .def_rw("linear_opts", &pipeline::WarpageCouplingConfig::linear_opts)
      .def_rw("nonlinear_opts", &pipeline::WarpageCouplingConfig::nonlinear_opts)
      .def_rw("buckling_opts", &pipeline::WarpageCouplingConfig::buckling_opts)
      .def_rw("compute_buckling", &pipeline::WarpageCouplingConfig::compute_buckling)
      .def_rw("in_mold_steps", &pipeline::WarpageCouplingConfig::in_mold_steps)
      .def_rw("T_ambient_K", &pipeline::WarpageCouplingConfig::T_ambient_K)
      .def_rw("T_eject_K", &pipeline::WarpageCouplingConfig::T_eject_K)
      .def_rw("matrix_E_Pa", &pipeline::WarpageCouplingConfig::matrix_E_Pa)
      .def_rw("matrix_nu", &pipeline::WarpageCouplingConfig::matrix_nu)
      .def_rw("matrix_cte_1_K", &pipeline::WarpageCouplingConfig::matrix_cte_1_K)
      .def_rw("pvt_shrinkage_weight", &pipeline::WarpageCouplingConfig::pvt_shrinkage_weight)
      .def_rw("patch_bcs", &pipeline::WarpageCouplingConfig::patch_bcs)
      .def_rw("patch_tractions", &pipeline::WarpageCouplingConfig::patch_tractions);

  nb::class_<pipeline::OutputConfig>(m, "OutputConfig")
      .def(nb::init<>())
      .def_rw("json_summary_path", &pipeline::OutputConfig::json_summary_path)
      .def_rw("vtu_path", &pipeline::OutputConfig::vtu_path)
      .def_rw("xdmf_prefix", &pipeline::OutputConfig::xdmf_prefix)
      .def_rw("telemetry_csv_path", &pipeline::OutputConfig::telemetry_csv_path);

  nb::class_<pipeline::PipelineConfig>(m, "PipelineConfig")
      .def(nb::init<>())
      .def_rw("case_name", &pipeline::PipelineConfig::case_name)
      .def_rw("material", &pipeline::PipelineConfig::material)
      .def_rw("recipe", &pipeline::PipelineConfig::recipe)
      .def_rw("fvm_config", &pipeline::PipelineConfig::fvm_config)
      .def_rw("patch_bcs", &pipeline::PipelineConfig::patch_bcs)
      .def_rw("cavity_pressure_sensor_cell", &pipeline::PipelineConfig::cavity_pressure_sensor_cell)
      .def_rw("runner", &pipeline::PipelineConfig::runner)
      .def_rw("cooling", &pipeline::PipelineConfig::cooling)
      .def_rw("fibers", &pipeline::PipelineConfig::fibers)
      .def_rw("kinetics", &pipeline::PipelineConfig::kinetics)
      .def_rw("warpage", &pipeline::PipelineConfig::warpage)
      .def_rw("output", &pipeline::PipelineConfig::output);

  nb::class_<pipeline::PipelineReport>(m, "PipelineReport")
      .def_ro("case_name", &pipeline::PipelineReport::case_name)
      .def_ro("converged", &pipeline::PipelineReport::converged)
      .def_ro("runner_converged", &pipeline::PipelineReport::runner_converged)
      .def_ro("cooling_converged", &pipeline::PipelineReport::cooling_converged)
      .def_ro("fill_pack_converged", &pipeline::PipelineReport::fill_pack_converged)
      .def_ro("warpage_converged", &pipeline::PipelineReport::warpage_converged)
      .def_ro("buckling_converged", &pipeline::PipelineReport::buckling_converged)
      .def_ro("runner_enabled", &pipeline::PipelineReport::runner_enabled)
      .def_ro("runner_pressure_drop_Pa", &pipeline::PipelineReport::runner_pressure_drop_Pa)
      .def_ro("gate_bulk_temp_K", &pipeline::PipelineReport::gate_bulk_temp_K)
      .def_ro("gate_freeze_time_s", &pipeline::PipelineReport::gate_freeze_time_s)
      .def_ro("cooling_mode", &pipeline::PipelineReport::cooling_mode)
      .def_ro("multi_cycle_iterations", &pipeline::PipelineReport::multi_cycle_iterations)
      .def_ro("final_mold_temp_residual_K", &pipeline::PipelineReport::final_mold_temp_residual_K)
      .def_ro("mean_mold_wall_temp_K", &pipeline::PipelineReport::mean_mold_wall_temp_K)
      .def_ro("min_mold_wall_temp_K", &pipeline::PipelineReport::min_mold_wall_temp_K)
      .def_ro("max_mold_wall_temp_K", &pipeline::PipelineReport::max_mold_wall_temp_K)
      .def_ro("mold_temp_delta_K", &pipeline::PipelineReport::mold_temp_delta_K)
      .def_ro("coolant_total_heat_removed_W", &pipeline::PipelineReport::coolant_total_heat_removed_W)
      .def_ro("coolant_pressure_drop_Pa", &pipeline::PipelineReport::coolant_pressure_drop_Pa)
      .def_ro("coolant_reynolds", &pipeline::PipelineReport::coolant_reynolds)
      .def_ro("fill_time_s", &pipeline::PipelineReport::fill_time_s)
      .def_ro("vp_switchover_time_s", &pipeline::PipelineReport::vp_switchover_time_s)
      .def_ro("vp_switchover_reason", &pipeline::PipelineReport::vp_switchover_reason)
      .def_ro("total_cycle_time_s", &pipeline::PipelineReport::total_cycle_time_s)
      .def_ro("fill_fraction", &pipeline::PipelineReport::fill_fraction)
      .def_ro("peak_injection_pressure_Pa", &pipeline::PipelineReport::peak_injection_pressure_Pa)
      .def_ro("avg_cavity_pressure_Pa", &pipeline::PipelineReport::avg_cavity_pressure_Pa)
      .def_ro("max_clamp_force_N", &pipeline::PipelineReport::max_clamp_force_N)
      .def_ro("frozen_fraction", &pipeline::PipelineReport::frozen_fraction)
      .def_ro("volumetric_shrinkage_pct", &pipeline::PipelineReport::volumetric_shrinkage_pct)
      .def_ro("mass_conservation_rel_error", &pipeline::PipelineReport::mass_conservation_rel_error)
      .def_ro("num_weld_cells", &pipeline::PipelineReport::num_weld_cells)
      .def_ro("num_air_trap_cells", &pipeline::PipelineReport::num_air_trap_cells)
      .def_ro("fibers_enabled", &pipeline::PipelineReport::fibers_enabled)
      .def_ro("mean_fiber_Axx", &pipeline::PipelineReport::mean_fiber_Axx)
      .def_ro("mean_fiber_Ayy", &pipeline::PipelineReport::mean_fiber_Ayy)
      .def_ro("mean_fiber_Azz", &pipeline::PipelineReport::mean_fiber_Azz)
      .def_ro("kinetics_mode", &pipeline::PipelineReport::kinetics_mode)
      .def_ro("mean_crystallinity", &pipeline::PipelineReport::mean_crystallinity)
      .def_ro("max_crystallinity", &pipeline::PipelineReport::max_crystallinity)
      .def_ro("mean_cure_conversion", &pipeline::PipelineReport::mean_cure_conversion)
      .def_ro("gelled_fraction", &pipeline::PipelineReport::gelled_fraction)
      .def_ro("warpage_enabled", &pipeline::PipelineReport::warpage_enabled)
      .def_ro("warpage_fidelity", &pipeline::PipelineReport::warpage_fidelity)
      .def_ro("max_warpage_x_m", &pipeline::PipelineReport::max_warpage_x_m)
      .def_ro("max_warpage_y_m", &pipeline::PipelineReport::max_warpage_y_m)
      .def_ro("max_warpage_z_m", &pipeline::PipelineReport::max_warpage_z_m)
      .def_ro("max_warpage_total_m", &pipeline::PipelineReport::max_warpage_total_m)
      .def_ro("rms_warpage_x_m", &pipeline::PipelineReport::rms_warpage_x_m)
      .def_ro("rms_warpage_y_m", &pipeline::PipelineReport::rms_warpage_y_m)
      .def_ro("rms_warpage_z_m", &pipeline::PipelineReport::rms_warpage_z_m)
      .def_ro("rms_warpage_total_m", &pipeline::PipelineReport::rms_warpage_total_m)
      .def_ro("max_von_mises_Pa", &pipeline::PipelineReport::max_von_mises_Pa)
      .def_ro("buckling_safety_factor", &pipeline::PipelineReport::buckling_safety_factor)
      .def_ro("fill_result", &pipeline::PipelineReport::fill_result)
      .def_ro("warpage_result", &pipeline::PipelineReport::warpage_result)
      .def_ro("buckling_result", &pipeline::PipelineReport::buckling_result)
      .def("cell_T_end", [](const pipeline::PipelineReport& r) { return vec_to_numpy(r.cell_T_end); })
      .def("cell_p_end", [](const pipeline::PipelineReport& r) { return vec_to_numpy(r.cell_p_end); })
      .def("cell_phi_end", [](const pipeline::PipelineReport& r) { return vec_to_numpy(r.cell_phi_end); })
      .def("cell_warp_mag", [](const pipeline::PipelineReport& r) { return vec_to_numpy(r.cell_warp_mag); })
      .def("export_json", &pipeline::PipelineReport::export_json, nb::arg("filepath"))
      .def("export_vtu", &pipeline::PipelineReport::export_vtu, nb::arg("filepath"), nb::arg("mesh"))
      .def("export_xdmf", &pipeline::PipelineReport::export_xdmf, nb::arg("prefix_path"), nb::arg("mesh"))
      .def("export_telemetry_csv", &pipeline::PipelineReport::export_telemetry_csv, nb::arg("filepath"))
      .def("summary_string", &pipeline::PipelineReport::summary_string);

  nb::class_<pipeline::MoldSimulationPipeline>(m, "MoldSimulationPipeline")
      .def(
          nb::init<const mesh::HybridMesh&, pipeline::PipelineConfig>(),
          nb::arg("mesh"),
          nb::arg("config") = pipeline::PipelineConfig{},
          nb::keep_alive<1, 2>())
      .def("run", &pipeline::MoldSimulationPipeline::run)
      .def(
          "config",
          nb::overload_cast<>(&pipeline::MoldSimulationPipeline::config),
          nb::rv_policy::reference_internal);
}
