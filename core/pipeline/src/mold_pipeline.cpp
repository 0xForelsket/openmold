#include <openmold/pipeline/mold_pipeline.hpp>

#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace openmold::pipeline {

namespace {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:   out += c; break;
    }
  }
  return out;
}

const char* cooling_mode_to_string(CoolingEngineMode m) {
  switch (m) {
    case CoolingEngineMode::None: return "None";
    case CoolingEngineMode::CHT:  return "CHT";
    case CoolingEngineMode::BEM:  return "BEM";
  }
  return "Unknown";
}

const char* kinetics_mode_to_string(KineticsMode m) {
  switch (m) {
    case KineticsMode::None:                    return "None";
    case KineticsMode::SemiCrystallineNakamura: return "SemiCrystallineNakamura";
    case KineticsMode::ThermosetKamalSourour:   return "ThermosetKamalSourour";
  }
  return "Unknown";
}

const char* warpage_fidelity_to_string(WarpageFidelity f) {
  switch (f) {
    case WarpageFidelity::ModeA_LinearThermoElastic:   return "ModeA_LinearThermoElastic";
    case WarpageFidelity::ModeB_ViscoelasticNonlinear: return "ModeB_ViscoelasticNonlinear";
  }
  return "Unknown";
}

/// Compute area-weighted patch area and centroid on a HybridMesh.
void compute_patch_stats(
    const mesh::HybridMesh& mesh,
    int32_t patch_id,
    Real& area_out,
    Vec3& centroid_out) {
  area_out = 0.0;
  centroid_out = Vec3{0.0, 0.0, 0.0};
  auto h_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_area);
  auto h_fcx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto h_fcy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto h_fcz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
  const auto& f_pat = mesh.host_face_patch();
  for (Index f = mesh.num_interior_faces(); f < mesh.num_faces(); ++f) {
    if (f_pat[static_cast<size_t>(f)] == patch_id) {
      const Real a = h_area(f);
      area_out += a;
      centroid_out.x += a * h_fcx(f);
      centroid_out.y += a * h_fcy(f);
      centroid_out.z += a * h_fcz(f);
    }
  }
  if (area_out > 1e-30) {
    centroid_out = centroid_out / area_out;
  }
}

/// Build a structured mold-steel backing block [0, lx] x [0, ly] x [0, lz] for CHT coupling.
mesh::HybridMesh make_mold_block_hex_mesh(Real lx, Real ly, Real lz) {
  const Real sx = std::max(lx, 0.01);
  const Real sy = std::max(ly, 0.01);
  const Real sz = std::max(lz, 0.005);
  return mesh::make_box_hex_mesh(6, 4, 5, sx, sy, sz);
}

/// Compute per-cell average nodal displacement components from a WarpageResult.
void compute_cell_warpage_fields(
    const mesh::HybridMesh& mesh,
    const fem::WarpageResult& wres,
    std::vector<Real>& cell_wx,
    std::vector<Real>& cell_wy,
    std::vector<Real>& cell_wz,
    std::vector<Real>& cell_wmag) {
  const Index n_cells = mesh.num_cells();
  cell_wx.assign(static_cast<size_t>(n_cells), 0.0);
  cell_wy.assign(static_cast<size_t>(n_cells), 0.0);
  cell_wz.assign(static_cast<size_t>(n_cells), 0.0);
  cell_wmag.assign(static_cast<size_t>(n_cells), 0.0);

  if (static_cast<Index>(wres.ux.size()) != mesh.num_nodes()) return;

  const auto& off = mesh.host_cell_node_offsets();
  const auto& cn = mesh.host_cell_nodes();
  for (Index c = 0; c < n_cells; ++c) {
    const Offset beg = off[static_cast<size_t>(c)];
    const Offset end = off[static_cast<size_t>(c + 1)];
    const Real inv_k = 1.0 / std::max<Real>(static_cast<Real>(end - beg), 1.0);
    Real sx = 0.0, sy = 0.0, sz = 0.0;
    for (Offset k = beg; k < end; ++k) {
      const size_t nid = static_cast<size_t>(cn[static_cast<size_t>(k)]);
      sx += wres.ux[nid];
      sy += wres.uy[nid];
      sz += wres.uz[nid];
    }
    sx *= inv_k;
    sy *= inv_k;
    sz *= inv_k;
    cell_wx[static_cast<size_t>(c)] = sx;
    cell_wy[static_cast<size_t>(c)] = sy;
    cell_wz[static_cast<size_t>(c)] = sz;
    cell_wmag[static_cast<size_t>(c)] = std::sqrt(sx * sx + sy * sy + sz * sz);
  }
}

/// Collect coupled cell fields for VTU / XDMF export.
std::vector<io::CellField> build_export_cell_fields(
    const PipelineReport& rep, const mesh::HybridMesh& mesh) {
  const size_t n = static_cast<size_t>(mesh.num_cells());
  std::vector<io::CellField> fields;
  auto push_if_valid = [&](const std::string& name, const std::vector<Real>& vals) {
    if (vals.size() == n) {
      fields.push_back({name, vals});
    }
  };
  push_if_valid("temperature_K", rep.cell_T_end);
  push_if_valid("pressure_Pa", rep.cell_p_end);
  push_if_valid("polymer_vof", rep.cell_phi_end);
  push_if_valid("fill_time_s", rep.cell_fill_time);
  push_if_valid("frozen_flag", rep.cell_frozen);
  push_if_valid("weld_angle_deg", rep.cell_weld_angle);
  push_if_valid("air_trap_flag", rep.cell_air_trap);
  if (rep.fibers_enabled) {
    push_if_valid("fiber_A11", rep.cell_A11);
    push_if_valid("fiber_A22", rep.cell_A22);
    push_if_valid("fiber_A33", rep.cell_A33);
  }
  if (rep.kinetics_mode == KineticsMode::SemiCrystallineNakamura) {
    push_if_valid("crystallinity", rep.cell_crystallinity);
  } else if (rep.kinetics_mode == KineticsMode::ThermosetKamalSourour) {
    push_if_valid("cure_conversion", rep.cell_cure_alpha);
  }
  if (rep.warpage_enabled) {
    push_if_valid("warpage_x_m", rep.cell_warp_x);
    push_if_valid("warpage_y_m", rep.cell_warp_y);
    push_if_valid("warpage_z_m", rep.cell_warp_z);
    push_if_valid("warpage_mag_m", rep.cell_warp_mag);
    if (rep.warpage_result.cell_von_mises.size() == n) {
      push_if_valid("von_mises_Pa", rep.warpage_result.cell_von_mises);
    }
  }
  return fields;
}

}  // namespace

// ============================================================================
// MoriTanakaHomogenizer
// ============================================================================

MoriTanakaHomogenizer::MoriTanakaHomogenizer(
    const fibers::MatrixProperties& matrix_props,
    const fibers::FiberProperties& fiber_props,
    fibers::ClosureModel closure)
    : mat_(matrix_props),
      fib_(fiber_props),
      closure_(closure),
      ud_(fibers::mori_tanaka_unidirectional(matrix_props, fiber_props)) {}

fibers::EffectiveProperties MoriTanakaHomogenizer::homogenize_cell(
    const fibers::SymTensor2& A) const {
  const fibers::SymTensor4 A4 = fibers::compute_closure(A, closure_);
  return fibers::advani_tucker_average(ud_, A, A4);
}

std::vector<fibers::EffectiveProperties> MoriTanakaHomogenizer::homogenize_field(
    const fibers::FiberFieldState& field,
    bool use_local_length,
    Real fiber_diameter) const {
  return fibers::homogenize_field(mat_, fib_, field, closure_, use_local_length, fiber_diameter);
}

fem::Mat66 MoriTanakaHomogenizer::to_fem_stiffness(const fibers::StiffnessMatrix6x6& C) {
  return C.to_row_major();
}

fem::Vec6 MoriTanakaHomogenizer::to_fem_thermal_strain(
    const fibers::CTEVector6& alpha, Real dT) {
  return {
      alpha[0] * dT,
      alpha[1] * dT,
      alpha[2] * dT,
      alpha[3] * dT,
      alpha[4] * dT,
      alpha[5] * dT,
  };
}

// ============================================================================
// PipelineReport Exports
// ============================================================================

void PipelineReport::export_json(const std::string& filepath) const {
  std::ofstream out(filepath);
  if (!out) {
    throw std::runtime_error("PipelineReport::export_json: failed to open " + filepath);
  }
  out << std::setprecision(10);
  out << "{\n";
  out << "  \"case_name\": \"" << json_escape(case_name) << "\",\n";
  out << "  \"converged\": " << (converged ? "true" : "false") << ",\n";
  out << "  \"stages\": {\n";
  out << "    \"runner_enabled\": " << (runner_enabled ? "true" : "false") << ",\n";
  out << "    \"runner_converged\": " << (runner_converged ? "true" : "false") << ",\n";
  out << "    \"cooling_mode\": \"" << cooling_mode_to_string(cooling_mode) << "\",\n";
  out << "    \"cooling_converged\": " << (cooling_converged ? "true" : "false") << ",\n";
  out << "    \"fill_pack_converged\": " << (fill_pack_converged ? "true" : "false") << ",\n";
  out << "    \"fibers_enabled\": " << (fibers_enabled ? "true" : "false") << ",\n";
  out << "    \"kinetics_mode\": \"" << kinetics_mode_to_string(kinetics_mode) << "\",\n";
  out << "    \"warpage_enabled\": " << (warpage_enabled ? "true" : "false") << ",\n";
  out << "    \"warpage_fidelity\": \"" << warpage_fidelity_to_string(warpage_fidelity) << "\",\n";
  out << "    \"warpage_converged\": " << (warpage_converged ? "true" : "false") << ",\n";
  out << "    \"buckling_converged\": " << (buckling_converged ? "true" : "false") << "\n";
  out << "  },\n";

  out << "  \"process_kpis\": {\n";
  out << "    \"fill_time_s\": " << fill_time_s << ",\n";
  out << "    \"vp_switchover_time_s\": " << vp_switchover_time_s << ",\n";
  out << "    \"vp_switchover_reason\": \"" << json_escape(vp_switchover_reason) << "\",\n";
  out << "    \"total_cycle_time_s\": " << total_cycle_time_s << ",\n";
  out << "    \"fill_fraction\": " << fill_fraction << ",\n";
  out << "    \"peak_injection_pressure_Pa\": " << peak_injection_pressure_Pa << ",\n";
  out << "    \"avg_cavity_pressure_Pa\": " << avg_cavity_pressure_Pa << ",\n";
  out << "    \"max_clamp_force_N\": " << max_clamp_force_N << ",\n";
  out << "    \"gate_freeze_time_s\": " << gate_freeze_time_s << ",\n";
  out << "    \"runner_pressure_drop_Pa\": " << runner_pressure_drop_Pa << ",\n";
  out << "    \"gate_bulk_temp_K\": " << gate_bulk_temp_K << ",\n";
  out << "    \"frozen_fraction\": " << frozen_fraction << ",\n";
  out << "    \"volumetric_shrinkage_pct\": " << volumetric_shrinkage_pct << ",\n";
  out << "    \"mass_conservation_rel_error\": " << mass_conservation_rel_error << ",\n";
  out << "    \"num_weld_cells\": " << num_weld_cells << ",\n";
  out << "    \"num_air_trap_cells\": " << num_air_trap_cells << "\n";
  out << "  },\n";

  out << "  \"cooling_kpis\": {\n";
  out << "    \"multi_cycle_iterations\": " << multi_cycle_iterations << ",\n";
  out << "    \"final_mold_temp_residual_K\": " << final_mold_temp_residual_K << ",\n";
  out << "    \"mean_mold_wall_temp_K\": " << mean_mold_wall_temp_K << ",\n";
  out << "    \"min_mold_wall_temp_K\": " << min_mold_wall_temp_K << ",\n";
  out << "    \"max_mold_wall_temp_K\": " << max_mold_wall_temp_K << ",\n";
  out << "    \"mold_temp_delta_K\": " << mold_temp_delta_K << ",\n";
  out << "    \"coolant_total_heat_removed_W\": " << coolant_total_heat_removed_W << ",\n";
  out << "    \"coolant_pressure_drop_Pa\": " << coolant_pressure_drop_Pa << ",\n";
  out << "    \"coolant_reynolds\": " << coolant_reynolds << "\n";
  out << "  },\n";

  out << "  \"microstructure_kpis\": {\n";
  out << "    \"mean_fiber_Axx\": " << mean_fiber_Axx << ",\n";
  out << "    \"mean_fiber_Ayy\": " << mean_fiber_Ayy << ",\n";
  out << "    \"mean_fiber_Azz\": " << mean_fiber_Azz << ",\n";
  out << "    \"mean_crystallinity\": " << mean_crystallinity << ",\n";
  out << "    \"max_crystallinity\": " << max_crystallinity << ",\n";
  out << "    \"mean_cure_conversion\": " << mean_cure_conversion << ",\n";
  out << "    \"gelled_fraction\": " << gelled_fraction << "\n";
  out << "  },\n";

  out << "  \"warpage_kpis\": {\n";
  out << "    \"max_warpage_x_m\": " << max_warpage_x_m << ",\n";
  out << "    \"max_warpage_y_m\": " << max_warpage_y_m << ",\n";
  out << "    \"max_warpage_z_m\": " << max_warpage_z_m << ",\n";
  out << "    \"max_warpage_total_m\": " << max_warpage_total_m << ",\n";
  out << "    \"rms_warpage_x_m\": " << rms_warpage_x_m << ",\n";
  out << "    \"rms_warpage_y_m\": " << rms_warpage_y_m << ",\n";
  out << "    \"rms_warpage_z_m\": " << rms_warpage_z_m << ",\n";
  out << "    \"rms_warpage_total_m\": " << rms_warpage_total_m << ",\n";
  out << "    \"max_von_mises_Pa\": " << max_von_mises_Pa << ",\n";
  out << "    \"buckling_safety_factor\": " << buckling_safety_factor << "\n";
  out << "  },\n";

  out << "  \"cavity_pressure_curve\": [\n";
  const size_t n_pts = std::min(cavity_pressure_t_s.size(), cavity_pressure_Pa.size());
  for (size_t i = 0; i < n_pts; ++i) {
    out << "    {\"time_s\": " << cavity_pressure_t_s[i]
        << ", \"pressure_Pa\": " << cavity_pressure_Pa[i] << "}"
        << ((i + 1 < n_pts) ? ",\n" : "\n");
  }
  out << "  ]\n";
  out << "}\n";
}

void PipelineReport::export_vtu(
    const std::string& filepath, const mesh::HybridMesh& mesh) const {
  const auto fields = build_export_cell_fields(*this, mesh);
  io::write_vtu(filepath, mesh, fields);
}

void PipelineReport::export_xdmf(
    const std::string& prefix_path, const mesh::HybridMesh& mesh) const {
  const auto fields = build_export_cell_fields(*this, mesh);
  io::write_xdmf_binary(prefix_path, mesh, fields);
}

void PipelineReport::export_telemetry_csv(const std::string& filepath) const {
  std::ofstream out(filepath);
  if (!out) {
    throw std::runtime_error("PipelineReport::export_telemetry_csv: failed to open " + filepath);
  }
  out << "time_s,stage,fill_fraction,inj_pressure_Pa,cavity_pressure_Pa,clamp_force_N,"
         "flow_rate_m3s,max_temp_K,frozen_fraction\n";
  out << std::setprecision(10);
  for (size_t i = 0; i < telemetry.size(); ++i) {
    const auto& s = telemetry[i];
    const Real pcav = (i < cavity_pressure_Pa.size()) ? cavity_pressure_Pa[i] : s.inj_pressure;
    out << s.time << ','
        << process::to_string(s.stage) << ','
        << s.fill_fraction << ','
        << s.inj_pressure << ','
        << pcav << ','
        << s.clamp_force << ','
        << s.flow_rate << ','
        << s.max_temp << ','
        << s.frozen_fraction << '\n';
  }
}

std::string PipelineReport::summary_string() const {
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "=== OpenMold Coupled F+P+C+W Pipeline Report [" << case_name << "] ===\n"
     << "  Converged:            " << (converged ? "YES" : "NO") << "\n"
     << "  Fill Time:            " << fill_time_s << " s (V/P=" << vp_switchover_time_s
     << " s, reason=" << vp_switchover_reason << ")\n"
     << "  Peak Inj Pressure:    " << (peak_injection_pressure_Pa * 1e-6) << " MPa\n"
     << "  Max Clamp Force:      " << (max_clamp_force_N * 1e-3) << " kN\n"
     << "  Gate Freeze Time:     " << gate_freeze_time_s << " s\n"
     << "  Multi-Cycle Cooling:  " << cooling_mode_to_string(cooling_mode)
     << " (" << multi_cycle_iterations << " cycles, res=" << final_mold_temp_residual_K
     << " K, T_wall=" << mean_mold_wall_temp_K << " K)\n"
     << "  Warpage (" << warpage_fidelity_to_string(warpage_fidelity) << "): "
     << "max=" << (max_warpage_total_m * 1e3) << " mm (Z=" << (max_warpage_z_m * 1e3)
     << " mm), rms=" << (rms_warpage_total_m * 1e3) << " mm, buckling_SF="
     << buckling_safety_factor << "\n";
  return os.str();
}

// ============================================================================
// MoldSimulationPipeline
// ============================================================================

MoldSimulationPipeline::MoldSimulationPipeline(
    const mesh::HybridMesh& mesh, PipelineConfig config)
    : mesh_(mesh), config_(std::move(config)) {
  if (mesh_.num_cells() <= 0 || mesh_.num_nodes() <= 0) {
    throw std::invalid_argument("MoldSimulationPipeline: mesh must be finalized and non-empty");
  }
}

std::vector<fvm::PatchBC> MoldSimulationPipeline::resolve_fvm_patch_bcs() const {
  const size_t n_patches = static_cast<size_t>(mesh_.num_patches());
  std::vector<fvm::PatchBC> bcs(n_patches);

  // Default heuristic: x_min -> Inlet, x_max -> Vent, others -> Wall.
  for (size_t p = 0; p < n_patches; ++p) {
    const std::string& name = mesh_.patches()[p].name;
    fvm::PatchBC bc{};
    if (name == "x_min" || name == "gate" || name == "inlet") {
      bc.type = fvm::PatchBCType::Inlet;
      bc.fixed_temp = true;
      bc.temperature = config_.recipe.melt_temp_K;
      bc.phi_inlet = 1.0;
    } else if (name == "x_max" || name == "vent" || name == "outlet") {
      bc.type = fvm::PatchBCType::Vent;
      bc.fixed_pressure = true;
      bc.pressure = config_.fvm_config.p_ambient;
      bc.fixed_temp = false;
    } else {
      bc.type = fvm::PatchBCType::Wall;
      bc.fixed_temp = true;
      bc.temperature = config_.recipe.mold_wall_temp_K;
    }
    bcs[p] = bc;
  }

  // Apply explicit user overrides.
  for (const auto& kv : config_.patch_bcs) {
    const int32_t pid = mesh_.patch_id(kv.first);
    if (pid >= 0 && static_cast<size_t>(pid) < n_patches) {
      bcs[static_cast<size_t>(pid)] = kv.second;
    }
  }
  return bcs;
}

void MoldSimulationPipeline::compute_cavity_geometry(
    const std::vector<fvm::PatchBC>& bcs,
    Vec3& bbox_min,
    Vec3& bbox_max,
    Real& inlet_area,
    Vec3& inlet_centroid) const {
  const auto& nx = mesh_.host_node_x();
  const auto& ny = mesh_.host_node_y();
  const auto& nz = mesh_.host_node_z();
  bbox_min = Vec3{1e30, 1e30, 1e30};
  bbox_max = Vec3{-1e30, -1e30, -1e30};
  for (Index i = 0; i < mesh_.num_nodes(); ++i) {
    bbox_min.x = std::min(bbox_min.x, nx[static_cast<size_t>(i)]);
    bbox_min.y = std::min(bbox_min.y, ny[static_cast<size_t>(i)]);
    bbox_min.z = std::min(bbox_min.z, nz[static_cast<size_t>(i)]);
    bbox_max.x = std::max(bbox_max.x, nx[static_cast<size_t>(i)]);
    bbox_max.y = std::max(bbox_max.y, ny[static_cast<size_t>(i)]);
    bbox_max.z = std::max(bbox_max.z, nz[static_cast<size_t>(i)]);
  }

  inlet_area = 0.0;
  Vec3 csum{0.0, 0.0, 0.0};
  for (size_t pid = 0; pid < bcs.size(); ++pid) {
    if (bcs[pid].type == fvm::PatchBCType::Inlet) {
      Real pa = 0.0;
      Vec3 pc{};
      compute_patch_stats(mesh_, static_cast<int32_t>(pid), pa, pc);
      inlet_area += pa;
      csum += pa * pc;
    }
  }
  if (inlet_area > 1e-30) {
    inlet_centroid = csum / inlet_area;
  } else {
    inlet_centroid = 0.5 * (bbox_min + bbox_max);
  }
}

cooling::PipeNetwork MoldSimulationPipeline::build_default_pipe_network(
    const Vec3& bbox_min, const Vec3& bbox_max) const {
  cooling::PipeNetwork net;
  const Real len = std::max(0.15, 2.0 * (bbox_max.x - bbox_min.x));
  const Real T_cool = std::clamp(config_.recipe.mold_wall_temp_K - 15.0, 288.15, 368.15);
  const Index n0 = net.add_node(
      Vec3{bbox_min.x, bbox_min.y, bbox_min.z - config_.cooling.mold_wall_thickness_m},
      cooling::PipeNodeBC::FixedFlow,
      config_.cooling.coolant_flow_rate_m3s,
      T_cool,
      "coolant_inlet");
  const Index n1 = net.add_node(
      Vec3{bbox_min.x + len, bbox_min.y, bbox_min.z - config_.cooling.mold_wall_thickness_m},
      cooling::PipeNodeBC::FixedPressure,
      101325.0,
      T_cool,
      "coolant_outlet");
  net.add_segment(cooling::PipeSegment::make_pipe(
      n0, n1, config_.cooling.cooling_channel_diameter_m, len, 1.5e-5, 0.5, "main_line"));
  return net;
}

fem::PronyModel MoldSimulationPipeline::build_default_prony_model(const fem::Mat66& C_ref) const {
  fem::WLFParams wlf;
  wlf.T_ref = std::max(config_.material.tait.b5, 333.15);
  wlf.C1 = 17.44;
  wlf.C2 = 51.6;
  wlf.T_freeze = std::max(wlf.T_ref - 40.0, 293.15);
  wlf.enabled = true;

  // 4-decade polymer relaxation spectrum (glassy -> rubbery transition; sum g_k + g_inf = 1.0)
  std::vector<fem::PronyBranch> branches = {
      {0.22, 0.05},
      {0.28, 0.8},
      {0.25, 12.0},
      {0.15, 180.0},
  };
  return fem::PronyModel::make_proportional(C_ref, 0.10, std::move(branches), wlf);
}

PipelineReport MoldSimulationPipeline::run() {
  PipelineReport report;
  report.case_name = config_.case_name;
  report.runner_enabled = config_.runner.enabled;
  report.cooling_mode = config_.cooling.mode;
  report.fibers_enabled = config_.fibers.enabled;
  report.kinetics_mode = config_.kinetics.mode;
  report.warpage_enabled = config_.warpage.enabled;
  report.warpage_fidelity = config_.warpage.fidelity;

  const Index n_cells = mesh_.num_cells();
  const auto base_bcs = resolve_fvm_patch_bcs();

  Vec3 bbox_min{}, bbox_max{}, inlet_centroid{};
  Real inlet_area = 0.0;
  compute_cavity_geometry(base_bcs, bbox_min, bbox_max, inlet_area, inlet_centroid);

  const Real cavity_Lx = std::max(bbox_max.x - bbox_min.x, 1e-4);
  const Real cavity_Ly = std::max(bbox_max.y - bbox_min.y, 1e-4);
  const Real cavity_Lz = std::max(bbox_max.z - bbox_min.z, 1e-4);
  const Real cavity_vol = std::max(mesh_.total_volume(), 1e-12);

  // Prepare working ProcessRecipe with guaranteed valve_gates for all Inlet patches.
  process::ProcessRecipe working_recipe = config_.recipe;
  if (working_recipe.velocity_profile.points.empty()) {
    working_recipe.velocity_profile.points = {{0.0, 0.08}, {1.0, 0.08}};
  }
  if (working_recipe.packing_pressure_profile.points.empty()) {
    working_recipe.packing_pressure_profile.points = {{0.0, 4.0e7}, {5.0, 4.0e7}};
  }
  if (working_recipe.valve_gates.empty()) {
    for (size_t p = 0; p < base_bcs.size(); ++p) {
      if (base_bcs[p].type == fvm::PatchBCType::Inlet) {
        process::ValveGateSpec vg;
        vg.patch_name = mesh_.patches()[p].name;
        vg.patch_id = static_cast<int32_t>(p);
        vg.trigger = process::ValveTrigger::AlwaysOpen;
        vg.is_open = true;
        working_recipe.valve_gates.push_back(vg);
      }
    }
  }

  // Select cavity pressure transducer cell (explicit or nearest cell to gate centroid).
  Index sensor_cell = config_.cavity_pressure_sensor_cell;
  if (sensor_cell < 0 || sensor_cell >= n_cells) {
    const auto& cx = mesh_.host_cell_cx();
    const auto& cy = mesh_.host_cell_cy();
    const auto& cz = mesh_.host_cell_cz();
    Real best_d2 = std::numeric_limits<Real>::max();
    for (Index c = 0; c < n_cells; ++c) {
      const Vec3 pt{cx[static_cast<size_t>(c)], cy[static_cast<size_t>(c)],
                    cz[static_cast<size_t>(c)]};
      const Real d2 = norm2(pt - inlet_centroid);
      if (d2 < best_d2) {
        best_d2 = d2;
        sensor_cell = c;
      }
    }
  }

  // ==========================================================================
  // STAGE 1: Optional 1D RunnerNetwork Coupled to 3D Cavity Gate BC
  // ==========================================================================
  report.gate_bulk_temp_K = working_recipe.melt_temp_K;
  if (config_.runner.enabled) {
    runners::RunnerNetwork rnet = config_.runner.network;
    rnet.validate();

    runners::RunnerNetworkSolver rsolver(rnet, config_.material, config_.runner.solver_config);
    const Real v0 = std::max(working_recipe.velocity_profile.eval(0.0), 1e-3);
    const Real q_in = (config_.runner.inlet_vol_flow_m3s > 0.0)
                          ? config_.runner.inlet_vol_flow_m3s
                          : std::max(inlet_area * v0, 1e-8);

    rsolver.set_inlet_flow_rate(q_in, working_recipe.melt_temp_K);
    const auto r_steady = rsolver.solve_steady();

    report.runner_converged = r_steady.converged;
    report.gate_states = r_steady.gates;

    Real mdot_sum = 0.0;
    Real temp_weighted = 0.0;
    Real gate_p_weighted = 0.0;
    for (const auto& gs : r_steady.gates) {
      if (gs.valve_open && gs.gate_mass_flux > 1e-15) {
        mdot_sum += gs.gate_mass_flux;
        temp_weighted += gs.gate_mass_flux * gs.gate_bulk_temp;
        gate_p_weighted += gs.gate_mass_flux * gs.gate_pressure;
      }
    }
    if (mdot_sum > 1e-15) {
      report.gate_bulk_temp_K = temp_weighted / mdot_sum;
      const Real avg_gate_p = gate_p_weighted / mdot_sum;
      report.runner_pressure_drop_Pa = std::max(0.0, r_steady.inlet_pressure - avg_gate_p);
    } else {
      report.runner_pressure_drop_Pa = std::max(0.0, r_steady.inlet_pressure);
    }

    // Feed coupled gate melt temperature into 3D cavity filling boundary condition.
    const Real T_min_safe = config_.material.cross_wlf.T_no_flow + 10.0;
    working_recipe.melt_temp_K =
        std::clamp(report.gate_bulk_temp_K, T_min_safe, working_recipe.melt_temp_K + 40.0);

    // Track transient gate freeze-off under packing pressure.
    const Real p_pack = (config_.runner.packing_pressure_Pa > 0.0)
                            ? config_.runner.packing_pressure_Pa
                            : working_recipe.packing_pressure_profile.eval(0.0);
    rsolver.set_inlet_pressure(p_pack, working_recipe.melt_temp_K);
    std::vector<Real> gate_back_p(static_cast<size_t>(rnet.num_gates()), 0.92 * p_pack);
    rsolver.set_gate_pressures(gate_back_p);

    const Real dt_frz = std::max(config_.runner.gate_freeze_dt_s, 0.02);
    const int max_frz_steps =
        std::max(1, static_cast<int>(std::ceil(config_.runner.max_packing_freeze_time_s / dt_frz)));
    for (int s = 0; s < max_frz_steps; ++s) {
      const auto r_tr = rsolver.step(dt_frz);
      for (const auto& gs : r_tr.gates) {
        if (gs.is_frozen && gs.freeze_time > 0.0) {
          if (report.gate_freeze_time_s < 0.0 || gs.freeze_time < report.gate_freeze_time_s) {
            report.gate_freeze_time_s = gs.freeze_time;
          }
        }
      }
      if (r_tr.all_gates_frozen) {
        report.gate_states = r_tr.gates;
        break;
      }
    }
  }

  // ==========================================================================
  // STAGE 2: Multi-Cycle Thermal Convergence Loop (Cooling <-> 3D FVM Fill/Pack)
  // ==========================================================================
  // Identify wall patches for mold-wall temperature coupling.
  std::vector<int32_t> wall_patch_ids;
  std::vector<std::string> wall_patch_names;
  std::vector<Real> wall_patch_areas;
  Real total_wall_area = 0.0;

  for (size_t p = 0; p < base_bcs.size(); ++p) {
    if (base_bcs[p].type != fvm::PatchBCType::Wall) continue;
    const std::string& pname = mesh_.patches()[p].name;
    bool keep = config_.cooling.wall_patch_names.empty();
    for (const auto& wanted : config_.cooling.wall_patch_names) {
      if (wanted == pname) {
        keep = true;
        break;
      }
    }
    if (!keep) continue;
    Real pa = 0.0;
    Vec3 pc{};
    compute_patch_stats(mesh_, static_cast<int32_t>(p), pa, pc);
    if (pa > 1e-12) {
      wall_patch_ids.push_back(static_cast<int32_t>(p));
      wall_patch_names.push_back(pname);
      wall_patch_areas.push_back(pa);
      total_wall_area += pa;
    }
  }
  if (wall_patch_ids.empty()) {
    for (size_t p = 0; p < base_bcs.size(); ++p) {
      if (base_bcs[p].type == fvm::PatchBCType::Wall) {
        Real pa = 0.0;
        Vec3 pc{};
        compute_patch_stats(mesh_, static_cast<int32_t>(p), pa, pc);
        wall_patch_ids.push_back(static_cast<int32_t>(p));
        wall_patch_names.push_back(mesh_.patches()[p].name);
        wall_patch_areas.push_back(std::max(pa, 1e-12));
        total_wall_area += std::max(pa, 1e-12);
      }
    }
  }
  total_wall_area = std::max(total_wall_area, 1e-9);
  const Real H_eff = std::max(2.0 * cavity_vol / total_wall_area, 5e-4);

  // Precompute wall-adjacent cell lists and face-to-cell distances per coupled wall patch.
  std::vector<std::vector<Index>> wall_adj_cells(wall_patch_ids.size());
  std::vector<std::vector<Real>> wall_adj_areas(wall_patch_ids.size());
  std::vector<std::vector<Real>> wall_adj_dists(wall_patch_ids.size());
  {
    auto h_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_area);
    auto h_dist = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_dist);
    const auto& f_own = mesh_.host_face_owner();
    const auto& f_pat = mesh_.host_face_patch();
    for (Index f = mesh_.num_interior_faces(); f < mesh_.num_faces(); ++f) {
      const int32_t pid = f_pat[static_cast<size_t>(f)];
      for (size_t w = 0; w < wall_patch_ids.size(); ++w) {
        if (wall_patch_ids[w] == pid) {
          wall_adj_cells[w].push_back(f_own[static_cast<size_t>(f)]);
          wall_adj_areas[w].push_back(h_area(f));
          wall_adj_dists[w].push_back(std::max(h_dist(f), 1e-6));
          break;
        }
      }
    }
  }

  // Last-cycle FVM artifacts captured directly on convergence.
  fvm::FillPackResult last_fill_res;
  std::vector<process::TelemetrySnapshot> last_telemetry;
  std::vector<Real> last_p_end, last_T_end, last_phi_end, last_ft_end, last_weld_end;
  std::vector<Real> last_ux_end, last_uy_end, last_uz_end, last_eta_end, last_gd_end;
  std::vector<uint8_t> last_frozen_end, last_air_end;
  Real last_vp_time = -1.0;
  std::string last_vp_reason = "None";
  std::vector<Real> last_wall_flux(wall_patch_ids.size(), 0.0);

  const Real t_closed_cycle =
      std::max(working_recipe.target_fill_time + working_recipe.packing_duration +
                   working_recipe.cooling_duration,
               1.0);
  const Real t_total_cycle = t_closed_cycle + std::max(config_.cooling.mold_open_time_s, 0.0);
  const Real T_eject_target =
      (config_.warpage.T_eject_K > 0.0) ? config_.warpage.T_eject_K : config_.material.T_eject;

  auto run_fvm_and_extract_flux = [&](const std::vector<Real>& wall_T_vec) -> std::vector<Real> {
    // Area-weighted average mold wall temperature.
    Real mean_Tw = working_recipe.mold_wall_temp_K;
    Real min_Tw = 1e30, max_Tw = -1e30;
    if (!wall_T_vec.empty()) {
      Real num = 0.0, den = 0.0;
      for (size_t w = 0; w < wall_T_vec.size(); ++w) {
        num += wall_T_vec[w] * wall_patch_areas[w];
        den += wall_patch_areas[w];
        min_Tw = std::min(min_Tw, wall_T_vec[w]);
        max_Tw = std::max(max_Tw, wall_T_vec[w]);
      }
      mean_Tw = num / std::max(den, 1e-30);
    }
    const bool has_diff_walls = (!wall_T_vec.empty() && (max_Tw - min_Tw) > 1e-3);

    process::ProcessRecipe cyc_recipe = working_recipe;
    cyc_recipe.mold_wall_temp_K = mean_Tw;

    fvm::FillPackConfig cyc_cfg = config_.fvm_config;
    if (cyc_cfg.end_time <= 0.0) {
      cyc_cfg.end_time = std::max(
          working_recipe.target_fill_time + working_recipe.packing_duration +
              working_recipe.cooling_duration,
          2.0);
    }

    fvm::FillPackSolver fvm_solver(mesh_, config_.material, cyc_cfg);
    for (size_t p = 0; p < base_bcs.size(); ++p) {
      fvm::PatchBC bc = base_bcs[p];
      if (bc.type == fvm::PatchBCType::Wall) {
        Real patch_Tw = mean_Tw;
        for (size_t w = 0; w < wall_patch_ids.size(); ++w) {
          if (wall_patch_ids[w] == static_cast<int32_t>(p) && w < wall_T_vec.size()) {
            patch_Tw = wall_T_vec[w];
            break;
          }
        }
        bc.temperature = patch_Tw;
        if (has_diff_walls) {
          // Robin BC preserves per-patch distinct wall temperatures inside run_fill_pack.
          bc.fixed_temp = false;
          bc.h_conv = std::max(config_.cooling.wall_contact_htc_W_m2K, 500.0);
        } else {
          bc.fixed_temp = true;
        }
      }
      fvm_solver.set_patch_bc(static_cast<int32_t>(p), bc);
    }

    process::ProcessController ctrl(cyc_recipe);
    last_fill_res = fvm_solver.run_fill_pack(ctrl);
    last_telemetry = ctrl.telemetry();
    last_vp_time = ctrl.vp_switch_time();
    last_vp_reason = process::to_string(ctrl.vp_reason());

    last_p_end = fvm_solver.state().host_p();
    last_T_end = fvm_solver.state().host_T();
    last_phi_end = fvm_solver.state().host_phi();
    last_ft_end = fvm_solver.state().host_fill_time();
    last_weld_end = fvm_solver.state().host_weld_angle();
    last_ux_end = fvm_solver.state().host_ux();
    last_uy_end = fvm_solver.state().host_uy();
    last_uz_end = fvm_solver.state().host_uz();
    last_eta_end = fvm_solver.state().host_eta();
    last_gd_end = fvm_solver.state().host_gamma_dot();
    last_frozen_end = fvm_solver.state().host_frozen();
    last_air_end = fvm_solver.state().host_air_trap_flag();

    // Compute cycle-averaged cavity-to-mold wall heat flux q_wall(x) [W/m^2] per wall patch.
    const Real T_melt = cyc_recipe.melt_temp_K;
    const Real rho_m = config_.material.density(0.5 * (T_melt + T_eject_target), cyc_cfg.p_ambient);
    const Real cp_m = config_.material.cp(0.5 * (T_melt + T_eject_target));
    const Real k_m = config_.material.thermal_conductivity(0.5 * (T_melt + mean_Tw));
    const Real duty = std::clamp(t_closed_cycle / std::max(t_total_cycle, 1e-6), 0.1, 1.0);

    std::vector<Real> q_wall(wall_patch_ids.size(), 0.0);
    for (size_t w = 0; w < wall_patch_ids.size(); ++w) {
      const Real Tw = (w < wall_T_vec.size()) ? wall_T_vec[w] : mean_Tw;
      Real T_adj_sum = 0.0, a_sum = 0.0, q_cond_sum = 0.0;
      for (size_t j = 0; j < wall_adj_cells[w].size(); ++j) {
        const size_t cid = static_cast<size_t>(wall_adj_cells[w][j]);
        const Real af = wall_adj_areas[w][j];
        const Real df = wall_adj_dists[w][j];
        const Real Tc = last_T_end[cid];
        T_adj_sum += Tc * af;
        a_sum += af;
        q_cond_sum += af * k_m * std::max(Tc - Tw, 0.0) / df;
      }
      const Real T_adj_mean = (a_sum > 1e-30) ? (T_adj_sum / a_sum) : T_melt;
      const Real q_cond_inst = (a_sum > 1e-30) ? (q_cond_sum / a_sum) : 0.0;

      // Cycle-averaged polymer enthalpy flux rejected through half-thickness to this wall:
      // q_enth = (rho * cp * (H/2) * max(T_melt - T_eject_eff, 0) / t_cycle)
      // modulated smoothly by local (T_melt - Tw) driving potential and FVM boundary-layer state.
      const Real dT_drive = std::max(T_melt - Tw, 1.0);
      const Real dT_ref = std::max(T_melt - T_eject_target, 20.0);
      const Real q_enth = (rho_m * cp_m * (0.5 * H_eff) * dT_drive) / std::max(t_total_cycle, 1.0);
      const Real q_fvm_scaled = duty * std::min(q_cond_inst, 3.0 * q_enth);
      const Real adj_weight =
          std::clamp((T_adj_mean - Tw) / std::max(dT_ref, 1.0), 0.15, 1.35);

      q_wall[w] = std::max(0.0, 0.65 * q_enth + 0.35 * (0.5 * q_fvm_scaled + 0.5 * q_enth * adj_weight));
    }
    last_wall_flux = q_wall;
    return q_wall;
  };

  // Run either single-pass (CoolingEngineMode::None) or multi-cycle AA(2) CHT/BEM convergence.
  std::vector<Real> converged_wall_T(wall_patch_ids.size(), working_recipe.mold_wall_temp_K);
  if (config_.cooling.mode == CoolingEngineMode::None) {
    // Allow explicit top/bottom offsets even in CoolingEngineMode::None for differential mold tests.
    for (size_t w = 0; w < wall_patch_names.size(); ++w) {
      if (wall_patch_names[w] == "z_max") {
        converged_wall_T[w] += config_.cooling.top_coolant_temp_offset_K;
      } else if (wall_patch_names[w] == "z_min") {
        converged_wall_T[w] += config_.cooling.bottom_coolant_temp_offset_K;
      }
    }
    run_fvm_and_extract_flux(converged_wall_T);
    report.cooling_converged = true;
    report.multi_cycle_iterations = 1;
    report.final_mold_temp_residual_K = 0.0;
  } else {
    // Prepare 1D PipeNetwork and solve coolant hydraulics once.
    cooling::PipeNetwork pipe_net = (config_.cooling.pipe_network.num_segments() > 0)
                                        ? config_.cooling.pipe_network
                                        : build_default_pipe_network(bbox_min, bbox_max);
    cooling::PipeNetworkResult pipe_res =
        pipe_net.solve(config_.cooling.coolant, {}, config_.cooling.pipe_opts);

    Real h_cool = 4500.0;
    Real T_cool_base = 313.15;
    if (!pipe_res.segments.empty()) {
      Real h_sum = 0.0, T_sum = 0.0, Re_sum = 0.0;
      for (const auto& seg : pipe_res.segments) {
        h_sum += seg.htc_W_m2K;
        T_sum += seg.temp_mean_K;
        Re_sum += seg.reynolds;
      }
      const Real inv_ns = 1.0 / static_cast<Real>(pipe_res.segments.size());
      h_cool = std::max(h_sum * inv_ns, 200.0);
      T_cool_base = T_sum * inv_ns;
      report.coolant_reynolds = Re_sum * inv_ns;
    }
    report.coolant_pressure_drop_Pa = pipe_res.total_pressure_drop_Pa;

    // Pre-build mold cooling solver (CHT 3D FVM block or H-Matrix 3D BEM shell) once so
    // geometry/H-matrix setup is amortized across all AA(2) multi-cycle iterations.
    const Real mold_L = config_.cooling.mold_wall_thickness_m;
    mesh::HybridMesh mold_block;
    std::unique_ptr<cooling::CHTSolver> cht_solver;
    std::unique_ptr<cooling::BEMSolver> bem_solver;

    if (config_.cooling.mode == CoolingEngineMode::CHT) {
      mold_block = make_mold_block_hex_mesh(cavity_Lx, cavity_Ly, mold_L);
      cht_solver = std::make_unique<cooling::CHTSolver>(mold_block);
      cht_solver->set_region_material(0, config_.cooling.mold_material);
      const auto amb_bc = cooling::ThermalPatchBC::make_robin(
          config_.cooling.ambient_htc_W_m2K, config_.cooling.ambient_temp_K);
      cht_solver->set_patch_bc("x_min", amb_bc);
      cht_solver->set_patch_bc("x_max", amb_bc);
      cht_solver->set_patch_bc("y_min", amb_bc);
      cht_solver->set_patch_bc("y_max", amb_bc);
    } else {
      auto bem_surf = cooling::BEMSurfaceMesh::make_box(cavity_Lx, cavity_Ly, mold_L, 4, 3, 3);
      bem_solver = std::make_unique<cooling::BEMSolver>(
          std::move(bem_surf), config_.cooling.mold_material.k, config_.cooling.bem_opts);
      const auto amb_bc = cooling::BEMPatchBC::make_robin(
          config_.cooling.ambient_htc_W_m2K, config_.cooling.ambient_temp_K);
      bem_solver->set_patch_bc("x_min", amb_bc);
      bem_solver->set_patch_bc("x_max", amb_bc);
      bem_solver->set_patch_bc("y_min", amb_bc);
      bem_solver->set_patch_bc("y_max", amb_bc);
      bem_solver->build_operators();
    }

    // Initial guess for mold cavity wall temperatures (start near coolant temperature).
    std::vector<Real> T_wall_init(wall_patch_ids.size(), T_cool_base + 5.0);
    for (size_t w = 0; w < wall_patch_names.size(); ++w) {
      if (wall_patch_names[w] == "z_max") {
        T_wall_init[w] += config_.cooling.top_coolant_temp_offset_K;
      } else if (wall_patch_names[w] == "z_min") {
        T_wall_init[w] += config_.cooling.bottom_coolant_temp_offset_K;
      }
    }

    // Define the coupled 1-cycle fixed-point operator G: T_wall -> T_wall_new.
    auto cycle_map = [&](const std::vector<Real>& T_in) -> std::vector<Real> {
      const std::vector<Real> q_wall = run_fvm_and_extract_flux(T_in);

      // Update 1D coolant axial heating based on total cavity heat load.
      Real Q_tot = 0.0;
      for (size_t w = 0; w < q_wall.size(); ++w) {
        Q_tot += q_wall[w] * wall_patch_areas[w];
      }
      if (!pipe_res.segments.empty()) {
        std::vector<cooling::SegmentThermalLoad> loads(pipe_res.segments.size());
        const Real q_per_seg = Q_tot / static_cast<Real>(pipe_res.segments.size());
        for (auto& ld : loads) {
          ld.mode = cooling::SegmentThermalLoad::Mode::PrescribedHeatLoad;
          ld.heat_load_W = q_per_seg;
        }
        pipe_net.solve_thermal(config_.cooling.coolant, loads, pipe_res, config_.cooling.pipe_opts);
      }

      Real T_cool_now = T_cool_base;
      if (!pipe_res.segments.empty()) {
        Real tsum = 0.0;
        for (const auto& seg : pipe_res.segments) tsum += seg.temp_mean_K;
        T_cool_now = tsum / static_cast<Real>(pipe_res.segments.size());
      }

      std::vector<Real> T_next(T_in.size(), T_cool_now);
      for (size_t w = 0; w < wall_patch_ids.size(); ++w) {
        Real offset = 0.0;
        if (wall_patch_names[w] == "z_max") {
          offset = config_.cooling.top_coolant_temp_offset_K;
        } else if (wall_patch_names[w] == "z_min") {
          offset = config_.cooling.bottom_coolant_temp_offset_K;
        }
        const Real T_c_eff = T_cool_now + offset;

        if (config_.cooling.mode == CoolingEngineMode::CHT) {
          cht_solver->set_patch_bc("z_max", cooling::ThermalPatchBC::make_neumann(q_wall[w]));
          cht_solver->set_patch_bc("z_min", cooling::ThermalPatchBC::make_robin(h_cool, T_c_eff));
          const auto sol = cht_solver->solve_steady(config_.cooling.cht_opts);
          const auto sum = cht_solver->compute_patch_summary(sol.host_temperature, "z_max");
          T_next[w] = sum.mean_surface_temp_K;
        } else {
          bem_solver->set_patch_bc("z_max", cooling::BEMPatchBC::make_neumann(q_wall[w]));
          bem_solver->set_patch_bc("z_min", cooling::BEMPatchBC::make_robin(h_cool, T_c_eff));
          const auto sol = bem_solver->solve();
          const auto sum = bem_solver->compute_patch_summary(sol, "z_max");
          T_next[w] = sum.mean_temp_K;
        }
      }
      return T_next;
    };

    cooling::MultiCycleController mc_ctrl(config_.cooling.multi_cycle_opts);
    const auto mc_res = mc_ctrl.solve(T_wall_init, cycle_map);

    report.cooling_converged = mc_res.converged;
    report.multi_cycle_iterations = mc_res.cycles_run;
    report.final_mold_temp_residual_K = mc_res.final_residual_linf_K;
    report.cycle_history = mc_res.history;
    converged_wall_T = mc_res.converged_temp_K;
    report.coolant_total_heat_removed_W = pipe_res.total_heat_removed_W;
  }

  // Populate cooling & FVM Fill+Pack KPIs into PipelineReport.
  report.cooled_wall_patches = wall_patch_names;
  report.converged_wall_temps_K = converged_wall_T;
  report.converged_wall_flux_W_m2 = last_wall_flux;

  if (!converged_wall_T.empty()) {
    Real tsum = 0.0, asum = 0.0, tmin = 1e30, tmax = -1e30;
    for (size_t w = 0; w < converged_wall_T.size(); ++w) {
      tsum += converged_wall_T[w] * wall_patch_areas[w];
      asum += wall_patch_areas[w];
      tmin = std::min(tmin, converged_wall_T[w]);
      tmax = std::max(tmax, converged_wall_T[w]);
    }
    report.mean_mold_wall_temp_K = tsum / std::max(asum, 1e-30);
    report.min_mold_wall_temp_K = tmin;
    report.max_mold_wall_temp_K = tmax;
    report.mold_temp_delta_K = tmax - tmin;
  } else {
    report.mean_mold_wall_temp_K = working_recipe.mold_wall_temp_K;
    report.min_mold_wall_temp_K = working_recipe.mold_wall_temp_K;
    report.max_mold_wall_temp_K = working_recipe.mold_wall_temp_K;
  }

  report.fill_result = last_fill_res;
  report.fill_pack_converged = last_fill_res.converged;
  report.telemetry = last_telemetry;
  report.vp_switchover_time_s = last_vp_time;
  report.vp_switchover_reason = last_vp_reason;
  report.total_cycle_time_s = t_total_cycle;
  report.fill_fraction = last_fill_res.fill_fraction;
  report.frozen_fraction = last_fill_res.frozen_fraction;
  report.volumetric_shrinkage_pct = 100.0 * last_fill_res.volumetric_shrinkage;
  report.mass_conservation_rel_error = last_fill_res.mass_conservation_rel_error;
  report.num_weld_cells = last_fill_res.num_weld_cells;
  report.num_air_trap_cells = last_fill_res.num_air_trap_cells;
  report.avg_cavity_pressure_Pa = last_fill_res.avg_pressure;

  // Derive fill time, peak injection pressure, max clamp force, and cavity pressure curve from telemetry.
  report.fill_time_s = (last_vp_time > 0.0) ? last_vp_time : last_fill_res.final_time;
  report.peak_injection_pressure_Pa = last_fill_res.max_pressure + report.runner_pressure_drop_Pa;
  report.max_clamp_force_N = last_fill_res.clamp_force;

  report.cavity_pressure_t_s.reserve(last_telemetry.size());
  report.cavity_pressure_Pa.reserve(last_telemetry.size());
  Real t_first_full = -1.0;
  for (const auto& snap : last_telemetry) {
    report.peak_injection_pressure_Pa =
        std::max(report.peak_injection_pressure_Pa, snap.inj_pressure + report.runner_pressure_drop_Pa);
    report.max_clamp_force_N = std::max(report.max_clamp_force_N, snap.clamp_force);
    report.cavity_pressure_t_s.push_back(snap.time);
    report.cavity_pressure_Pa.push_back(snap.inj_pressure);
    if (t_first_full < 0.0 && snap.fill_fraction >= 0.98) {
      t_first_full = snap.time;
    }
    if (report.gate_freeze_time_s < 0.0 && snap.stage != process::MachineStage::Filling &&
        snap.frozen_fraction >= 0.55) {
      report.gate_freeze_time_s = snap.time;
    }
  }
  if (report.vp_switchover_time_s > 0.0) {
    report.fill_time_s = report.vp_switchover_time_s;
  } else if (t_first_full > 0.0) {
    report.fill_time_s = t_first_full;
  }

  // Fallback gate freeze time from thermal diffusion scaling if gate never froze in short horizon.
  if (report.gate_freeze_time_s < 0.0) {
    const Real T_m = working_recipe.melt_temp_K;
    const Real T_w = report.mean_mold_wall_temp_K;
    const Real T_nf = config_.material.cross_wlf.T_no_flow;
    const Real rho_g = config_.material.density(T_nf, config_.fvm_config.p_ambient);
    const Real cp_g = config_.material.cp(T_nf);
    const Real k_g = config_.material.thermal_conductivity(T_nf);
    const Real alpha_th = k_g / std::max(rho_g * cp_g, 1.0);
    const Real theta = std::clamp((T_nf - T_w) / std::max(T_m - T_w, 1.0), 0.05, 0.95);
    // 1D slab centerline solidification time: t_f = (H^2 / (pi^2 * alpha)) * ln((4/pi) / theta)
    constexpr Real kPi = 3.14159265358979323846;
    report.gate_freeze_time_s =
        (H_eff * H_eff / (kPi * kPi * alpha_th)) * std::max(0.1, std::log((4.0 / kPi) / theta));
  }

  // Copy per-cell FVM field snapshots.
  report.cell_T_end = last_T_end;
  report.cell_p_end = last_p_end;
  report.cell_phi_end = last_phi_end;
  report.cell_fill_time = last_ft_end;
  report.cell_weld_angle = last_weld_end;
  report.cell_frozen.resize(static_cast<size_t>(n_cells), 0.0);
  report.cell_air_trap.resize(static_cast<size_t>(n_cells), 0.0);
  for (Index c = 0; c < n_cells; ++c) {
    report.cell_frozen[static_cast<size_t>(c)] = static_cast<Real>(last_frozen_end[static_cast<size_t>(c)]);
    report.cell_air_trap[static_cast<size_t>(c)] = static_cast<Real>(last_air_end[static_cast<size_t>(c)]);
  }

  // ==========================================================================
  // STAGE 3: Coupled Post-Fill Physics (3D Fibers + Micromechanics + Kinetics)
  // ==========================================================================
  // Obtain active filling velocity/shear field (if post-packing velocity decayed near zero,
  // compute a 3D creeping-flow filling velocity snapshot on the identical HybridMesh).
  std::vector<Real> ux_flow = last_ux_end;
  std::vector<Real> uy_flow = last_uy_end;
  std::vector<Real> uz_flow = last_uz_end;
  std::vector<Real> eta_flow = last_eta_end;
  std::vector<Real> gd_flow = last_gd_end;

  Real max_u_mag = 0.0;
  for (Index c = 0; c < n_cells; ++c) {
    const size_t i = static_cast<size_t>(c);
    max_u_mag = std::max(max_u_mag, std::sqrt(ux_flow[i] * ux_flow[i] + uy_flow[i] * uy_flow[i] +
                                              uz_flow[i] * uz_flow[i]));
  }

  if ((config_.fibers.enabled || config_.kinetics.mode == KineticsMode::SemiCrystallineNakamura) &&
      max_u_mag < 1e-3) {
    fvm::FillPackConfig snap_cfg = config_.fvm_config;
    snap_cfg.phi_init = 1.0;
    snap_cfg.T_init = working_recipe.melt_temp_K;
    snap_cfg.solve_energy = false;
    snap_cfg.compressible_packing = false;
    snap_cfg.detect_weld_lines = false;
    snap_cfg.detect_air_traps = false;
    snap_cfg.max_steps = 4;
    snap_cfg.dt_init = 0.005;
    snap_cfg.dt_max = 0.01;
    snap_cfg.end_time = 0.025;
    snap_cfg.max_pimple_iters = 4;

    process::ProcessRecipe snap_rec = working_recipe;
    snap_rec.vp_switchover.volume_fraction = 2.0;  // Keep velocity-controlled during snapshot
    snap_rec.vp_switchover.max_inj_pressure = 1e12;
    snap_rec.vp_switchover.max_fill_time = 1e6;
    snap_rec.limits.max_injection_pressure = 1e12;

    fvm::FillPackSolver snap_solver(mesh_, config_.material, snap_cfg);
    for (size_t p = 0; p < base_bcs.size(); ++p) {
      fvm::PatchBC bc = base_bcs[p];
      if (bc.type == fvm::PatchBCType::Vent) {
        bc.type = fvm::PatchBCType::Outlet;
        bc.fixed_pressure = true;
        bc.pressure = snap_cfg.p_ambient;
      }
      snap_solver.set_patch_bc(static_cast<int32_t>(p), bc);
    }
    process::ProcessController snap_ctrl(snap_rec);
    (void)snap_solver.run_fill_pack(snap_ctrl);
    ux_flow = snap_solver.state().host_ux();
    uy_flow = snap_solver.state().host_uy();
    uz_flow = snap_solver.state().host_uz();
    eta_flow = snap_solver.state().host_eta();
    gd_flow = snap_solver.state().host_gamma_dot();
  }

  // --- Stage 3A: 3D Fiber Orientation + Mori-Tanaka Micromechanics ---
  std::vector<fibers::EffectiveProperties> cell_eff_props;
  if (config_.fibers.enabled) {
    fibers::FiberOrientationSolver fsolver(mesh_, config_.fibers.orientation_params);
    for (size_t p = 0; p < base_bcs.size(); ++p) {
      fibers::FiberPatchBC fbc{};
      if (base_bcs[p].type == fvm::PatchBCType::Inlet) {
        fbc.type = fibers::FiberPatchBCType::Inlet;
        fbc.inlet_A = config_.fibers.inlet_A;
      } else if (base_bcs[p].type == fvm::PatchBCType::Vent ||
                 base_bcs[p].type == fvm::PatchBCType::Outlet) {
        fbc.type = fibers::FiberPatchBCType::Outlet;
      } else if (base_bcs[p].type == fvm::PatchBCType::Symmetry) {
        fbc.type = fibers::FiberPatchBCType::Symmetry;
      } else {
        fbc.type = fibers::FiberPatchBCType::Wall;
      }
      fsolver.set_patch_bc(static_cast<int32_t>(p), fbc);
    }
    fsolver.initialize(config_.fibers.inlet_A);

    const Real t_adv = (config_.fibers.advection_time_s > 0.0)
                           ? config_.fibers.advection_time_s
                           : std::max(report.fill_time_s, 0.25);
    const Real dt_cfl = fsolver.compute_cfl_dt(ux_flow, uy_flow, uz_flow, config_.fibers.cfl);
    int n_fsteps = static_cast<int>(std::ceil(t_adv / std::max(dt_cfl, 1e-5)));
    n_fsteps = std::clamp(n_fsteps, config_.fibers.min_advection_steps, config_.fibers.max_advection_steps);
    const Real dt_f = t_adv / static_cast<Real>(n_fsteps);

    for (int s = 0; s < n_fsteps; ++s) {
      fsolver.step(dt_f, ux_flow, uy_flow, uz_flow, eta_flow);
    }

    report.cell_A11 = fsolver.state().host_a11();
    report.cell_A22 = fsolver.state().host_a22();
    report.cell_A33 = fsolver.state().host_a33();

    const auto& vols = mesh_.host_cell_volumes();
    Real s11 = 0.0, s22 = 0.0, s33 = 0.0, vsum = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      const size_t i = static_cast<size_t>(c);
      s11 += report.cell_A11[i] * vols[i];
      s22 += report.cell_A22[i] * vols[i];
      s33 += report.cell_A33[i] * vols[i];
      vsum += vols[i];
    }
    report.mean_fiber_Axx = s11 / std::max(vsum, 1e-30);
    report.mean_fiber_Ayy = s22 / std::max(vsum, 1e-30);
    report.mean_fiber_Azz = s33 / std::max(vsum, 1e-30);

    MoriTanakaHomogenizer homogenizer(
        config_.fibers.matrix_props,
        config_.fibers.fiber_props,
        config_.fibers.orientation_params.closure);
    cell_eff_props = homogenizer.homogenize_field(
        fsolver.state(),
        config_.fibers.use_local_fiber_length,
        config_.fibers.orientation_params.length_params.fiber_diameter);
  }

  // --- Stage 3B: Semi-Crystalline Nakamura+FIC or Thermoset Kamal-Sourour Kinetics ---
  std::vector<Real> cell_eps_v_kinetics(static_cast<size_t>(n_cells), 0.0);
  std::vector<Real> cell_E_kinetics(static_cast<size_t>(n_cells), config_.warpage.matrix_E_Pa);

  if (config_.kinetics.mode == KineticsMode::SemiCrystallineNakamura) {
    const auto& np = config_.kinetics.nakamura_params;
    const int n_steps = std::max(config_.kinetics.num_steps, 10);
    const Real dt_k = std::max(config_.kinetics.hold_cool_time_s, 1.0) / static_cast<Real>(n_steps);
    const auto& vols = mesh_.host_cell_volumes();

    report.cell_crystallinity.assign(static_cast<size_t>(n_cells), 0.0);
    Real chi_vsum = 0.0, vsum = 0.0, chi_max = 0.0;

    for (Index c = 0; c < n_cells; ++c) {
      const size_t i = static_cast<size_t>(c);
      Real T_c = std::min(std::max(last_T_end[i], np.T_g + 20.0), np.T_m0 - 2.0);
      const Real T_target = std::max(config_.warpage.T_ambient_K, np.T_g - 10.0);
      const Real cool_rate = (T_c - T_target) / std::max(config_.kinetics.hold_cool_time_s, 1.0);
      const Real q_cool = -np.rho_ref * np.cp_ref * cool_rate;

      Real u_c = 0.0;
      Real psi_c = 0.0;
      const Real gd_fill = (i < gd_flow.size()) ? gd_flow[i] : 0.0;
      const int shear_steps = std::max(1, n_steps / 8);

      for (int s = 0; s < n_steps; ++s) {
        const Real gd_now = (s < shear_steps) ? gd_fill : 0.0;
        const auto lr = specialty::integrate_nakamura_fic_local(
            np, T_c, u_c, psi_c, gd_now, dt_k, np.rho_ref, np.cp_ref, q_cool,
            config_.kinetics.cryst_opts);
        T_c = std::max(lr.T, config_.warpage.T_ambient_K);
        u_c = lr.u;
        psi_c = lr.psi_fic;
      }

      const Real chi_final = np.chi_inf * np.u_to_chi_r(u_c);
      report.cell_crystallinity[i] = chi_final;
      cell_eps_v_kinetics[i] = np.volumetric_shrinkage(chi_final);
      cell_E_kinetics[i] = np.modulus(chi_final, config_.warpage.T_ambient_K);

      chi_vsum += chi_final * vols[i];
      vsum += vols[i];
      chi_max = std::max(chi_max, chi_final);
    }
    report.mean_crystallinity = chi_vsum / std::max(vsum, 1e-30);
    report.max_crystallinity = chi_max;
  } else if (config_.kinetics.mode == KineticsMode::ThermosetKamalSourour) {
    const auto& kp = config_.kinetics.kamal_params;
    const int n_steps = std::max(config_.kinetics.num_steps, 10);
    const Real dt_k = std::max(config_.kinetics.hold_cool_time_s, 1.0) / static_cast<Real>(n_steps);
    const auto& vols = mesh_.host_cell_volumes();

    report.cell_cure_alpha.assign(static_cast<size_t>(n_cells), 0.0);
    Real alpha_vsum = 0.0, gel_vsum = 0.0, vsum = 0.0;

    for (Index c = 0; c < n_cells; ++c) {
      const size_t i = static_cast<size_t>(c);
      Real T_c = std::max(last_T_end[i], report.mean_mold_wall_temp_K);
      Real a_c = 0.0;
      for (int s = 0; s < n_steps; ++s) {
        const auto cr = specialty::integrate_kamal_sourour_local(
            kp, T_c, a_c, dt_k, kp.rho_ref, kp.cp_ref, 0.0, config_.kinetics.cure_opts);
        T_c = cr.T;
        a_c = cr.alpha;
      }
      report.cell_cure_alpha[i] = a_c;
      cell_eps_v_kinetics[i] = kp.post_gel_volumetric_shrinkage(a_c);
      alpha_vsum += a_c * vols[i];
      if (a_c >= kp.alpha_gel) gel_vsum += vols[i];
      vsum += vols[i];
    }
    report.mean_cure_conversion = alpha_vsum / std::max(vsum, 1e-30);
    report.gelled_fraction = gel_vsum / std::max(vsum, 1e-30);
  }

  // ==========================================================================
  // STAGE 4: Dual-Fidelity Structural Warpage & Buckling (FEM on identical mesh)
  // ==========================================================================
  if (config_.warpage.enabled) {
    fem::WarpageProblem wprob;
    wprob.cell_C.resize(static_cast<size_t>(n_cells));
    wprob.cell_eps0.resize(static_cast<size_t>(n_cells), fem::zero_vec6());
    wprob.dirichlet_bcs = config_.warpage.dirichlet_bcs;
    wprob.patch_bcs = config_.warpage.patch_bcs;
    wprob.nodal_forces = config_.warpage.nodal_forces;
    wprob.patch_tractions = config_.warpage.patch_tractions;

    const Real T_amb = config_.warpage.T_ambient_K;
    const Real T_no_flow = config_.material.cross_wlf.T_no_flow;
    const Real p_amb = config_.fvm_config.p_ambient;
    const Real w_pvt = std::clamp(config_.warpage.pvt_shrinkage_weight, 0.0, 1.0);

    // Compute volume-weighted mean post-fill/pack temperature so spatial gradients
    // (including differential top/bottom mold wall temperatures) preserve exact physical magnitude.
    const auto& vols = mesh_.host_cell_volumes();
    Real T_end_mean = 0.0, v_tot = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      T_end_mean += last_T_end[static_cast<size_t>(c)] * vols[static_cast<size_t>(c)];
      v_tot += vols[static_cast<size_t>(c)];
    }
    T_end_mean /= std::max(v_tot, 1e-30);

    const bool mode_b = (config_.warpage.fidelity == WarpageFidelity::ModeB_ViscoelasticNonlinear);
    if (mode_b) {
      wprob.cell_sigma0.resize(static_cast<size_t>(n_cells), fem::zero_vec6());
    }

    for (Index c = 0; c < n_cells; ++c) {
      const size_t i = static_cast<size_t>(c);

      // 1. Per-cell 6x6 stiffness tensor C_eff[c] and CTE vector alpha_eff[c].
      fibers::CTEVector6 alpha_c;
      alpha_c[0] = config_.warpage.matrix_cte_1_K;
      alpha_c[1] = config_.warpage.matrix_cte_1_K;
      alpha_c[2] = config_.warpage.matrix_cte_1_K;
      alpha_c[3] = 0.0;
      alpha_c[4] = 0.0;
      alpha_c[5] = 0.0;

      if (config_.fibers.enabled && i < cell_eff_props.size()) {
        wprob.cell_C[i] = MoriTanakaHomogenizer::to_fem_stiffness(cell_eff_props[i].C_eff);
        alpha_c = cell_eff_props[i].alpha_eff;
        if (config_.kinetics.mode == KineticsMode::SemiCrystallineNakamura &&
            config_.fibers.matrix_props.E > 1.0) {
          const Real scale =
              std::clamp(cell_E_kinetics[i] / config_.fibers.matrix_props.E, 0.5, 2.5);
          for (Real& entry : wprob.cell_C[i]) entry *= scale;
        }
      } else if (config_.kinetics.mode == KineticsMode::SemiCrystallineNakamura) {
        wprob.cell_C[i] =
            fem::make_isotropic_stiffness(cell_E_kinetics[i], config_.warpage.matrix_nu);
      } else {
        wprob.cell_C[i] =
            fem::make_isotropic_stiffness(config_.warpage.matrix_E_Pa, config_.warpage.matrix_nu);
      }

      // 2. Local freeze-off / ejection temperatures incorporating 3D FVM thermal field.
      const Real dT_spatial = last_T_end[i] - T_end_mean;
      const Real T_freeze_local =
          std::clamp(T_no_flow + 0.65 * dT_spatial, T_amb + 10.0, working_recipe.melt_temp_K);
      const Real T_eject_local =
          std::clamp(T_eject_target + dT_spatial, T_amb + 5.0, T_freeze_local - 2.0);
      const Real p_local = std::max(last_p_end[i], p_amb);

      // Compressible 2-domain Tait pvT volumetric shrinkage (higher packing pressure -> lower shrinkage).
      const Real v_amb = config_.material.specific_volume(T_amb, p_amb);
      const Real v_frz = config_.material.specific_volume(T_freeze_local, p_local);
      const Real eps_lin_pvt = ((v_amb - v_frz) / std::max(v_frz, 1e-9)) / 3.0;
      const Real eps_lin_kin = cell_eps_v_kinetics[i] / 3.0;

      if (!mode_b) {
        // Mode A: Total incompatible strain from freeze-off to room temperature.
        const Real dT_total = T_amb - T_freeze_local;  // Negative on cooling
        const fem::Vec6 eps_th = MoriTanakaHomogenizer::to_fem_thermal_strain(alpha_c, dT_total);
        const fem::Vec6 eps_pvt = fem::make_isotropic_strain(eps_lin_pvt);
        const fem::Vec6 eps_kin = fem::make_isotropic_strain(eps_lin_kin);
        for (int k = 0; k < 6; ++k) {
          wprob.cell_eps0[i][k] = (1.0 - w_pvt) * eps_th[k] + w_pvt * eps_pvt[k] + eps_kin[k];
        }
      } else {
        // Mode B: Exact O(1)-memory Prony viscoelastic in-mold residual stress (T_freeze -> T_eject)
        // followed by post-ejection springback (T_eject -> T_amb).
        fem::PronyModel cell_prony = config_.warpage.prony_model.branches.empty()
                                         ? build_default_prony_model(wprob.cell_C[i])
                                         : config_.warpage.prony_model;
        if (!cell_prony.deviatoric_only) {
          cell_prony.C_0 = wprob.cell_C[i];
        }

        const int n_im = std::max(config_.warpage.in_mold_steps, 4);
        const Real dt_im =
            std::max(working_recipe.packing_duration + working_recipe.cooling_duration, 1.0) /
            static_cast<Real>(n_im);

        std::vector<fem::ThermalPackingStep> hist(static_cast<size_t>(n_im));
        for (int s = 0; s < n_im; ++s) {
          const Real f0 = static_cast<Real>(s) / static_cast<Real>(n_im);
          const Real f1 = static_cast<Real>(s + 1) / static_cast<Real>(n_im);
          const Real Ts = T_freeze_local + f0 * (T_eject_local - T_freeze_local);
          const Real Te = T_freeze_local + f1 * (T_eject_local - T_freeze_local);
          const Real p_step = std::max(0.0, (p_local - p_amb) * (1.0 - f1));
          const Real dT_step = Te - Ts;

          hist[static_cast<size_t>(s)].dt = dt_im;
          hist[static_cast<size_t>(s)].T_start = Ts;
          hist[static_cast<size_t>(s)].T_end = Te;
          hist[static_cast<size_t>(s)].pressure = p_step;
          hist[static_cast<size_t>(s)].d_eps_th_sh =
              MoriTanakaHomogenizer::to_fem_thermal_strain(alpha_c, dT_step);
        }

        fem::InMoldStressConfig im_cfg = config_.warpage.in_mold_cfg;
        im_cfg.T_solid = T_freeze_local;
        wprob.cell_sigma0[i] = fem::compute_ejection_residual_stress(cell_prony, hist, im_cfg);

        // Post-ejection thermal + kinetic contraction from T_eject_local -> T_amb.
        const Real dT_post = T_amb - T_eject_local;
        const fem::Vec6 eps_post = MoriTanakaHomogenizer::to_fem_thermal_strain(alpha_c, dT_post);
        const fem::Vec6 eps_kin = fem::make_isotropic_strain(eps_lin_kin);
        wprob.cell_eps0[i] = fem::add6(eps_post, eps_kin);
      }
    }

    fem::WarpageSolver warpage_solver;
    if (!mode_b) {
      report.warpage_result =
          warpage_solver.solve_linear(mesh_, wprob, config_.warpage.linear_opts);
    } else {
      fem::NonlinearSolverOptions nl_opts = config_.warpage.nonlinear_opts;
      // Guard against degenerate 0/0 residual normalization in WarpageSolver::solve_nonlinear
      // when pure thermal/residual-stress springback has zero external nodal/traction forces.
      if (wprob.nodal_forces.empty() && wprob.patch_tractions.empty() &&
          nl_opts.imperfection_force == 0.0) {
        nl_opts.imperfection_force = 1e-3;
      }
      report.warpage_result = warpage_solver.solve_nonlinear(mesh_, wprob, nl_opts);
      if (!report.warpage_result.converged) {
        // Fallback for free-floating residual-stress Hex8 meshes: pure B-bar + direct LDL^T.
        nl_opts.base.elem_opts.hex_incompatible_modes = false;
        nl_opts.base.linear_solver = fem::LinearSolverType::DirectLDLT;
        nl_opts.num_load_steps = std::max(nl_opts.num_load_steps, 8);
        nl_opts.rel_force_tol = std::max(nl_opts.rel_force_tol, 1e-5);
        report.warpage_result = warpage_solver.solve_nonlinear(mesh_, wprob, nl_opts);
      }
    }
    report.warpage_converged = report.warpage_result.converged;

    // Compute X / Y / Z / Total max & RMS warpage across all mesh nodes.
    const size_t nn = static_cast<size_t>(mesh_.num_nodes());
    if (report.warpage_result.ux.size() == nn) {
      Real sx2 = 0.0, sy2 = 0.0, sz2 = 0.0, st2 = 0.0;
      for (size_t i = 0; i < nn; ++i) {
        const Real ax = std::abs(report.warpage_result.ux[i]);
        const Real ay = std::abs(report.warpage_result.uy[i]);
        const Real az = std::abs(report.warpage_result.uz[i]);
        const Real am = std::sqrt(ax * ax + ay * ay + az * az);
        report.max_warpage_x_m = std::max(report.max_warpage_x_m, ax);
        report.max_warpage_y_m = std::max(report.max_warpage_y_m, ay);
        report.max_warpage_z_m = std::max(report.max_warpage_z_m, az);
        report.max_warpage_total_m = std::max(report.max_warpage_total_m, am);
        sx2 += ax * ax;
        sy2 += ay * ay;
        sz2 += az * az;
        st2 += am * am;
      }
      const Real inv_nn = 1.0 / std::max<Real>(static_cast<Real>(nn), 1.0);
      report.rms_warpage_x_m = std::sqrt(sx2 * inv_nn);
      report.rms_warpage_y_m = std::sqrt(sy2 * inv_nn);
      report.rms_warpage_z_m = std::sqrt(sz2 * inv_nn);
      report.rms_warpage_total_m = std::sqrt(st2 * inv_nn);
      report.max_von_mises_Pa = report.warpage_result.max_von_mises;
    }

    compute_cell_warpage_fields(
        mesh_, report.warpage_result,
        report.cell_warp_x, report.cell_warp_y, report.cell_warp_z, report.cell_warp_mag);

    // Optional linearized eigenvalue buckling analysis (K_M phi = -lambda K_G phi).
    if (config_.warpage.compute_buckling) {
      report.buckling_result =
          warpage_solver.solve_buckling(mesh_, wprob, config_.warpage.buckling_opts);
      report.buckling_converged = report.buckling_result.converged;
      for (Real lam : report.buckling_result.load_factors) {
        if (lam > 0.0) {
          report.buckling_safety_factor = lam;
          break;
        }
      }
    }
  }

  report.converged = report.runner_converged && report.cooling_converged &&
                     report.fill_pack_converged && report.warpage_converged;

  // Suppress unused variable warning for cavity_Lz (retained for future 3D aspect diagnostics).
  (void)cavity_Lz;
  (void)sensor_cell;

  // ==========================================================================
  // STAGE 5: Optional Automated Output Exports (JSON, VTU, XDMF, CSV)
  // ==========================================================================
  if (!config_.output.json_summary_path.empty()) {
    report.export_json(config_.output.json_summary_path);
  }
  if (!config_.output.vtu_path.empty()) {
    report.export_vtu(config_.output.vtu_path, mesh_);
  }
  if (!config_.output.xdmf_prefix.empty()) {
    report.export_xdmf(config_.output.xdmf_prefix, mesh_);
  }
  if (!config_.output.telemetry_csv_path.empty()) {
    report.export_telemetry_csv(config_.output.telemetry_csv_path);
  }

  return report;
}

}  // namespace openmold::pipeline
