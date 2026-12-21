#include <Kokkos_Core.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <openmold/io/vtk_xdmf_writer.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesh/mesh.hpp>

#include <cstdlib>
#include <cstring>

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
  std::memcpy(data, v.data(), v.size() * sizeof(double));
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  size_t shape[1] = {v.size()};
  return nb::ndarray<nb::numpy, double, nb::ndim<1>>(data, 1, shape, owner);
}

}  // namespace

NB_MODULE(_openmold_core, m) {
  ensure_kokkos_initialized();

  m.doc() = "OpenMold Phase 0 Kokkos C++20 core (HybridMesh, AnisotropicAMG, Krylov, VTU/XDMF)";

  m.def("kokkos_backend", []() -> std::string { return ExecSpace::name(); });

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

  nb::class_<linalg::AMGOptions>(m, "AMGOptions")
      .def(nb::init<>())
      .def_rw("strength_threshold", &linalg::AMGOptions::strength_threshold)
      .def_rw("double_pairwise", &linalg::AMGOptions::double_pairwise)
      .def_rw("smooth_prolongation", &linalg::AMGOptions::smooth_prolongation)
      .def_rw("smoother_degree", &linalg::AMGOptions::smoother_degree)
      .def_rw("max_levels", &linalg::AMGOptions::max_levels)
      .def_rw("max_coarse_size", &linalg::AMGOptions::max_coarse_size);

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
}
