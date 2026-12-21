#pragma once

#include <openmold/common/types.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace openmold::mesh {

// VTK-compatible 3D cell type identifiers.
enum class CellType : uint8_t {
  Tet = 10,
  Hex = 12,
  Prism = 13,
  Pyramid = 14,
};

struct BeamSegment {
  Index node0{0};
  Index node1{0};
  Real radius{0.002};
  int32_t region_id{0};  // 0 = runner, 1 = cooling channel
};

struct BoundaryPatch {
  std::string name;
  int32_t id{0};
  std::vector<Index> faces;
};

/**
 * Hybrid 3D unstructured volumetric mesh (Hex, Prism/Wedge, Tet, Pyramid) + 1D beams.
 * Stores topology and FVM/FEM geometric metrics in Kokkos Structure-of-Arrays (SoA) Views
 * with zero-atomic cell-to-face gather adjacency for GPU portability.
 */
class HybridMesh {
 public:
  HybridMesh() = default;

  // --- Host-side mesh construction API ---
  void set_nodes(std::vector<Real> x, std::vector<Real> y, std::vector<Real> z);
  void add_cell(CellType type, const std::vector<Index>& nodes);
  void add_beam(Index n0, Index n1, Real radius, int32_t region_id = 0);

  // Assign boundary patch IDs by predicate on face centroid & outward normal.
  int32_t register_patch(const std::string& name);

  // Build unique faces, cell-face adjacency, exact FVM geometric metrics, and sync to device.
  // Optional callback maps (face_centroid, outward_unit_normal) -> patch_id for boundary faces.
  using PatchClassifier = int32_t (*)(const Vec3& centroid, const Vec3& normal, void* user_data);
  void finalize(PatchClassifier classifier = nullptr, void* user_data = nullptr);

  // --- Counts ---
  Index num_nodes() const { return num_nodes_; }
  Index num_cells() const { return num_cells_; }
  Index num_faces() const { return num_faces_; }
  Index num_interior_faces() const { return num_interior_faces_; }
  Index num_boundary_faces() const { return num_faces_ - num_interior_faces_; }
  Index num_beams() const { return static_cast<Index>(beams_.size()); }
  Index num_patches() const { return static_cast<Index>(patches_.size()); }

  const std::vector<BoundaryPatch>& patches() const { return patches_; }
  const std::vector<BeamSegment>& beams() const { return beams_; }
  int32_t patch_id(const std::string& name) const;

  // --- Host mirror accessors (for I/O, Python bindings, validation) ---
  const std::vector<Real>& host_node_x() const { return h_node_x_; }
  const std::vector<Real>& host_node_y() const { return h_node_y_; }
  const std::vector<Real>& host_node_z() const { return h_node_z_; }
  const std::vector<uint8_t>& host_cell_types() const { return h_cell_types_; }
  const std::vector<Offset>& host_cell_node_offsets() const { return h_cell_node_offsets_; }
  const std::vector<Index>& host_cell_nodes() const { return h_cell_nodes_; }
  const std::vector<Real>& host_cell_volumes() const { return h_cell_vol_; }
  const std::vector<Real>& host_cell_cx() const { return h_cell_cx_; }
  const std::vector<Real>& host_cell_cy() const { return h_cell_cy_; }
  const std::vector<Real>& host_cell_cz() const { return h_cell_cz_; }
  const std::vector<Index>& host_face_owner() const { return h_face_owner_; }
  const std::vector<Index>& host_face_neighbor() const { return h_face_neighbor_; }
  const std::vector<int32_t>& host_face_patch() const { return h_face_patch_; }

  // --- Kokkos Device SoA Views ---
  View1D<Real> node_x, node_y, node_z;

  View1D<uint8_t> cell_type;
  View1D<Offset> cell_node_offsets;
  View1D<Index> cell_nodes;
  View1D<Real> cell_vol, cell_cx, cell_cy, cell_cz;

  // Cell-gather face adjacency: for cell c, faces are cell_faces[off[c] .. off[c+1])
  // with sign +1 if c is owner, -1 if c is neighbor.
  View1D<Offset> cell_face_offsets;
  View1D<Index> cell_faces;
  View1D<int8_t> cell_face_signs;

  // Face connectivity & FVM metrics (ordered: interior [0, num_interior_faces), boundary [num_interior_faces, num_faces))
  View1D<Index> face_owner;
  View1D<Index> face_neighbor;  // -1 on boundary faces
  View1D<int32_t> face_patch;   // -1 on interior faces
  View1D<Real> face_cx, face_cy, face_cz;
  View1D<Real> face_sx, face_sy, face_sz, face_area;
  // Over-relaxed non-orthogonal decomposition: S_f = Delta_f + k_f
  View1D<Real> face_delta_x, face_delta_y, face_delta_z, face_delta_mag;
  View1D<Real> face_kx, face_ky, face_kz;
  View1D<Real> face_dist;    // |x_N - x_P| (or |x_f - x_P| on boundary)
  View1D<Real> face_weight;  // interpolation weight g_f for owner cell

  // Geometric quality diagnostics
  Real total_volume() const;
  Real max_divergence_closure_error() const;
  Real min_cell_volume() const;

 private:
  Index num_nodes_{0};
  Index num_cells_{0};
  Index num_faces_{0};
  Index num_interior_faces_{0};

  std::vector<Real> h_node_x_, h_node_y_, h_node_z_;
  std::vector<uint8_t> h_cell_types_;
  std::vector<Offset> h_cell_node_offsets_{0};
  std::vector<Index> h_cell_nodes_;
  std::vector<BeamSegment> beams_;
  std::vector<BoundaryPatch> patches_;

  std::vector<Real> h_cell_vol_, h_cell_cx_, h_cell_cy_, h_cell_cz_;
  std::vector<Index> h_face_owner_, h_face_neighbor_;
  std::vector<int32_t> h_face_patch_;
  std::vector<Real> h_face_cx_, h_face_cy_, h_face_cz_;
  std::vector<Real> h_face_sx_, h_face_sy_, h_face_sz_, h_face_area_;
  std::vector<Real> h_face_dx_, h_face_dy_, h_face_dz_, h_face_dmag_;
  std::vector<Real> h_face_kx_, h_face_ky_, h_face_kz_;
  std::vector<Real> h_face_dist_, h_face_weight_;
  std::vector<Offset> h_cell_face_offsets_;
  std::vector<Index> h_cell_faces_;
  std::vector<int8_t> h_cell_face_signs_;

  void sync_to_device();
};

}  // namespace openmold::mesh
