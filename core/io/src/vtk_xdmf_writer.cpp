#include <openmold/io/vtk_xdmf_writer.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace openmold::io {

void write_vtu(
    const std::string& filepath,
    const mesh::HybridMesh& mesh,
    const std::vector<CellField>& cell_fields) {
  std::ofstream out(filepath);
  if (!out) {
    throw std::runtime_error("Failed to open VTU output file: " + filepath);
  }

  const Index n_pts = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& types = mesh.host_cell_types();
  const auto& offsets = mesh.host_cell_node_offsets();
  const auto& conn = mesh.host_cell_nodes();

  out << std::setprecision(10);
  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out << "  <UnstructuredGrid>\n";
  out << "    <Piece NumberOfPoints=\"" << n_pts << "\" NumberOfCells=\"" << n_cells << "\">\n";

  // Points
  out << "      <Points>\n";
  out << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
  for (Index i = 0; i < n_pts; ++i) {
    out << "          " << nx[i] << " " << ny[i] << " " << nz[i] << "\n";
  }
  out << "        </DataArray>\n";
  out << "      </Points>\n";

  // Cells
  out << "      <Cells>\n";
  out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
  for (Index c = 0; c < n_cells; ++c) {
    out << "         ";
    for (Offset k = offsets[c]; k < offsets[c + 1]; ++k) {
      out << " " << conn[k];
    }
    out << "\n";
  }
  out << "        </DataArray>\n";

  out << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n          ";
  for (Index c = 0; c < n_cells; ++c) {
    out << offsets[c + 1] << (c + 1 < n_cells ? " " : "");
  }
  out << "\n        </DataArray>\n";

  out << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ";
  for (Index c = 0; c < n_cells; ++c) {
    out << static_cast<int>(types[c]) << (c + 1 < n_cells ? " " : "");
  }
  out << "\n        </DataArray>\n";
  out << "      </Cells>\n";

  // CellData
  if (!cell_fields.empty()) {
    out << "      <CellData>\n";
    for (const auto& f : cell_fields) {
      if (static_cast<Index>(f.values.size()) != n_cells) {
        throw std::invalid_argument("CellField size mismatch for field: " + f.name);
      }
      out << "        <DataArray type=\"Float64\" Name=\"" << f.name << "\" format=\"ascii\">\n";
      for (Index c = 0; c < n_cells; ++c) {
        out << "          " << f.values[c] << "\n";
      }
      out << "        </DataArray>\n";
    }
    out << "      </CellData>\n";
  }

  out << "    </Piece>\n";
  out << "  </UnstructuredGrid>\n";
  out << "</VTKFile>\n";
}

namespace {

int32_t vtk_to_xdmf_cell_type(uint8_t vtk_type) {
  switch (static_cast<mesh::CellType>(vtk_type)) {
    case mesh::CellType::Tet:
      return 6;  // XDMF Tetrahedron
    case mesh::CellType::Pyramid:
      return 7;  // XDMF Pyramid
    case mesh::CellType::Prism:
      return 8;  // XDMF Wedge
    case mesh::CellType::Hex:
      return 9;  // XDMF Hexahedron
  }
  return 0;
}

}  // namespace

void write_xdmf_binary(
    const std::string& prefix_path,
    const mesh::HybridMesh& mesh,
    const std::vector<CellField>& cell_fields) {
  const std::string bin_path = prefix_path + ".bin";
  const std::string xdmf_path = prefix_path + ".xdmf";
  const std::string bin_basename = std::filesystem::path(bin_path).filename().string();

  std::ofstream bin(bin_path, std::ios::binary);
  if (!bin) throw std::runtime_error("Failed to open binary file: " + bin_path);

  const Index n_pts = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& types = mesh.host_cell_types();
  const auto& offsets = mesh.host_cell_node_offsets();
  const auto& conn = mesh.host_cell_nodes();

  // Write interleaved XYZ coordinates (FP64)
  std::vector<double> coords(static_cast<size_t>(n_pts) * 3);
  for (Index i = 0; i < n_pts; ++i) {
    coords[3 * i + 0] = nx[i];
    coords[3 * i + 1] = ny[i];
    coords[3 * i + 2] = nz[i];
  }
  const size_t coords_offset = 0;
  bin.write(reinterpret_cast<const char*>(coords.data()), coords.size() * sizeof(double));

  // Write Mixed XDMF topology array: [xdmf_type, n0, n1, ...]
  std::vector<int32_t> mixed_topo;
  mixed_topo.reserve(conn.size() + n_cells);
  for (Index c = 0; c < n_cells; ++c) {
    mixed_topo.push_back(vtk_to_xdmf_cell_type(types[c]));
    for (Offset k = offsets[c]; k < offsets[c + 1]; ++k) {
      mixed_topo.push_back(conn[k]);
    }
  }
  const size_t topo_offset = static_cast<size_t>(bin.tellp());
  bin.write(reinterpret_cast<const char*>(mixed_topo.data()), mixed_topo.size() * sizeof(int32_t));

  // Write cell fields
  std::vector<size_t> field_offsets;
  for (const auto& f : cell_fields) {
    if (static_cast<Index>(f.values.size()) != n_cells) {
      throw std::invalid_argument("CellField size mismatch for field: " + f.name);
    }
    field_offsets.push_back(static_cast<size_t>(bin.tellp()));
    bin.write(reinterpret_cast<const char*>(f.values.data()), f.values.size() * sizeof(double));
  }
  bin.close();

  std::ofstream xdmf(xdmf_path);
  if (!xdmf) throw std::runtime_error("Failed to open XDMF file: " + xdmf_path);

  xdmf << "<?xml version=\"1.0\" ?>\n";
  xdmf << "<Xdmf Version=\"3.0\">\n";
  xdmf << "  <Domain>\n";
  xdmf << "    <Grid Name=\"OpenMoldMesh\" GridType=\"Uniform\">\n";
  xdmf << "      <Topology TopologyType=\"Mixed\" NumberOfElements=\"" << n_cells << "\">\n";
  xdmf << "        <DataItem Dimensions=\"" << mixed_topo.size()
       << "\" NumberType=\"Int\" Precision=\"4\" Format=\"Binary\" Seek=\"" << topo_offset
       << "\">" << bin_basename << "</DataItem>\n";
  xdmf << "      </Topology>\n";
  xdmf << "      <Geometry GeometryType=\"XYZ\">\n";
  xdmf << "        <DataItem Dimensions=\"" << n_pts
       << " 3\" NumberType=\"Float\" Precision=\"8\" Format=\"Binary\" Seek=\"" << coords_offset
       << "\">" << bin_basename << "</DataItem>\n";
  xdmf << "      </Geometry>\n";

  for (size_t idx = 0; idx < cell_fields.size(); ++idx) {
    xdmf << "      <Attribute Name=\"" << cell_fields[idx].name
         << "\" AttributeType=\"Scalar\" Center=\"Cell\">\n";
    xdmf << "        <DataItem Dimensions=\"" << n_cells
         << "\" NumberType=\"Float\" Precision=\"8\" Format=\"Binary\" Seek=\""
         << field_offsets[idx] << "\">" << bin_basename << "</DataItem>\n";
    xdmf << "      </Attribute>\n";
  }

  xdmf << "    </Grid>\n";
  xdmf << "  </Domain>\n";
  xdmf << "</Xdmf>\n";
}

}  // namespace openmold::io
