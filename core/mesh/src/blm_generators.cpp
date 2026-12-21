#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace openmold::mesh {

namespace {

struct BoxPatchCtx {
  Real lx, ly, lz;
  int32_t x_min, x_max, y_min, y_max, z_min, z_max;
};

int32_t classify_box_patch(const Vec3& c, const Vec3& /*n*/, void* ptr) {
  const auto* ctx = static_cast<const BoxPatchCtx*>(ptr);
  const Real eps_x = 1e-7 * ctx->lx;
  const Real eps_y = 1e-7 * ctx->ly;
  const Real eps_z = 1e-7 * ctx->lz;
  if (c.z <= eps_z) return ctx->z_min;
  if (c.z >= ctx->lz - eps_z) return ctx->z_max;
  if (c.x <= eps_x) return ctx->x_min;
  if (c.x >= ctx->lx - eps_x) return ctx->x_max;
  if (c.y <= eps_y) return ctx->y_min;
  if (c.y >= ctx->ly - eps_y) return ctx->y_max;
  return -1;
}

BoxPatchCtx register_box_patches(HybridMesh& m, Real lx, Real ly, Real lz) {
  BoxPatchCtx ctx{};
  ctx.lx = lx;
  ctx.ly = ly;
  ctx.lz = lz;
  ctx.x_min = m.register_patch("x_min");
  ctx.x_max = m.register_patch("x_max");
  ctx.y_min = m.register_patch("y_min");
  ctx.y_max = m.register_patch("y_max");
  ctx.z_min = m.register_patch("z_min");
  ctx.z_max = m.register_patch("z_max");
  return ctx;
}

// Compute symmetric graded z-coordinates through thin-wall thickness:
// [blm_layers near z=0] + [uniform core_layers] + [blm_layers near z=thickness].
std::vector<Real> build_blm_z_coords(
    Index blm_layers_per_wall, Index core_layers, Real thickness, Real growth_ratio) {
  if (blm_layers_per_wall < 0 || core_layers < 1 || thickness <= 0.0 || growth_ratio < 1.0) {
    throw std::invalid_argument("Invalid BLM z-grading parameters");
  }
  const Index nz = 2 * blm_layers_per_wall + core_layers;
  std::vector<Real> dz(nz, 0.0);

  // Compute raw unnormalized layer thicknesses with geometric growth from walls to core.
  Real r = growth_ratio;
  Real core_h = (blm_layers_per_wall > 0) ? std::pow(r, static_cast<Real>(blm_layers_per_wall)) : 1.0;
  Real sum = 0.0;
  for (Index k = 0; k < blm_layers_per_wall; ++k) {
    const Real h = std::pow(r, static_cast<Real>(k));
    dz[k] = h;
    dz[nz - 1 - k] = h;
    sum += 2.0 * h;
  }
  for (Index k = 0; k < core_layers; ++k) {
    dz[blm_layers_per_wall + k] = core_h;
    sum += core_h;
  }

  std::vector<Real> z(nz + 1, 0.0);
  for (Index k = 0; k < nz; ++k) {
    z[k + 1] = z[k] + (dz[k] / sum) * thickness;
  }
  z.back() = thickness;
  return z;
}

// Signed 6x volume of tet (a, b, c, d) for orientation checking.
Real signed_tet_vol6(
    const std::vector<Real>& x,
    const std::vector<Real>& y,
    const std::vector<Real>& z,
    Index a,
    Index b,
    Index c,
    Index d) {
  const Vec3 pa{x[a], y[a], z[a]};
  const Vec3 pb{x[b], y[b], z[b]};
  const Vec3 pc{x[c], y[c], z[c]};
  const Vec3 pd{x[d], y[d], z[d]};
  return dot(cross(pb - pa, pc - pa), pd - pa);
}

void add_oriented_tet(
    HybridMesh& mesh,
    const std::vector<Real>& x,
    const std::vector<Real>& y,
    const std::vector<Real>& z,
    Index a,
    Index b,
    Index c,
    Index d) {
  if (signed_tet_vol6(x, y, z, a, b, c, d) < 0.0) {
    std::swap(b, c);
  }
  mesh.add_cell(CellType::Tet, {a, b, c, d});
}

}  // namespace

HybridMesh make_box_hex_mesh(Index nx, Index ny, Index nz, Real lx, Real ly, Real lz) {
  HybridMesh m;
  const Index px = nx + 1;
  const Index py = ny + 1;
  const Index pz = nz + 1;
  const size_t n_nodes = static_cast<size_t>(px) * py * pz;

  std::vector<Real> x(n_nodes), y(n_nodes), z(n_nodes);
  auto nid = [&](Index i, Index j, Index k) -> Index { return (k * py + j) * px + i; };

  for (Index k = 0; k < pz; ++k) {
    const Real zk = (static_cast<Real>(k) / nz) * lz;
    for (Index j = 0; j < py; ++j) {
      const Real yj = (static_cast<Real>(j) / ny) * ly;
      for (Index i = 0; i < px; ++i) {
        const Index id = nid(i, j, k);
        x[id] = (static_cast<Real>(i) / nx) * lx;
        y[id] = yj;
        z[id] = zk;
      }
    }
  }
  m.set_nodes(std::move(x), std::move(y), std::move(z));

  for (Index k = 0; k < nz; ++k) {
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        m.add_cell(
            CellType::Hex,
            {
                nid(i, j, k),
                nid(i + 1, j, k),
                nid(i + 1, j + 1, k),
                nid(i, j + 1, k),
                nid(i, j, k + 1),
                nid(i + 1, j, k + 1),
                nid(i + 1, j + 1, k + 1),
                nid(i, j + 1, k + 1),
            });
      }
    }
  }

  auto ctx = register_box_patches(m, lx, ly, lz);
  m.finalize(classify_box_patch, &ctx);
  return m;
}

HybridMesh make_box_tet_mesh(Index nx, Index ny, Index nz, Real lx, Real ly, Real lz) {
  HybridMesh m;
  const Index px = nx + 1;
  const Index py = ny + 1;
  const Index pz = nz + 1;
  const size_t n_nodes = static_cast<size_t>(px) * py * pz;

  std::vector<Real> x(n_nodes), y(n_nodes), z(n_nodes);
  auto nid = [&](Index i, Index j, Index k) -> Index { return (k * py + j) * px + i; };

  for (Index k = 0; k < pz; ++k) {
    const Real zk = (static_cast<Real>(k) / nz) * lz;
    for (Index j = 0; j < py; ++j) {
      const Real yj = (static_cast<Real>(j) / ny) * ly;
      for (Index i = 0; i < px; ++i) {
        const Index id = nid(i, j, k);
        x[id] = (static_cast<Real>(i) / nx) * lx;
        y[id] = yj;
        z[id] = zk;
      }
    }
  }

  // Conformal 6-tet Kuhn triangulation along space diagonal (v0 -> v6) of every hex.
  for (Index k = 0; k < nz; ++k) {
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        const Index v0 = nid(i, j, k);
        const Index v1 = nid(i + 1, j, k);
        const Index v2 = nid(i + 1, j + 1, k);
        const Index v3 = nid(i, j + 1, k);
        const Index v4 = nid(i, j, k + 1);
        const Index v5 = nid(i + 1, j, k + 1);
        const Index v6 = nid(i + 1, j + 1, k + 1);
        const Index v7 = nid(i, j + 1, k + 1);

        add_oriented_tet(m, x, y, z, v0, v1, v2, v6);
        add_oriented_tet(m, x, y, z, v0, v2, v3, v6);
        add_oriented_tet(m, x, y, z, v0, v3, v7, v6);
        add_oriented_tet(m, x, y, z, v0, v7, v4, v6);
        add_oriented_tet(m, x, y, z, v0, v4, v5, v6);
        add_oriented_tet(m, x, y, z, v0, v5, v1, v6);
      }
    }
  }
  m.set_nodes(std::move(x), std::move(y), std::move(z));

  auto ctx = register_box_patches(m, lx, ly, lz);
  m.finalize(classify_box_patch, &ctx);
  return m;
}

HybridMesh make_thin_wall_blm_prism_mesh(
    Index nx,
    Index ny,
    Index blm_layers_per_wall,
    Index core_layers,
    Real lx,
    Real ly,
    Real thickness,
    Real growth_ratio) {
  auto z_coords = build_blm_z_coords(blm_layers_per_wall, core_layers, thickness, growth_ratio);
  const Index nz = static_cast<Index>(z_coords.size()) - 1;
  const Index px = nx + 1;
  const Index py = ny + 1;
  const Index pz = nz + 1;
  const size_t n_nodes = static_cast<size_t>(px) * py * pz;

  std::vector<Real> x(n_nodes), y(n_nodes), z(n_nodes);
  auto nid = [&](Index i, Index j, Index k) -> Index { return (k * py + j) * px + i; };

  for (Index k = 0; k < pz; ++k) {
    for (Index j = 0; j < py; ++j) {
      const Real yj = (static_cast<Real>(j) / ny) * ly;
      for (Index i = 0; i < px; ++i) {
        const Index id = nid(i, j, k);
        x[id] = (static_cast<Real>(i) / nx) * lx;
        y[id] = yj;
        z[id] = z_coords[k];
      }
    }
  }

  HybridMesh m;
  m.set_nodes(std::move(x), std::move(y), std::move(z));

  for (Index k = 0; k < nz; ++k) {
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        // Split each XY quad into two triangles along (i,j)-(i+1,j+1) -> two prisms.
        const Index a0 = nid(i, j, k);
        const Index b0 = nid(i + 1, j, k);
        const Index c0 = nid(i + 1, j + 1, k);
        const Index d0 = nid(i, j + 1, k);
        const Index a1 = nid(i, j, k + 1);
        const Index b1 = nid(i + 1, j, k + 1);
        const Index c1 = nid(i + 1, j + 1, k + 1);
        const Index d1 = nid(i, j + 1, k + 1);

        m.add_cell(CellType::Prism, {a0, b0, c0, a1, b1, c1});
        m.add_cell(CellType::Prism, {a0, c0, d0, a1, c1, d1});
      }
    }
  }

  auto ctx = register_box_patches(m, lx, ly, thickness);
  m.finalize(classify_box_patch, &ctx);
  return m;
}

HybridMesh make_hybrid_blm_prism_tet_mesh(
    Index nx,
    Index ny,
    Index blm_layers_per_wall,
    Index core_layers,
    Real lx,
    Real ly,
    Real thickness,
    Real growth_ratio) {
  auto z_coords = build_blm_z_coords(blm_layers_per_wall, core_layers, thickness, growth_ratio);
  const Index nz = static_cast<Index>(z_coords.size()) - 1;
  const Index px = nx + 1;
  const Index py = ny + 1;
  const Index pz = nz + 1;
  const size_t n_nodes = static_cast<size_t>(px) * py * pz;

  std::vector<Real> x(n_nodes), y(n_nodes), z(n_nodes);
  auto nid = [&](Index i, Index j, Index k) -> Index { return (k * py + j) * px + i; };
  auto nid2d = [&](Index i, Index j) -> Index { return j * px + i; };

  for (Index k = 0; k < pz; ++k) {
    for (Index j = 0; j < py; ++j) {
      const Real yj = (static_cast<Real>(j) / ny) * ly;
      for (Index i = 0; i < px; ++i) {
        const Index id = nid(i, j, k);
        x[id] = (static_cast<Real>(i) / nx) * lx;
        y[id] = yj;
        z[id] = z_coords[k];
      }
    }
  }

  HybridMesh m;
  auto split_prism_to_3_tets = [&](std::array<Index, 3> v2d, Index k) {
    // Global 2D vertex-ID ordering (Dompierre et al.) guarantees conformal lateral diagonals.
    std::sort(v2d.begin(), v2d.end());
    const Index stride = px * py;
    const Index i0 = k * stride + v2d[0];
    const Index j0 = k * stride + v2d[1];
    const Index k0 = k * stride + v2d[2];
    const Index i1 = (k + 1) * stride + v2d[0];
    const Index j1 = (k + 1) * stride + v2d[1];
    const Index k1 = (k + 1) * stride + v2d[2];

    add_oriented_tet(m, x, y, z, i0, j0, k0, k1);
    add_oriented_tet(m, x, y, z, i0, j0, k1, j1);
    add_oriented_tet(m, x, y, z, i0, j1, k1, i1);
  };

  for (Index k = 0; k < nz; ++k) {
    const bool is_blm_layer = (k < blm_layers_per_wall) || (k >= nz - blm_layers_per_wall);
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        if (is_blm_layer) {
          const Index a0 = nid(i, j, k);
          const Index b0 = nid(i + 1, j, k);
          const Index c0 = nid(i + 1, j + 1, k);
          const Index d0 = nid(i, j + 1, k);
          const Index a1 = nid(i, j, k + 1);
          const Index b1 = nid(i + 1, j, k + 1);
          const Index c1 = nid(i + 1, j + 1, k + 1);
          const Index d1 = nid(i, j + 1, k + 1);
          m.add_cell(CellType::Prism, {a0, b0, c0, a1, b1, c1});
          m.add_cell(CellType::Prism, {a0, c0, d0, a1, c1, d1});
        } else {
          split_prism_to_3_tets({nid2d(i, j), nid2d(i + 1, j), nid2d(i + 1, j + 1)}, k);
          split_prism_to_3_tets({nid2d(i, j), nid2d(i + 1, j + 1), nid2d(i, j + 1)}, k);
        }
      }
    }
  }

  m.set_nodes(std::move(x), std::move(y), std::move(z));
  auto ctx = register_box_patches(m, lx, ly, thickness);
  m.finalize(classify_box_patch, &ctx);
  return m;
}

}  // namespace openmold::mesh
