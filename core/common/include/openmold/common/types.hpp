#pragma once

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>

namespace openmold {

using Index = int32_t;
using Offset = int64_t;
using Real = double;
using Real32 = float;

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostExecSpace = Kokkos::DefaultHostExecutionSpace;
using HostMemSpace = Kokkos::HostSpace;

template <typename T>
using View1D = Kokkos::View<T*, MemSpace>;

template <typename T>
using View2D = Kokkos::View<T**, MemSpace>;

template <typename T>
using HostView1D = typename View1D<T>::HostMirror;

template <typename T>
using HostView2D = typename View2D<T>::HostMirror;

struct Vec3 {
  Real x{0.0}, y{0.0}, z{0.0};

  KOKKOS_INLINE_FUNCTION constexpr Vec3() = default;
  KOKKOS_INLINE_FUNCTION constexpr Vec3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}

  KOKKOS_INLINE_FUNCTION Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  KOKKOS_INLINE_FUNCTION Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  KOKKOS_INLINE_FUNCTION Vec3 operator-() const { return {-x, -y, -z}; }
  KOKKOS_INLINE_FUNCTION Vec3 operator*(Real s) const { return {x * s, y * s, z * s}; }
  KOKKOS_INLINE_FUNCTION Vec3 operator/(Real s) const { return {x / s, y / s, z / s}; }
  KOKKOS_INLINE_FUNCTION Vec3& operator+=(const Vec3& o) {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION Vec3& operator-=(const Vec3& o) {
    x -= o.x;
    y -= o.y;
    z -= o.z;
    return *this;
  }
};

KOKKOS_INLINE_FUNCTION Vec3 operator*(Real s, const Vec3& v) { return {s * v.x, s * v.y, s * v.z}; }

KOKKOS_INLINE_FUNCTION Real dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

KOKKOS_INLINE_FUNCTION Vec3 cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

KOKKOS_INLINE_FUNCTION Real norm2(const Vec3& a) { return dot(a, a); }

KOKKOS_INLINE_FUNCTION Real norm(const Vec3& a) { return Kokkos::sqrt(norm2(a)); }

}  // namespace openmold
