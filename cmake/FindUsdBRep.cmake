# SPDX-License-Identifier: Apache-2.0
#
# FindUsdBRep.cmake
# -----------------
# Locate NVIDIA-Omniverse usd-brep (SMLib + SM_API + optional SM_API_USD / OpenUSD bridge).
# Upstream repository: https://github.com/NVIDIA-Omniverse/usd-brep (Apache-2.0)
#
# Usage:
#   list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
#   find_package(UsdBRep [REQUIRED] [COMPONENTS USD])
#   target_link_libraries(openmold_cad PUBLIC UsdBRep::UsdBRep)
#
# Hints:
#   -DUSD_BREP_ROOT=/path/to/usd-brep   (either an installed prefix or a built upstream repo checkout)
#   ENV{USD_BREP_ROOT}
#
# Imported Targets:
#   UsdBRep::SMLib       - Core NURBS / B-Rep solid modeling kernel (libSMLib)
#   UsdBRep::SM_API      - High-level C++ solid modeling API (libSM_API, depends on SMLib)
#   UsdBRep::SM_API_USD  - Optional USD PrelimBrep stage I/O bridge (libSM_API_USD, BREP_SM_USD, BREP_USD_DATA)
#   UsdBRep::UsdBRep     - Aggregate INTERFACE target for OpenMold; defines OPENMOLD_HAS_USD_BREP=1
#                          (and OPENMOLD_HAS_USD_BREP_USD_IO=1 when SM_API_USD is available)
#
# Result Variables:
#   UsdBRep_FOUND
#   UsdBRep_HAS_USD_IO
#   UsdBRep_INCLUDE_DIRS
#   UsdBRep_LIBRARIES

include(FindPackageHandleStandardArgs)

set(_usd_brep_hints)
if(DEFINED USD_BREP_ROOT AND NOT "${USD_BREP_ROOT}" STREQUAL "")
  list(APPEND _usd_brep_hints "${USD_BREP_ROOT}")
endif()
if(DEFINED ENV{USD_BREP_ROOT} AND NOT "$ENV{USD_BREP_ROOT}" STREQUAL "")
  list(APPEND _usd_brep_hints "$ENV{USD_BREP_ROOT}")
endif()

# Support both upstream Premake build layouts (_build/linux-x86_64/release, etc.) and standard install prefixes.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_usd_brep_arch "aarch64")
else()
  set(_usd_brep_arch "x86_64")
endif()

if(WIN32)
  set(_usd_brep_plat "windows-${_usd_brep_arch}")
elseif(APPLE)
  set(_usd_brep_plat "macos-universal")
else()
  set(_usd_brep_plat "linux-${_usd_brep_arch}")
endif()

set(_usd_brep_lib_suffixes
  "_build/${_usd_brep_plat}/release"
  "_build/${_usd_brep_plat}/debug"
  "_build/${_usd_brep_plat}/release/lib"
  "_build/${_usd_brep_plat}/release/extraLibs"
  "lib"
  "lib64"
  "bin"
)

# 1. Core SMLib headers and library (zero OpenUSD dependency)
find_path(USD_BREP_SMLIB_INCLUDE_DIR
  NAMES SmBrep.h
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES
    source/SMLib/inc
    include/SMLib
    include/usd-brep/SMLib
    include
  PATHS
    /opt/usd-brep
    /usr/local
)

find_library(USD_BREP_SMLIB_LIBRARY
  NAMES SMLib libSMLib
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES ${_usd_brep_lib_suffixes}
  PATHS
    /opt/usd-brep
    /usr/local
)

# 2. High-level SM_API headers and library (SmApiBrep.h, SmApiPrimitives.h, SmApiQueries.h, etc.)
find_path(USD_BREP_SM_API_INCLUDE_DIR
  NAMES SmApiBrep.h
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES
    source/SM_API/inc
    include/SM_API
    include/usd-brep/SM_API
    include
  PATHS
    /opt/usd-brep
    /usr/local
)

find_library(USD_BREP_SM_API_LIBRARY
  NAMES SM_API libSM_API
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES ${_usd_brep_lib_suffixes}
  PATHS
    /opt/usd-brep
    /usr/local
)

# 3. Optional USD PrelimBrep I/O bridge (SM_API_USD + BREP_SM_USD + BREP_USD_DATA)
find_path(USD_BREP_SM_API_USD_INCLUDE_DIR
  NAMES SmApiUsd.h
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES
    source/SM_API_USD/inc
    include/SM_API_USD
    include/usd-brep/SM_API_USD
    include
  PATHS
    /opt/usd-brep
    /usr/local
)

find_library(USD_BREP_SM_API_USD_LIBRARY
  NAMES SM_API_USD libSM_API_USD
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES ${_usd_brep_lib_suffixes}
  PATHS
    /opt/usd-brep
    /usr/local
)

find_library(USD_BREP_BREP_SM_USD_LIBRARY
  NAMES BREP_SM_USD libBREP_SM_USD
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES ${_usd_brep_lib_suffixes}
  PATHS
    /opt/usd-brep
    /usr/local
)

find_library(USD_BREP_BREP_USD_DATA_LIBRARY
  NAMES BREP_USD_DATA libBREP_USD_DATA
  HINTS ${_usd_brep_hints}
  PATH_SUFFIXES ${_usd_brep_lib_suffixes}
  PATHS
    /opt/usd-brep
    /usr/local
)

# Component handling: core SMLib + SM_API are always required; USD component is optional unless requested.
if(USD_BREP_SM_API_USD_INCLUDE_DIR AND USD_BREP_SM_API_USD_LIBRARY)
  set(UsdBRep_USD_FOUND TRUE)
  set(UsdBRep_HAS_USD_IO TRUE)
else()
  set(UsdBRep_USD_FOUND FALSE)
  set(UsdBRep_HAS_USD_IO FALSE)
endif()

find_package_handle_standard_args(UsdBRep
  REQUIRED_VARS
    USD_BREP_SMLIB_INCLUDE_DIR
    USD_BREP_SMLIB_LIBRARY
    USD_BREP_SM_API_INCLUDE_DIR
    USD_BREP_SM_API_LIBRARY
  HANDLE_COMPONENTS
)

if(UsdBRep_FOUND)
  set(UsdBRep_INCLUDE_DIRS
    "${USD_BREP_SM_API_INCLUDE_DIR}"
    "${USD_BREP_SMLIB_INCLUDE_DIR}"
  )
  set(UsdBRep_LIBRARIES
    "${USD_BREP_SM_API_LIBRARY}"
    "${USD_BREP_SMLIB_LIBRARY}"
  )

  if(NOT TARGET UsdBRep::SMLib)
    add_library(UsdBRep::SMLib UNKNOWN IMPORTED)
    set(_smlib_inc_dirs "${USD_BREP_SMLIB_INCLUDE_DIR}")
    # Upstream NVIDIA-Omniverse/usd-brep builds as C++17 and currently has `~SmProbArray<TYPE>()`
    # in SmHealProbArray.h (rejected under C++20 DR2237 by GCC 13+ / Clang 17+). Generate a
    # build-local C++20-compatible header overlay automatically if needed (never mutating upstream).
    if(EXISTS "${USD_BREP_SMLIB_INCLUDE_DIR}/SmHealProbArray.h")
      file(READ "${USD_BREP_SMLIB_INCLUDE_DIR}/SmHealProbArray.h" _sm_prob_hdr)
      if(_sm_prob_hdr MATCHES "~SmProbArray<TYPE>\\(\\)")
        set(_sm_cxx20_shim_dir "${CMAKE_BINARY_DIR}/generated/usd_brep_cxx20_shim")
        file(MAKE_DIRECTORY "${_sm_cxx20_shim_dir}")
        string(REPLACE "~SmProbArray<TYPE>()" "~SmProbArray()" _sm_prob_hdr_fixed "${_sm_prob_hdr}")
        file(WRITE "${_sm_cxx20_shim_dir}/SmHealProbArray.h" "${_sm_prob_hdr_fixed}")
        list(PREPEND _smlib_inc_dirs "${_sm_cxx20_shim_dir}")
      endif()
    endif()
    set_target_properties(UsdBRep::SMLib PROPERTIES
      IMPORTED_LOCATION "${USD_BREP_SMLIB_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${_smlib_inc_dirs}"
    )
    if(WIN32)
      set_property(TARGET UsdBRep::SMLib APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS NOMINMAX)
    endif()
  endif()

  if(NOT TARGET UsdBRep::SM_API)
    add_library(UsdBRep::SM_API UNKNOWN IMPORTED)
    set_target_properties(UsdBRep::SM_API PROPERTIES
      IMPORTED_LOCATION "${USD_BREP_SM_API_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${USD_BREP_SM_API_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "UsdBRep::SMLib"
    )
  endif()

  if(UsdBRep_HAS_USD_IO)
    list(APPEND UsdBRep_INCLUDE_DIRS "${USD_BREP_SM_API_USD_INCLUDE_DIR}")
    list(APPEND UsdBRep_LIBRARIES "${USD_BREP_SM_API_USD_LIBRARY}")

    set(_usd_io_deps "UsdBRep::SM_API;UsdBRep::SMLib")
    if(USD_BREP_BREP_SM_USD_LIBRARY)
      list(APPEND UsdBRep_LIBRARIES "${USD_BREP_BREP_SM_USD_LIBRARY}")
      list(APPEND _usd_io_deps "${USD_BREP_BREP_SM_USD_LIBRARY}")
    endif()
    if(USD_BREP_BREP_USD_DATA_LIBRARY)
      list(APPEND UsdBRep_LIBRARIES "${USD_BREP_BREP_USD_DATA_LIBRARY}")
      list(APPEND _usd_io_deps "${USD_BREP_BREP_USD_DATA_LIBRARY}")
    endif()

    if(NOT TARGET UsdBRep::SM_API_USD)
      add_library(UsdBRep::SM_API_USD UNKNOWN IMPORTED)
      set_target_properties(UsdBRep::SM_API_USD PROPERTIES
        IMPORTED_LOCATION "${USD_BREP_SM_API_USD_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${USD_BREP_SM_API_USD_INCLUDE_DIR}"
        INTERFACE_LINK_LIBRARIES "${_usd_io_deps}"
        INTERFACE_COMPILE_DEFINITIONS "OPENMOLD_HAS_USD_BREP_USD_IO=1"
      )
    endif()
  endif()

  if(NOT TARGET UsdBRep::UsdBRep)
    add_library(UsdBRep::UsdBRep INTERFACE IMPORTED)
    set_property(TARGET UsdBRep::UsdBRep APPEND PROPERTY
      INTERFACE_COMPILE_DEFINITIONS "OPENMOLD_HAS_USD_BREP=1"
    )
    if(UsdBRep_HAS_USD_IO)
      set_property(TARGET UsdBRep::UsdBRep APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES "UsdBRep::SM_API_USD"
      )
    else()
      set_property(TARGET UsdBRep::UsdBRep APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES "UsdBRep::SM_API"
      )
    endif()
  endif()

  list(REMOVE_DUPLICATES UsdBRep_INCLUDE_DIRS)
endif()

mark_as_advanced(
  USD_BREP_SMLIB_INCLUDE_DIR
  USD_BREP_SMLIB_LIBRARY
  USD_BREP_SM_API_INCLUDE_DIR
  USD_BREP_SM_API_LIBRARY
  USD_BREP_SM_API_USD_INCLUDE_DIR
  USD_BREP_SM_API_USD_LIBRARY
  USD_BREP_BREP_SM_USD_LIBRARY
  USD_BREP_BREP_USD_DATA_LIBRARY
)
