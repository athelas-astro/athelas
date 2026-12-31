# unit testing

Include( FetchContent )

message( STATUS "Fetching Catch2 as needed" )
FetchContent_Declare( 
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.9.0 # or later
  )
FetchContent_MakeAvailable(Catch2)

add_executable( unit_tests
  test_utils.hpp
  unit_tests_main.cpp

  test_quadrature.cpp
  ../../src/composition/compdata.cpp
  ../../src/composition/saha.cpp
  ../../src/composition/mixing.cpp
  ../../src/eos/eos_paczynski.cpp
  ../../src/eos/eos_ideal.cpp
  ../../src/eos/eos_polytropic.cpp
  ../../src/eos/eos_marshak.cpp
  ../../src/io/restart.cpp
  ../../src/io/tables.cpp
  ../../src/math/linear_algebra.cpp
  ../../src/math/quadrature.cpp
  ../../src/opacity/opac_constant.cpp
  ../../src/opacity/opac_powerlaw.cpp
  ../../src/opacity/opac_tabular.cpp
  ../../src/basis/nodal_basis.cpp
  ../../src/bc/boundary_conditions.cpp
  ../../src/geometry/mesh.cpp
  ../../src/limiters/bound_enforcing_limiter.cpp
  ../../src/limiters/slope_limiter_utilities.cpp
  ../../src/timestepper/tableau.cpp
  ../../src/pgen/lua_validator.cpp
  ../../src/pgen/problem_in.cpp
  ../../src/pgen/progenitor_profile.cpp
  ../../src/interface/params.cpp
  ../../src/interface/state.cpp
  test_parser.cpp
  test_lua_validator.cpp
  test_legendre.cpp
  test_troubled_cell_indicator.cpp
  test_weno.cpp
  test_fluid_riemann.cpp
  test_nickel_gamma.cpp
  test_one_sided_limiting.cpp
  test_constitutive_point.cpp
  test_characteristic_decomposition.cpp
  test_composition.cpp
  test_mixing.cpp
  test_mix_model.cpp
  test_paczynski.cpp
  test_root_finders.cpp
  test_block_thomas.cpp
  test_bernstein.cpp
  test_grid_spacing.cpp
  test_opacity_interp.cpp
  test_bound_enforcing_limiter.cpp
  test_fd.cpp
  test_radiation_flux.cpp
  test_radiation_sources.cpp
  test_newton_coordinates.cpp
  test_sipg_operator.cpp
  test_sipg_average.cpp
  test_flux_limiter.cpp
  test_cell_geometry.cpp
  test_tracers.cpp
  test_progenitor_profile.cpp
  test_tableau.cpp
  )

target_link_libraries( unit_tests
  PRIVATE
    Eigen3::Eigen
    Catch2::Catch2
    sol2::sol2
    ${LUA_LIBRARIES}
    ${HDF5_C_LIBRARIES}
    ${HDF5_LIBRARIES}
    kokkos
    Kokkos::kokkoskernels
    spiner::spiner
)

target_compile_definitions(unit_tests PRIVATE
  ATHELAS_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# add_subdirectory( basis )

include( Catch )
catch_discover_tests( unit_tests )
