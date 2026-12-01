# cmake/KokkosKernelsConfig.cmake
# KokkosKernels options for Athelas.

set(KokkosKernels_INST_DOUBLE             ON  CACHE BOOL "")
set(KokkosKernels_INST_FLOAT              OFF CACHE BOOL "")
set(KokkosKernels_INST_COMPLEX_DOUBLE     OFF CACHE BOOL "")
set(KokkosKernels_INST_COMPLEX_FLOAT      OFF CACHE BOOL "")

# May need to be more careful abot layouts
set(KokkosKernels_INST_LAYOUTLEFT         OFF  CACHE BOOL "")
set(KokkosKernels_INST_LAYOUTRIGHT        ON CACHE BOOL "")

# Supernodal SPTRSV needs LayoutLeft. Without it, Kokkos Kernels turns the
# feature off by writing the upper-case KOKKOSKERNELS_ENABLE_SUPERNODAL_SPTRSV
# into the cache, and its own option check rejects that name at the next
# configure. Turn the feature off here with the name the check accepts, and
# remove an upper-case entry that an earlier configure left in the cache.
set(KokkosKernels_ENABLE_SUPERNODAL_SPTRSV OFF CACHE BOOL
    "Supernodal SPTRSV needs KokkosKernels_INST_LAYOUTLEFT" FORCE)
unset(KOKKOSKERNELS_ENABLE_SUPERNODAL_SPTRSV CACHE)

set(KokkosKernels_INST_ORDINAL_INT        ON  CACHE BOOL "")
set(KokkosKernels_INST_ORDINAL_INT64_T    OFF CACHE BOOL "")
set(KokkosKernels_INST_OFFSET_INT         ON  CACHE BOOL "")
set(KokkosKernels_INST_OFFSET_SIZE_T      OFF CACHE BOOL "")

set(KokkosKernels_ENABLE_ALL_COMPONENTS   OFF CACHE BOOL "")
set(KokkosKernels_ENABLE_COMPONENT_BATCHED ON  CACHE BOOL "")
set(KokkosKernels_ENABLE_COMPONENT_BLAS    ON  CACHE BOOL "")

set(KokkosKernels_ENABLE_TPL_BLAS         OFF CACHE BOOL "")
set(KokkosKernels_ENABLE_TPL_LAPACK       OFF CACHE BOOL "")
set(KokkosKernels_ENABLE_TPL_CUBLAS       OFF CACHE BOOL "")
set(KokkosKernels_ENABLE_TPL_CUSOLVER     OFF CACHE BOOL "")
set(KokkosKernels_ENABLE_TPL_CUSPARSE     OFF CACHE BOOL "")
