## @file kaminpar-dist/CMakeLists.txt
# @brief Builds the distributed partitioning library and links its MPI and coarsening dependencies.

file(GLOB_RECURSE KAMINPAR_DIST_SOURCE_FILES CONFIGURE_DEPENDS
	*.cc *.h)

add_library(dKaMinPar ${KAMINPAR_DIST_SOURCE_FILES})
add_library(KaMinPar::dKaMinPar ALIAS dKaMinPar)

target_include_directories(dKaMinPar PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>)
target_link_libraries(dKaMinPar PUBLIC KaMinPar::KaMinPar KaMinPar::KaMinParMPI growt)
target_compile_options(dKaMinPar PRIVATE ${KAMINPAR_WARNING_FLAGS})
set_target_properties(dKaMinPar PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})
