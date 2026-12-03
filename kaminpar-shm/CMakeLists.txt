## @file kaminpar-shm/CMakeLists.txt
# @brief Builds the shared-memory partitioning library and configures its dependencies.

file(GLOB_RECURSE KAMINPAR_SHM_SOURCE_FILES CONFIGURE_DEPENDS
	*.cc *.h)

add_library(KaMinPar ${KAMINPAR_SHM_SOURCE_FILES})
add_library(KaMinPar::KaMinPar ALIAS KaMinPar)

target_include_directories(KaMinPar PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>)

target_link_libraries(KaMinPar PUBLIC KaMinPar::KaMinParCommon)
target_compile_options(KaMinPar PRIVATE ${KAMINPAR_WARNING_FLAGS})
set_target_properties(KaMinPar PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})

if (KAMINPAR_BUILD_WITH_WHFC)
    target_include_directories(KaMinPar PRIVATE $<BUILD_INTERFACE:${whfc_SOURCE_DIR}>)
endif ()
