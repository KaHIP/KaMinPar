## @file tests/CMakeLists.txt
# @brief Builds and registers shared-memory, MPI and command-line tests.

include(GoogleTest)

add_library(KaMinParTestMain STATIC gtest_main.cc)
target_link_libraries(KaMinParTestMain PUBLIC GTest::gtest GTest::gmock TBB::tbb)

function(kaminpar_add_shm_test target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE 
        KaMinParTestMain
        KaMinPar::KaMinPar)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(${target} PRIVATE ${KAMINPAR_WARNING_FLAGS})
    set_target_properties(${target} PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})
    gtest_discover_tests(${target})

    message(STATUS "Enabled shared-memory test: ${target}")
endfunction()

function(kaminpar_add_common_test target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE 
        KaMinParTestMain
        KaMinPar::KaMinParCommon)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(${target} PRIVATE ${KAMINPAR_WARNING_FLAGS})
    set_target_properties(${target} PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})
    gtest_discover_tests(${target})

    message(STATUS "Enabled common test: ${target}")
endfunction()

function(kaminpar_add_io_test target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE 
        KaMinParTestMain
        KaMinPar::KaMinParIO)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(${target} PRIVATE ${KAMINPAR_WARNING_FLAGS})
    set_target_properties(${target} PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})
    gtest_discover_tests(${target})

    # Path to the test graphs
    target_compile_definitions(${target} PRIVATE KAMINPAR_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

    message(STATUS "Enabled IO test: ${target}")
endfunction()

# Common -> Datastructures
kaminpar_add_common_test(test_common_binary_heap common/datastructures/binary_heap_test.cc)
kaminpar_add_common_test(test_common_fast_reset_array common/datastructures/fast_reset_array_test.cc)
kaminpar_add_common_test(test_common_marker common/datastructures/marker_test.cc)
kaminpar_add_common_test(test_common_static_array common/datastructures/static_array_test.cc)
kaminpar_add_common_test(test_common_compact_static_array common/datastructures/compact_static_array_test.cc)
kaminpar_add_common_test(test_common_dynamic_map common/datastructures/dynamic_map_test.cc)
kaminpar_add_common_test(test_common_flat_hash_map common/datastructures/flat_hash_map_test.cc)
kaminpar_add_common_test(test_common_compact_hash_map common/datastructures/compact_hash_map_test.cc)
kaminpar_add_common_test(test_common_compact_hash_map_concurrency common/datastructures/compact_hash_map_concurrency_test.cc)
kaminpar_add_common_test(test_common_sparse_map common/datastructures/sparse_map_test.cc)
kaminpar_add_common_test(test_common_bitvector_rank common/datastructures/bitvector_rank_test.cc)

# Common -> Misc
kaminpar_add_common_test(test_common_math common/math_test.cc)
kaminpar_add_common_test(test_common_string common/strutils_test.cc)
kaminpar_add_common_test(test_common_parallel_atomic common/parallel/atomic_test.cc)
kaminpar_add_common_test(test_common_parallel_algorithm common/parallel/algorithm_test.cc)
kaminpar_add_common_test(test_common_parallel_aligned_prefix_sum common/parallel/aligned_prefix_sum_test.cc)
kaminpar_add_common_test(test_common_parallel_quickselect common/parallel/quickselect_test.cc)
kaminpar_add_common_test(test_common_varint common/graph_compression/varint_test.cc)
kaminpar_add_common_test(test_common_streamvbyte common/graph_compression/streamvbyte_test.cc)
kaminpar_add_common_test(test_common_compressed_neighborhoods common/graph_compression/compressed_neighborhoods_test.cc)
target_compile_definitions(test_common_compressed_neighborhoods PRIVATE KAMINPAR_COMPRESSION_STREAMVBYTE_ENCODING)

# IO
if (TARGET KaMinParIO)
    kaminpar_add_io_test(test_shm_metis_io io/shm_metis_io_test.cc)
    kaminpar_add_io_test(test_shm_parhip_io io/shm_parhip_io_test.cc)
    kaminpar_add_io_test(test_shm_compressed_binary_io io/shm_compressed_binary_io_test.cc)
endif ()

# KaMinPar
kaminpar_add_shm_test(test_shm_metrics shm/metrics_test.cc)
kaminpar_add_shm_test(test_shm_endtoend endtoend/shm_endtoend_test.cc)

# KaMinPar -> Algorithms
kaminpar_add_shm_test(
    test_shm_label_propagation_components
    shm/algorithms/label_propagation_test.cc
    shm/algorithms/two_hop_clustering_test.cc
)

# KaMinPar -> Partitioning
kaminpar_add_shm_test(test_shm_partition_utils shm/partitioning/partition_utils_test.cc)
kaminpar_add_shm_test(test_shm_vcycle shm/partitioning/vcycle_test.cc)
kaminpar_add_shm_test(test_shm_partitioning_components shm/partitioning/component_test.cc)

# KaMinPar -> Coarsening
kaminpar_add_shm_test(test_shm_cluster_contraction shm/coarsening/cluster_contraction_test.cc)
kaminpar_add_shm_test(test_shm_coarsening_components shm/coarsening/component_test.cc)
kaminpar_add_shm_test(test_shm_hem_clusterer shm/coarsening/hem_clusterer_test.cc)

# KaMinPar -> Graph
kaminpar_add_shm_test(test_shm_graph shm/graph/graph_test.cc)
kaminpar_add_shm_test(test_shm_delta_partitioned_graph shm/graph/delta_partitioned_graph_test.cc)
kaminpar_add_shm_test(test_shm_compressed_graph shm/graph/compressed_graph_test.cc)
kaminpar_add_shm_test(test_compressed_graph_builder shm/graph/compressed_graph_builder_test.cc)
kaminpar_add_shm_test(test_shm_subgraph_extraction shm/graph/subgraph_extraction_test.cc)
kaminpar_add_shm_test(test_shm_isolated_nodes_min_block_weights shm/graph/isolated_nodes_min_block_weights_test.cc)

# KaMinPar -> Refinement
kaminpar_add_shm_test(test_shm_gain_caches shm/refinement/gain_cache_test.cc)
kaminpar_add_shm_test(test_shm_jet_balancer shm/refinement/jet_balancer_test.cc)
kaminpar_add_shm_test(test_shm_jet_refiner shm/refinement/jet_refiner_test.cc)
kaminpar_add_shm_test(test_shm_compact_gain_query shm/refinement/compact_gain_query_test.cc)
kaminpar_add_shm_test(test_shm_fm_correctness shm/refinement/fm_correctness_test.cc)
kaminpar_add_shm_test(test_shm_refinement_min_block_weights shm/refinement/min_block_weights_test.cc)
kaminpar_add_shm_test(test_shm_fm_min_block_weights shm/refinement/fm_min_block_weights_test.cc)
kaminpar_add_shm_test(test_shm_flow_min_block_weights shm/refinement/flow_min_block_weights_test.cc)
kaminpar_add_shm_test(test_shm_unconstrained_min_block_weights shm/refinement/unconstrained_min_block_weight_test.cc)
kaminpar_add_shm_test(test_shm_underload_balancer_nonadjacent shm/refinement/underload_balancer_nonadjacent_test.cc)
kaminpar_add_shm_test(test_shm_partitioned_graph_min_weight_transactions shm/refinement/partitioned_graph_min_weight_transactions_test.cc)

if (KAMINPAR_BUILD_DISTRIBUTED)
    include(cmake/KaTestrophe.cmake)

    function(kaminpar_add_mpi_test KAMINPAR_TARGET_NAME)
        cmake_parse_arguments(
                "KAMINPAR"
                ""
                ""
                "FILES;CORES"
                ${ARGN}
        )
        katestrophe_add_test_executable(${KAMINPAR_TARGET_NAME} FILES ${KAMINPAR_FILES})
        target_link_libraries(${KAMINPAR_TARGET_NAME} PRIVATE
                mpi-gtest-main
                KaMinPar::KaMinPar
                KaMinPar::KaMinParMPI)
        target_include_directories(${KAMINPAR_TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_options(${KAMINPAR_TARGET_NAME} PRIVATE ${KAMINPAR_WARNING_FLAGS})
        set_target_properties(${KAMINPAR_TARGET_NAME} PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})
        katestrophe_add_mpi_test(${KAMINPAR_TARGET_NAME} CORES ${KAMINPAR_CORES})

        message(STATUS "Enabled MPI test: ${KAMINPAR_TARGET_NAME}, PEs: ${KAMINPAR_CORES}")
    endfunction()

    function(kaminpar_add_dist_test KAMINPAR_TARGET_NAME)
        cmake_parse_arguments(
            "KAMINPAR"
            ""
            ""
            "FILES;CORES"
            ${ARGN}
        )
        katestrophe_add_test_executable(${KAMINPAR_TARGET_NAME} FILES ${KAMINPAR_FILES})
        target_link_libraries(${KAMINPAR_TARGET_NAME} PRIVATE 
            mpi-gtest-main
            KaMinPar::dKaMinPar)
        target_include_directories(${KAMINPAR_TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_options(${KAMINPAR_TARGET_NAME} PRIVATE ${KAMINPAR_WARNING_FLAGS})
        set_target_properties(${KAMINPAR_TARGET_NAME} PROPERTIES KASSERT_ASSERTION_LEVEL ${KAMINPAR_ASSERTION_LEVEL_CODE})
        katestrophe_add_mpi_test(${KAMINPAR_TARGET_NAME} CORES ${KAMINPAR_CORES})
    
        message(STATUS "Enabled distributed test: ${KAMINPAR_TARGET_NAME}, PEs: ${KAMINPAR_CORES}")
    endfunction()

    # dKaMinPar -> End-to-end
    kaminpar_add_dist_test(test_dist_endtoend 
        FILES endtoend/dist_endtoend_test.cc
        CORES 1 2 4)

    # dKaMinPar -> Coarsening
    kaminpar_add_dist_test(test_dist_coarsening_cluster_contraction
        FILES dist/coarsening/cluster_contraction_test.cc
        CORES 1)

    kaminpar_add_dist_test(test_dist_coarsening_cluster_contraction_internal
        FILES dist/coarsening/internal_cluster_contraction_test.cc
        CORES 1)

    # dKaMinPar -> IO
    if (TARGET dKaMinParIO)
        kaminpar_add_dist_test(test_dist_io_metis_parser
            FILES io/dist_metis_parser_test.cc
            CORES 1 2 3 4 5 8)
        target_link_libraries(test_dist_io_metis_parser PRIVATE KaMinPar::dKaMinParIO)

        kaminpar_add_dist_test(test_dist_io_parhip_parser
            FILES io/dist_parhip_parser_test.cc
            CORES 1 2 4 5 8)
        target_link_libraries(test_dist_io_parhip_parser PRIVATE KaMinPar::dKaMinParIO)
    endif ()

    # dKaMinPar -> Graph
    kaminpar_add_dist_test(test_dist_compressed_graph
        FILES dist/graph/distributed_compressed_graph_test.cc
        CORES 1)

    kaminpar_add_dist_test(test_dist_graph_block_extractor
        FILES dist/graph/block_extractor_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_graph_rearrangement
        FILES dist/graph/rearrangement_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_graph_bfs_extractor
        FILES dist/graph/bfs_extractor_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_graph_allgather
        FILES dist/graph/allgather_test.cc
        CORES 1 4)

    # dKaMinPar -> Algorithms
    kaminpar_add_dist_test(test_dist_cluster_weight_concurrency
        FILES dist/algorithms/cluster_weight_concurrency_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_greedy_node_coloring
        FILES dist/algorithms/greedy_node_coloring_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_independent_set
        FILES dist/algorithms/independent_set_test.cc
        CORES 1 4)

    #  MPI
    kaminpar_add_mpi_test(test_mpi_sparse_alltoall
        FILES mpi/sparse_alltoall_test.cc
        CORES 1 4 11)

    kaminpar_add_mpi_test(test_mpi_graph_topology
        FILES mpi/grid_topology_test.cc
        CORES 1)

    kaminpar_add_mpi_test(test_mpi_sparse_allreduce
        FILES mpi/sparse_allreduce_test.cc
        CORES 1 4 8)
endif ()

kaminpar_add_common_test(test_common_multi_queue common/datastructures/multi_queue_test.cc)

kaminpar_add_shm_test(test_shm_gain_cache_concurrency shm/refinement/gain_cache_concurrency_test.cc)

kaminpar_add_shm_test(test_shm_node_tracker shm/refinement/node_tracker_test.cc)

kaminpar_add_shm_test(test_shm_underload_balancer_concurrency shm/refinement/underload_balancer_concurrency_test.cc)

kaminpar_add_shm_test(test_shm_buffered_vector shm/refinement/buffered_vector_test.cc)

kaminpar_add_shm_test(test_shm_parallel_max_flow shm/refinement/parallel_max_flow_test.cc)

if (KAMINPAR_BUILD_DISTRIBUTED)
    kaminpar_add_dist_test(test_dist_foreign_cluster_weights
        FILES dist/datastructures/foreign_cluster_weights_test.cc
        CORES 1 4)
    kaminpar_add_dist_test(test_dist_global_lp_phase
        FILES dist/coarsening/global_lp_phase_test.cc
        CORES 1 4)
    kaminpar_add_dist_test(test_dist_growt_slot
        FILES dist/datastructures/growt_slot_test.cc
        CORES 1 4)
    if (KAMINPAR_BUILD_EXPERIMENTAL_FEATURES)
        kaminpar_add_dist_test(test_dist_gain_cache_concurrency
            FILES dist/refinement/gain_cache_concurrency_test.cc
            CORES 1 2)
    endif ()
endif ()

if(KAMINPAR_BUILD_DISTRIBUTED)
    kaminpar_add_dist_test(test_dist_frozen_ghost_map
        FILES dist/datastructures/frozen_ghost_map_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_capacity_mask
        FILES dist/refinement/capacity_mask_test.cc
        CORES 1 4)

    kaminpar_add_dist_test(test_dist_node_balancer_lifecycle
        FILES dist/refinement/node_balancer_lifecycle_test.cc
        CORES 1 4)
endif()

if (KAMINPAR_BUILD_DISTRIBUTED)
    # Schedule growth between protection and epoch validation without adding a
    # production test hook. Only this standalone target sees the copied header.
    find_package(Threads REQUIRED)
    set(growt_snapshot_overlay "${CMAKE_CURRENT_BINARY_DIR}/growt-snapshot")
    set(growt_snapshot_header
        "${growt_snapshot_overlay}/data-structures/strategies/estrat_async.hpp")
    add_custom_command(OUTPUT "${growt_snapshot_header}"
        COMMAND "${CMAKE_COMMAND}"
            "-DSOURCE_HEADER=${PROJECT_SOURCE_DIR}/external/growt/data-structures/strategies/estrat_async.hpp"
            "-DOUTPUT_HEADER=${growt_snapshot_header}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/InstrumentGrowtSnapshot.cmake"
        DEPENDS
            "${PROJECT_SOURCE_DIR}/external/growt/data-structures/strategies/estrat_async.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/InstrumentGrowtSnapshot.cmake"
        VERBATIM)
    add_executable(test_dist_growt_growth_snapshot
        dist/datastructures/growt_growth_snapshot_test.cc
        "${growt_snapshot_header}")
    target_include_directories(test_dist_growt_growth_snapshot BEFORE PRIVATE
        "${growt_snapshot_overlay}")
    target_link_libraries(test_dist_growt_growth_snapshot PRIVATE growt Threads::Threads TBB::tbb)
    foreach(mode init load)
        add_test(NAME dist_growt_growth_snapshot.${mode}
            COMMAND test_dist_growt_growth_snapshot "${mode}")
        set_tests_properties(dist_growt_growth_snapshot.${mode} PROPERTIES
            TIMEOUT 15 PROCESSORS 2 LABELS "distributed;growt")
    endforeach()
endif ()

if(KAMINPAR_BUILD_APPS)
    foreach(bounds IN ITEMS absolute relative)
        if(bounds STREQUAL "absolute")
            set(block_limits -B 5 5 5 5)
        else()
            set(block_limits -b 0.3 0.3 0.3 0.3)
        endif()
        add_test(NAME shm_cli_vcycle_${bounds}_weights
            COMMAND KaMinParApp -G "${CMAKE_CURRENT_SOURCE_DIR}/io/rgg16.metis"
                -m vcycle --p-vcycles 2 ${block_limits} --no-empty-blocks -t 1 -v)
        set_tests_properties(shm_cli_vcycle_${bounds}_weights PROPERTIES
            PASS_REGULAR_EXPRESSION "RESULT cut=[^\n]* k=4")
    endforeach()
    add_test(NAME shm_cli_automatic_storage
        COMMAND KaMinParApp -G "${CMAKE_CURRENT_SOURCE_DIR}/io/rgg16.metis"
            -k 2 -t 1 -v --disable-colors)
    set_tests_properties(shm_cli_automatic_storage PROPERTIES
        PASS_REGULAR_EXPRESSION "Automatic graph storage: csr.*RESULT"
        FAIL_REGULAR_EXPRESSION "Compression Scheme:")
    add_test(NAME shm_cli_automatic_compression_order
        COMMAND KaMinParApp -G "${CMAKE_CURRENT_SOURCE_DIR}/io/rgg16.metis"
            -k 2 -t 1 -c -v --disable-colors)
    set_tests_properties(shm_cli_automatic_compression_order PROPERTIES
        PASS_REGULAR_EXPRESSION "Automatic graph storage: input.*Compression Scheme:.*RESULT")
    add_test(NAME shm_cli_force_input_compression
        COMMAND KaMinParApp -G "${CMAKE_CURRENT_SOURCE_DIR}/io/rgg16.metis"
            -k 2 -t 1 -c --compression-order input -v --disable-colors)
    set_tests_properties(shm_cli_force_input_compression PROPERTIES
        PASS_REGULAR_EXPRESSION "Compression Scheme:.*RESULT"
        FAIL_REGULAR_EXPRESSION "Automatic graph storage:")
    add_test(NAME shm_cli_force_csr
        COMMAND KaMinParApp -G "${CMAKE_CURRENT_SOURCE_DIR}/io/rgg16.metis"
            -k 2 -t 1 --no-compress -v --disable-colors)
    set_tests_properties(shm_cli_force_csr PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT"
        FAIL_REGULAR_EXPRESSION "Automatic graph storage:;Compression Scheme:")
    add_test(NAME shm_cli_component_choices
        COMMAND "${CMAKE_COMMAND}" "-DAPP=$<TARGET_FILE:KaMinParApp>"
            "-DHELP_CHOICES=unbuffered-naive"
            "-DSELECTORS=--p-mode;--p-kway-initial-partitioning-mode;--c-algorithm;--c-contraction-algorithm;--i-p-algorithms;--r-algorithms"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckComponentChoices.cmake")
    if(KAMINPAR_BUILD_DISTRIBUTED)
        add_test(NAME dist_cli_component_choices
            COMMAND "${CMAKE_COMMAND}" "-DAPP=$<TARGET_FILE:dKaMinParApp>"
                "-DHELP_CHOICES=local-lp;local-noop"
                "-DSELECTORS=--mode;--i-algorithm;--r-algorithms"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckComponentChoices.cmake")
    endif()
endif()
