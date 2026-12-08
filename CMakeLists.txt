cmake_minimum_required(VERSION 3.20)
project(hft_microstructure_sim VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CTest)
enable_testing()

add_library(hft_sim_warnings INTERFACE)
if(MSVC)
    target_compile_options(hft_sim_warnings INTERFACE /W4 /WX)
else()
    target_compile_options(hft_sim_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wformat=2)
endif()

set(HFT_CORE_SOURCES
    src/core/event_engine.cpp
    src/core/config.cpp
    src/core/simulator.cpp
    src/orderbook/order_book.cpp
    src/matching/matching_engine.cpp
    src/stochastic/hawkes_process.cpp
    src/stochastic/order_flow_generator.cpp
    src/strategies/market_maker.cpp
    src/telemetry/telemetry_exporter.cpp
)

add_library(hft_sim_core STATIC ${HFT_CORE_SOURCES})
target_include_directories(hft_sim_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hft_sim_core PUBLIC hft_sim_warnings)

add_executable(hft_sim src/main.cpp)
target_link_libraries(hft_sim PRIVATE hft_sim_core)

add_executable(hft_bench benchmarks/bench_orderbook_and_sim.cpp)
target_link_libraries(hft_bench PRIVATE hft_sim_core)

add_executable(test_order_book tests/unit/test_order_book.cpp)
target_link_libraries(test_order_book PRIVATE hft_sim_core)
add_test(NAME UnitTestOrderBook COMMAND test_order_book)

add_executable(test_hawkes tests/unit/test_hawkes.cpp)
target_link_libraries(test_hawkes PRIVATE hft_sim_core)
add_test(NAME UnitTestHawkes COMMAND test_hawkes)

add_executable(test_strategy tests/unit/test_strategy.cpp)
target_link_libraries(test_strategy PRIVATE hft_sim_core)
add_test(NAME UnitTestStrategy COMMAND test_strategy)

add_executable(test_full_simulation tests/integration/test_full_simulation.cpp)
target_link_libraries(test_full_simulation PRIVATE hft_sim_core)
target_compile_definitions(test_full_simulation PRIVATE HFT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME IntegrationTestFullSimulation COMMAND test_full_simulation)

add_executable(test_audit_invariants tests/unit/test_audit_invariants.cpp)
target_link_libraries(test_audit_invariants PRIVATE hft_sim_core)
add_test(NAME AuditTestOrderBookInvariants COMMAND test_audit_invariants)

add_executable(test_audit_pnl_and_toxic tests/unit/test_audit_pnl_and_toxic.cpp)
target_link_libraries(test_audit_pnl_and_toxic PRIVATE hft_sim_core)
add_test(NAME AuditTestPnlAndToxicFlow COMMAND test_audit_pnl_and_toxic)

add_executable(test_edge_cases tests/unit/test_edge_cases.cpp)
target_link_libraries(test_edge_cases PRIVATE hft_sim_core)
add_test(NAME RedTeamEdgeCases COMMAND test_edge_cases)
