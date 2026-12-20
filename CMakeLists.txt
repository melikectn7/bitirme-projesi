cmake_minimum_required(VERSION 3.16)
project(caydirma_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
find_package(Threads REQUIRED)
find_package(nlohmann_json 3.2.0 QUIET)

add_executable(caydirma_core src/main.cpp)

target_include_directories(caydirma_core PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(caydirma_core PRIVATE ${OpenCV_LIBS} Threads::Threads)

if(nlohmann_json_FOUND)
    target_link_libraries(caydirma_core PRIVATE nlohmann_json::nlohmann_json)
endif()
