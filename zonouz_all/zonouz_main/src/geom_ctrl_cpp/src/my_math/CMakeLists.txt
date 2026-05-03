add_library(my_math_lib my_math.cpp)
target_include_directories(
    my_math_lib PUBLIC
    ${PROJECT_SOURCE_DIR}/include)

