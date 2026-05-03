cmake_minimum_required(VERSION 3.8)
project(geom_ctrl_cpp)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)

include_directories(include)

# Add math library
add_subdirectory(src/my_math)

# Main node
add_executable(trial1 src/trial1.cpp)
target_link_libraries(trial1 my_math_lib)
ament_target_dependencies(trial1 rclcpp)

install(TARGETS
  trial1
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
