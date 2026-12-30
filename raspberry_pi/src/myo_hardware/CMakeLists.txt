cmake_minimum_required(VERSION 3.8)
project(myo_hardware)
find_package(ament_cmake REQUIRED)
install(PROGRAMS
  scripts/hardware_command_guard.py
  scripts/physical_lane_geometry.py
  scripts/perception_geometry.py
  scripts/lane_detector_node.py
  scripts/obstacle_detector_node.py
  scripts/localization_node.py
  scripts/motion_controller_node.py
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(DIRECTORY scripts DESTINATION share/${PROJECT_NAME} PATTERN "__pycache__" EXCLUDE)
ament_package()
