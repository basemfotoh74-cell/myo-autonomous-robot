"""Launch Gazebo simulation, ROS 2 controllers, localization, and modular autonomy."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_setup(context):
    """Build launch actions dynamically from launch arguments."""
    package_share = get_package_share_directory('robot_sim')
    world_name = context.launch_configurations['world']
    if world_name not in {'task1.sdf', 'task2.sdf'}:
        raise ValueError('world must be task1.sdf or task2.sdf')

    world_path = os.path.join(package_share, 'worlds', world_name)
    robot_path = os.path.join(package_share, 'urdf', 'robot.urdf.xacro')
    geometry_config = context.launch_configurations['geometry_config']
    if not geometry_config:
        geometry_config = os.path.join(package_share, 'config', 'robot_geometry.yaml')

    start_x = context.launch_configurations['start_x']
    start_y = context.launch_configurations['start_y']
    if start_y == 'auto':
        start_y = '-0.22' if world_name == 'task2.sdf' else '0.0'
    start_z = context.launch_configurations['start_z']
    gui = context.launch_configurations['gui'].lower() == 'true'

    gz_args = f'-r -v 3 {" " if gui else "-s --headless-rendering "}"{world_path}"'
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py',
            )
        ),
        launch_arguments={
            'gz_args': gz_args,
            'on_exit_shutdown': 'true',
        }.items(),
    )

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'),
            " '",
            robot_path,
            "' 'geometry_config:=",
            geometry_config,
            "'",
        ]),
        value_type=str,
    )
    state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'robot_description': robot_description,
                'use_sim_time': True,
            }
        ],
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-topic',
            'robot_description',
            '-name',
            'robot_sim_robot',
            '-allow_renaming',
            'true',
            '-x',
            start_x,
            '-y',
            start_y,
            '-z',
            start_z,
        ],
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/tof/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/camera/color/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/color/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/camera/depth/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        ],
        parameters=[{'use_sim_time': True}],
    )

    localization_node = Node(
        package='robot_sim',
        executable='localization_node.py',
        name='localization_node',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    lane_detector_node = Node(
        package='robot_sim',
        executable='lane_detector_node.py',
        name='lane_detector_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('autonomy')),
        parameters=[{'use_sim_time': True}],
    )

    obstacle_detector_node = Node(
        package='robot_sim',
        executable='obstacle_detector_node.py',
        name='obstacle_detector_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('autonomy')),
        parameters=[{'use_sim_time': True}],
    )

    motion_controller_node = Node(
        package='robot_sim',
        executable='motion_controller_node.py',
        name='motion_controller_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('autonomy')),
        parameters=[{'use_sim_time': True}],
    )

    rviz_config = os.path.join(package_share, 'rviz', 'robot_sim.rviz')
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d', rviz_config] if os.path.exists(rviz_config) else [],
        parameters=[{'use_sim_time': True}],
    )

    controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        output='screen',
        arguments=[
            'joint_state_broadcaster',
            'diff_drive_base_controller',
            '--controller-manager',
            '/controller_manager',
            '--controller-manager-timeout',
            '60',
            '--switch-timeout',
            '120',
        ],
    )

    return [
        gazebo,
        state_publisher,
        bridge,
        localization_node,
        lane_detector_node,
        obstacle_detector_node,
        motion_controller_node,
        rviz_node,
        RegisterEventHandler(
            OnProcessExit(
                target_action=spawn_robot,
                on_exit=[controller_spawner],
            )
        ),
        spawn_robot,
    ]


def generate_launch_description():
    """Declare launch arguments for Task 1 and Task 2 simulations."""
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'world',
                default_value='task1.sdf',
                description='Gazebo world file: task1.sdf or task2.sdf',
            ),
            DeclareLaunchArgument(
                'geometry_config',
                default_value='',
                description='Optional override YAML for chassis and sensor mount poses',
            ),
            DeclareLaunchArgument('start_x', default_value='0.5'),
            DeclareLaunchArgument(
                'start_y',
                default_value='auto',
                description='auto picks 0.0 for task1 and -0.22 for task2 right lane',
            ),
            DeclareLaunchArgument('start_z', default_value='0.052'),
            DeclareLaunchArgument('gui', default_value='true'),
            DeclareLaunchArgument('rviz', default_value='false'),
            DeclareLaunchArgument(
                'autonomy',
                default_value='false',
                description='Enable modular perception, localization, and lane control',
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
