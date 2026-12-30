"""Camera-only physical lane test. The bench origin is directly under the camera."""
import math
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    height = float(LaunchConfiguration('camera_height_m').perform(context))
    pitch = math.radians(float(LaunchConfiguration('pitch_deg').perform(context)))
    spacing = float(LaunchConfiguration('lane_spacing').perform(context))
    black_threshold = int(LaunchConfiguration('black_threshold').perform(context))
    detect_tape_end = LaunchConfiguration('detect_tape_end').perform(context).lower() == 'true'
    if not (0.05 <= height <= 1.5 and -0.2 <= pitch <= 1.3 and 0.15 <= spacing <= 1.5):
        raise ValueError('Check height in meters, pitch in degrees, and tape center spacing in meters.')
    if not 0 <= black_threshold <= 255:
        raise ValueError('Black threshold must be 0 through 255.')
    here = os.path.dirname(os.path.abspath(__file__))
    nodes = [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(here, 'camera.launch.py')),
            launch_arguments={'camera_info_url': 'file:///myo_calibration/myo_rgb.yaml',
                              'framerate': '30.0', 'width': '640', 'height': '480'}.items()),
        Node(package='tf2_ros', executable='static_transform_publisher', name='bench_camera_mount_tf',
             arguments=['--x', LaunchConfiguration('camera_x').perform(context), '--y', LaunchConfiguration('camera_y').perform(context), '--z', str(height), '--roll', '0',
                        '--pitch', str(pitch), '--yaw', '0', '--frame-id', 'base_footprint',
                        '--child-frame-id', 'camera_mount']),
        Node(package='tf2_ros', executable='static_transform_publisher', name='bench_camera_optical_tf',
             arguments=['--x', '0', '--y', '0', '--z', '0', '--roll', str(-math.pi / 2),
                        '--pitch', '0', '--yaw', str(-math.pi / 2), '--frame-id', 'camera_mount',
                        '--child-frame-id', 'camera_optical_frame']),
        ExecuteProcess(cmd=['python3', os.path.join(here, '..', 'scripts', 'lane_preview_support.py')], output='screen'),
        Node(executable='python3', arguments=[os.path.join(here, '..', 'scripts', 'lane_detector_node.py')], output='screen',
             parameters=[{'image_topic': '/camera/color/image_rect',
                          'camera_info_topic': '/camera/color/camera_info_rect',
                          'lane_spacing': spacing, 'black_threshold': black_threshold,
                          'detect_tape_end': detect_tape_end,
                          'follow_tilt': LaunchConfiguration('follow_tilt').perform(context).lower() == 'true',
                          'lookahead_x': 0.75, 'bev_x_min': 0.05, 'bev_x_max': 1.35,
                          'bev_y_min': -max(0.75, spacing), 'bev_y_max': max(0.75, spacing),
                          'use_sim_time': False}]),
    ]
    if LaunchConfiguration('show_view').perform(context).lower() == 'true':
        nodes.append(ExecuteProcess(cmd=['python3', os.path.join(here, '..', 'scripts', 'lane_preview_web.py')], output='screen', additional_env={'MYO_REFERENCE_SETUP': f'{height},{pitch},{spacing}'}))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera_height_m'),
        DeclareLaunchArgument('camera_x', default_value='0.0'),
        DeclareLaunchArgument('camera_y', default_value='0.0'),
        DeclareLaunchArgument('pitch_deg'),
        DeclareLaunchArgument('lane_spacing'),
        DeclareLaunchArgument('black_threshold', default_value='85'),
        DeclareLaunchArgument('show_view', default_value='false'),
        DeclareLaunchArgument('detect_tape_end', default_value='false'),
        DeclareLaunchArgument('follow_tilt', default_value='false'),
        OpaqueFunction(function=setup),
    ])
