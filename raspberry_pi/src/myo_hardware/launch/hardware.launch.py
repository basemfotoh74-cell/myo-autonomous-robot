"""Physical camera, sensor transforms and optional guarded autonomy."""
import os
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    here = os.path.dirname(os.path.abspath(__file__))
    config_path = LaunchConfiguration('config').perform(context)
    with open(config_path) as stream:
        cfg = yaml.safe_load(stream)
    task = LaunchConfiguration('task').perform(context)
    if task not in ('task1', 'task2'):
        raise ValueError('task must be task1 or task2')
    scripts = os.path.join(here, '..', 'scripts')
    def script(name, parameters=None):
        return Node(executable='python3', arguments=[os.path.join(scripts, name)],
                    output='screen', parameters=[{'use_sim_time': False, **(parameters or {})}])
    def transform(name, parent, child, xyz, rpy):
        return Node(package='tf2_ros', executable='static_transform_publisher', name=name,
                    arguments=['--x', str(xyz[0]), '--y', str(xyz[1]), '--z', str(xyz[2]),
                               '--roll', str(rpy[0]), '--pitch', str(rpy[1]), '--yaw', str(rpy[2]),
                               '--frame-id', parent, '--child-frame-id', child])
    nodes = [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(here, 'lane_preview.launch.py')),
            launch_arguments={'camera_height_m': str(cfg['camera_height_m']),
                              'pitch_deg': str(cfg['camera_pitch_deg']), 'camera_x': str(cfg['camera_x']),
                              'camera_y': str(cfg['camera_y']), 'lane_spacing': str(cfg['lane_spacing_m']),
                              'show_view': 'true', 'detect_tape_end': 'true' if task == 'task1' else 'false'}.items()),
        transform('base_ground_tf', 'base_link', 'base_footprint', [0,0,0], [0,0,0]),
        transform('imu_mount_tf', 'base_link', 'imu_link', cfg['imu_xyz'], cfg['imu_rpy']),
        transform('range_mount_tf', 'base_link', 'tof_link', cfg['range_xyz'], cfg['range_rpy']),
        script('localization_node.py'),
        script('obstacle_detector_node.py', {'input_type': 'range',
            'front_bumper_x': float(cfg['front_bumper_x']), 'min_x_base': float(cfg['front_bumper_x'])}),
    ]
    if LaunchConfiguration('start_motion').perform(context).lower() == 'true':
        nodes += [
            script('motion_controller_node.py', {
                'lane_error_topic': '/perception/lane_error_relative',
                'cmd_vel_topic': '/hardware/cmd_vel_request',
                'obstacle_topic': '/perception/obstacle_distance' if task == 'task2' else '/hardware/task1_unused_obstacle',
                'linear_speed': float(cfg['linear_speed']),
                'min_linear_speed': float(cfg.get('min_linear_speed', cfg['linear_speed'])) if task == 'task1' else float(cfg['linear_speed']),
                'lateral_gain': float(cfg.get('lateral_gain', 2.4)) if task == 'task1' else 2.4,
                'heading_gain': float(cfg.get('heading_gain', 1.6)) if task == 'task1' else 1.6,
                'yaw_rate_damping': float(cfg.get('yaw_rate_damping', 0.0)) if task == 'task1' else 0.0,
                'linear_acceleration': float(cfg.get('linear_acceleration', 0.0)) if task == 'task1' else 0.0,
                'angular_acceleration': float(cfg.get('angular_acceleration', 0.0)) if task == 'task1' else 0.0,
                'finish_from_tape': task == 'task1',
                'max_angular_speed': float(cfg['max_angular_speed']),
                'track_finish_distance': float(cfg['track_finish_distance']),
                'lane_shift_distance': float(cfg['lane_spacing_m']), 'brief_loss_grace_sec': 0.3 if task == 'task1' else 0.0}),
            script('hardware_command_guard.py', {'require_range': task == 'task2',
                                                 'allow_tape_finish': task == 'task1',
                                                 'lane_loss_grace_sec': 0.3 if task == 'task1' else 0.0}),
        ]
    return nodes


def generate_launch_description():
    here = os.path.dirname(os.path.abspath(__file__))
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=os.path.join(here, '..', 'config', 'hardware.yaml')),
        DeclareLaunchArgument('task', default_value='task1'),
        DeclareLaunchArgument('start_motion', default_value='false'),
        OpaqueFunction(function=setup),
    ])
