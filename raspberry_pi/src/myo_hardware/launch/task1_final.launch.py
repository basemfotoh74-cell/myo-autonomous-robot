"""Camera and lane detector only. scripts/task1_final.py drives."""
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
import yaml


def generate_launch_description():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, '..', 'config', 'hardware.yaml')) as stream:
        cfg = yaml.safe_load(stream)
    return LaunchDescription([IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(here, 'lane_preview.launch.py')),
        launch_arguments={'camera_height_m': str(cfg['camera_height_m']), 'pitch_deg': str(cfg['camera_pitch_deg']),
                          'camera_x': str(cfg['camera_x']), 'camera_y': str(cfg['camera_y']),
                          'lane_spacing': str(cfg['lane_spacing_m']), 'show_view': 'true',
                          'detect_tape_end': 'true', 'follow_tilt': 'true'}.items())])
