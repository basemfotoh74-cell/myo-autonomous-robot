"""Launch only the Astra Pro RGB camera on the physical Pi."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("video_device", default_value="/dev/video0"),
        DeclareLaunchArgument("pixel_format", default_value="mjpeg2rgb"),
        DeclareLaunchArgument("width", default_value="640"),
        DeclareLaunchArgument("height", default_value="480"),
        DeclareLaunchArgument("framerate", default_value="30.0"),
        DeclareLaunchArgument("camera_info_url", default_value=""),
        Node(
            package="usb_cam",
            executable="usb_cam_node_exe",
            namespace="camera/color",
            name="myo_rgb_camera",
            output="screen",
            parameters=[{
                "video_device": ParameterValue(LaunchConfiguration("video_device"), value_type=str),
                "pixel_format": ParameterValue(LaunchConfiguration("pixel_format"), value_type=str),
                "image_width": ParameterValue(LaunchConfiguration("width"), value_type=int),
                "image_height": ParameterValue(LaunchConfiguration("height"), value_type=int),
                "framerate": ParameterValue(LaunchConfiguration("framerate"), value_type=float),
                "camera_info_url": ParameterValue(LaunchConfiguration("camera_info_url"), value_type=str),
                "camera_name": "myo_rgb",
                "frame_id": "camera_optical_frame",
                "use_sim_time": False,
            }],
        ),
    ])
