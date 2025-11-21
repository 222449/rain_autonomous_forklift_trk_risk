import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    package_name = 'rain_autonomous_forklift_trk_risk'

    config_file = os.path.join(
        get_package_share_directory(package_name),
        'config',
        'rain_autonomous_forklift_trk_risk_param.yaml'
    )

    rviz_config_file = os.path.join(
        get_package_share_directory(package_name),
        'rviz',
        'rain_autonomous_forklift_tracking_spatial_risk.rviz'
    )

    return LaunchDescription([
        Node(
            package=package_name,
            executable='rain_autonomous_forklift_trk_risk',
            name='rain_autonomous_forklift_trk_risk',
            output='screen',
            parameters=[config_file],
            arguments=['--ros-args', '--log-level', 'info']
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config_file]
        )
    ])