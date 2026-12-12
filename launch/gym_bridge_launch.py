# MIT License

# Copyright (c) 2020 Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math
import os
import pathlib
import yaml

from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess, LogInfo,
                            OpaqueFunction, SetLaunchConfiguration, Shutdown)
from launch.conditions import IfCondition
from launch.substitutions import Command, EqualsSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory

# Tints the accent mesh so ego and opponents stay as easy to tell apart as the
# blue and orange boxes were. Same colours the primitive models use.
EGO_ACCENT_COLOR = '0.3 0.57 1.0 1.0'
OPP_ACCENT_COLOR = '1.0 0.57 0.1 1.0'
# Name of the generated Gazebo world; the bridge's set_pose service lives under it.
GZ_WORLD_NAME = 'f1tenth'


def _launch_flag(context, name):
    """True/False for a boolean launch argument, None when it was left empty."""
    value = LaunchConfiguration(name).perform(context).strip().lower()
    if not value:
        return None
    if value in ('true', '1', 'yes', 'on'):
        return True
    if value in ('false', '0', 'no', 'off'):
        return False
    raise RuntimeError(f'{name} must be true or false, got {value!r}.')


def _resolve_yaml_path(base_path: pathlib.Path) -> pathlib.Path:
    if base_path.suffix in ('.yaml', '.yml'):
        return base_path
    candidates = (
        base_path.with_suffix('.yaml'),
        base_path.with_suffix('.yml'),
        base_path.parent / f"{base_path.stem}_map.yaml",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_path.with_suffix('.yaml')


def _resolve_map_yaml_path(map_path: str, package_share: str) -> pathlib.Path:
    if map_path.startswith(('/', '\\')):
        return _resolve_yaml_path(pathlib.Path(map_path))
    if '/' in map_path or '\\' in map_path:
        return _resolve_yaml_path(pathlib.Path(package_share) / map_path)
    try:
        from f1tenth_gym.envs.track.utils import find_track_dir
        track_dir = find_track_dir(map_path)
        yaml_path = track_dir / f"{track_dir.stem}.yaml"
        if not yaml_path.exists():
            yaml_path = track_dir / f"{track_dir.stem}_map.yaml"
        return yaml_path
    except Exception:
        return _resolve_yaml_path(pathlib.Path(package_share) / 'maps' / map_path)

def _launch_setup(context, *args, **kwargs):
    # The number of cars decides how many robot_state_publishers to spawn, and
    # launch arguments only have values inside an OpaqueFunction, so everything
    # that reads the sim config is built here.
    package_share = get_package_share_directory('f1tenth_gym_ros')
    config = LaunchConfiguration('config').perform(context)
    if not os.path.isabs(config):
        config = os.path.join(package_share, 'config', config)
    with open(config, 'r') as config_file:
        config_dict = yaml.safe_load(config_file)

    # launch accepts undeclared key:=value pairs silently, so the old spelling would
    # quietly run a single car; reject it with a pointer to the new name instead.
    if context.launch_configurations.get('num_agent') is not None:
        raise RuntimeError('num_agent was renamed: use num_agents:=<n> (and num_agents in sim.yaml).')
    num_agents = LaunchConfiguration('num_agents').perform(context)  # command line wins
    num_agents = int(num_agents) if num_agents.strip() else config_dict['bridge']['ros__parameters']['num_agents']
    if num_agents < 1:
        raise RuntimeError(f'num_agents must be at least 1, got {num_agents}.')
    # map_path:=<path> on the command line wins over the sim config, same as
    # num_agents. It is handed to both the bridge and the map server below.
    map_path = LaunchConfiguration('map_path').perform(context).strip()
    if not map_path:
        map_path = config_dict['bridge']['ros__parameters']['map_path']
    params = config_dict['bridge']['ros__parameters']
    teleop = params['kb_teleop']
    use_sim_time = params['use_sim_time']

    # gazebo:=true/false on the command line wins over gz_enabled in the sim config.
    gz_enabled = _launch_flag(context, 'gazebo')
    if gz_enabled is None:
        gz_enabled = bool(params.get('gz_enabled', False))
    if gz_enabled and use_sim_time:
        raise RuntimeError(
            'use_sim_time and Gazebo cannot both be on: with Gazebo every node runs on '
            "Gazebo's /clock. Set use_sim_time: False in the sim config.")
    gz_lidar = gz_enabled and bool(params.get('gz_lidar', True))
    gz_camera = gz_enabled and bool(params.get('gz_camera', True))
    # With Gazebo, everything (the bridge included) runs on Gazebo's /clock, so
    # the gym, the camera and the lidar share one timeline. The bridge's timers
    # then tick on Gazebo time too, which runs at real time while Gazebo keeps up.
    nodes_use_sim_time = use_sim_time or gz_enabled

    bridge_node = Node(
        package='f1tenth_gym_ros',
        executable='gym_bridge',
        name='bridge',
        parameters=[config, {
            'num_agents': num_agents,
            'map_path': map_path,
            # Real time for the bridge node, unless it follows Gazebo's clock
            'use_sim_time': gz_enabled,
            'use_sim_time_bridge': use_sim_time, # Whether to internally use and publish sim time
            'gz_enabled': gz_enabled,
            'gz_lidar': gz_lidar,
            'gz_world_name': GZ_WORLD_NAME,
            }], 
        # Nothing else is useful without the sim, so take the whole launch down
        # with it instead of leaving foxglove_bridge and map_server running.
        # Should make it clearer to the user that the gym died in the logs.
        on_exit=[Shutdown(reason='gym bridge exited')],
    )
    foxglove_host = LaunchConfiguration('foxglove_host')
    foxglove_port = LaunchConfiguration('foxglove_port')
    foxglove_app_url = LaunchConfiguration('foxglove_app_url')
    open_foxglove = LaunchConfiguration('open_foxglove')
    foxglove_target = LaunchConfiguration('foxglove_target')
    foxglove_open_url = LaunchConfiguration('foxglove_open_url')
    foxglove_ws_url_parts = ['ws://', foxglove_host, ':', foxglove_port]
    foxglove_layout = LaunchConfiguration('foxglove_layout')

    foxglove_bridge_node = Node(
        package='foxglove_bridge',
        executable='foxglove_bridge',
        name='foxglove_bridge',
        parameters=[{'port': foxglove_port}, {'use_sim_time': nodes_use_sim_time}],
        output='screen')

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz',
        arguments=['-d', os.path.join(package_share, 'config', 'rviz', 'gym_bridge.rviz')],
        parameters=[{'use_sim_time': nodes_use_sim_time}],
        condition=IfCondition(LaunchConfiguration('open_rviz')),
    )

    foxglove_open = ExecuteProcess(
        cmd=['xdg-open', foxglove_open_url],
        condition=IfCondition(open_foxglove),
        output='screen',
    )
    foxglove_log = LogInfo(msg=['\033[34mFoxglove app: ', foxglove_app_url, '\033[0m'])
    foxglove_ws_log = LogInfo(msg=['\033[34mFoxglove WebSocket: '] + foxglove_ws_url_parts + ['\033[0m'])
    foxglove_target_log = LogInfo(msg=['\033[34mFoxglove target: ', foxglove_target, '\033[0m'])
    foxglove_layout_log = LogInfo(msg=['\033[34mFoxglove layout: ', foxglove_layout, '\033[0m'])

    # Create custom yaml file for map server by copying the original yaml file and scaling the resolution.
    map_yaml_path = _resolve_map_yaml_path(map_path, package_share)
    with open(map_yaml_path, 'r') as file:
        map_yaml = yaml.safe_load(file)
    scale = config_dict['bridge']['ros__parameters']['scale']
    map_yaml['resolution'] *= scale
    origin = map_yaml['origin']
    scaled_origin = (
        origin[0] * scale,
        origin[1] * scale,
        origin[2],
    )
    map_yaml['origin'] = scaled_origin
    image_field = map_yaml.get('image')
    if not image_field:
        raise ValueError('map yaml is missing image field')
    image_path = pathlib.Path(image_field)
    if not image_path.is_absolute():
        image_path = map_yaml_path.parent / image_path
    map_img_ext = image_path.suffix
    map_yaml['image'] = 'scaled_map' + map_img_ext

    temp_yaml_path = None
    # Create a temporary directory to store the scaled map yaml and image
    # Create a temporary directory to store the scaled map yaml and image in the same location as the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(script_dir, 'temp')
    os.makedirs(temp_dir, exist_ok=True)

    temp_yaml_path = os.path.join(temp_dir, 'scaled_map.yaml')
    temp_img_path = os.path.join(temp_dir, 'scaled_map' + map_img_ext)

    # Write the scaled map yaml to the temporary file
    with open(temp_yaml_path, 'w') as file:
        yaml.dump(map_yaml, file)

    # Copy the map image to the temporary directory
    map_image_path = image_path
    with open(temp_img_path, 'wb') as file:
        with open(map_image_path, 'rb') as img_file:
            file.write(img_file.read())

    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        parameters=[{'yaml_filename': temp_yaml_path},
                    {'topic': 'map'},
                    {'frame_id': 'map'},
                    {'output': 'screen'},
                    {'use_sim_time': nodes_use_sim_time}],
    )
    nav_lifecycle_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{'use_sim_time': nodes_use_sim_time},
                    {'autostart': True},
                    {'node_names': ['map_server']}]
    )


    vehicle_params = params['vehicle_params']
    urdf_dir = os.path.join(package_share, 'urdf')
    ego_namespace = params.get('ego_namespace', 'ego_racecar')
    opp_namespace = params.get('opp_namespace', 'opp_racecar')
    camera_topic = params.get('gz_camera_topic', 'camera').strip('/')
    ego_scan_topic = params.get('ego_scan_topic', 'scan').strip('/')

    def gazebo_xacro_args(ego):
        """xacro arguments for the Gazebo model and sensors (only the ego car has sensors)."""
        if not gz_enabled:
            return []
        args = [' gazebo:=true']
        if ego and gz_camera:
            camera_xyz = params.get('gz_camera_xyz', [0.32, 0.0, 0.13])
            if len(camera_xyz) != 3:
                raise RuntimeError('gz_camera_xyz must be [x, y, z].')
            args += [
                ' camera:=true',
                f' camera_x:={camera_xyz[0]} camera_y:={camera_xyz[1]} camera_z:={camera_xyz[2]}',
                f" camera_width:={int(params.get('gz_camera_width', 640))}",
                f" camera_height:={int(params.get('gz_camera_height', 360))}",
                f" camera_hfov:={math.radians(params.get('gz_camera_fov', 62.4))}",
                f" camera_rate:={params.get('gz_camera_rate', 30.0)}",
                f' camera_topic:={camera_topic}',
            ]
        if ego and gz_lidar:
            # Same scan the gym would produce: defaults are the bridge's parameter defaults.
            lidar_tf = params.get('lidar_base_link_to_lidar_tf', [0.275, 0.0, 0.0])
            if len(lidar_tf) != 3:
                raise RuntimeError('lidar_base_link_to_lidar_tf must be [x, y, yaw].')
            args += [
                ' gz_lidar:=true',
                f' lidar_x:={lidar_tf[0]} lidar_y:={lidar_tf[1]} lidar_yaw:={lidar_tf[2]}',
                f" lidar_z:={params.get('gz_lidar_height', 0.14)}",
                f" lidar_samples:={int(params.get('scan_num_beams', 1080))}",
                f" lidar_angle_min:={math.radians(params.get('scan_angle_min', -135.0))}",
                f" lidar_angle_max:={math.radians(params.get('scan_angle_max', 135.0))}",
                # A gpu_lidar renders its rays, so its minimum range is a near clip
                # plane, which cannot be 0. 5 cm also clips the lidar's own housing.
                f" lidar_range_min:={max(float(params.get('scan_range_min', 0.0)), 0.05)}",
                f" lidar_range_max:={params.get('scan_range_max', 30.0)}",
                f" lidar_noise_std:={params.get('lidar_noise_std', 0.01)}",
                f" lidar_rate:={params.get('gz_lidar_rate', 40.0)}",
                f' lidar_topic:={ego_scan_topic}',
            ]
        return args

    def robot_description(car_name, accent_color, ego=False):
        """xacro command line for one car."""
        # Quoted because the accent colour is an rgba string with spaces in it
        # and Command shlex-splits what it is given.
        # ParameterValue(value_type=str) stops launch from yaml-parsing the URDF
        # string, which blows up on any "colon + space" in the xacro output.
        return ParameterValue(Command([
            'xacro ', os.path.join(urdf_dir, 'racecar_mesh.xacro'),
            ' car_name:=', car_name,
            ' accent_color:="', accent_color, '"',
            ' vehicle:=', vehicle_params,
            *gazebo_xacro_args(ego),
        ]), value_type=str)

    ego_robot_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='ego_robot_state_publisher',
        parameters=[
            {'robot_description': robot_description(
                ego_namespace, EGO_ACCENT_COLOR, ego=True)},
            {'use_sim_time': nodes_use_sim_time},
        ],
        remappings=[('/robot_description', 'ego_robot_description')]
    )
    # One publisher per opponent, matching the namespaces the bridge publishes
    # TF for: opp_racecar, opp_racecar2, opp_racecar3, ...
    opp_robot_publishers = []
    for i in range(1, num_agents):
        suffix = '' if i == 1 else str(i)  # first opponent keeps the unsuffixed names
        opp_robot_publishers.append(Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='opp_robot_state_publisher' + suffix,
            parameters=[
                {'robot_description': robot_description(
                    opp_namespace + suffix, OPP_ACCENT_COLOR)},
                {'use_sim_time': nodes_use_sim_time},
            ],
            remappings=[('/robot_description', 'opp_robot_description' + suffix)]
        ))

    gazebo_actions = []
    if gz_enabled:
        gazebo_actions = _gazebo_actions(
            context, params, package_share, temp_dir, map_yaml_path, num_agents,
            ego_namespace, opp_namespace, camera_topic if gz_camera else None,
            ego_scan_topic if gz_lidar else None)

    return [
        *gazebo_actions,
        foxglove_bridge_node,
        foxglove_open,
        bridge_node,
        nav_lifecycle_node,
        map_server_node,
        ego_robot_publisher,
        *opp_robot_publishers,
        foxglove_log,
        foxglove_ws_log,
        foxglove_target_log,
        foxglove_layout_log,
        rviz_node,
    ]


def _gazebo_actions(context, params, package_share, temp_dir, map_yaml_path, num_agents,
                    ego_namespace, opp_namespace, camera_topic, scan_topic):
    """gz sim on a world built from the map, one model per car, and the ROS bridges.

    The cars are spawned from the robot_description topics of the
    robot_state_publishers, so Gazebo shows the same model as RViz/Foxglove.
    camera_topic / scan_topic are None when that ego sensor is off.
    """
    from f1tenth_gym_ros.gz_track import generate_world

    scale = params['scale']
    wall_height = float(params.get('gz_wall_height', 0.5))
    gz_gui = _launch_flag(context, 'gz_gui')
    if gz_gui is None:
        gz_gui = bool(params.get('gz_gui', True))
    world_path = generate_world(
        map_yaml_path, os.path.join(temp_dir, 'gazebo'), scale=scale,
        wall_height=wall_height, world_name=GZ_WORLD_NAME)

    gz_cmd = ['gz', 'sim', '-r', str(world_path)]
    if not gz_gui:
        # Server only; sensors still render, offscreen.
        gz_cmd[2:2] = ['-s', '--headless-rendering']
    actions = [
        # The URDF's package://f1tenth_gym_ros/meshes URIs reach Gazebo as
        # model://f1tenth_gym_ros/meshes, looked up under these directories.
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(package_share)),
        LogInfo(msg=f'\033[34mGazebo world: {world_path}\033[0m'),
        ExecuteProcess(
            cmd=gz_cmd,
            output='screen',
            # Closing the Gazebo window leaves the sensors without a renderer,
            # so take the launch down with it, like the gym bridge.
            on_exit=[Shutdown(reason='gz sim exited')],
        ),
    ]

    # One static model per car, named after its namespace (the bridge teleports
    # them by that name), at its configured start pose so it does not flash at
    # the origin before the first pose arrives.
    cars = [(ego_namespace, '/ego_robot_description', ('sx', 'sy', 'stheta'))]
    for i in range(1, num_agents):
        suffix = '' if i == 1 else str(i)
        cars.append((opp_namespace + suffix, '/opp_robot_description' + suffix,
                     (f'sx{i}', f'sy{i}', f'stheta{i}')))
    for name, description_topic, pose_keys in cars:
        x, y, yaw = (float(params.get(key, 0.0)) for key in pose_keys)
        actions.append(Node(
            package='ros_gz_sim',
            executable='create',
            name='spawn_' + name,
            arguments=['-world', GZ_WORLD_NAME, '-name', name, '-topic', description_topic,
                       '-x', str(x), '-y', str(y), '-Y', str(yaw)],
            output='screen',
        ))

    # Clock and set_pose always; the ego sensors when they are on. Direction
    # '[' is Gazebo -> ROS; a service is exposed to ROS clients.
    bridged = [
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
        f'/world/{GZ_WORLD_NAME}/set_pose@ros_gz_interfaces/srv/SetEntityPose',
    ]
    if scan_topic is not None:
        bridged.append(f'/{scan_topic}@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan')
    if camera_topic is not None:
        bridged.append(f'/{camera_topic}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo')
    actions.append(Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_bridge',
        arguments=bridged,
        parameters=[{'use_sim_time': True}],
        output='screen',
    ))
    if camera_topic is not None:
        # image_bridge also offers the image_transport topics (compressed, ...).
        actions.append(Node(
            package='ros_gz_image',
            executable='image_bridge',
            name='gz_image_bridge',
            arguments=[f'/{camera_topic}/image_raw'],
            parameters=[{'use_sim_time': True}],
            output='screen',
        ))
    return actions


def generate_launch_description():
    ld = LaunchDescription()
    package_share = get_package_share_directory('f1tenth_gym_ros')
    # Foxglove defaults come from the default config, because launch argument
    # defaults have to exist before config:= can be resolved. Override them on the
    # command line if your config carries different foxglove settings.
    with open(os.path.join(package_share, 'config', 'sim.yaml'), 'r') as config_file:
        foxglove_config = yaml.safe_load(config_file).get('foxglove', {})
    if 'ros__parameters' in foxglove_config:
        foxglove_config = foxglove_config['ros__parameters']
    open_foxglove_default = str(foxglove_config.get('open_foxglove', True)).lower()
    foxglove_target_default = str(foxglove_config.get('target', 'browser')).lower()
    if foxglove_target_default not in ('browser', 'studio'):
        raise ValueError("config/foxglove/target must be either 'browser' or 'studio'.")

    # referenced by the foxglove_open_url substitutions below
    foxglove_host = LaunchConfiguration('foxglove_host')
    foxglove_port = LaunchConfiguration('foxglove_port')
    foxglove_app_url = LaunchConfiguration('foxglove_app_url')

    # finalize
    ld.add_action(
        DeclareLaunchArgument(
            'config',
            default_value='sim.yaml',
            description='Sim config: a file name in config/, or an absolute path.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'num_agents',
            default_value='',
            description='Number of agents (1 ego + opponents). Empty takes it from the sim config.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'map_path',
            default_value='',
            description='Map to load: an absolute path, a package-relative path like maps/levine, '
                        'or a built-in gym track name like Spielberg. Empty takes it from the sim config.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'gazebo',
            default_value='',
            description='true runs Gazebo alongside the gym (walls from the map, car models, '
                        'gpu_lidar and camera on the ego car). Empty takes gz_enabled from the sim config.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'gz_gui',
            default_value='',
            description="false runs Gazebo headless (no 3D window). Empty takes gz_gui from the sim config.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'open_rviz',
            default_value='true',
            description='Whether to open RViz.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'foxglove_host',
            default_value='localhost',
            description='Host for foxglove_bridge websocket server.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'foxglove_port',
            default_value='8765',
            description='Port for foxglove_bridge websocket server.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'foxglove_app_url',
            default_value='https://app.foxglove.dev',
            description='Foxglove app URL to open in a browser.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'foxglove_layout',
            default_value=os.path.join(package_share, 'config', 'foxglove', 'gym_bridge_foxglove.json'),
            description='Path to Foxglove layout JSON.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'open_foxglove',
            default_value=open_foxglove_default,
            description='Whether to open Foxglove automatically.',
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            'foxglove_target',
            default_value=foxglove_target_default,
            description="Where to open Foxglove: 'browser' or 'studio'.",
        )
    )
    ld.add_action(
        SetLaunchConfiguration(
            'foxglove_open_url',
            [foxglove_app_url, '/?ds=foxglove-websocket&ds.url=ws://', foxglove_host, ':', foxglove_port],
        )
    )
    ld.add_action(
        SetLaunchConfiguration(
            'foxglove_open_url',
            ['foxglove://open?ds=foxglove-websocket&ds.url=ws://', foxglove_host, ':', foxglove_port],
            condition=IfCondition(EqualsSubstitution(LaunchConfiguration('foxglove_target'), 'studio')),
        )
    )
    ld.add_action(OpaqueFunction(function=_launch_setup))

    return ld
