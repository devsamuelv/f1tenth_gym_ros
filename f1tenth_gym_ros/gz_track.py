# MIT License

# Copyright (c) 2026 Hongrui Zheng, Ahmad Amine, Cedric Hollande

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

"""Turn a 2D track map (nav2 map yaml + image) into a Gazebo world.

The gym only knows an occupancy grid, so the Gazebo world is that grid
extruded: every occupied cell becomes a block of wall `wall_height` tall,
standing on a flat floor. Only the outside of the walls is meshed (the tops,
and the sides that face free space), with neighbouring faces merged into
larger quads, so even a 2048x2048 map stays a mesh Gazebo loads quickly.

The walls are visual only. The gym does all the physics; Gazebo just renders
the camera and the gpu_lidar against them, so nothing here needs collisions.

No ROS imports: the launch file calls generate_world() directly, and
`python3 -m f1tenth_gym_ros.gz_track <map.yaml> <out_dir>` does the same from
a shell.
"""

import argparse
import math
import pathlib
from itertools import groupby

import numpy as np
import yaml
from PIL import Image

WORLD_NAME = 'f1tenth'
WALL_COLOR = (0.82, 0.80, 0.76)
FLOOR_COLOR = (0.32, 0.33, 0.35)
FLOOR_MARGIN = 10.0  # m of floor around the map, so the camera does not see its edge up close
# Gazebo steps this often. Every step publishes /clock, which every ROS node on
# sim time (the gym bridge included) processes in Python, so this is kept coarser
# than Gazebo's 1 ms default. The models only teleport, so physics accuracy does
# not matter.
PHYSICS_STEP = 0.004


def load_occupancy(map_yaml_path, scale=1.0):
    """Occupied cells of a nav2-style map.

    Returns (occupied, resolution, origin): occupied is a bool array indexed
    [row, col] with row 0 at the map's lowest y (the image is flipped, as the
    gym and map_server do), resolution is metres per cell and origin is the
    (x, y, yaw) of the corner of cell (0, 0), both already multiplied by `scale`.
    A cell is occupied when its occupancy probability is above the yaml's
    occupied_thresh, the same rule map_server applies. Unknown (grey) cells are
    free, so they get no wall.
    """
    map_yaml_path = pathlib.Path(map_yaml_path)
    with open(map_yaml_path, 'r') as f:
        meta = yaml.safe_load(f)
    image_path = pathlib.Path(meta['image'])
    if not image_path.is_absolute():
        image_path = map_yaml_path.parent / image_path
    image = Image.open(image_path)
    if image.mode in ('RGBA', 'LA', 'P'):
        image = image.convert('RGBA').convert('L')
    else:
        image = image.convert('L')
    pixels = np.asarray(image, dtype=np.float32)[::-1]  # row 0 = bottom of the image = lowest y

    occupied_thresh = float(meta.get('occupied_thresh', 0.65))
    if int(meta.get('negate', 0)):
        probability = pixels / 255.0
    else:
        probability = (255.0 - pixels) / 255.0
    occupied = probability > occupied_thresh

    resolution = float(meta['resolution']) * scale
    origin = meta.get('origin', [0.0, 0.0, 0.0])
    origin = (float(origin[0]) * scale, float(origin[1]) * scale,
              float(origin[2]) if len(origin) > 2 else 0.0)
    return occupied, resolution, origin


def _runs(mask):
    """Start/end (exclusive) of every run of True along the last axis.

    Returns (line, start, end) arrays: line is the index along axis 0.
    """
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    diff = np.diff(padded, axis=1)
    line_s, start = np.nonzero(diff == 1)
    line_e, end = np.nonzero(diff == -1)
    # nonzero walks row-major, so starts and ends pair up in order.
    assert np.array_equal(line_s, line_e)
    return line_s, start, end


def _merge_rectangles(mask):
    """Cover the True cells of a 2D mask with axis-aligned rectangles.

    Runs along each row are merged with identical runs on the rows right
    above them. Returns a list of (row0, row1, col0, col1), ends exclusive.
    """
    rects = []
    growing = {}  # (col0, col1) -> row0, for runs that reached the previous row
    prev_row = None
    for row, group in groupby(zip(*_runs(mask)), key=lambda run: run[0]):
        row = int(row)
        keys = {(int(start), int(end)) for _, start, end in group}
        adjacent = prev_row is not None and row == prev_row + 1
        for key in list(growing):
            if not adjacent or key not in keys:
                rects.append((growing.pop(key), prev_row + 1, key[0], key[1]))
        for key in keys:
            growing.setdefault(key, row)
        prev_row = row
    for key, row0 in growing.items():
        rects.append((row0, prev_row + 1, key[0], key[1]))
    return rects


def wall_mesh(occupied, resolution, wall_height):
    """Vertices (N, 3), normals (M, 3) and quads of the extruded walls.

    Coordinates are in the map frame: x along columns, y along rows, both
    from the corner of cell (0, 0). Quads are (4 vertex indices, normal index),
    counter-clockwise seen from outside.
    """
    occupied = np.asarray(occupied, dtype=bool)
    rows, cols = occupied.shape
    r = resolution
    h = wall_height
    vertices = []
    quads = []
    normals = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]

    def quad(corners, normal_index):
        base = len(vertices)
        vertices.extend(corners)
        quads.append(((base, base + 1, base + 2, base + 3), normal_index))

    # Tops.
    for row0, row1, col0, col1 in _merge_rectangles(occupied):
        x0, x1, y0, y1 = col0 * r, col1 * r, row0 * r, row1 * r
        quad([(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)], 0)

    # Sides: an occupied cell gets a face where its neighbour is free or off
    # the map. Faces sharing a boundary line merge into one quad per run.
    free = np.pad(~occupied, 1, constant_values=True)
    east = occupied & free[1:-1, 2:]
    west = occupied & free[1:-1, :-2]
    north = occupied & free[2:, 1:-1]
    south = occupied & free[:-2, 1:-1]

    # East/west faces: runs along a column (y), so run over the transposed mask.
    for col, row0, row1 in zip(*_runs(east.T)):
        x = (col + 1) * r
        y0, y1 = row0 * r, row1 * r
        quad([(x, y0, 0.0), (x, y1, 0.0), (x, y1, h), (x, y0, h)], 1)
    for col, row0, row1 in zip(*_runs(west.T)):
        x = col * r
        y0, y1 = row0 * r, row1 * r
        quad([(x, y1, 0.0), (x, y0, 0.0), (x, y0, h), (x, y1, h)], 2)
    # North/south faces: runs along a row (x).
    for row, col0, col1 in zip(*_runs(north)):
        y = (row + 1) * r
        x0, x1 = col0 * r, col1 * r
        quad([(x1, y, 0.0), (x0, y, 0.0), (x0, y, h), (x1, y, h)], 3)
    for row, col0, col1 in zip(*_runs(south)):
        y = row * r
        x0, x1 = col0 * r, col1 * r
        quad([(x0, y, 0.0), (x1, y, 0.0), (x1, y, h), (x0, y, h)], 4)

    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3), normals, quads


def write_obj(path, vertices, normals, quads):
    """Write the mesh as a Wavefront OBJ (triangulated, flat normals)."""
    lines = ['# Walls extruded from a track occupancy map by f1tenth_gym_ros/gz_track.py']
    lines += [f'v {x:.4f} {y:.4f} {z:.4f}' for x, y, z in vertices]
    lines += [f'vn {x:.1f} {y:.1f} {z:.1f}' for x, y, z in normals]
    for (a, b, c, d), n in quads:
        a, b, c, d, n = a + 1, b + 1, c + 1, d + 1, n + 1  # OBJ is 1-based
        lines.append(f'f {a}//{n} {b}//{n} {c}//{n}')
        lines.append(f'f {a}//{n} {c}//{n} {d}//{n}')
    pathlib.Path(path).write_text('\n'.join(lines) + '\n')


def _rgba(color, alpha=1.0):
    return f'{color[0]} {color[1]} {color[2]} {alpha}'


def world_sdf(mesh_uri, origin, extent, world_name=WORLD_NAME):
    """SDF of the world: the walls mesh at the map origin, a floor and a sun.

    extent is the map's (width, height) in metres, used to size the floor.
    mesh_uri None leaves the walls out (a map without any occupied cell).
    """
    ox, oy, oyaw = origin
    width, height = extent
    # Floor centre in the map frame, rotated by the map yaw into the world.
    cx, cy = width / 2.0, height / 2.0
    fx = ox + cx * math.cos(oyaw) - cy * math.sin(oyaw)
    fy = oy + cx * math.sin(oyaw) + cy * math.cos(oyaw)
    floor_w = width + 2 * FLOOR_MARGIN
    floor_h = height + 2 * FLOOR_MARGIN
    walls = '' if mesh_uri is None else f'''
    <model name="track_walls">
      <static>true</static>
      <pose>{ox:.4f} {oy:.4f} 0 0 0 {oyaw:.6f}</pose>
      <link name="link">
        <visual name="visual">
          <geometry>
            <mesh>
              <uri>{mesh_uri}</uri>
            </mesh>
          </geometry>
          <material>
            <ambient>{_rgba(WALL_COLOR)}</ambient>
            <diffuse>{_rgba(WALL_COLOR)}</diffuse>
            <specular>0.1 0.1 0.1 1</specular>
          </material>
        </visual>
      </link>
    </model>
'''
    return f'''<?xml version="1.0"?>
<!-- Generated by f1tenth_gym_ros/gz_track.py from a track map. Regenerated on every
     launch with gazebo:=true, so edits here are lost. -->
<sdf version="1.10">
  <world name="{world_name}">
    <physics name="teleport" type="ode">
      <max_step_size>{PHYSICS_STEP}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>{1.0 / PHYSICS_STEP:.1f}</real_time_update_rate>
    </physics>
    <!-- The gym moves the cars; Gazebo only teleports them (set_pose), so there
         is no gravity for the car models to fall or settle under. -->
    <gravity>0 0 0</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.75 0.82 0.9 1</background>
      <grid>false</grid>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 30 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.4 0.3 -0.9</direction>
    </light>

    <model name="floor">
      <static>true</static>
      <pose>{fx:.4f} {fy:.4f} 0 0 0 {oyaw:.6f}</pose>
      <link name="link">
        <visual name="visual">
          <cast_shadows>false</cast_shadows>
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>{floor_w:.3f} {floor_h:.3f}</size>
            </plane>
          </geometry>
          <material>
            <ambient>{_rgba(FLOOR_COLOR)}</ambient>
            <diffuse>{_rgba(FLOOR_COLOR)}</diffuse>
            <specular>0.05 0.05 0.05 1</specular>
          </material>
        </visual>
      </link>
    </model>

{walls}  </world>
</sdf>
'''


def generate_world(map_yaml_path, out_dir, scale=1.0, wall_height=0.5, world_name=WORLD_NAME):
    """Write <out_dir>/track_walls.obj and <out_dir>/<world_name>.sdf.

    Returns the path of the world file.
    """
    if wall_height <= 0.0:
        raise ValueError('wall height must be positive.')
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    occupied, resolution, origin = load_occupancy(map_yaml_path, scale)
    vertices, normals, quads = wall_mesh(occupied, resolution, wall_height)
    mesh_path = out_dir / 'track_walls.obj'
    mesh_uri = None
    if quads:  # Gazebo refuses an empty mesh, and a blank map has no walls
        write_obj(mesh_path, vertices, normals, quads)
        mesh_uri = mesh_path.resolve().as_uri()
    elif mesh_path.exists():
        mesh_path.unlink()  # left over from a map that had walls
    extent = (occupied.shape[1] * resolution, occupied.shape[0] * resolution)
    world_path = out_dir / f'{world_name}.sdf'
    world_path.write_text(world_sdf(mesh_uri, origin, extent, world_name))
    return world_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('map_yaml', help='nav2 map yaml, e.g. maps/levine.yaml')
    parser.add_argument('out_dir', help='directory for the .sdf world and the walls .obj')
    parser.add_argument('--scale', type=float, default=1.0, help='map scale, as sim.yaml scale')
    parser.add_argument('--wall-height', type=float, default=0.5, help='wall height in metres')
    args = parser.parse_args(argv)
    world = generate_world(args.map_yaml, args.out_dir, args.scale, args.wall_height)
    print(world)


if __name__ == '__main__':
    main()
