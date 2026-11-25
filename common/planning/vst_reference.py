"""Original VST A* + GPMP: robot odom and existing interactive goal -> /pct_path.

Usage: ros2 launch Entrance/launch/sim/global_path.launch.py
The SCAN workspace bridge continues to own the single interactive marker server.
"""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np

from common.io import atomic_json
from common.paths import ROOT
from common.planning.native_vst import NativeVST, native_log, publish_native_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tomogram', type=Path, required=True)
    parser.add_argument('--native-dir', type=Path, required=True)
    parser.add_argument('--body-height', type=float, default=.32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.tomogram.open('rb') as stream:
        payload = pickle.load(stream)
    if payload.get('frame_id') != 'world':
        raise ValueError('Expected a scene-matched world-frame VST map')
    with native_log(args.output/'initialisation.log'):
        engine = NativeVST(args.tomogram, args.native_dir, args.body_height)
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path as PathMsg
    from std_msgs.msg import Header, String
    from pct_planning.utils.vis_ros import traj2ros
    rclpy.init()
    node = rclpy.create_node('entry_vst_global_reference', parameter_overrides=[Parameter('use_sim_time', value=True)])
    durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    path_pub = node.create_publisher(PathMsg, '/pct_path', durable)
    astar_pub = node.create_publisher(PathMsg, '/entry/global/astar_path', durable)
    status_pub = node.create_publisher(String, '/entry/global/status', durable)
    map_view = publish_native_map(node, engine.planner, durable)
    state = dict(odom=None, goal=None, pending=False, goal_stamp=-1, sequence=0, status='waiting_goal')

    def path_message(xyz, header):
        message = traj2ros(xyz, header.stamp)
        message.header.frame_id = header.frame_id
        for pose in message.poses:
            pose.header.frame_id = header.frame_id
        return message

    def status(**extra):
        value = dict(ready=True, source='flight-type-3 native TomogramPlanner A* + GPMP', frame='world',
            tomogram=str(args.tomogram), body_height_m=args.body_height,
            planner_source=engine.source, map_topics=map_view.counts,
            phase=state['status'], sequence=state['sequence'], **extra)
        status_pub.publish(String(data=json.dumps(value, allow_nan=False)))
        atomic_json(args.output/'status.json', value)

    def odom(message):
        if message.header.frame_id != 'world':
            return
        p = message.pose.pose.position
        state['odom'] = np.array([p.x, p.y, p.z])

    def goal(message):
        if message.header.frame_id not in ('world', ''):
            node.get_logger().warning('Global goal must be in world, as published by the existing SCAN marker')
            return
        p = message.pose.position
        xyz = np.array([p.x, p.y, p.z])
        if not np.isfinite(xyz).all() or (state['goal'] is not None and np.linalg.norm(xyz-state['goal']) < .01):
            return
        state.update(goal=xyz, pending=True, status='planning',
                     goal_stamp=message.header.stamp.sec*1000000000+message.header.stamp.nanosec)

    def cancel(message):
        stamp = message.stamp.sec*1000000000+message.stamp.nanosec
        if stamp >= state['goal_stamp']:
            state.update(goal=None, pending=False, status='cancelled')
            status()

    def plan():
        if not state['pending'] or state['odom'] is None:
            return
        state['pending'] = False;state['sequence'] += 1
        began = time.perf_counter()
        start, end = state['odom'].copy(), state['goal'].copy()
        try:
            with native_log(args.output/f'native_{state["sequence"]:04d}.log'):
                xyz, layers, astar = engine.route(start, end)
            if xyz is None:
                raise ValueError('native_astar_or_gpmp_failed')
            if not np.isfinite(xyz).all():
                raise ValueError('nonfinite_native_path')
            header = Header(frame_id='world', stamp=node.get_clock().now().to_msg())
            path_pub.publish(path_message(xyz, header))
            astar_pub.publish(path_message(astar, header))
            np.savez_compressed(args.output/f'query_{state["sequence"]:04d}.npz',
                measured_start=start, goal=end, start_cell=engine.planner.start_idx[[0, 2, 1]],
                goal_cell=engine.planner.end_idx[[0, 2, 1]],
                gpmp=xyz, astar=astar, layers=layers)
            state['status'] = 'path_ready'
            status(start=start.tolist(), goal=end.tolist(), points=len(xyz),
                   path_length_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
                   planning_s=time.perf_counter()-began)
        except Exception as error:
            state['status'] = 'planning_failed';status(error=str(error), start=start.tolist(), goal=end.tolist())

    node.create_subscription(Odometry, '/Odometry_gazebo', odom, qos_profile_sensor_data)
    node.create_subscription(PoseStamped, '/scan/goal', goal, 10)
    node.create_subscription(Header, '/scan/planning/cancel_goal', cancel, durable)
    node.create_timer(.1, plan)
    status()
    node.get_logger().info('Global VST ready. Robot start follows odom. Drag the existing interactive GOAL; P resumes local execution.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node();rclpy.try_shutdown()


if __name__ == '__main__':
    main()
