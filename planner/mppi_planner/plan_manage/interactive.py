"""分组 MPPI 的完整 terrain / RViz 虚拟 odom 交互验证。只发布隔离的可视化与虚拟状态话题。

Usage: source /opt/ros/humble/setup.bash, python3 -m ...cost_mppi.interactive --folder ... --checkpoint ...
运动约束来自封存 cost_mpc/config.py，采样参数来自本组件 controller.Options。Goal 松开后提交，Cancel/Reset 位于标记右键菜单。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from common.visualization.planner_messages import path_message, slice_message
from planner.mppi_planner.plan_manage.resources import ROOT, CONTROLLER_SOURCE

PREFIX = "/entry/cost_mppi/interactive"


def run(args):
    """虚拟 odom 交互前端：加载离线地图、worker 与 RViz 控件。"""
    import rclpy
    import yaml
    from geometry_msgs.msg import Point, Pose, TransformStamped, TwistStamped
    from nav_msgs.msg import Odometry, Path as PathMsg
    from interactive_markers.interactive_marker_server import InteractiveMarkerServer
    from interactive_markers.menu_handler import MenuHandler
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header, ColorRGBA, String
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import (
        Marker,
        MarkerArray,
        InteractiveMarker,
        InteractiveMarkerControl,
        InteractiveMarkerFeedback,
    )

    # ---- 加载离线地图并启动虚拟 worker ----
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((folder / "map.json").read_text())
    z = metadata["fixed_body_z"]
    with np.load(folder / "map.npz") as d:
        plane = d["plane_cost"]
        height = d["projected_height"]
        origin = d["origin"][:2]
    x, y = np.indices(plane.shape)
    xy = origin + np.stack((x, y), axis=-1) * 0.1
    cloud = np.c_[
        xy.reshape(-1, 2), np.nan_to_num(height, nan=0.05).ravel(), plane.ravel(), np.zeros(plane.size)
    ]
    with np.load(folder / "geometry.npz") as d:
        geometry = d["cloud"]
    worker_log = (folder / "worker.log").open("a")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLCONFIGDIR="/tmp/cost_mppi_mpl")
    worker = subprocess.Popen(
        [
            str(args.python),
            "-u",
            "-m",
            "planner.mppi_planner.plan_manage.virtual_worker",
            "--folder",
            str(folder),
            "--checkpoint",
            str(args.checkpoint.resolve()),
            "--groups",
            str(args.groups),
            "--start",
            *map(str, args.start),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=worker_log,
        text=True,
        bufsize=1,
        env=env,
    )
    (folder / "worker.pid").write_text(str(worker.pid) + "\n")
    ready = json.loads(worker.stdout.readline())
    if not ready.get("ready"):
        raise RuntimeError("Worker did not become ready")
    print("Full-terrain worker ready:", ready, flush=True)
    (folder / "session.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(args.checkpoint.resolve()),
                model_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                epoch=ready["epoch"],
                map_sha256=metadata["sha256"],
                start=args.start,
                mode="interactive numerical virtual odom, fixed Z",
                frame="world",
                namespace=PREFIX,
                domain=os.environ.get("ROS_DOMAIN_ID", "0"),
                options=ready.get("options"),
                controller_sha256=hashlib.sha256(CONTROLLER_SOURCE.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    # ---- ROS 节点、发布器与交互标记 ----
    rclpy.init()
    node = rclpy.create_node("cost_mppi_full_terrain_interactive")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def publisher(kind, name):
        """按命名空间创建带持久 QoS 的 ROS 发布器。"""
        return node.create_publisher(kind, PREFIX + "/" + name, qos)

    cost_pub = publisher(PointCloud2, "cost")
    geometry_pub = publisher(PointCloud2, "geometry")
    trace_pub = publisher(PathMsg, "trace")
    predicted_pub = publisher(PathMsg, "prediction")
    candidate_pub = publisher(MarkerArray, "candidates")
    marker_pub = publisher(MarkerArray, "state")
    status_pub = publisher(String, "status")
    odom_pub = publisher(Odometry, "odom")
    command_pub = publisher(TwistStamped, "command")
    goal_pub = publisher(String, "goal_record")
    tf = TransformBroadcaster(node)
    header = Header(frame_id="world", stamp=node.get_clock().now().to_msg())
    cost_pub.publish(slice_message(cloud, header))
    geometry_pub.publish(slice_message(geometry, header))
    state = dict(
        position=args.start,
        velocity=[0.0, 0.0],
        yaw=0.0,
        yaw_rate=0.0,
        command=[0.0, 0.0, 0.0],
        predicted=[args.start],
        virtual_time=0.0,
        status="waiting_goal",
        epoch=ready["epoch"],
        active=False,
    )
    trace = [list(args.start)]
    sequence = 0
    pending = {}
    future = None
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="virtual_mpc")
    solver_times = []
    ipc_times = []
    timing_log = (folder / "timing_samples.jsonl").open("a", buffering=1)
    server = InteractiveMarkerServer(node, PREFIX + "/controls")
    menu = MenuHandler()

    # ---- 交互标记与请求回调 ----
    def pose(xyz):
        """构造交互标记使用的单位朝向 Pose。"""
        p = Pose(position=Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])))
        p.orientation.w = 1.0
        return p

    def request(action):
        """登记一次 cancel/reset 请求并递增序号。"""
        nonlocal pending, sequence
        sequence += 1
        pending = dict(action=action, seq=sequence)

    menu.insert("Cancel and brake", callback=lambda _: request("cancel"))
    menu.insert("Reset virtual robot", callback=lambda _: request("reset"))
    goal_marker = InteractiveMarker(name="goal", description="GOAL | drag XY, release to move", scale=2.0)
    goal_marker.header.frame_id = "world"
    goal_marker.pose = pose([args.start[0] - 1.5, args.start[1] - 2.5, z])
    ball = Marker(type=Marker.SPHERE)
    ball.pose.orientation.w = 1.0
    ball.scale.x = ball.scale.y = ball.scale.z = 0.5
    ball.color = ColorRGBA(r=1.0, g=0.15, b=0.65, a=1.0)
    plane_control = InteractiveMarkerControl(
        name="drag_xy",
        interaction_mode=InteractiveMarkerControl.MOVE_PLANE,
        always_visible=True,
        markers=[ball],
    )
    plane_control.orientation.y = -(2**-0.5)
    plane_control.orientation.w = 2**-0.5
    goal_marker.controls.append(plane_control)
    for name, q in [("x", (0.0, 0.0, 0.0, 1.0)), ("y", (0.0, 0.0, 2**-0.5, 2**-0.5))]:
        c = InteractiveMarkerControl(
            name="move_" + name,
            interaction_mode=InteractiveMarkerControl.MOVE_AXIS,
            orientation_mode=InteractiveMarkerControl.FIXED,
        )
        c.orientation.x, c.orientation.y, c.orientation.z, c.orientation.w = q
        goal_marker.controls.append(c)

    def feedback(message):
        """处理 RViz 目标标记释放事件并提交新目标。"""
        nonlocal pending, sequence
        if message.event_type != InteractiveMarkerFeedback.MOUSE_UP:
            return
        p = message.pose.position
        goal = [float(p.x), float(p.y), z]
        sequence += 1
        pending = dict(action="step", goal=goal, seq=sequence)
        server.setPose("goal", pose(goal))
        server.applyChanges()
        goal_pub.publish(String(data=json.dumps(dict(seq=sequence, goal=goal, from_odom=state["position"]))))
        node.get_logger().info(f'Goal {sequence}: {goal}, odom={state["position"]}')

    server.insert(goal_marker, feedback_callback=feedback)
    menu.apply(server, "goal")
    server.applyChanges()

    # An isolated text control input also supports repeatable smoke checks.
    def control(message):
        """处理文本控制话题中的 reset/cancel/goal 请求。"""
        nonlocal pending, sequence
        value = json.loads(message.data)
        if value.get("action") in ("reset", "cancel"):
            request(value["action"])
        elif "goal" in value:
            sequence += 1
            goal = [float(value["goal"][0]), float(value["goal"][1]), z]
            pending = dict(action="step", goal=goal, seq=sequence)
            server.setPose("goal", pose(goal))
            server.applyChanges()

    node.create_subscription(String, PREFIX + "/control", control, 10)

    def transact(message):
        """与虚拟数值 worker 做一次 JSON 请求/响应。"""
        ipc_start = perf_counter()
        worker.stdin.write(json.dumps(message) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError("Numerical worker exited")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        result["ipc_roundtrip_ms"] = 1000 * (perf_counter() - ipc_start)
        return result

    def marker(ns, index, kind, xyz, color):
        """构造带颜色和位姿的 RViz Marker。"""
        m = Marker(header=header, ns=ns, id=index, type=kind, pose=pose(xyz))
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=1.0)
        return m

    # ---- 虚拟控制节拍 ----
    def tick():
        """虚拟时间节拍：推进状态、发布预测/轨迹/诊断。"""
        nonlocal state, future, pending, trace
        if future is not None and future.done():
            try:
                state = future.result()
                if state.get("compute_ms", 0.0) > 0.0:
                    solver_times.append(state["compute_ms"])
                    ipc_times.append(state["ipc_roundtrip_ms"])
                    timing_log.write(
                        json.dumps(
                            dict(
                                solver_ms=state["compute_ms"],
                                ipc_ms=state["ipc_roundtrip_ms"],
                                goal_seq=state["goal_seq"],
                                status=state["status"],
                                timings=state.get("timings"),
                            )
                        )
                        + "\n"
                    )
                if solver_times:
                    state["latency_summary"] = dict(
                        samples=len(solver_times),
                        solver_p50_ms=float(np.median(solver_times[-500:])),
                        solver_p95_ms=float(np.percentile(solver_times[-500:], 95)),
                        ipc_p95_ms=float(np.percentile(ipc_times[-500:], 95)),
                    )
                if pending.get("action") == "reset":
                    trace = []
                if not trace or np.linalg.norm(np.array(trace[-1]) - state["position"]) > 1e-5:
                    trace.append(state["position"])
            except Exception as error:
                state["status"] = "worker_error: " + str(error)
                node.get_logger().error(state["status"])
            future = None
        # 1) 取回上一轮结果并提交下一轮
        if future is None:
            message = pending or dict(action="step")
            pending = {}
            if message.get("action") == "reset":
                trace = [list(args.start)]
            future = pool.submit(transact, message)
        # 2) 发布虚拟 odom、TF 与命令
        h = Header(frame_id="world", stamp=node.get_clock().now().to_msg())
        p = state["position"]
        yaw = state["yaw"]
        qz = math.sin(yaw / 2)
        qw = math.cos(yaw / 2)
        odom = Odometry(header=h, child_frame_id="cost_mppi_virtual_body")
        odom.pose.pose = pose(p)
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = state["command"][0]
        odom.twist.twist.linear.y = state["command"][1]
        odom.twist.twist.angular.z = state["yaw_rate"]
        odom_pub.publish(odom)
        transform = TransformStamped(header=h, child_frame_id="cost_mppi_virtual_body")
        (
            transform.transform.translation.x,
            transform.transform.translation.y,
            transform.transform.translation.z,
        ) = map(float, p)
        transform.transform.rotation = odom.pose.pose.orientation
        tf.sendTransform(transform)
        command = TwistStamped(header=Header(frame_id="cost_mppi_virtual_body", stamp=h.stamp))
        command.twist = odom.twist.twist
        command_pub.publish(command)
        trace_pub.publish(path_message(np.asarray(trace)[:: max(1, len(trace) // 5000)], h))
        predicted_pub.publish(path_message(np.asarray(state["predicted"]), h))
        body = marker("robot", 0, Marker.SPHERE, p, (0.95, 0.95, 1.0))
        body.scale.x = body.scale.y = body.scale.z = 0.4
        direction = marker("velocity", 0, Marker.ARROW, [0, 0, 0], (1.0, 0.75, 0.1))
        v = state["velocity"]
        direction.points = [
            Point(x=float(p[0]), y=float(p[1]), z=float(p[2] + 0.2)),
            Point(x=float(p[0] + 2 * v[0]), y=float(p[1] + 2 * v[1]), z=float(p[2] + 0.2)),
        ]
        direction.scale.x = 0.08
        direction.scale.y = 0.15
        direction.scale.z = 0.25
        if np.linalg.norm(v) < 1e-5:
            direction.action = Marker.DELETE
        label = marker(
            "robot_label", 0, Marker.TEXT_VIEW_FACING, np.asarray(p) + [0, 0, 1.0], (0.95, 0.95, 0.95)
        )
        label.scale.z = 0.45
        label.text = (
            f'MPPI | {state["status"]}\n'
            f'vx={state["command"][0]:+.2f}, vy={state["command"][1]:+.2f} | '
            f'solve={state.get("compute_ms",0.):.1f}ms | valid={state.get("valid_samples",0)}\n'
            f'P50/P95={state.get("latency_summary",{}).get("solver_p50_ms",0.):.1f}/'
            f'{state.get("latency_summary",{}).get("solver_p95_ms",0.):.1f}ms'
        )
        marker_pub.publish(MarkerArray(markers=[body, direction, label]))
        # 3) 发布候选轨迹与评分标签
        proposals = [Marker(action=Marker.DELETEALL)]
        colors = [(1.0, 0.55, 0.05), (0.05, 0.8, 0.8), (0.8, 0.2, 0.8)]
        for index, candidate in enumerate(state.get("candidates", [])):
            line = marker("mppi_candidate", index, Marker.LINE_STRIP, [0, 0, 0], colors[index])
            line.scale.x = 0.06 if candidate["selected"] else 0.025
            line.points = [Point(x=float(a), y=float(b), z=float(c + 0.06)) for a, b, c in candidate["path"]]
            proposals.append(line)
            text = marker(
                "mppi_score",
                index,
                Marker.TEXT_VIEW_FACING,
                np.asarray(candidate["path"][-1]) + [0, 0, 0.3 + index * 0.15],
                colors[index],
            )
            text.scale.z = 0.14
            text.text = (
                f"G{candidate['group']} | J={candidate['score']:.2f} | L={candidate['length']:.2f}m\n"
                f"risk={candidate['mean_risk']:.2f} | dmin={candidate['min_risk_distance']:.2f}m | dG={candidate['goal_progress']:.2f}m"
            )
            proposals.append(text)
        candidate_pub.publish(MarkerArray(markers=proposals))
        status_pub.publish(String(data=json.dumps(state, allow_nan=False)))
        temp = folder / "status.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(folder / "status.json")

    node.create_timer(0.1, tick)
    config = yaml.safe_load((ROOT / "planner/learning_planner/neupan/visualization/preview.rviz").read_text())
    manager = config["Visualization Manager"]
    displays = [manager["Displays"][0]]
    template_cloud = manager["Displays"][1]
    template_path = manager["Displays"][2]
    c = copy.deepcopy(template_cloud)
    c.update(Name="Complete terrain cost at fixed height", Alpha=0.95)
    c["Topic"]["Value"] = PREFIX + "/cost"
    c["Min Color"] = "35; 200; 95"
    c["Max Color"] = "245; 45; 40"
    c["Size (m)"] = 0.095
    displays.append(c)
    c = copy.deepcopy(template_cloud)
    c.update(Name="All GT surfaces (optional)", Enabled=False, Alpha=0.2)
    c["Topic"]["Value"] = PREFIX + "/geometry"
    c["Style"] = "Points"
    c["Size (Pixels)"] = 2
    displays.append(c)
    for name, topic, color in [
        ("Actual virtual trace", "trace", "40; 210; 255"),
        ("MPC horizon", "prediction", "255; 195; 55"),
    ]:
        d = copy.deepcopy(template_path)
        d.update(Name=name, Color=color)
        d["Topic"]["Value"] = PREFIX + "/" + topic
        d["Offset"]["Z"] = 0.03
        d["Line Width"] = 0.09
        displays.append(d)
    displays.append(
        dict(
            Class="rviz_default_plugins/MarkerArray",
            Name="Virtual odom and velocity",
            Enabled=True,
            Topic={"Value": PREFIX + "/state", "Durability Policy": "Transient Local"},
        )
    )
    displays.append(
        dict(
            Class="rviz_default_plugins/InteractiveMarkers",
            Name="Drag GOAL XY",
            Enabled=True,
            **{
                "Interactive Markers Namespace": PREFIX + "/controls",
                "Show Descriptions": True,
                "Show Visual Aids": True,
                "Enable Transparency": True,
                "Value": True,
            },
        )
    )
    displays.append(
        dict(
            Class="rviz_default_plugins/MarkerArray",
            Name="MPPI candidates and scores",
            Enabled=True,
            Topic={"Value": PREFIX + "/candidates", "Durability Policy": "Transient Local"},
        )
    )
    manager["Displays"] = displays
    manager["Global Options"]["Fixed Frame"] = "world"
    center = np.mean(np.asarray(metadata["extent"]), axis=0)
    manager["Views"]["Current"].update(
        Distance=65.0,
        Pitch=1.35,
        Yaw=1.57,
        **{"Focal Point": dict(X=float(center[0]), Y=float(center[1]), Z=0.2)},
    )
    config["Window Geometry"].update(Width=1350, Height=1000, X=30, Y=30)
    config_path = folder / "full_terrain_interactive.rviz"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    viewer = subprocess.Popen(["rviz2", "-d", str(config_path)])
    (folder / "rviz.pid").write_text(str(viewer.pid) + "\n")
    print(f"Interactive RViz PID={viewer.pid}; fixed Z={z}; frame=world; prefix={PREFIX}", flush=True)
    try:
        while rclpy.ok() and viewer.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait(timeout=5)
        server.shutdown()
        pool.shutdown(wait=False)
        worker.terminate()
        worker.wait(timeout=5)
        worker_log.close()
        timing_log.close()
        np.savez_compressed(folder / "latest_trace.npz", position=np.asarray(trace))
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    """命令行入口：解析参数并启动交互式虚拟验证。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--python", type=Path, default=Path("/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python"))
    p.add_argument("--groups", type=int, choices=[1, 8], default=8)
    p.add_argument("--start", type=float, nargs=3, default=[1.8013242125, 4.7978769976, 0.45])
    a = p.parse_args()
    run(a)


if __name__ == "__main__":
    main()
