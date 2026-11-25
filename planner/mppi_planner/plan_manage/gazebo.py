"""Gazebo MPPI FSM with independent C++ execution and visualization.

Usage: ./Entrance/shell/total_terminal.sh --planner costnav-mppi --flight-type 4
Input is the existing online /entry/local/cost_cloud, not a GT map.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import monotonic, monotonic_ns

import numpy as np

from planner.mppi_planner.traj_utils.coordinates import odom_values, rotation
from planner.mppi_planner.path_searching.global_reference import (
    GlobalReference,
    load_options,
    path_message_is_current,
    path_points_world,
)
from common.visualization.planner_messages import path_message

from planner.mppi_planner.plan_manage.resources import ROOT, FROZEN

PREFIX = "/entry/mppi"


def command_gate(enabled, paused, result, version, sim, wall, result_wall, disabled_reason):
    """Expose exactly why the command gate suppresses a solver result."""
    if not enabled:
        return disabled_reason
    if paused:
        return "paused"
    if result.get("version") != version:
        return "waiting_current_goal_result"
    if sim - result.get("request_time", -1e6) > 0.35:
        return "result_sim_timeout"
    if wall - result_wall > 2.0:
        return "result_wall_timeout"
    return "publish_result"


def cost_control_timing(result, timing, published_ns, status_ns):
    """把 cost 回调、worker、命令发布等时间戳整理成时延诊断。"""
    if timing is None or timing["cost"] is None:
        return None
    cost = timing["cost"]
    ready, submitted = cost["ready_ns"], timing["submitted_ns"]
    previous = cost["previous_job"] or {}
    reaped = max(ready, min(submitted, previous.get("reaped_ns", ready)))
    old_return = max(ready, min(reaped, previous.get("return_ns", reaped)))
    returned = timing["completion"]["return_ns"]
    ns = 1e6
    return dict(
        cost_version=result["cost_version"],
        scan_stamp=cost["scan_stamp"],
        points=cost["points"],
        npy_write_ms=(cost["saved_ns"] - cost["write_ns"]) / ns,
        npy_read_ms=result.get("npy_read_ms", 0.0),
        cost_callback_ms=(ready - cost["received_ns"]) / ns,
        waiting_old_task_ms=(reaped - ready) / ns,
        waiting_old_worker_ms=(old_return - ready) / ns,
        waiting_old_reap_ms=(reaped - old_return) / ns,
        ready_to_submit_ms=(submitted - reaped) / ns,
        thread_dispatch_ms=(timing["worker_start_ns"] - submitted) / ns,
        worker_roundtrip_ms=(returned - timing["worker_start_ns"]) / ns,
        worker_map_prepare_ms=result.get("prepare_ms"),
        mppi_solve_ms=result.get("total_ms"),
        worker_return_to_cmd_ms=(published_ns - returned) / ns,
        worker_response_decode_ms=(timing["decode_end_ns"] - returned) / ns,
        worker_done_to_tick_ms=(timing["completion"]["reaped_ns"] - timing["decode_end_ns"]) / ns,
        tick_to_cmd_ms=(published_ns - timing["completion"]["reaped_ns"]) / ns,
        cmd_to_status_publish_ms=(status_ns - published_ns) / ns,
        cost_to_cmd_ms=(published_ns - cost["received_ns"]) / ns,
    )


def run(args):
    """Gazebo 在线主循环：接收 odom/cost/goal，调度 worker 并发布控制。"""
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.impl.implementation_singleton import rclpy_implementation
    from rclpy.clock import Clock, ClockType
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from control_input_msgs.msg import Inputs
    from geometry_msgs.msg import Point, Pose, PoseStamped, Twist
    from nav_msgs.msg import Odometry, Path as PathMsg
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header, ColorRGBA, String
    from std_srvs.srv import Trigger
    from visualization_msgs.msg import Marker, MarkerArray

    # ---- 全局参考、输出目录与日志 ----
    reference_options = load_options(args.config)
    reference = GlobalReference()
    reference_file = None
    reference_error = None
    cancel_stamp = -1
    pending_global_path = None
    last_reference_stamp = -1
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = (output / "worker.log").open("a")
    # The SCAN/Unitree environment loads its C++ libtorch. The numerical
    # worker must instead use the version bundled with its Python environment.
    # ---- 启动常驻数值 worker ----
    worker_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"):
        worker_env.pop(key, None)
    worker_env["PYTHONPATH"] = str(ROOT)
    worker = subprocess.Popen(
        [
            args.python,
            "-u",
            "-m",
            "planner.mppi_planner.plan_manage.physical_worker",
            "--output",
            str(output),
            "--cost-limit",
            str(args.cost_limit),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
        bufsize=1,
        env=worker_env,
    )
    (output / "worker.pid").write_text(str(worker.pid) + "\n")
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f'Physical MPPI worker failed initialization. See {output / "worker.log"}')
    ready = json.loads(line)
    if not ready.get("ready"):
        raise RuntimeError("Physical MPPI worker failed initialization")
    # ---- ROS 节点、发布器与线程池 ----
    rclpy.init()
    node = Node("mppi_gazebo", parameter_overrides=[Parameter("use_sim_time", value=True)])
    durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    # C++ execution is the only /cmd_vel owner. RViz is a separate process.
    plan_pub = node.create_publisher(String, PREFIX + '/plan', durable)
    context_pub = node.create_publisher(String, PREFIX + '/context', durable)
    global_reference_pub = node.create_publisher(String, PREFIX + '/global_reference', durable)
    cancel_pub = node.create_publisher(Header, '/scan/planning/cancel_goal', durable)
    from planner.mppi_planner.plan_manage.native_runtime import binaries
    native = binaries()
    children = [subprocess.Popen([str(native[name]), '--ros-args', '-p', 'use_sim_time:=true',
                 '-p', 'output:='+str(output)], stdout=log, stderr=log)
                for name in ('mppi_trajectory_server', 'mppi_visualization_node')]
    (output/'runtime_processes.json').write_text(json.dumps(dict(
        trajectory_server_pid=children[0].pid, visualization_pid=children[1].pid,
        binaries={k:str(v) for k,v in native.items()}), indent=2))
    pool = ThreadPoolExecutor(max_workers=1)
    journal = (output / "planner_responses.jsonl").open("a", buffering=1)
    latency_journal = (output / "fsm_timing.jsonl").open("a", buffering=1)
    cost_timing = None
    active_timing = result_timing = None
    logged_cost_version = 0
    observed = dict(
        odom=None,
        wall=0.0,
        enabled=False,
        paused=False,
        cost_path=None,
        cost_version=0,
        cost_wall=0.0,
        cost_stamp=0.0,
        cost_digest=None,
        cost_frame=None,
    )
    goal = None
    last_goal = None
    version = 0
    future = None
    last_request = -1.0
    goal_stamp = -1
    result = {}
    result_wall = 0.0
    command = np.zeros(3)
    acceleration = [0.0, 0.0]
    execution_feedback = {}
    plan_counter = 0
    latencies = []
    arrived_since = None
    phase = "waiting_odom"
    last_record = -1.0

    # ---- 回调与状态辅助函数 ----
    def pose(xyz):
        """构造世界系下朝向为单位的 ROS Pose。"""
        value = Pose()
        value.position.x, value.position.y, value.position.z = map(float, xyz)
        value.orientation.w = 1.0
        return value

    def publish_reference():
        """把当前全局参考路径发布到 RViz。"""
        points = [] if reference.points is None else reference.points.tolist()
        global_reference_pub.publish(String(data=json.dumps(dict(points=points, version=reference.version))))

    def clear_reference():
        """清空全局参考及相关状态并刷新显示。"""
        nonlocal reference_file, reference_error, pending_global_path
        reference.clear()
        reference_file = None
        reference_error = None
        pending_global_path = None
        publish_reference()

    def odometry(message):
        """缓存世界系 odom 消息与到达时间。"""
        if message.header.frame_id != "world":
            return
        observed.update(odom=message, wall=monotonic())

    node.create_subscription(Odometry, "/Odometry_gazebo", odometry, qos_profile_sensor_data)

    def cloud_update(message):
        """接收在线 cost 点云，保存快照并记录版本/时序。"""
        nonlocal cost_timing
        received_ns = monotonic_ns()
        if message.header.frame_id != "world":
            return
        observed["cost_wall"] = monotonic()
        observed["cost_stamp"] = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        observed["cost_frame"] = message.header.frame_id
        if not message.width * message.height:
            observed["cost_path"] = None
            observed["cost_digest"] = None
            observed["cost_version"] += 1
            cost_timing = None
            return
        digest = hashlib.blake2b(bytes(message.data), digest_size=16).hexdigest()
        if digest == observed["cost_digest"]:
            return
        from sensor_msgs_py import point_cloud2

        values = point_cloud2.read_points_numpy(
            message, field_names=["x", "y", "z", "trav_cost"], skip_nans=True
        )
        observed["cost_version"] += 1
        path = output / f'cost_{observed["cost_version"]}.npy'
        points = np.asarray(values, dtype=np.float32).reshape(-1, 4)
        write_ns = monotonic_ns()
        np.save(path, points)
        saved_ns = monotonic_ns()
        observed["cost_path"] = str(path)
        observed["cost_digest"] = digest
        # Keep the current and in-flight snapshot plus a small tail.
        for old in output.glob("cost_*.npy"):
            if int(old.stem.split("_")[1]) < observed["cost_version"] - 3:
                old.unlink(missing_ok=True)
        cost_timing = dict(
            received_ns=received_ns,
            ready_ns=monotonic_ns(),
            write_ns=write_ns,
            saved_ns=saved_ns,
            previous_job=None if active_timing is None else active_timing["completion"],
            scan_stamp=observed["cost_stamp"],
            points=len(points),
        )

    node.create_subscription(PointCloud2, "/entry/local/cost_cloud", cloud_update, durable)

    def mode(message):
        """处理键盘模式：使能、暂停或复位规划。"""
        if message.command == 7:
            observed["enabled"] = True
        elif message.command in (1, 2):
            observed["enabled"] = False
        elif message.command == 11 and observed["enabled"]:
            observed["paused"] = not observed["paused"]

    node.create_subscription(Inputs, "/control_input", mode, 10)

    def cancel(reason="cancelled", notify=True):
        """取消当前目标、清空轨迹并进入停车状态。"""
        nonlocal goal, version, phase, arrived_since, command, acceleration
        nonlocal cancel_stamp
        goal = None
        version += 1
        phase = reason
        arrived_since = None
        command = np.zeros(3)
        acceleration = [0.0, 0.0]
        cancel_stamp = node.get_clock().now().nanoseconds
        clear_reference()
        if notify:
            cancel_pub.publish(Header(frame_id="world", stamp=node.get_clock().now().to_msg()))

    def cancelled(message):
        """响应 SCAN 的取消消息并触发本地取消。"""
        stamp = message.stamp.sec * 1000000000 + message.stamp.nanosec
        if goal is not None and stamp >= goal_stamp:
            cancel(notify=False)

    node.create_subscription(Header, "/scan/planning/cancel_goal", cancelled, durable)

    def cancel_service(request, response):
        """ROS Trigger 服务：取消当前 MPPI 任务。"""
        cancel()
        response.success = True
        response.message = "MPPI goal cancelled"
        return response

    node.create_service(Trigger, "/entry/navigation/cancel_goal", cancel_service)

    def submit(xyz, from_path=False):
        """提交人工/滚动目标并递增求解版本。"""
        nonlocal goal, last_goal, version, phase, arrived_since
        if not np.isfinite(xyz).all():
            return False
        new_goal = list(map(float, xyz))
        if goal is not None and np.linalg.norm(np.asarray(goal) - new_goal) < 0.01:
            return False
        goal = new_goal
        last_goal = list(goal)
        version += 1
        phase = "planning"
        arrived_since = None
        if reference_options.reference_mode == "global_path" and not from_path:
            clear_reference()
            phase = "waiting_global_path"
        node.get_logger().info(f"MPPI goal {version}: {goal}")
        return True

    def external_goal(message):
        """处理外部目标话题，必要时转换为世界系目标。"""
        nonlocal goal_stamp
        if message.header.frame_id in ("", "world"):
            p = message.pose.position
            if submit([p.x, p.y, p.z]):
                goal_stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec

    for topic in ("/mppi/goal", "/goal_pose", "/scan/goal"):
        node.create_subscription(PoseStamped, topic, external_goal, 10)

    if reference_options.reference_mode == "global_path":
        from tf2_ros import Buffer, TransformListener, TransformException
        from rclpy.time import Time
        from common.io import atomic_npy

        tf_buffer = Buffer(node=node)
        # The listener must live as long as the node's global-path callbacks.
        node.tf_listener = TransformListener(tf_buffer, node)

        def global_path(message):
            """接收全局路径，投影/校验并更新滚动参考目标。"""
            nonlocal reference_file, reference_error, goal_stamp, pending_global_path, last_reference_stamp
            stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
            if not path_message_is_current(
                stamp, goal_stamp, cancel_stamp, goal is not None, last_reference_stamp
            ):
                if pending_global_path is message:
                    pending_global_path = None
                return
            try:
                points = path_points_world(
                    message,
                    lambda frame, when: tf_buffer.lookup_transform(
                        "world", frame, Time.from_msg(when)
                    ).transform,
                )
                if not reference.set(points, expected_goal=goal):
                    reference_error = None
                    pending_global_path = None
                    last_reference_stamp = max(last_reference_stamp, stamp)
                    return
                if goal is None:
                    submit(reference.points[-1], from_path=True)
                    goal_stamp = stamp
                reference_file = str(output / f"global_reference_{reference.version}.npy")
                atomic_npy(reference_file, reference.points)
                reference_error = None
                pending_global_path = None
                last_reference_stamp = max(last_reference_stamp, stamp)
                publish_reference()
                node.get_logger().info(f"Global path {reference.version}: {len(reference.points)} points")
            except TransformException as error:
                pending_global_path = message
                reference_error = str(error)
            except Exception as error:
                pending_global_path = None
                reference_error = str(error)
                node.get_logger().warning("Global path rejected: " + reference_error)

        node.create_subscription(PathMsg, reference_options.global_path_topic, global_path, durable)
        node.create_timer(
            0.2,
            lambda: global_path(pending_global_path) if pending_global_path is not None else None,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )

    publish_reference()

    # ---- 与数值 worker 的同步 IPC ----
    def transact(request, timing):
        """把请求发送给常驻数值 worker 并读取结果。"""
        timing["worker_start_ns"] = monotonic_ns()
        worker.stdin.write(json.dumps(request) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
        timing["completion"]["return_ns"] = monotonic_ns()
        if not line:
            raise RuntimeError("Physical worker exited")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        timing["decode_end_ns"] = monotonic_ns()
        response["ipc_ms"] = (timing["decode_end_ns"] - timing["worker_start_ns"]) / 1e6
        response["request_time"] = request["time"]
        return response

    # ---- Completion events, context and independent C++ execution ----
    def execution_update(message):
        nonlocal execution_feedback
        execution_feedback = json.loads(message.data)

    node.create_subscription(String, PREFIX+'/execution', execution_update, 1)

    def arrived(message):
        event=json.loads(message.data)
        if goal is not None and event.get('version')==version:
            cancel('goal_reached')
            publish_context()
    node.create_subscription(String, PREFIX+'/arrival', arrived, 1)

    def publish_context():
        fresh = observed['odom'] is not None and monotonic()-observed['wall']<1.
        context=dict(ready=True, source='online_trav_cost', version=version, goal=goal,
            last_goal=last_goal, phase=phase, epoch=ready['epoch'], enabled=observed['enabled'],
            execution_paused=observed['paused'], cost_fresh=observed['cost_path'] is not None and monotonic()-observed['cost_wall']<=2.,
            cost_version=observed['cost_version'], cost_frame=observed['cost_frame'],
            map_ready=result.get('map_ready',False), odom_fresh=fresh,
            reference_mode=reference_options.reference_mode, global_path_topic=reference_options.global_path_topic,
            reference_version=reference.version, waiting_global_path=goal is not None and reference_options.reference_mode=='global_path' and reference_file is None,
            global_path_error=reference_error, worker_in_flight=future is not None, cost_limit=args.cost_limit)
        context_pub.publish(String(data=json.dumps(context,allow_nan=False)))

    def collect():
        nonlocal future, active_timing, result, result_wall, acceleration, plan_counter, phase
        if future is None or not future.done():
            return
        timing=active_timing
        timing['completion']['reaped_ns']=monotonic_ns()
        try:
            response=future.result()
            accepted=response['version']==version
            event=dict(plan_id=plan_counter+1, accepted=accepted, version=response['version'],
                cost_version=response['cost_version'], status=response['status'], request_time=response['request_time'],
                mppi_timings=response.get('timings',{}), solve_ms=response.get('total_ms',0.),
                worker_ms=response.get('worker_ms',0.), prepare_ms=response.get('prepare_ms',0.))
            if accepted:
                result=response;result_wall=monotonic();acceleration=response['acceleration']
                plan_counter+=1;response['plan_id']=plan_counter
                runtime_timing={k:v for k,v in timing.items() if k!='completion'}
                runtime_timing.update(timing['completion'])
                runtime_timing['sent_ns']=monotonic_ns()
                response['runtime_timing']=runtime_timing
                plan_pub.publish(String(data=json.dumps(response,allow_nan=False)))
                event['runtime_timing']=runtime_timing
            journal.write(json.dumps(event,allow_nan=False)+'\n')
        except Exception as error:
            phase='worker_error: '+str(error)
            node.get_logger().error(phase)
        future=None;active_timing=None
        publish_context()
        tick()  # Start the next eligible request without a 50ms polling delay.

    completed=node.create_guard_condition(collect)
    def signal_done(_):
        try:
            if rclpy.ok(context=node.context):completed.trigger()
        except (RuntimeError,rclpy_implementation.RCLError):
            pass

    def tick():
        nonlocal future, active_timing, last_request, phase
        began=monotonic_ns()
        for child in children:
            if child.poll() is not None:raise RuntimeError('C++ runtime exited; see '+str(output/'worker.log'))
        sim=node.get_clock().now().nanoseconds*1e-9
        odom=observed['odom']
        fresh=odom is not None and monotonic()-observed['wall']<1.
        cost_fresh=observed['cost_path'] is not None and monotonic()-observed['cost_wall']<=2.
        enabled=observed['enabled'] and fresh and cost_fresh
        values=odom_values(odom) if odom is not None else None
        if values is not None:
            q=odom.pose.pose.orientation
            if rotation([q.x,q.y,q.z,q.w])[2,2]<=math.cos(.8) or values['position'][2]<.18:
                enabled=False;phase='robot_pose_invalid'
        if not fresh:phase='waiting_odom'
        elif not observed['enabled']:phase='waiting_RL_mode_7'
        elif not cost_fresh:phase='waiting_online_cost'
        if enabled and future is None and sim-last_request>=.095:
            values['acceleration']=execution_feedback.get('acceleration_world',acceleration)
            stamp=odom.header.stamp.sec+odom.header.stamp.nanosec*1e-9
            request=dict(state=values, goal=goal, version=version, time=sim,state_stamp=stamp,
                execution=execution_feedback, cost_path=observed['cost_path'],cost_version=observed['cost_version'],
                execution_paused=observed['paused'])
            if reference_options.reference_mode=='global_path':
                request.update(reference_mode='global_path',reference_version=reference.version,
                    global_lookahead_m=reference_options.global_lookahead_m,
                    reference=None if reference_file is None else dict(path=reference_file,version=reference.version))
            active_timing=dict(cost=cost_timing,submitted_ns=monotonic_ns(),completion={})
            future=pool.submit(transact,request,active_timing);last_request=sim
            future.add_done_callback(signal_done)
        publish_context()
        latency_journal.write(json.dumps(dict(sim_time=sim,fsm_wall_ms=(monotonic_ns()-began)/1e6,
            worker_in_flight=future is not None))+'\n')

    node.create_timer(.05,tick,clock=Clock(clock_type=ClockType.STEADY_TIME))
    publish_context()
    # Use the exact Light layout. The original bridge owns its interactive marker.
    rviz_path = ROOT / "Entrance/config/local_cost.rviz"
    viewer = subprocess.Popen(["rviz2", "-d", str(rviz_path)]) if args.rviz else None
    (output / "session.json").write_text(
        json.dumps(
            dict(
                mode="Gazebo physical A1, measured odom",
                source="online_trav_cost",
                cost_topic="/entry/local/cost_cloud",
                flight_type=4,
                planner="costnav-mppi",
                execution_backend="cpp_timed_sequence",
                visualization_backend="cpp_independent",
                execution_frequency_hz=20., visualization_frequency_hz=2.,
                reference_options=reference_options.__dict__,
                reference_config=str(args.config.resolve()),
                rviz_config=str(rviz_path),
                start_attachment_m=1.0,
                checkpoint_sha256=hashlib.sha256((FROZEN / "epoch_30.pt").read_bytes()).hexdigest(),
                **ready,
            ),
            indent=2,
        )
    )
    node.get_logger().info("Physical MPPI ready. Mode 2, 2, 7, then drag GOAL or publish /mppi/goal.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # ROS installs SIGINT handling that may invalidate the context before
        # spin returns. Cleanup must still reap the owned worker and viewer.
        if rclpy.ok(context=node.context):
            try:
                observed["enabled"] = False
                publish_context()
            except rclpy_implementation.RCLError:
                pass
        if viewer is not None and viewer.poll() is None:
            viewer.terminate()
        for child in children:
            if child.poll() is None:child.send_signal(__import__('signal').SIGINT)
        for child in children:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        worker.terminate()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait(timeout=5)
        latency_journal.close()
        journal.close()
        log.close()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    """命令行入口：解析参数并启动 Gazebo MPPI 主循环。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default="/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python")
    parser.add_argument("--rviz", action="store_true")
    parser.add_argument("--cost-limit", type=float, default=0.8)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "Entrance/config/local_planners.yaml",
        help="Shared planner wiring and optional mppi global-reference settings",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
