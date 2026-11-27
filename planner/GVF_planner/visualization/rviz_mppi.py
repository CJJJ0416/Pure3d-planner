"""RViz layers for the velocity rollouts produced by the online GVF MPPI."""

import math

import numpy as np
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

TOPIC_ROOT = "/scan/gvf/mppi_viz"
LAYERS = ("terrain", "reference", "seeds", "round1", "round2", "selected", "heading")
_LIVE_PERIOD = 0.25


def _point(xyz):
    return Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))


def _marker(header, namespace, shape, color, scale, *, action=Marker.ADD):
    marker = Marker(header=header, ns=namespace, type=shape, action=action)
    marker.pose.orientation.w = 1.0
    marker.color = ColorRGBA(r=float(color[0]), g=float(color[1]), b=float(color[2]), a=float(color[3]))
    marker.scale.x, marker.scale.y, marker.scale.z = map(float, scale)
    return marker


def _line(header, namespace, xyz, color, width):
    marker = _marker(header, namespace, Marker.LINE_STRIP, color, (width, 0.0, 0.0))
    marker.points = [_point(p) for p in xyz]
    return marker


def _ball(header, namespace, xyz, color, diameter):
    marker = _marker(header, namespace, Marker.SPHERE, color, (diameter,) * 3)
    marker.pose.position = _point(xyz)
    return marker


def _arrow(header, namespace, position, yaw, color, height):
    start = position + [0.0, 0.0, height]
    end = start + [0.44 * math.cos(yaw), 0.44 * math.sin(yaw), 0.0]
    marker = _marker(header, namespace, Marker.ARROW, color, (0.023, 0.072, 0.09))
    marker.points = [_point(start), _point(end)]
    return marker


def _terrain(graph, reference, body_height, header):
    points = graph.tomo.cloud()
    ground = reference[:, 2] - body_height
    points = points[(points[:, 2] >= ground.min() - 0.42) & (points[:, 2] <= ground.max() + 0.42)]
    _, unique = np.unique(np.round(points[:, :3], 3), return_index=True, axis=0)
    points = points[unique[:: max(1, int(np.ceil(len(unique) / 4500)))]]
    palette = np.array([[0.13, 0.64, 0.63], [0.32, 0.72, 0.46], [0.96, 0.76, 0.24], [0.87, 0.24, 0.26]])
    colors = np.column_stack([np.interp(points[:, 3], (0.0, 0.35, 0.65, 0.9), rgb) for rgb in palette.T])
    marker = _marker(
        header,
        "observed A",
        Marker.CUBE_LIST,
        (1.0, 1.0, 1.0, 1.0),
        (graph.tomo.resolution * 0.73, graph.tomo.resolution * 0.73, 0.028),
    )
    marker.points = [_point(p) for p in points]
    marker.colors = [ColorRGBA(r=float(r), g=float(g), b=float(b), a=0.82) for r, g, b in colors]
    return [marker]


def _rollouts(header, batch, color):
    traces, scores = batch
    markers = []
    for label, mask, rgba, limit in (
        ("valid", np.isfinite(scores), color, 48),
        ("rejected", ~np.isfinite(scores), (0.59, 0.63, 0.69, 0.24), 18),
    ):
        rows = np.flatnonzero(mask)
        rows = rows[np.linspace(0, len(rows) - 1, min(len(rows), limit), dtype=int)]
        marker = _marker(header, label, Marker.LINE_LIST, rgba, (0.012, 0.0, 0.0))
        for trace in traces[rows]:
            marker.points.extend(
                point for left, right in zip(trace[:-1], trace[1:]) for point in (_point(left), _point(right))
            )
        if not marker.points:
            marker.action = Marker.DELETE
        markers.append(marker)
    return markers


class MppiRviz:
    """把 MPPI 计划、轨迹和状态发布为 RViz Marker。"""

    def __init__(self, node, frame, body_height):
        self.frame = frame
        self.body_height = body_height
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publishers = {
            layer: node.create_publisher(MarkerArray, f"{TOPIC_ROOT}/{layer}", qos) for layer in LAYERS
        }
        self.next_publish = 0.0
        self.active = set()

    def requested(self):
        """判断是否有订阅者请求 RViz 可视化。"""
        return any(p.get_subscription_count() for p in self.publishers.values())

    def clear(self):
        """清空已发布的 RViz Marker。"""
        for layer in self.active:
            marker = Marker(action=Marker.DELETEALL, header=Header(frame_id=self.frame))
            self.publishers[layer].publish(MarkerArray(markers=[marker]))
        self.active.clear()
        self.next_publish = 0.0

    def publish(self, now, stamp, cost_stamp, graph, plan, body, yaw, yaw_rate, command, global_path):
        """发布本帧 MPPI 轨迹/调试可视化。"""
        debug = plan.debug
        if debug is None or now < self.next_publish:
            return
        self.next_publish = now + _LIVE_PERIOD
        header = Header(frame_id=self.frame, stamp=stamp)

        def emit(layer, make_markers):
            """向指定图层发布一组 Marker。"""
            pub = self.publishers[layer]
            if pub.get_subscription_count():
                pub.publish(MarkerArray(markers=make_markers()))
                self.active.add(layer)

        def reference():
            """构造参考轨迹与目标 Marker。"""
            markers = [
                _line(header, "GVF guide", debug.reference_xyz, (0.92, 0.95, 1.0, 0.96), 0.027),
                _ball(header, "GVF terminal", debug.goal_xyz, (0.98, 0.25, 0.49, 0.85), 0.18),
                _ball(header, "Short path end", debug.reference_xyz[-1], (0.98, 0.74, 0.16, 1.0), 0.10),
            ]
            if global_path is not None:
                nearest = int(np.argmin(np.linalg.norm(global_path - body, axis=1)))
                markers.append(
                    _line(
                        header,
                        "Global reference",
                        global_path[max(0, nearest - 8) : nearest + 16],
                        (0.37, 0.55, 0.95, 0.85),
                        0.024,
                    )
                )
            else:
                markers.append(
                    _marker(
                        header,
                        "Global reference",
                        Marker.LINE_STRIP,
                        (0.0,) * 4,
                        (0.0,) * 3,
                        action=Marker.DELETE,
                    )
                )
            return markers

        def heading():
            """构造朝向/速度文本 Marker。"""

            def label(name, value, z):
                """构造文本标签 Marker。"""
                text = _marker(
                    header, name, Marker.TEXT_VIEW_FACING, (0.92, 0.96, 1.0, 1.0), (0.0, 0.0, 0.093)
                )
                text.pose.position = _point(body + [-0.3, 0.2, z])
                text.text = value
                return text

            error = math.atan2(math.sin(plan.heading_rad - yaw), math.cos(plan.heading_rad - yaw))
            rounds = (0,) if len(debug.batches) == 1 else (0, len(debug.batches) - 1)
            counts = "|".join(
                f"R{i + 1}:{plan.eligible_per_round[i]}/{len(debug.batches[i][1])}" for i in rounds
            )
            return [
                label("Yaw rate", f"wz:{command[2]:+.2f}|odom:{yaw_rate:+.2f}", 0.86),
                label("Sample counts", f"{counts}|J:{plan.score:+.2f}", 0.68),
                label(
                    "MPPI status",
                    f"{cost_stamp * 1e-9:.2f}s|yaw:{math.degrees(error):+.0f}deg|{debug.goal_kind}",
                    0.50,
                ),
                _ball(header, "Odom", body, (0.24, 0.60, 1.0, 1.0), 0.12),
                _arrow(header, "Measured yaw", body, yaw, (0.26, 0.63, 1.0, 1.0), 0.09),
                _arrow(header, "Desired yaw", body, plan.heading_rad, (1.0, 0.54, 0.25, 1.0), 0.14),
            ]

        emit("terrain", lambda: _terrain(graph, debug.reference_xyz, self.body_height, header))
        emit("reference", reference)
        emit(
            "seeds",
            lambda: [
                _line(header, "GVF velocity seed", debug.seed_xyz, (0.36, 0.90, 0.57, 0.95), 0.023),
                _line(header, "Weighted center", debug.center_xyz, (0.31, 0.83, 1.0, 0.95), 0.021),
            ],
        )
        emit("round1", lambda: _rollouts(header, debug.batches[0], (0.99, 0.63, 0.27, 0.38)))
        if len(debug.batches) > 1:
            emit("round2", lambda: _rollouts(header, debug.batches[-1], (0.37, 0.81, 0.99, 0.32)))
        emit(
            "selected",
            lambda: [
                _line(header, "Selected velocity rollout", plan.body_xyz, (1.0, 0.77, 0.22, 1.0), 0.047),
                _ball(header, "Selected end", plan.body_xyz[-1], (1.0, 0.77, 0.22, 1.0), 0.078),
            ],
        )
        emit("heading", heading)
