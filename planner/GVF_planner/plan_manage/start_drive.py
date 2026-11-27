"""Body-frame velocity for the one-time start connector."""

import math

HEADING_LIMIT_RAD = 0.45
BRAKING_MPS2 = 0.8


def drive_heading(travel_heading, yaw):
    """Choose the body-axis orientation with the shorter turn."""
    error = math.atan2(math.sin(travel_heading - yaw), math.cos(travel_heading - yaw))
    return travel_heading if abs(error) <= math.pi / 2 else travel_heading + math.pi


def connector_twist(body, anchor, yaw, *, max_forward, max_side, period):
    """Drive as fast as the component limits and remaining stopping distance allow."""
    dx, dy = anchor[0] - body[0], anchor[1] - body[1]
    distance = math.hypot(dx, dy)
    if distance <= 1e-9:
        return 0.0, 0.0, 0.0
    heading = math.atan2(dy, dx)
    facing = drive_heading(heading, yaw)
    error = math.atan2(math.sin(facing - yaw), math.cos(facing - yaw))
    if abs(error) > HEADING_LIMIT_RAD:
        return 0.0, 0.0, math.copysign(min(0.70, max(0.60, 1.2 * abs(error))), error)
    forward, lateral = math.cos(heading - yaw), math.sin(heading - yaw)
    speed = min(max_forward, math.sqrt(2.0 * BRAKING_MPS2 * distance), distance / period)
    if abs(lateral) * speed > max_side:
        speed = max_side / abs(lateral)
    return speed * forward, speed * lateral, 1.2 * error
