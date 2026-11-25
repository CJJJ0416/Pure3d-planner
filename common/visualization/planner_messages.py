"""ROS path/cloud conversion with lazy message imports."""
from math import atan2,cos,sin

def path_message(points, header):
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path
    message = Path(header=header)
    for i, (x, y, z) in enumerate(points):
        if len(points) > 1:
            start = min(i, len(points) - 2)
            dx, dy = points[start + 1, :2] - points[start, :2]
            yaw = atan2(float(dy), float(dx))
        else:
            yaw = 0.
        pose = PoseStamped(header=header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = float(x), float(y), float(z)
        pose.pose.orientation.z, pose.pose.orientation.w = sin(yaw / 2), cos(yaw / 2)
        message.poses.append(pose)
    return message


def slice_message(slices, header):
    from sensor_msgs.msg import PointCloud2, PointField
    cloud = slices.astype('<f4', copy=False)
    names = ('x', 'y', 'z', 'trav_cost', 'slice_id')
    fields = [PointField(name=name, offset=4 * index, datatype=PointField.FLOAT32, count=1)
              for index, name in enumerate(names)]
    return PointCloud2(header=header, height=1, width=len(cloud), fields=fields,
                       is_bigendian=False, point_step=20, row_step=cloud.nbytes,
                       is_dense=True, data=cloud.tobytes())
