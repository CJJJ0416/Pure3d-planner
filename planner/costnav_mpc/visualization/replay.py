"""只读 RViz 回放。Usage: source ROS Humble, python3 -m ...cost_mpc.rviz --folder <result>."""
import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

from common.visualization.planner_messages import path_message,slice_message

PREFIX='/entry/cost_mpc/preview'


def run(folder):
    import rclpy
    import yaml
    from geometry_msgs.msg import Point,TransformStamped
    from nav_msgs.msg import Path as PathMsg
    from rclpy.qos import QoSProfile,DurabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header,ColorRGBA
    from tf2_ros import StaticTransformBroadcaster
    from visualization_msgs.msg import Marker,MarkerArray

    report=json.loads((folder/'report.json').read_text())
    row=report['routes'][0]
    dataset=Path(report['dataset'])
    manifest=json.loads((dataset/'manifest.json').read_text())
    with np.load(folder/'route_00.npz') as data:
        archive={k:data[k] for k in data.files}
    p=archive['position'];goal=archive['goals'][-1]
    with np.load(Path(manifest['parents'])/f"{report['split']}_map.npz") as data:
        cost=data['plane_cost'];origin=data['origin'][:2]
    with np.load(Path(manifest['parents'])/row['source']) as data:
        reference=data['native_gpmp']
    ix,iy=np.indices(cost.shape)
    xy=origin+np.stack((ix,iy),axis=-1)*.1
    lo=p[:,:2].min(0)-1.4;hi=p[:,:2].max(0)+1.4
    mask=((xy>=lo)&(xy<=hi)).all(-1)
    cloud=np.c_[xy[mask],np.full(mask.sum(),p[0,2]-.4),cost[mask],np.zeros(mask.sum())]
    center=(p.min(0)+p.max(0))/2
    template=Path(__file__).parents[1]/'visualization/preview.rviz'
    config=yaml.safe_load(template.read_text())
    manager=config['Visualization Manager']
    manager['Global Options']['Fixed Frame']='world'
    displays=[manager['Displays'][0]]
    c=copy.deepcopy(manager['Displays'][1]);c.update(Name='GT trav_cost (green low / red high)',Alpha=.95)
    c['Topic']['Value']=PREFIX+'/cost';c['Min Color']='35; 200; 95';c['Max Color']='245; 45; 40'
    c['Size (m)']=.095;displays.append(c)
    for name,topic,color,enabled in [('Executed MPC trajectory','path','40; 210; 255',True),
                                     ('GPMP reference (comparison only)','reference','255; 180; 55',False)]:
        display=copy.deepcopy(manager['Displays'][2]);display.update(Name=name,Color=color,Enabled=enabled)
        display['Topic']['Value']=PREFIX+'/'+topic;display['Offset']['Z']=.025
        displays.append(display)
    for name,topic in [('Start and single goal','anchors'),('State and velocity replay','motion')]:
        displays.append(dict(Class='rviz_default_plugins/MarkerArray',Name=name,Enabled=True,
            Topic={'Value':PREFIX+'/'+topic,'Reliability Policy':'Reliable','Durability Policy':'Transient Local'}))
    manager['Displays']=displays
    manager['Views']['Current'].update(Distance=16.,Pitch=1.25,Yaw=0.,
        **{'Focal Point':dict(X=float(center[0]),Y=float(center[1]),Z=.15)})
    config['Window Geometry'].update(Width=1350,Height=900,X=30,Y=30)
    config_path=folder/'single_goal.rviz';config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    rclpy.init();node=rclpy.create_node('cost_mpc_single_goal_review')
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    cloud_pub=node.create_publisher(PointCloud2,PREFIX+'/cost',qos)
    path_pub=node.create_publisher(PathMsg,PREFIX+'/path',qos)
    reference_pub=node.create_publisher(PathMsg,PREFIX+'/reference',qos)
    anchors_pub=node.create_publisher(MarkerArray,PREFIX+'/anchors',qos)
    motion_pub=node.create_publisher(MarkerArray,PREFIX+'/motion',qos)
    tf=StaticTransformBroadcaster(node)
    header=Header(frame_id='world',stamp=node.get_clock().now().to_msg())
    transform=TransformStamped(header=header,child_frame_id='cost_mpc_preview')
    transform.transform.rotation.w=1.;tf.sendTransform(transform)

    def marker(ns,index,kind,xyz,color):
        m=Marker(header=header,ns=ns,id=index,type=kind)
        m.pose.orientation.w=1.;m.pose.position.x,m.pose.position.y,m.pose.position.z=map(float,xyz)
        m.color=ColorRGBA(r=color[0],g=color[1],b=color[2],a=1.)
        return m

    anchors=[]
    for i,(name,xyz,color) in enumerate([('Start',p[0],(.1,1.,.3)),('Single goal',goal,(1.,.3,.15))]):
        m=marker('anchors',i,Marker.SPHERE,xyz,color);m.scale.x=m.scale.y=m.scale.z=.24;anchors.append(m)
        text=marker('labels',i,Marker.TEXT_VIEW_FACING,xyz+[0,0,.5],color)
        text.scale.z=.24;text.text=name;anchors.append(text)
    ring=marker('tolerance',0,Marker.LINE_STRIP,goal,(1.,.4,.2));ring.scale.x=.025
    tolerance=report['config']['position_tolerance']
    ring.points=[Point(x=float(goal[0]+tolerance*math.cos(a)),y=float(goal[1]+tolerance*math.sin(a)),z=float(goal[2]))
                 for a in np.linspace(0,2*np.pi,65)]
    anchors.append(ring)
    pubs=[(cloud_pub,slice_message(cloud,header)),(path_pub,path_message(p,header)),
          (reference_pub,path_message(reference,header)),(anchors_pub,MarkerArray(markers=anchors))]
    for pub,message in pubs:pub.publish(message)
    began=monotonic();duration=float(archive['time'][-1]);notified=False

    def refresh():
        nonlocal notified
        elapsed=(monotonic()-began)%(duration+3.)
        i=min(int(elapsed/.1),len(p)-1)
        xyz=p[i];v=archive['velocity'][i];command=archive['command'][i]
        body=marker('body',0,Marker.SPHERE,xyz,(.9,.9,1.));body.scale.x=body.scale.y=body.scale.z=.20
        arrow=marker('velocity',0,Marker.ARROW,[0,0,0],(1.,.7,.1))
        arrow.points=[Point(x=float(xyz[0]),y=float(xyz[1]),z=float(xyz[2]+.1)),
                      Point(x=float(xyz[0]+v[0]),y=float(xyz[1]+v[1]),z=float(xyz[2]+.1))]
        arrow.scale.x=.035;arrow.scale.y=.08;arrow.scale.z=.12
        text=marker('status',0,Marker.TEXT_VIEW_FACING,center+[2.1,0,1.],(.95,.95,.95))
        text.scale.z=.20
        text.text=(f"Single goal | epoch {report['epoch']} | t={min(elapsed,duration):.1f}/{duration:.1f}s\n"
                   f"vx={command[0]:+.2f}  vy={command[1]:+.2f} m/s\n"
                   f"Final error={row['stops'][-1]['position_error']:.3f}m | final v=0\n"
                   'Numerical replay, no simulator')
        motion_pub.publish(MarkerArray(markers=[body,arrow,text]))
        if not notified and path_pub.get_subscription_count()>0 and cloud_pub.get_subscription_count()>0:
            print('RViz subscribed to trajectory and cost cloud',flush=True);notified=True

    node.create_timer(.1,refresh)
    viewer=subprocess.Popen(['rviz2','-d',str(config_path)])
    (folder/'rviz.pid').write_text(str(viewer.pid)+'\n')
    print(f'RViz PID={viewer.pid}, frame=world, points={len(cloud)}, duration={duration:.1f}s',flush=True)
    try:
        while rclpy.ok() and viewer.poll() is None:rclpy.spin_once(node,timeout_sec=.2)
    except KeyboardInterrupt:pass
    finally:
        if viewer.poll() is None:viewer.terminate();viewer.wait(timeout=5)
        node.destroy_node();rclpy.try_shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    a=p.parse_args();run(a.folder.resolve())


if __name__=='__main__':main()
