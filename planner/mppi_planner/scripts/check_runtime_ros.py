"""Isolated ROS contract check. Publishes synthetic inputs, never domain 0.

Usage: source Entrance/shell/_internal/sim_env.bash; ROS_DOMAIN_ID=185 python3 -m planner.mppi_planner.scripts.check_runtime_ros
"""
import json,os,signal,subprocess,time
from pathlib import Path
import numpy as np
import rclpy
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry,Path as PathMsg
from sensor_msgs.msg import PointCloud2
from rosgraph_msgs.msg import Clock
from builtin_interfaces.msg import Time
from control_input_msgs.msg import Inputs
from visualization_msgs.msg import MarkerArray
from rclpy.qos import QoSProfile,DurabilityPolicy
from planner.mppi_planner.plan_manage.native_runtime import binaries
from common.paths import ROOT


def main():
    if int(os.environ.get('ROS_DOMAIN_ID','0'))==0:raise RuntimeError('Use an isolated ROS_DOMAIN_ID')
    out=ROOT/'outputs/profiling/mppi_decoupling_20261124/ros_contract';out.mkdir(parents=True,exist_ok=True)
    log=(out/'nodes.log').open('w');native=binaries();children=[]
    try:
        for name in ['mppi_trajectory_server','mppi_visualization_node']:
            children.append(subprocess.Popen([str(native[name]),'--ros-args','-p','use_sim_time:=true','-p','output:='+str(out)],stdout=log,stderr=log))
        rclpy.init();node=rclpy.create_node('mppi_runtime_contract');durable=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        context=node.create_publisher(String,'/entry/mppi/context',durable);plan=node.create_publisher(String,'/entry/mppi/plan',durable)
        odom=node.create_publisher(Odometry,'/Odometry_gazebo',10);cost=node.create_publisher(PointCloud2,'/entry/local/cost_cloud',durable)
        mode=node.create_publisher(Inputs,'/control_input',10);clock=node.create_publisher(Clock,'/clock',10)
        feedback=[];arrivals=[];paths=[];markers=[]
        node.create_subscription(String,'/entry/mppi/execution',lambda m:feedback.append(json.loads(m.data)),10)
        node.create_subscription(String,'/entry/mppi/arrival',lambda m:arrivals.append(json.loads(m.data)),10)
        node.create_subscription(PathMsg,'/pure_path',lambda m:paths.append(len(m.poses)),durable)
        node.create_subscription(MarkerArray,'/entry/mppi/candidates',lambda m:markers.append(len(m.markers)),durable)
        end=time.monotonic()+5
        while time.monotonic()<end and (context.get_subscription_count()<2 or mode.get_subscription_count()<1):rclpy.spin_once(node,timeout_sec=.05)
        assert context.get_subscription_count()>=2,'native subscriptions not ready'
        mode.publish(Inputs(command=7));sim=10.;version=1;counter=0;paused=False;target=[5.,0.,.4]
        def stamp(t):return Time(sec=int(t),nanosec=int(round((t-int(t))*1e9)))
        def cycle(count,*,advance=True,send_plan=True,status='optimized',lead=None):
            nonlocal sim,counter
            for i in range(count):
                if advance:sim+=.05
                clock.publish(Clock(clock=stamp(sim)))
                o=Odometry();o.header.frame_id='world';o.header.stamp=stamp(sim);o.pose.pose.position.z=.4;o.pose.pose.orientation.w=1.;odom.publish(o)
                c=PointCloud2();c.header=o.header;c.width=1;c.height=1;cost.publish(c)
                ctx=dict(ready=True,enabled=True,execution_paused=paused,version=version,goal=target,reference_mode='direct_goal',cost_fresh=True,cost_version=1)
                context.publish(String(data=json.dumps(ctx)))
                if send_plan and i%2==0:
                    counter+=1
                    ep=dict(dt=.1,position=[[j*.03,0.,.4] for j in range(21)],velocity_world=[[min(j*.05,.4),0.] for j in range(21)],acceleration_world=[[.5,0.] for j in range(21)],yaw_rate=[0.]*21,limits=dict(speed=.8,acceleration=.6,jerk=3.,yaw_rate=1.2,yaw_acceleration=2.))
                    p=dict(plan_id=counter,version=version,cost_version=1,state_time=sim-.12 if lead is None else sim+lead,status=status,execution_plan=ep,manual_goal_eligible=True,map_ready=True,predicted=ep['position'],spatial_paths=[],spatial_anchors=[],candidates=[],local_goal=target)
                    plan.publish(String(data=json.dumps(p)))
                until=time.monotonic()+.05
                while time.monotonic()<until:rclpy.spin_once(node,timeout_sec=.005)
                assert all(p.poll() is None for p in children),'native node exited'
        cycle(40)
        active=[r for r in feedback if r['command_gate']=='publish_result']
        assert len(active)>10 and max(np.linalg.norm(r['command'][:2]) for r in active)>.05,'no executed motion'
        assert all(r['sequence_index']>=1 for r in active),'replayed expired first control'
        first=len(feedback);cycle(2,lead=.02);cycle(2)
        assert all(r['command_gate']=='publish_result' for r in feedback[first:]),'future handover interrupted current plan'
        index=len(feedback);cycle(8,advance=False)
        frozen=[r for r in feedback[index:] if r['command_gate']=='publish_result']
        assert len(frozen)>2 and np.max(np.ptp([r['velocity_world'] for r in frozen[1:]],axis=0))<1e-8,'clock stop consumed controls'
        paused=True;cycle(5);assert feedback[-1]['command_gate']=='paused' and np.linalg.norm(feedback[-1]['command'])==0.,'pause gate'
        paused=False;version=2;cycle(5,send_plan=False);assert feedback[-1]['command_gate']=='waiting_current_goal_result' and np.linalg.norm(feedback[-1]['command'])==0.,'old goal accepted'
        cycle(8);cycle(10,send_plan=False);assert feedback[-1]['command_gate']=='result_sim_timeout','stale plan accepted'
        version=3;target=[0.,0.,.4];cycle(18,status='hold');assert len(arrivals)==1 and arrivals[0]['version']==3,'single arrival event'
        assert paths and markers,'visual interfaces missing'
        report=dict(domain=os.environ['ROS_DOMAIN_ID'],active_samples=len(active),peak_command_mps=max(np.linalg.norm(r['command'][:2]) for r in active),
            checks=['elapsed sampling','future-time handover','sim clock stop','pause','goal version','expiry','single arrival','RViz topics'],arrivals=arrivals,
            p50_command_interval_ms=float(np.median([r['command_interval_ms'] for r in active])),scope='synthetic isolated ROS interfaces, not physical execution')
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
        node.destroy_node();rclpy.shutdown()
    finally:
        for p in children:
            if p.poll() is None:p.send_signal(signal.SIGINT)
        for p in children:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        log.close()

if __name__=='__main__':main()
