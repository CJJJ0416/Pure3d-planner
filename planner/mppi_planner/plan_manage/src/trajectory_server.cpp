// Independent 20Hz execution. It never builds maps or RViz messages.
#include <costnav_mppi/runtime.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <control_input_msgs/msg/inputs.hpp>
#include <filesystem>
#include <set>
using namespace costnav_mppi;
class TrajectoryServer : public rclcpp::Node {
 public:
  TrajectoryServer():Node("mppi_trajectory_server") {
    output_=declare_parameter<std::string>("output","/tmp/costnav_mppi");
    std::filesystem::create_directories(output_);
    commands_.open(output_+"/command_history.jsonl");latency_.open(output_+"/plan_latency.jsonl");legacy_.open(output_+"/control_latency.jsonl");
    auto durable=rclcpp::QoS(1).transient_local();
    command_=create_publisher<geometry_msgs::msg::Twist>("/cmd_vel",rclcpp::QoS(1));
    feedback_=create_publisher<std_msgs::msg::String>("/entry/mppi/execution",rclcpp::QoS(1));
    arrival_=create_publisher<std_msgs::msg::String>("/entry/mppi/arrival",rclcpp::QoS(1));
    context_sub_=create_subscription<std_msgs::msg::String>("/entry/mppi/context",durable,[this](const std_msgs::msg::String&m){
      try{context_=parse(m.data);context_wall_=monotonicNs();}catch(const std::exception&e){RCLCPP_WARN(get_logger(),"Context: %s",e.what());}
    });
    plan_sub_=create_subscription<std_msgs::msg::String>("/entry/mppi/plan",durable,[this](const std_msgs::msg::String&m){
      auto received=monotonicNs();try{
        Json::Value p=parse(m.data);
        if(p["plan_id"].asInt64()<=seen_id_)return;
        seen_id_=p["plan_id"].asInt64();
        if(p["execution_plan"].isObject()){
          TimedPlan next;next.load(p,received);
          // Different nodes can observe /clock a few milliseconds apart.
          // Keep executing the current same-goal plan until the new t0 arrives.
          if(has_plan_&&packet_["version"]==p["version"]&&next.start>now().seconds()){
            pending_plan_=std::move(next);pending_=true;return;
          }
        }
        pending_=false;last_id_=p["plan_id"].asInt64();packet_=p;packet_received_=received;
        has_plan_=false;
        if(p["execution_plan"].isObject()){TimedPlan next;next.load(p,received);plan_=std::move(next);has_plan_=true;}
      }catch(const std::exception&e){RCLCPP_WARN(get_logger(),"Plan: %s",e.what());has_plan_=false;}
    });
    odom_sub_=create_subscription<nav_msgs::msg::Odometry>("/Odometry_gazebo",rclcpp::SensorDataQoS(),[this](const nav_msgs::msg::Odometry&m){
      if(m.header.frame_id!="world")return;
      odom_=m;odom_wall_=monotonicNs();have_odom_=true;
    });
    cost_sub_=create_subscription<sensor_msgs::msg::PointCloud2>("/entry/local/cost_cloud",durable,[this](const sensor_msgs::msg::PointCloud2&m){
      if(m.header.frame_id=="world"){cost_wall_=monotonicNs();have_cost_=m.width*m.height>0;}
    });
    mode_sub_=create_subscription<control_input_msgs::msg::Inputs>("/control_input",10,[this](const control_input_msgs::msg::Inputs&m){
      if(m.command==7){mode_enabled_=true;have_mode_=true;}
      else if(m.command==1||m.command==2){mode_enabled_=false;have_mode_=true;}
      else if(m.command==11&&mode_enabled_)mode_paused_=!mode_paused_;
    });
    timer_=create_wall_timer(std::chrono::milliseconds(50),[this]{tick();});
    RCLCPP_INFO(get_logger(),"C++ execution ready: single /cmd_vel owner, 20Hz, existing limits and freshness gates");
  }
  ~TrajectoryServer(){if(rclcpp::ok()){geometry_msgs::msg::Twist zero;command_->publish(zero);}}
 private:
  std::string output_;Json::Value context_,packet_;TimedPlan plan_,pending_plan_;CommandTracker tracker_;
  bool pending_=false;int64_t seen_id_=-1;
  bool have_odom_=false,have_cost_=false,has_plan_=false,have_mode_=false,mode_enabled_=false,mode_paused_=false;
  nav_msgs::msg::Odometry odom_;int64_t odom_wall_=0,cost_wall_=0,context_wall_=0,packet_received_=0,last_id_=-1,logged_id_=-1,arrived_version_=-1;
  double last_sim_=-1.,arrived_since_=-1.;int64_t last_tick_=0;std::set<int64_t>logged_cost_;
  std::ofstream commands_,latency_,legacy_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr command_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr feedback_,arrival_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr context_sub_,plan_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cost_sub_;
  rclcpp::Subscription<control_input_msgs::msg::Inputs>::SharedPtr mode_sub_;rclcpp::TimerBase::SharedPtr timer_;
  std::string gate(double sim,int64_t wall,bool upright){
    if(!have_odom_||(wall-odom_wall_)*1e-9>=1.)return "waiting_odom";
    if(!upright||odom_.pose.pose.position.z<.18)return "robot_pose_invalid";
    bool enabled=have_mode_?mode_enabled_:context_["enabled"].asBool();
    if(!enabled)return "waiting_RL_mode_7";
    if(!have_cost_||(wall-cost_wall_)*1e-9>2.)return "waiting_online_cost";
    if((wall-context_wall_)*1e-9>2.)return "planner_context_timeout";
    if((have_mode_&&mode_paused_)||context_["execution_paused"].asBool())return "paused";
    if(context_["goal"].isNull())return "waiting_goal";
    if(arrived_version_==context_["version"].asInt64())return "goal_reached";
    if(!has_plan_||packet_["version"]!=context_["version"])return "waiting_current_goal_result";
    if(sim-plan_.start>.35)return "result_sim_timeout";
    if(sim<plan_.start)return "future_plan";
    if((wall-packet_received_)*1e-9>2.)return "result_wall_timeout";
    if(count_publishers("/cmd_vel")>1)return "multiple_cmd_vel_publishers";
    auto status=packet_["status"].asString();
    if(status=="hold"||status=="waiting_prefix_cost")return status;
    if(status!="optimized"&&status!="goal_braking"&&status!="prefix_braking"&&status!="braking_fallback")return status.empty()?"waiting_plan":status;
    return "publish_result";
  }
  void recordLatency(int64_t end){
    const auto&t=packet_["runtime_timing"];
    if(!t.isObject())return;
    auto ns=[&t](const char*k){return t.get(k,Json::Int64(0)).asInt64();};
    int64_t submitted=ns("submitted_ns"),start=ns("worker_start_ns"),returned=ns("return_ns"),decoded=ns("decode_end_ns"),reaped=ns("reaped_ns"),sent=ns("sent_ns");
    Json::Value row;row["plan_id"]=last_id_;row["cost_version"]=packet_["cost_version"];row["version"]=packet_["version"];row["status"]=packet_["status"];
    row["submitted_to_command_ms"]=(end-submitted)/1e6;row["worker_roundtrip_ms"]=(returned-start)/1e6;
    row["mppi_solve_ms"]=packet_.get("total_ms",0.);row["worker_ms"]=packet_.get("worker_ms",0.);row["worker_map_prepare_ms"]=packet_.get("prepare_ms",0.);
    row["thread_dispatch_ms"]=(start-submitted)/1e6;row["worker_response_decode_ms"]=(decoded-returned)/1e6;
    row["worker_done_to_tick_ms"]=(reaped-decoded)/1e6;row["planner_pack_publish_ms"]=(sent-reaped)/1e6;
    row["transport_to_executor_ms"]=(packet_received_-sent)/1e6;row["executor_wait_and_command_ms"]=(end-packet_received_)/1e6;
    row["first_command_ns"]=Json::Int64(end);row["request_time"]=packet_["state_time"];
    const auto&c=t["cost"];if(c.isObject()){
      int64_t ready=c["ready_ns"].asInt64(),recv=c["received_ns"].asInt64();
      auto previous=c["previous_job"];int64_t reaped_old=std::max(ready,std::min(submitted,previous.get("reaped_ns",Json::Int64(ready)).asInt64()));
      int64_t returned_old=std::max(ready,std::min(reaped_old,previous.get("return_ns",Json::Int64(reaped_old)).asInt64()));
      row["cost_to_cmd_ms"]=(end-recv)/1e6;row["cost_callback_ms"]=(ready-recv)/1e6;
      row["waiting_old_worker_ms"]=(returned_old-ready)/1e6;row["waiting_old_reap_ms"]=(reaped_old-returned_old)/1e6;
      row["waiting_old_task_ms"]=(reaped_old-ready)/1e6;row["ready_to_submit_ms"]=(submitted-reaped_old)/1e6;
      row["scan_stamp"]=c["scan_stamp"];row["points"]=c["points"];
      row["npy_write_ms"]=(c["saved_ns"].asInt64()-c["write_ns"].asInt64())/1e6;row["npy_read_ms"]=packet_.get("npy_read_ms",0.);
      row["worker_return_to_cmd_ms"]=(end-returned)/1e6;row["tick_to_cmd_ms"]=(end-reaped)/1e6;
      if(logged_cost_.insert(packet_["cost_version"].asInt64()).second)legacy_<<dump(row)<<'\n';
    }
    latency_<<dump(row)<<'\n';latency_.flush();legacy_.flush();
  }
  void tick(){
    int64_t began=monotonicNs();double sim=now().seconds();const auto&q=odom_.pose.pose.orientation;
    if(pending_&&sim>=pending_plan_.start){
      plan_=std::move(pending_plan_);packet_=plan_.packet;packet_received_=plan_.received;
      last_id_=packet_["plan_id"].asInt64();has_plan_=true;pending_=false;
    }
    double qn=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
    double yaw=std::atan2(2*(q.w*q.z+q.x*q.y),qn-2*(q.y*q.y+q.z*q.z));
    bool upright=std::isfinite(qn)&&qn>1e-12&&(1-2*(q.x*q.x+q.y*q.y)/qn)>std::cos(.8);
    const auto&body=odom_.twist.twist;
    double inv=qn>1e-12?1./qn:0.;
    double r00=1-2*(q.y*q.y+q.z*q.z)*inv,r01=2*(q.x*q.y-q.w*q.z)*inv,r02=2*(q.x*q.z+q.w*q.y)*inv;
    double r10=2*(q.x*q.y+q.w*q.z)*inv,r11=1-2*(q.x*q.x+q.z*q.z)*inv,r12=2*(q.y*q.z-q.w*q.x)*inv;
    double r20=2*(q.x*q.z-q.w*q.y)*inv,r21=2*(q.y*q.z+q.w*q.x)*inv,r22=1-2*(q.x*q.x+q.y*q.y)*inv;
    Vec2 measured_world{r00*body.linear.x+r01*body.linear.y+r02*body.linear.z,r10*body.linear.x+r11*body.linear.y+r12*body.linear.z};
    double measured_omega=r20*body.angular.x+r21*body.angular.y+r22*body.angular.z;
    std::string reason=gate(sim,began,upright);Reference ref;
    double dt=last_sim_<0?.05:std::clamp(sim-last_sim_,0.,.1);
    if(last_sim_>=0&&sim<last_sim_){reason="clock_reset";has_plan_=false;}
    if(reason=="publish_result"){
      ref=plan_.sample(sim);auto limits=packet_["execution_plan"]["limits"];
      tracker_.step(ref,dt,limits.get("speed",.8).asDouble(),limits.get("acceleration",.6).asDouble(),limits.get("jerk",3.).asDouble(),limits.get("yaw_rate",1.2).asDouble(),limits.get("yaw_acceleration",2.).asDouble());
    }else tracker_.reset();
    double error=1e9;
    if(context_["goal"].isArray()&&have_odom_){auto goal=vec3(context_["goal"]);const auto&p=odom_.pose.pose.position;
      error=std::sqrt(std::pow(p.x-goal[0],2)+std::pow(p.y-goal[1],2)+std::pow(p.z-goal[2],2));
      bool eligible=context_.get("reference_mode","global_path").asString()=="direct_goal"||packet_.get("manual_goal_eligible",false).asBool();
      bool stopped=norm(measured_world)<=.12&&std::abs(measured_omega)<=.15&&norm(tracker_.velocity)<=.05;
      if(error<=.5&&stopped&&eligible&&(reason=="publish_result"||reason=="hold")){
        if(arrived_since_<0)arrived_since_=sim;
        if(sim-arrived_since_>=.5){arrived_version_=context_["version"].asInt64();tracker_.reset();reason="goal_reached";
          std_msgs::msg::String m;Json::Value a;a["version"]=context_["version"];a["reason"]="goal_reached";m.data=dump(a);arrival_->publish(m);}
      }else arrived_since_=-1.;
    }
    double c=std::cos(yaw),s=std::sin(yaw);geometry_msgs::msg::Twist cmd;
    cmd.linear.x=c*tracker_.velocity[0]+s*tracker_.velocity[1];cmd.linear.y=-s*tracker_.velocity[0]+c*tracker_.velocity[1];cmd.angular.z=tracker_.omega;
    command_->publish(cmd);int64_t published=monotonicNs();
    Json::Value f;f["command"]=array(Vec3{cmd.linear.x,cmd.linear.y,cmd.angular.z});f["velocity_world"]=array(tracker_.velocity);f["acceleration_world"]=array(tracker_.acceleration);f["yaw_rate"]=tracker_.omega;
    f["sim_time"]=sim;f["wall_ns"]=Json::Int64(published);f["plan_id"]=last_id_;f["version"]=context_["version"];f["processed_cost_version"]=packet_["cost_version"];
    f["command_gate"]=reason;f["plan_status"]=packet_["status"];f["sequence_index"]=Json::UInt64(ref.index);f["plan_age_sim_s"]=has_plan_?sim-plan_.start:0.;
    f["command_interval_ms"]=last_tick_?(published-last_tick_)/1e6:0.;f["executor_compute_ms"]=(published-began)/1e6;
    f["odom"]["position"]=array(Vec3{odom_.pose.pose.position.x,odom_.pose.pose.position.y,odom_.pose.pose.position.z});f["odom"]["yaw"]=yaw;
    f["odom"]["velocity"]=array(measured_world);f["odom"]["yaw_rate"]=measured_omega;
    f["measured_body_velocity"]=array(Vec2{odom_.twist.twist.linear.x,odom_.twist.twist.linear.y});f["goal_error_m"]=error;
    f["result_age_wall_s"]=(began-packet_received_)*1e-9;
    std_msgs::msg::String feedback;feedback.data=dump(f);feedback_->publish(feedback);
    commands_<<feedback.data<<'\n';
    if(reason=="publish_result"&&last_id_!=logged_id_){recordLatency(published);logged_id_=last_id_;}
    last_tick_=published;last_sim_=sim;
  }
};
int main(int argc,char**argv){rclcpp::init(argc,argv);rclcpp::spin(std::make_shared<TrajectoryServer>());rclcpp::shutdown();}
