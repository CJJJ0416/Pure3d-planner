// Path / history / Marker assembly lives entirely behind this reusable API.
#include <costnav_mppi/visualization.hpp>
#include <costnav_mppi/runtime.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <filesystem>
#include <sstream>
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;
namespace costnav_mppi {
struct Visualization::Impl {
  rclcpp::Node&node;Json::Value plan,context,execution,reference;
  std::vector<Vec3>trace;double last_trace_sim=-1.;std::string output;
  std::ofstream journal,timing;int64_t published_plan=-1;bool reference_dirty=true;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path,executing,history,global;
  rclcpp::Publisher<Marker>::SharedPtr selected,local;
  rclcpp::Publisher<MarkerArray>::SharedPtr candidates,light_candidates,hud;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status;
  Impl(rclcpp::Node&n,const std::string&o):node(n),output(o){
    auto durable=rclcpp::QoS(1).transient_local();
    path=n.create_publisher<nav_msgs::msg::Path>("/pure_path",durable);
    executing=n.create_publisher<nav_msgs::msg::Path>("/entry/mppi/execution_path",durable);
    history=n.create_publisher<nav_msgs::msg::Path>("/entry/mppi/trace",durable);
    global=n.create_publisher<nav_msgs::msg::Path>("/entry/mppi/global_path",durable);
    selected=n.create_publisher<Marker>("/scan/optimal_list",durable);local=n.create_publisher<Marker>("/entry/mppi/local_goal",durable);
    candidates=n.create_publisher<MarkerArray>("/entry/mppi/candidates",durable);
    light_candidates=n.create_publisher<MarkerArray>("/entry/local/candidate_paths",durable);
    hud=n.create_publisher<MarkerArray>("/entry/mppi/state",durable);
    status=n.create_publisher<std_msgs::msg::String>("/entry/mppi/status",durable);
    if(!o.empty()){std::filesystem::create_directories(o);journal.open(o+"/execution.jsonl");timing.open(o+"/visualization_timing.jsonl");}
  }
  std_msgs::msg::Header header(){std_msgs::msg::Header h;h.frame_id="world";h.stamp=node.now();return h;}
  nav_msgs::msg::Path makePath(const Json::Value&points,const std_msgs::msg::Header&h){
    nav_msgs::msg::Path p;p.header=h;p.poses.reserve(points.size());
    for(Json::ArrayIndex i=0;i<points.size();++i){geometry_msgs::msg::PoseStamped v;v.header=h;
      v.pose.position.x=points[i][0].asDouble();v.pose.position.y=points[i][1].asDouble();v.pose.position.z=points[i][2].asDouble();
      double yaw=0.;if(points.size()>1){auto j=std::min(i,points.size()-2);yaw=std::atan2(points[j+1][1].asDouble()-points[j][1].asDouble(),points[j+1][0].asDouble()-points[j][0].asDouble());}
      v.pose.orientation.z=std::sin(yaw/2);v.pose.orientation.w=std::cos(yaw/2);p.poses.push_back(v);
    }return p;
  }
  Marker marker(const std_msgs::msg::Header&h,const std::string&ns,int id,int type,double width,std::array<float,4>color){
    Marker m;m.header=h;m.ns=ns;m.id=id;m.type=type;m.pose.orientation.w=1.;m.scale.x=m.scale.y=m.scale.z=width;
    m.color.r=color[0];m.color.g=color[1];m.color.b=color[2];m.color.a=color[3];return m;
  }
  void points(Marker&m,const Json::Value&values,double dz=0.){
    m.points.reserve(values.size());for(const auto&row:values){geometry_msgs::msg::Point p;p.x=row[0].asDouble();p.y=row[1].asDouble();p.z=row[2].asDouble()+dz;m.points.push_back(p);}
  }
  void writeStatus(){
    Json::Value s=context;auto result=plan;for(const auto&key:{"map_ready","low_cost_cells","valid_samples","rejected","local_goal","guidance","guide_match","planner_goal_kind","stop_reason","manual_goal_error_m","prefix_error_m","prefix_exhausted","start_exemption","motion_state","light_guides","candidates","global_reference"})s[key]=result[key];
    s["ready"]=context.get("ready",false);s["backend"]="grouped_mppi";s["planner"]="costnav-mppi";s["source"]="online_trav_cost";s["flight_type"]=4;
    s["phase"]=execution.get("command_gate","waiting_execution");
    if(s["phase"].asString()=="publish_result")s["phase"]=result.get("status","optimized");
    if(context["execution_paused"].asBool())s["phase"]="paused_preview";
    s["command_gate"]=execution.get("command_gate","waiting_execution");s["command"]=execution["command"];s["odom"]=execution["odom"];
    s["measured_body_velocity"]=execution["measured_body_velocity"];s["sim_time"]=node.now().seconds();
    s["processed_cost_version"]=result["cost_version"];s["processed_reference_version"]=result["reference_version"];
    s["solve_ms"]=result.get("total_ms",result.get("worker_ms",0.));s["ipc_ms"]=result.get("ipc_ms",0.);
    s["result_age_sim_s"]=execution["plan_age_sim_s"];s["result_age_wall_s"]=execution["result_age_wall_s"];
    s["prediction_horizon_s"]=2.;s["execution_horizon_s"]=.1;s["runtime_decoupled"]=true;s["execution_backend"]="cpp";s["visualization_backend"]="cpp";
    std_msgs::msg::String msg;msg.data=dump(s);status->publish(msg);
    if(journal.is_open()){journal<<msg.data<<'\n';journal.flush();std::ofstream temp(output+"/status.tmp");temp<<msg.data;temp.close();std::filesystem::rename(output+"/status.tmp",output+"/status.json");}
  }
};
Visualization::Visualization(rclcpp::Node&n,const std::string&o):impl_(new Impl(n,o)){}
Visualization::~Visualization()=default;
void Visualization::setPlan(const Json::Value&p){impl_->plan=p;}
void Visualization::setContext(const Json::Value&p){impl_->context=p;}
void Visualization::setExecution(const Json::Value&p){impl_->execution=p;}
void Visualization::setGlobalReference(const Json::Value&p){impl_->reference=p;impl_->reference_dirty=true;}
void Visualization::appendOdometry(const nav_msgs::msg::Odometry&o){
  auto&i=*impl_;double sim=i.node.now().seconds();if(sim-i.last_trace_sim<.095)return;i.last_trace_sim=sim;
  const auto&p=o.pose.pose.position;Vec3 xyz{p.x,p.y,p.z};
  if(i.trace.empty()||std::sqrt(std::pow(i.trace.back()[0]-p.x,2)+std::pow(i.trace.back()[1]-p.y,2)+std::pow(i.trace.back()[2]-p.z,2))>.02)i.trace.push_back(xyz);
}
void Visualization::publish(){
  auto&i=*impl_;int64_t began=monotonicNs();auto h=i.header();bool goal=i.context["goal"].isArray();
  bool valid=goal&&i.plan["version"]==i.context["version"];Json::Value empty(Json::arrayValue);
  Json::Value predicted=valid?i.plan["predicted"]:empty;
  i.path->publish(i.makePath(predicted,h));
  auto selected=i.marker(h,"mppi_selected",0,Marker::LINE_STRIP,.04,{1.f,.7f,.1f,1.f});i.points(selected,predicted);i.selected->publish(selected);
  Json::Value execution(Json::arrayValue);
  if(valid&&!i.context["execution_paused"].asBool()&&predicted.size()){execution.append(i.execution["odom"]["position"]);execution.append(predicted[std::min(Json::ArrayIndex(i.execution.get("sequence_index",0).asUInt()),predicted.size()-1)]);}
  i.executing->publish(i.makePath(execution,h));
  auto local=i.marker(h,"mppi_local_goal",0,Marker::SPHERE,.18,{.1f,.85f,1.f,1.f});
  if(valid&&i.plan["local_goal"].isArray()){auto p=vec3(i.plan["local_goal"]);local.pose.position.x=p[0];local.pose.position.y=p[1];local.pose.position.z=p[2];}else local.action=Marker::DELETE;
  i.local->publish(local);
  int64_t paths_done=monotonicNs();Json::Value trace(Json::arrayValue);
  // Full recorded motion stays in command_history.jsonl. Display only is capped.
  size_t stride=std::max(size_t(1),(i.trace.size()+1998)/1999);
  for(size_t j=0;j<i.trace.size();j+=stride)trace.append(array(i.trace[j]));
  if(i.trace.size()>1&&(i.trace.size()-1)%stride)trace.append(array(i.trace.back()));
  i.history->publish(i.makePath(trace,h));int64_t trace_done=monotonicNs();
  MarkerArray all;Marker clear;clear.action=Marker::DELETEALL;all.markers.push_back(clear);
  if(valid){int id=0;for(const auto&p:i.plan["spatial_paths"]){auto m=i.marker(h,"light_spatial_candidates",id++,Marker::LINE_STRIP,.012,{.1f,.7f,1.f,.35f});i.points(m,p,.03);all.markers.push_back(std::move(m));}
    auto anchors=i.marker(h,"light_spatial_anchors",0,Marker::SPHERE_LIST,.09,{.1f,.8f,1.f,.75f});i.points(anchors,i.plan["spatial_anchors"],.03);all.markers.push_back(std::move(anchors));
    id=0;const std::array<std::array<float,4>,3>colors={{{1.f,.5f,.05f,1.f},{.05f,.85f,.85f,1.f},{.8f,.1f,.85f,1.f}}};
    for(const auto&p:i.plan["candidates"]){auto m=i.marker(h,"mppi_candidate",id,Marker::LINE_STRIP,p["selected"].asBool()?.04:.02,colors[std::min(id,2)]);++id;i.points(m,p["path"],.05);all.markers.push_back(std::move(m));}
    auto ex=i.plan["start_exemption"];if(ex["active"].asBool()){Json::Value line(Json::arrayValue);line.append(ex["origin_body"]);line.append(ex["anchor_body"]);auto m=i.marker(h,"initial_blind_connector",100,Marker::LINE_STRIP,.06,{0.f,1.f,1.f,1.f});i.points(m,line);all.markers.push_back(std::move(m));}
  }
  if(i.execution["odom"]["position"].isArray()){
    auto label=i.marker(h,"mppi_status",0,Marker::TEXT_VIEW_FACING,.16,{1.f,1.f,1.f,1.f});auto p=vec3(i.execution["odom"]["position"]);label.pose.position.x=p[0];label.pose.position.y=p[1];label.pose.position.z=p[2]+1.;
    std::ostringstream text;text<<"costnav-mppi | C++ execution 20Hz / visualization 2Hz\n"<<i.execution.get("command_gate","waiting").asString()<<" | cost "<<i.plan.get("cost_version",0).asInt()<<" | valid "<<i.plan.get("valid_samples",0).asInt()<<"\nMPC "<<i.plan.get("total_ms",0.).asDouble()<<" ms | sequence "<<i.execution.get("sequence_index",0).asInt();label.text=text.str();MarkerArray hud;hud.markers.push_back(label);i.hud->publish(hud);all.markers.push_back(std::move(label));
  }
  i.candidates->publish(all);i.light_candidates->publish(all);int64_t marker_done=monotonicNs();
  if(i.reference_dirty){i.global->publish(i.makePath(i.reference.get("points",empty),h));i.reference_dirty=false;}
  i.writeStatus();int64_t done=monotonicNs();
  if(i.timing.is_open()){Json::Value t;t["sim_time"]=i.node.now().seconds();t["paths_ms"]=(paths_done-began)/1e6;t["trace_ms"]=(trace_done-paths_done)/1e6;t["markers_ms"]=(marker_done-trace_done)/1e6;t["global_status_log_ms"]=(done-marker_done)/1e6;t["total_ms"]=(done-began)/1e6;t["trace_total_points"]=Json::UInt64(i.trace.size());t["trace_display_points"]=trace.size();i.timing<<dump(t)<<'\n';i.timing.flush();}
}
}
#ifdef COSTNAV_VISUALIZATION_STANDALONE
int main(int argc,char**argv){
  rclcpp::init(argc,argv);auto node=std::make_shared<rclcpp::Node>("mppi_visualization");
  auto output=node->declare_parameter<std::string>("output","");costnav_mppi::Visualization view(*node,output);auto qos=rclcpp::QoS(1).transient_local();
  auto bind=[&](auto method){return [&,method](const std_msgs::msg::String&m){try{(view.*method)(costnav_mppi::parse(m.data));}catch(const std::exception&e){RCLCPP_WARN(node->get_logger(),"Visualization input: %s",e.what());}};};
  auto plan=node->create_subscription<std_msgs::msg::String>("/entry/mppi/plan",qos,bind(&costnav_mppi::Visualization::setPlan));
  auto context=node->create_subscription<std_msgs::msg::String>("/entry/mppi/context",qos,bind(&costnav_mppi::Visualization::setContext));
  auto execution=node->create_subscription<std_msgs::msg::String>("/entry/mppi/execution",rclcpp::QoS(1),bind(&costnav_mppi::Visualization::setExecution));
  auto global=node->create_subscription<std_msgs::msg::String>("/entry/mppi/global_reference",qos,bind(&costnav_mppi::Visualization::setGlobalReference));
  auto odom=node->create_subscription<nav_msgs::msg::Odometry>("/Odometry_gazebo",rclcpp::SensorDataQoS(),[&](const nav_msgs::msg::Odometry&m){if(m.header.frame_id=="world")view.appendOdometry(m);});
  auto timer=node->create_wall_timer(std::chrono::milliseconds(500),[&]{view.publish();});rclcpp::spin(node);rclcpp::shutdown();
}
#endif
