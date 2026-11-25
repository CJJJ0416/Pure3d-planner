#pragma once
#include <jsoncpp/json/json.h>
#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <memory>
namespace costnav_mppi {
// Reusable interface. Call these methods from the owning executor thread.
// No map building, optimization or command publication belongs in this class.
class Visualization {
 public:
  explicit Visualization(rclcpp::Node &node,const std::string &output="");
  ~Visualization();
  void setPlan(const Json::Value &packet);
  void setContext(const Json::Value &context);
  void setExecution(const Json::Value &feedback);
  void setGlobalReference(const Json::Value &reference);
  void appendOdometry(const nav_msgs::msg::Odometry &odom);
  void publish();
 private:
  struct Impl;std::unique_ptr<Impl> impl_;
};
}
