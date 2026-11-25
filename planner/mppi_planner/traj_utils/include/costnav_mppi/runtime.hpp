#pragma once
#include <jsoncpp/json/json.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

namespace costnav_mppi {
using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;
inline int64_t monotonicNs() {
  timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t);
  return int64_t(t.tv_sec)*1000000000LL+t.tv_nsec;
}
inline Json::Value parse(const std::string &s) {
  Json::CharReaderBuilder b; Json::Value v; std::string error;
  std::unique_ptr<Json::CharReader> reader(b.newCharReader());
  if (!reader->parse(s.data(), s.data()+s.size(), &v, &error)) throw std::runtime_error(error);
  return v;
}
inline std::string dump(const Json::Value &v) {
  Json::StreamWriterBuilder b; b["indentation"]=""; return Json::writeString(b,v);
}
inline Json::Value array(Vec2 v) { Json::Value a(Json::arrayValue); for(auto x:v)a.append(x);return a; }
inline Json::Value array(Vec3 v) { Json::Value a(Json::arrayValue); for(auto x:v)a.append(x);return a; }
inline Vec2 vec2(const Json::Value &a) {return {a[0].asDouble(),a[1].asDouble()};}
inline Vec3 vec3(const Json::Value &a) {return {a[0].asDouble(),a[1].asDouble(),a[2].asDouble()};}
inline double norm(Vec2 v) {return std::hypot(v[0],v[1]);}
inline Vec2 clip(Vec2 v,double limit) {
  double scale=std::min(1.,limit/std::max(norm(v),1e-12));return {v[0]*scale,v[1]*scale};
}
struct Reference {Vec2 velocity{},acceleration{};Vec3 position{};double omega=0.;size_t index=0;};
struct TimedPlan {
  Json::Value packet;
  double start=0.,dt=.1; int64_t received=0;
  std::vector<Vec2> velocity, acceleration; std::vector<Vec3> position;
  std::vector<double> omega;
  void load(const Json::Value &p,int64_t wall) {
    auto e=p["execution_plan"];
    if(!e.isObject()) throw std::runtime_error("missing execution_plan");
    double step=e["dt"].asDouble();
    size_t count=e["velocity_world"].size();
    if(!(step>0.)||count<2||e["position"].size()!=count||e["acceleration_world"].size()!=count||e["yaw_rate"].size()!=count)
      throw std::runtime_error("invalid timed execution arrays");
    std::vector<Vec2> vv,aa;std::vector<Vec3>pp;std::vector<double>ww;
    for(size_t i=0;i<count;++i){
      auto v=vec2(e["velocity_world"][Json::ArrayIndex(i)]);
      auto a=vec2(e["acceleration_world"][Json::ArrayIndex(i)]);
      auto x=vec3(e["position"][Json::ArrayIndex(i)]);double w=e["yaw_rate"][Json::ArrayIndex(i)].asDouble();
      for(double q:{v[0],v[1],a[0],a[1],x[0],x[1],x[2],w}) if(!std::isfinite(q))throw std::runtime_error("nonfinite execution array");
      vv.push_back(v);aa.push_back(a);pp.push_back(x);ww.push_back(w);
    }
    start=p["state_time"].asDouble();if(!std::isfinite(start))throw std::runtime_error("invalid state_time");
    packet=p;received=wall;dt=step;velocity=std::move(vv);acceleration=std::move(aa);position=std::move(pp);omega=std::move(ww);
  }
  Reference sample(double now) const {
    if(velocity.empty())throw std::runtime_error("empty execution plan");
    double t=std::clamp((now-start)/dt,0.,double(velocity.size()-1));
    size_t i=std::min(size_t(t),velocity.size()-2);double f=t-i;Reference r;r.index=i;
    for(size_t k=0;k<2;++k){r.velocity[k]=(1-f)*velocity[i][k]+f*velocity[i+1][k];r.acceleration[k]=(1-f)*acceleration[i][k]+f*acceleration[i+1][k];}
    for(size_t k=0;k<3;++k)r.position[k]=(1-f)*position[i][k]+f*position[i+1][k];
    r.omega=(1-f)*omega[i]+f*omega[i+1];return r;
  }
};
// This adapter preserves Config's speed/acceleration/jerk/yaw limits across
// packet switches. Accepting a plan never resets its execution state.
struct CommandTracker {
  Vec2 velocity{},acceleration{};double omega=0.;bool active=false;
  void reset(){velocity={0.,0.};acceleration={0.,0.};omega=0.;active=false;}
  void step(const Reference&r,double dt,double speed=.8,double amax=.6,double jerk=3.,double wmax=1.2,double alphamax=2.){
    if(!(dt>0.))return;
    Vec2 desired{(r.velocity[0]-velocity[0])/dt,(r.velocity[1]-velocity[1])/dt};
    auto delta=clip({desired[0]-acceleration[0],desired[1]-acceleration[1]},jerk*dt);
    acceleration=clip({acceleration[0]+delta[0],acceleration[1]+delta[1]},amax);
    velocity=clip({velocity[0]+acceleration[0]*dt,velocity[1]+acceleration[1]*dt},speed);
    omega=std::clamp(omega+std::clamp(r.omega-omega,-alphamax*dt,alphamax*dt),-wmax,wmax);active=true;
  }
};
}
