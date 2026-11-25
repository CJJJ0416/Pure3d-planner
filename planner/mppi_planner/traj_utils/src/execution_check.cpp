#include <costnav_mppi/runtime.hpp>
#include <iostream>
using namespace costnav_mppi;
void require(bool good,const char*why){if(!good)throw std::runtime_error(why);}
int main(){
  Json::Value p;p["state_time"]=10.;auto&e=p["execution_plan"];e["dt"]=.1;
  for(int i=0;i<=20;++i){e["velocity_world"].append(array(Vec2{.04*i,0.}));e["acceleration_world"].append(array(Vec2{.4,0.}));e["position"].append(array(Vec3{double(i),0.,.4}));e["yaw_rate"].append(.02*i);}
  TimedPlan plan;plan.load(p,0);auto ref=plan.sample(10.25);require(std::abs(ref.velocity[0]-.1)<1e-10,"elapsed interpolation");
  require(ref.index==2,"latency does not replay step zero");
  CommandTracker t;Vec2 previous_v{},previous_a{};double previous_w=0.;
  for(int i=0;i<300;++i){Reference r;r.velocity={(i<100?.8:-.8),.4};r.omega=i<100?1.2:-1.2;
    if(i==100)plan.load(p,1); // packet replacement does not reset tracker
    t.step(r,.05);require(norm(t.velocity)<=.8+1e-10,"speed bound");require(norm(t.acceleration)<=.6+1e-10,"acceleration bound");
    require(norm({(t.velocity[0]-previous_v[0])/.05,(t.velocity[1]-previous_v[1])/.05})<=.6+1e-8,"published acceleration");
    require(norm({(t.acceleration[0]-previous_a[0])/.05,(t.acceleration[1]-previous_a[1])/.05})<=3.+1e-8,"jerk bound");
    require(std::abs(t.omega)<=1.2+1e-10&&std::abs(t.omega-previous_w)/.05<=2.+1e-8,"yaw limits");
    previous_v=t.velocity;previous_a=t.acceleration;previous_w=t.omega;
  }
  auto before=t.velocity;t.step(ref,0.);require(t.velocity==before,"stopped sim clock");t.reset();require(norm(t.velocity)==0.,"gate resets command");
  bool rejected=false;try{p["execution_plan"]["dt"]=0.;plan.load(p,1);}catch(...){rejected=true;}require(rejected,"invalid plan rejected");
  std::cout<<"Timed execution, packet switch and unchanged motion limits passed\n";
}
