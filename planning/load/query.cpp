// Single-query loaded version of the frozen corridor planner.
#include <vamp/robots/baxter.hh>
#include "payload.hpp"
#include "core.hpp"
#include "rope.hpp"
static thread_local Deadline cutoff;
#include "index_tree.hpp"
#include "transfer.hpp"

extern "C" int query(int kind,const float *start,const float *goal,const float *boxes,int n,
                     int seed,int budget_us,int capacity,float *out){
    if(kind%100!=87 || kind/100>3)return -4;
    cutoff=Clock::now()+std::chrono::microseconds(budget_us);
    Robot::payloads=kind/100;
    auto a=read_q(start),b=read_q(goal);
    auto e=protected_scene(boxes,n,a,b,.0007f);
    if(!edge(a,a,e))return -1;
    if(!edge(b,b,e))return -2;
    Sampler rng;
    for(int i=0;i<seed;i++)rng.next();
    rng.dist.rng.seed(seed);
    bool ready=false;
    int used=0;
    auto p=transfer(a,b,e,rng,ready,used);
    if(used>16384)return -5;
    if(!ready && p.size()>2 && Clock::now()<cutoff)p=polish(p,e);
    if(int(p.size())>capacity)return -3;
    for(auto&v:p){
        auto x=v.to_array();
        std::copy_n(x.begin(),14,out);
        out+=14;
    }
    return p.size();
}
