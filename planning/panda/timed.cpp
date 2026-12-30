// One request from an already encoded MBM scene. All methods receive the same goal set.
#include "robot.hpp"
#include "core.hpp"
#include "rope.hpp"
#include "index_tree.hpp"
#if DIM == 14
#include "release.hpp"
#include "transfer.hpp"
#else
// Single moving chain. The arm search and its shortening are the two operations retained from transfer().
static thread_local double searchms,polishms;
Path transfer(const Q&a,const Q&b,const Env&e,Sampler&rng,bool&,int&used,bool){
    auto begin=Clock::now();
    auto path=indexed(a,b,e,rng,-1,1000000,used);
    auto mid=Clock::now(); auto p=polish(path,e);
    searchms=std::chrono::duration<double,std::milli>(mid-begin).count();
    polishms=std::chrono::duration<double,std::milli>(Clock::now()-mid).count();return p;
}
#endif
using namespace std::chrono;
static double millis(Deadline t){return duration<double,std::milli>(Clock::now()-t).count();}
extern "C" int plan(int kind,const float *start,const float *goals,int ng,const float *boxes,int n,
                      int cap,float*out,double*d){
    auto t=Clock::now();
    const auto a=read_q(start);
    std::vector<Q> target;
    for(int k=0;k<ng;k++)target.push_back(read_q(goals+k*DIM));
    const auto&b=target.front();
    auto e=scene(boxes,n);
    auto rng=std::make_shared<Sampler>();
    rng->reset();
    d[0]=millis(t);
    t=Clock::now();
    Path path;
    if(kind==0){
        vamp::planning::RRTCSettings opt;
        opt.range=.5f;
        opt.max_samples=opt.max_iterations=1000000;
        auto x=vamp::planning::RRTC<Robot,W,Robot::resolution>::solve(a,target,e,opt,rng);
        path=std::move(x.path);
        d[2]=x.iterations;
        d[3]=x.nanoseconds*1.e-6;
    }else{
        searchms=polishms=0;
        auto safe=protected_scene(boxes,n,a,b,.0007f);
        bool done=false;
        int used=0;
        if(edge(a,a,safe)&&edge(b,b,safe))path=transfer(a,b,safe,*rng,done,used,true);
        if(used>1000000)return -5;
        d[2]=used;
        d[4]=searchms;d[5]=polishms;
        d[3]=millis(t);
    }
    d[1]=millis(t);
    if(path.size()>size_t(cap))return -3;
    for(const auto&q:path){auto v=q.to_array();std::copy_n(v.begin(),DIM,out);out+=DIM;}
    return int(path.size());
}

extern "C" void bounds(float*a,float*b){
    for(int j=0;j<DIM;++j){a[j]=Robot::s_a[j];b[j]=a[j]+Robot::s_m[j];}
}
extern "C" int valid(const float*x,const float*p,int n){
    auto e=scene(p,n);
    auto q=read_q(x);
    return edge(q,q,e);
}
extern "C" void balls(const float*q,float*xyz){
    auto a=read_q(q);
    Robot::ConfigurationBlock<W> x;
    for(int j=0;j<DIM;j++)x[j]=a.broadcast(j);
    Robot::Spheres<W> m;
    Robot::sphere_fk<W>(x,m);
    auto X=m.x.to_array(),Y=m.y.to_array(),Z=m.z.to_array(),R=m.r.to_array();
    for(int i=0;i<Robot::n_spheres;i++){
        int j=i*W;
        xyz[4*i]=X[j]; xyz[4*i+1]=Y[j]; xyz[4*i+2]=Z[j]; xyz[4*i+3]=R[j];
    }
}
