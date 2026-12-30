#pragma once
#include <chrono>
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>

#include <vamp/planning/rrtc.hh>
#include <vamp/planning/simplify.hh>
#include <vamp/random/halton.hh>

using Q = Robot::Configuration;
constexpr auto W = vamp::FloatVectorWidth;
using Env = vamp::collision::Environment<vamp::FloatVector<W>>;
using Path = vamp::planning::Path<Robot>;
using Sampler = vamp::rng::Halton<Robot>;
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;

Q read_q(const float *p){
    Robot::ConfigurationBuffer data{};
    std::copy_n(p,DIM,data.begin());
    return Q(data.data());
}

Env scene(const float *p, int n){
    vamp::collision::Environment<float> e;
    for(int i=0;i<n;i++,p+=15){
        // Last three values store half-extents. Missing dimensions distinguish the other primitives.
        if(p[13]==0)e.spheres.emplace_back(p[0],p[1],p[2],p[12]);
        else if(p[14]==0){
            float h=p[13],x=h*p[9],y=h*p[10],z=h*p[11];
            auto &group=(x==0 && y==0)?e.z_aligned_capsules:e.capsules;
            group.emplace_back(p[0]+x,p[1]+y,p[2]+z,-2*x,-2*y,-2*z,p[12],.25f/(h*h));
        }
        else (p[11]==1.f?e.z_aligned_cuboids:e.cuboids).emplace_back(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],p[14]);
    }
    e.sort();
    return Env(e);
}

inline bool edge(const Q &a,const Q &b,const Env &e){
    return vamp::planning::validate_motion<Robot,W,Robot::resolution>(a,b,e);
}

// A small clearance at the original scene, never at the expense of either endpoint.
Env protected_scene(const float*p,int n,const Q&a,const Q&b,float margin){
    for(int i=0;i<3 && margin>0 && n>0;++i,margin*=.25f){
        std::vector<float> v(p,p+15*n);
        for(int j=12;j<15*n;j+=15){
            v[j]+=margin; // sphere or capsule radius, or first box half-extent
            if(v[j+2]>0){v[j+1]+=margin;v[j+2]+=margin;}
        }
        auto e=scene(v.data(),n);
        if(edge(a,a,e)&&edge(b,b,e))return e;
    }
    return scene(p,n);
}
