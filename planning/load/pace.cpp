// Piecewise constant path acceleration. At each interval all checks are
// half-planes in the squared speeds x and y at its two ends.
#include <mujoco/mujoco.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
using namespace std;
namespace {
struct Line {double slope,offset;
    double at(double x)const{return offset+slope*x;}
};
struct Slice {
    vector<Line> low{{0,0}},high;
    double cap=1.e10;
    void bound(double a,double b,double c){ // a*x+b*y <= c
        if(c<0)cap=-1; // this implementation requires static feasibility
        if(b>0)high.push_back({-a/b,c/b});
        else if(b<0)low.push_back({-a/b,c/b});
        else if(a>0)cap=min(cap,c/a);
    }
    void box(double slope,double bias,double center,double span,double f,double h){
        double a=bias*(1-f)-slope*h,b=bias*f+slope*h;
        bound(a,b,span-center);
        bound(-a,-b,span+center);
    }
    // An infeasible x violates the two tightest lines. Their intersection
    // bounds every feasible x from above. Repeat until they overlap.
    double backward(double ymax){
        high.push_back({0,ymax});
        for(int it=0;it<128 && cap>=0;it++){
            auto less=[&](Line a,Line b){return a.at(cap)<b.at(cap);};
            auto l=*max_element(low.begin(),low.end(),less);
            auto u=*min_element(high.begin(),high.end(),less);
            if(l.at(cap)<=u.at(cap)+1.e-10)return cap;
            if(l.slope<=u.slope)return -1;
            // Round to the feasible side even when a nearly zero derivative
            // makes one slope huge, so forward substitution remains stable.
            cap=nextafter(min(cap,(u.offset-l.offset)/(l.slope-u.slope)),0.);
        }
        return -1;
    }
    double forward(double x)const{
        double y=1.e10;
        for(auto line:high)y=min(y,line.at(x));
        for(auto line:low)if(y+1.e-7<line.at(x))return -1;
        return max(0.,y);
    }
};
}
extern "C" int pace(const mjModel*m,mjData*d,int n,const double*s,
    const double*q,const double*v,const double*a,const double*vmax,
    const double*amax,const double*tmax,double*x){
    if(m->nq!=14 || m->nv!=14 || n<3)return 1;
    vector<Slice> limits(n-1);
    double end=0;
    for(int i=n-2;i>=0;i--){
        if(s[i+1]<=s[i])return 2;
        auto& c=limits[i];
        double h=.5/(s[i+1]-s[i]);
        for(int side=0;side<=1;++side){
            int j=14*(i+side);
            double g[14],A[14],B[14];
            mju_copy(d->qpos,q+j,14);
            mj_kinematics(m,d); mj_comPos(m,d);
            mju_zero(d->qvel,14);mj_comVel(m,d);
            mj_rne(m,d,0,g);
            mju_copy(d->qacc,v+j,14);mj_rne(m,d,1,A);
            mju_copy(d->qvel,v+j,14);mj_comVel(m,d);
            mju_copy(d->qacc,a+14*i,14);mj_rne(m,d,1,B);
            double speed=1.e10;
            for(int z=0;z<14;z++)if(v[j+z]!=0.)
                speed=min(speed,vmax[z]/abs(v[j+z]));
            for(int z=0;z<14;z++){
                double u=v[j+z];
                c.bound((1-side)*u*u,side*u*u,vmax[z]*vmax[z]);
                c.box(u,a[14*i+z],0,amax[z],side,h);
                // A shared path speed bounds all joints, including those
                // almost stationary while another joint limits the motion.
                double half=.5*m->dof_damping[z]*abs(u)*speed;
                double center=g[z]+half*((u>0)-(u<0));
                c.box(A[z]-g[z],B[z]-g[z],center,tmax[z]-half,side,h);
            }
        }
        end=c.backward(end);
        if(end<0)return 3;
    }
    x[0]=0;
    for(int i=0;i<n-1;++i){
        x[i+1]=limits[i].forward(x[i]);
        if(!(x[i+1]>=0) || x[i]+x[i+1]<=0)return 4;
    }
    return 0;
}
