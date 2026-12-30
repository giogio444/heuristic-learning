#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>
using Clock=std::chrono::steady_clock;
using Q=std::array<double,14>;
using Path=std::vector<Q>;
struct Node{Q q;int prev;};
using Tree=std::vector<Node>;
Q lerp(const Q&a,const Q&b,double u){
Q r;
for(int k=0;k<14;k++)r[k]=a[k]+(b[k]-a[k])*u;
return r;
}
double distance(const Q&a,const Q&b){
double s=0;
for(int k=0;k<14;k++)s+=(a[k]-b[k])*(a[k]-b[k]);
return std::sqrt(s);
}
int nearest(const Tree&tree,const Q&q){
int best=0;
double score=1e100;
for(int i=0;i<(int)tree.size();i++){
double s=distance(tree[i].q,q);
if(s<score){best=i;score=s;}
}
return best;
}
struct World{
const mjModel*m;
mjData*d;
const double*effort;
bool free(const Q&q,bool hold)const{
std::copy(q.begin(),q.end(),d->qpos);
mj_kinematics(m,d);
mj_collision(m,d);
if(d->ncon)return false;
if(!hold)return true;
mj_comPos(m,d);
for(int j=0;j<14;j++){
int id=m->jnt_bodyid[j];
const double*x=d->xanchor+3*j,*z=d->xaxis+3*j,*c=d->subtree_com+3*id;
double moment=9.81*m->body_subtreemass[id]*(z[0]*(c[1]-x[1])-z[1]*(c[0]-x[0]));
if(std::abs(moment)>effort[j])return false;
}
return true;
}
bool edge(const Q&a,const Q&b)const{
int n=std::max(2,int(std::ceil(distance(a,b)/.042)));
for(int i=1;i<n;i++)
if(!free(lerp(a,b,double(i)/n),i%3==0))return false;
return true;
}
Path trim(const Path&path)const{
Path out={path.front()};
for(int i=0;i+1<(int)path.size();){
int j=path.size()-1;
while(j>i+1&&!edge(path[i],path[j]))--j;
out.push_back(path[j]);
i=j;
}
return out;
}
};
extern "C" int route(mjModel*m,mjData*d,const Q*start,const Q*goal,const double*effort,
int us,int seed,int bias,Q*out){
World w{m,d,effort};
if(m->nq!=14||m->njnt!=14)return-1;
auto until=Clock::now()+std::chrono::microseconds(us);
Tree trees[2]={{{*start,-1}},{{*goal,-1}}};
std::mt19937 gen(seed);
std::uniform_real_distribution<double>u(0,1);
for(int t=0;Clock::now()<until;t++){
Tree&A=trees[t%2],&B=trees[1-t%2];
Q q=lerp(*start,*goal,u(gen));
bool local=bias&&t%4<2;
for(int k=0;k<14;k++){
double a=m->jnt_range[2*k],b=m->jnt_range[2*k+1];
double span=(bias==2&&k%7>=4)?.20:1.35;
q[k]=local?std::clamp(q[k]+span*(u(gen)-.5),a+.003,b-.003):a+(b-a)*u(gen);
}
int i=nearest(A,q);
q=lerp(A[i].q,q,std::min(1.,.43/std::max(1e-9,distance(A[i].q,q))));
if(!w.free(q,true)||!w.edge(A[i].q,q))continue;
A.push_back({q,i});
int j=nearest(B,q);
while(Clock::now()<until){
double delta=distance(q,B[j].q);
if(delta<=.43){
if(!w.edge(B[j].q,q))break;
Path path;
for(int k=A.size()-1;k>=0;k=A[k].prev)path.push_back(A[k].q);
std::reverse(path.begin(),path.end());
for(;j>=0;j=B[j].prev)path.push_back(B[j].q);
if(t%2)std::reverse(path.begin(),path.end());
path=w.trim(path);
if(path.size()>128)return 0;
std::copy(path.begin(),path.end(),out);
return path.size();
}
auto v=lerp(B[j].q,q,.43/delta);
if(!w.free(v,true)||!w.edge(B[j].q,v))break;
B.push_back({v,j});
j=B.size()-1;
}
}
return 0;
}
extern "C" bool inverse(const mjModel*m,mjData*d,int side,const double*target,
const double*rotation,double*q){
if(m->nq!=14||m->nv!=14||m->nsite!=2||side<0||side>1)return false;
double J[6*14],A[6*6],e[6],dy[6],step[14],dq[4],R[9];
int offset=7*side;
for(int iter=0;iter<32;iter++){
std::copy_n(q,7,d->qpos+offset);
mj_kinematics(m,d);
mju_sub3(e,target,d->site_xpos+3*side);
mju_mulMatMatT(R,rotation,d->site_xmat+9*side,3,3,3);
mju_mat2Quat(dq,R);
mju_quat2Vel(e+3,dq,1.);
if(mju_norm3(e)<.0006&&mju_norm3(e+3)<.004)return true;
mj_comPos(m,d);
mj_jacSite(m,d,J,J+42,side);
mju_mulMatMatT(A,J,J,6,14,6);
for(int i=0;i<6;i++)A[i*7]+=.0004;
if(mju_cholFactor(A,6,1e-12)<6)return false;
mju_cholSolve(dy,A,e,6);
mju_mulMatTVec(step,J,dy,6,14);
double scale=1.;
for(int k=offset;k<offset+7;k++)scale=std::max(scale,std::abs(step[k])/.45);
for(int k=offset;k<offset+7;k++)
q[k-offset]=std::clamp(q[k-offset]+step[k]/scale,m->jnt_range[2*k],m->jnt_range[2*k+1]);
}
return false;
}
extern "C" bool coefficients(const mjModel*m,mjData*d,int n,const Q*q,const Q*v,
const Q*a,Q*g,Q*h){
if(m->nq!=14||m->nv!=14)return false;
for(int i=0;i<n;i++){
std::copy_n(q[i].data(),14,d->qpos);
mj_kinematics(m,d);
mj_collision(m,d);
if(d->ncon)return false;
mj_comPos(m,d);
for(int k=0;k<14;k++){
auto p=d->xanchor+3*k,z=d->xaxis+3*k;
int body=m->jnt_bodyid[k];
auto c=d->subtree_com+3*body;
g[i][k]=9.81*m->body_subtreemass[body]*(z[0]*(c[1]-p[1])-z[1]*(c[0]-p[0]));
}
std::copy_n(v[i].data(),14,d->qvel);
std::copy_n(a[i].data(),14,d->qacc);
mj_comVel(m,d);
mj_rne(m,d,1,h[i].data());
}
return true;
}
