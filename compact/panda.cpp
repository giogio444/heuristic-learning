#include <vamp/robots/panda.hh>
using Robot=vamp::robots::Panda;
#define DIM 7
#include <chrono>
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <vamp/planning/rrtc.hh>
#include <vamp/planning/simplify.hh>
#include <vamp/random/halton.hh>
using Q=Robot::Configuration;
constexpr auto W=vamp::FloatVectorWidth;
using Env=vamp::collision::Environment<vamp::FloatVector<W>>;
using Path=vamp::planning::Path<Robot>;
using Sampler=vamp::rng::Halton<Robot>;
using Clock=std::chrono::steady_clock;
using Deadline=Clock::time_point;
Q read_q(const float*p){
Robot::ConfigurationBuffer data{};
std::copy_n(p,DIM,data.begin());
return Q(data.data());
}
Env scene(const float*p,int n){
vamp::collision::Environment<float>e;
for(int i=0;i<n;i++,p+=15){
if(p[13]==0)e.spheres.emplace_back(p[0],p[1],p[2],p[12]);
else if(p[14]==0){
float h=p[13],x=h*p[9],y=h*p[10],z=h*p[11];
auto&group=(x==0&&y==0)?e.z_aligned_capsules:e.capsules;
group.emplace_back(p[0]+x,p[1]+y,p[2]+z,-2*x,-2*y,-2*z,p[12],.25f/(h*h));
}
else(p[11]==1.f?e.z_aligned_cuboids:e.cuboids).emplace_back(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],p[14]);
}
e.sort();
return Env(e);
}
inline bool edge(const Q&a,const Q&b,const Env&e){
return vamp::planning::validate_motion<Robot,W,Robot::resolution>(a,b,e);
}
Env protected_scene(const float*p,int n,const Q&a,const Q&b,float margin){
for(int i=0;i<3&&margin>0&&n>0;++i,margin*=.25f){
std::vector<float>v(p,p+15*n);
for(int j=12;j<15*n;j+=15){
v[j]+=margin;
if(v[j+2]>0){v[j+1]+=margin;v[j+2]+=margin;}
}
auto e=scene(v.data(),n);
if(edge(a,a,e)&&edge(b,b,e))return e;
}
return scene(p,n);
}
template<int resolution>bool dense(const Path&p,const Env&e){
for(size_t i=1;i<p.size();i++)
if(!vamp::planning::validate_motion<Robot,W,resolution>(p[i-1],p[i],e))return false;
return true;
}
template<bool safe>bool clear(const Q&a,const Q&b,const Env&e){
if constexpr(safe)return vamp::planning::validate_motion<Robot,W,320>(a,b,e);
return edge(a,b,e);
}
template<bool safe>Path round_edges(const Path&p,const Env&e){
Path out;
out.push_back(p.front());
for(size_t i=1;i+1<p.size();++i){
const auto&a=out.back(),&x=p[i],&b=p[i+1];
if(clear<safe>(a,b,e))continue;
bool cut=false;
for(float t:{.65f,.26f,.10f}){
auto u=x.interpolate(a,t),v=x.interpolate(b,t);
if(!clear<safe>(u,v,e))continue;
out.push_back(u);
out.push_back(v);
cut=true;
break;
}
if(!cut)out.push_back(x);
}
out.push_back(p.back());
return out;
}
template<bool safe>Path tauten(Path p,const Env&e){
if(p.size()<3)return p;
{
Path r;
size_t i=0;
r.push_back(p[i]);
while(i+1<p.size()){
size_t j=p.size()-1;
while(j>i+1&&!clear<safe>(p[i],p[j],e))j=i+(j-i)/2;
r.push_back(p[i=j]);
}
p=std::move(r);
}
for(int pass=0;pass<3;pass++){
for(size_t i=1;i+1<p.size();){
auto a=p[i-1],x=p[i],b=p[i+1];
if(clear<safe>(a,b,e)){p.erase(p.begin()+i);continue;}
const float d=a.distance(x),f=d/std::max(1.e-6f,d+x.distance(b));
const Q target=a.interpolate(b,f);
for(float amount:{.70f,.21f,.055f}){
auto q=x.interpolate(target,amount);
if(clear<safe>(a,q,e)&&clear<safe>(q,b,e)){
p[i]=q;
break;
}
}
++i;
}
std::reverse(p.begin(),p.end());
}
std::reverse(p.begin(),p.end());
return p;
}
Path cord(Path p,const Env&e){
if(p.size()<3)return p;
std::vector<float>d(p.size(),0);
for(size_t i=1;i<p.size();++i)d[i]=d[i-1]+p[i-1].distance(p[i]);
if(d.back()<1.e-5f)return p;
for(size_t i=1;i+1<p.size();i++){
auto a=p[i].to_array();
auto goal=p.front().interpolate(p.back(),d[i]/d.back()).to_array();
for(int j=DIM-3;j<DIM;j++)a[j]=goal[j];
auto q=read_q(a.data());
auto&u=p[i-1],&v=p[i+1];
if(u.distance(q)+q.distance(v)<u.distance(p[i])+p[i].distance(v)&&edge(u,q,e)&&edge(q,v,e))
p[i]=q;
}
return p;
}
Path polish(const Path&p,const Env&e){
if(p.size()<3)return p;
auto trial=round_edges<false>(cord(tauten<false>(p,e),e),e);
if(dense<320>(trial,e))return trial;
return tauten<true>(p,e);
}
Q hint(const Q&a,const Q&b,const Q&sample){
auto x=a.interpolate(b,.5f).to_array(),r=sample.to_array();
for(int i=0;i<DIM;i++){
float spread=i<DIM-3?.75f:.10f;
float noise=2.f*(r[i]-Robot::s_a[i])/Robot::s_m[i]-1.f;
float shift=0.f;
x[i]=std::clamp(x[i]+shift+spread*noise,Robot::s_a[i],Robot::s_a[i]+Robot::s_m[i]);
}
return read_q(x.data());
}
#include <deque>
struct IndexTree{
struct Node{Robot::ConfigurationBuffer x;int parent;bool blocked;};
std::deque<Node>nodes;
vamp::planning::NN<DIM>index;
int add(const Q&q,int parent){
int id=int(nodes.size());
nodes.push_back({{},parent,false});
auto data=nodes.back().x.data();
q.to_array(data);
index.insert(vamp::planning::NNNode<DIM>{size_t(id),{data}});
return id;
}
int closest(const Q&q){
Robot::ConfigurationBuffer x;
q.to_array(x.data());
return int(index.nearest(vamp::planning::NNFloatArray<DIM>{x.data()})->first.index);
}
Q point(int i)const{return Q(nodes[i].x.data());}
void append(Path&p,int i){
for(;i>=0;i=nodes[i].parent)p.push_back(point(i));
}
};
#include <Eigen/Cholesky>
using V3=Eigen::Vector3f;
V3 tip(const Q&q){
Robot::ConfigurationBlock<W>x;
for(int j=0;j<DIM;j++)x[j]=q.broadcast(j);
Robot::Spheres<W>s;
Robot::sphere_fk<W>(x,s);
auto X=s.x.to_array(),Y=s.y.to_array(),Z=s.z.to_array();
constexpr int first=DIM==8?98:55,count=DIM==8?12:4;
V3 c=V3::Zero();
for(int i=first;i<first+count;i++)c+=V3(X[i*W],Y[i*W],Z[i*W]);
return c/count;
}
Q glide(const Q&q,const Q&r,float distance){
V3 x=tip(q);
int axis=std::abs(x[0])>std::abs(x[1])?0:1;
V3 shift=V3::Zero();
shift[axis]=-std::copysign(.032f,x[axis]);
Eigen::Matrix<float,3,DIM>J;
auto v=q.to_array(),y=r.to_array();
Eigen::Matrix<float,DIM,1>dq;
for(int j=0;j<DIM;j++){
auto d=v;d[j]+=.001f;
J.col(j)=(tip(read_q(d.data()))-x)*1000.f;
dq[j]=.30f*(y[j]-v[j])/std::max(.30f,distance);
}
V3 w=(J*J.transpose()+.004f*Eigen::Matrix3f::Identity()).ldlt().solve(shift-J*dq);
for(int j=0;j<DIM;j++)
v[j]=std::clamp(v[j]+dq[j]+J.col(j).dot(w),Robot::s_a[j],Robot::s_a[j]+Robot::s_m[j]);
return read_q(v.data());
}
Path indexed(const Q&a,const Q&b,const Env&e,Sampler&rng,int,int limit,int&used){
IndexTree tree[2];
tree[0].add(a,-1);
tree[1].add(b,-1);
if(edge(a,b,e)){Path p;p.push_back(a);p.push_back(b);return p;}
int draws=0;
struct Charge{
int&total;
int&draws;
IndexTree*tree;
~Charge(){
total+=std::max(draws,int(tree[0].nodes.size()+tree[1].nodes.size()));
}
}charge{used,draws,tree};
auto room=[&](){return tree[0].nodes.size()+tree[1].nodes.size()<size_t(limit);};
for(int t=0;t<limit&&room();t++){
++draws;
int flip=t%2;
if(tree[0].nodes.size()>tree[1].nodes.size()*2)flip=1;
if(tree[1].nodes.size()>tree[0].nodes.size()*2)flip=0;
auto&A=tree[flip],&B=tree[!flip];
Q r=rng.next();
if(t%8<6&&t<1024)r=hint(a,b,r).interpolate(r,t<80?0.f:.48f);
int i=A.closest(r);
Q x=A.point(i);
float d=x.distance(r);
bool slide=t<4096&&A.nodes[i].blocked&&t%5==0;
if(!slide&&A.nodes[i].blocked&&d>4.f&&t%16<14)continue;
float h=t%3==2?.22f:.56f;
Q q=slide?glide(x,r,d):x.interpolate(r,std::min(1.f,h/std::max(1.e-6f,d)));
if(!edge(x,q,e)){A.nodes[i].blocked=true;continue;}
i=A.add(q,i);
int j=B.closest(q);
auto v=B.point(j);
int n=std::max(1,int(std::ceil(v.distance(q)/.56f)));
for(int k=1;k<=n&&room();++k){
auto z=k==n?q:v.interpolate(q,float(k)/n);
if(!edge(B.point(j),z,e))break;
if(k==n){
Path p;
A.append(p,i);
std::reverse(p.begin(),p.end());
B.append(p,j);
if(flip)std::reverse(p.begin(),p.end());
return p;
}
j=B.add(z,j);
}
}
return{};
}
static thread_local double searchms,polishms;
Path transfer(const Q&a,const Q&b,const Env&e,Sampler&rng,bool&,int&used,bool){
auto begin=Clock::now();
auto path=indexed(a,b,e,rng,-1,1000000,used);
auto mid=Clock::now();auto p=polish(path,e);
searchms=std::chrono::duration<double,std::milli>(mid-begin).count();
polishms=std::chrono::duration<double,std::milli>(Clock::now()-mid).count();return p;
}
using namespace std::chrono;
static double millis(Deadline t){return duration<double,std::milli>(Clock::now()-t).count();}
extern "C" int plan(int kind,const float*start,const float*goals,int ng,const float*boxes,int n,
int cap,float*out,double*d){
auto t=Clock::now();
const auto a=read_q(start);
std::vector<Q>target;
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
if(used>1000000)return-5;
d[2]=used;
d[4]=searchms;d[5]=polishms;
d[3]=millis(t);
}
d[1]=millis(t);
if(path.size()>size_t(cap))return-3;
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
Robot::ConfigurationBlock<W>x;
for(int j=0;j<DIM;j++)x[j]=a.broadcast(j);
Robot::Spheres<W>m;
Robot::sphere_fk<W>(x,m);
auto X=m.x.to_array(),Y=m.y.to_array(),Z=m.z.to_array(),R=m.r.to_array();
for(int i=0;i<Robot::n_spheres;i++){
int j=i*W;
xyz[4*i]=X[j];xyz[4*i+1]=Y[j];xyz[4*i+2]=Z[j];xyz[4*i+3]=R[j];
}
}
