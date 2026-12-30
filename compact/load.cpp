#include <vamp/robots/baxter.hh>
struct Robot:vamp::robots::Baxter{
inline static thread_local unsigned payloads=0;
template<size_t W>
static bool fkcc(const vamp::collision::Environment<vamp::FloatVector<W>>&e,
const ConfigurationBlock<W>&q)noexcept{
if(!Baxter::fkcc<W>(e,q))return false;
if(!payloads)return true;
Spheres<W>s;
sphere_fk<W>(q,s);
using V=vamp::FloatVector<W>;
V x[2],y[2],z[2],radius=V::fill(.05f);
for(int a=0;a<2;a++){
if(!(payloads&(1<<a)))continue;
int offset=36*a;
auto tip=[offset](const auto&c){
auto mid=(c[offset+26]+c[offset+36])*.5f;
return mid+(mid-c[offset+17])*(.005f/.30625f);
};
x[a]=tip(s.x);y[a]=tip(s.y);z[a]=tip(s.z);
if(vamp::sphere_environment_in_collision(e,x[a],y[a],z[a],radius))return false;
for(int k=0;k<75;k++){
if(k>=offset+14&&k<=offset+38)continue;
if(vamp::sphere_sphere_self_collision<V>(x[a],y[a],z[a],radius,
s.x[k],s.y[k],s.z[k],s.r[k]))return false;
}
}
return payloads!=3||!vamp::sphere_sphere_self_collision<V>(
x[0],y[0],z[0],radius,x[1],y[1],z[1],radius);
}
};
#include <chrono>
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <vamp/robots/baxter.hh>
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
std::copy_n(p,14,data.begin());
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
if(margin>0&&n>0){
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
Path polish(const Path&p,const Env&e){
if(p.size()<3)return p;
auto trial=tauten<false>(p,e);
if(dense<320>(trial,e))return trial;
return tauten<true>(p,e);
}
static thread_local Deadline cutoff;
Q corridor(const Q&a,const Q&b,const Q&r,int side,int t){
const auto z=r.to_array();
int free=side==0?7:0;
float u=(z[free]-Robot::s_a[free])/Robot::s_m[free];
auto x=a.interpolate(b,u).to_array();
for(int j=side*7;j<side*7+7;j++){
float delta=2*(z[j]-Robot::s_a[j])/Robot::s_m[j]-1;
float radius=(j%7<4?.65f:.16f)*(t%4<2?1.f:2.f);
x[j]=std::clamp(x[j]+delta*radius+(j%7==3?.28f:0.f),Robot::s_a[j],Robot::s_a[j]+Robot::s_m[j]);
}
return read_q(x.data());
}
Q hint(const Q&a,const Q&b,const Q&sample){
auto x=a.interpolate(b,.5f).to_array(),r=sample.to_array();
for(int i=0;i<14;i++){
float spread=i%7<4?.75f:.10f;
float noise=2.f*(r[i]-Robot::s_a[i])/Robot::s_m[i]-1.f;
float shift=(i%7==3)?.52f:0.f;
x[i]=std::clamp(x[i]+shift+spread*noise,Robot::s_a[i],Robot::s_a[i]+Robot::s_m[i]);
}
return read_q(x.data());
}
#include <deque>
struct IndexTree{
struct Node{Robot::ConfigurationBuffer x;int parent;bool blocked;};
std::deque<Node>nodes;
vamp::planning::NN<14>index;
int add(const Q&q,int parent){
int id=int(nodes.size());
nodes.push_back({{},parent,false});
auto data=nodes.back().x.data();
q.to_array(data);
index.insert(vamp::planning::NNNode<14>{size_t(id),{data}});
return id;
}
int closest(const Q&q){
Robot::ConfigurationBuffer x;
q.to_array(x.data());
return int(index.nearest(vamp::planning::NNFloatArray<14>{x.data()})->first.index);
}
Q point(int i)const{return Q(nodes[i].x.data());}
void append(Path&p,int i){
for(;i>=0;i=nodes[i].parent)p.push_back(point(i));
}
};
Path indexed(const Q&a,const Q&b,const Env&e,Sampler&rng,int side,int limit,int&used){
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
if((t&15)==0&&Clock::now()>=cutoff)return{};
++draws;
int flip=t%2;
if(tree[0].nodes.size()>tree[1].nodes.size()*2)flip=1;
if(tree[1].nodes.size()>tree[0].nodes.size()*2)flip=0;
auto&A=tree[flip],&B=tree[!flip];
Q r=rng.next();
if(side>=0&&t%8<6)r=corridor(a,b,r,side,t);
else if(t%8<6)r=hint(a,b,r).interpolate(r,t<80?0.f:.48f);
if(side>=0){
auto x=r.to_array(),y=a.to_array();
int j=(1-side)*7;
std::copy_n(y.begin()+j,7,x.begin()+j);
r=read_q(x.data());
}
int i=A.closest(r);
Q x=A.point(i);
float d=x.distance(r);
if(A.nodes[i].blocked&&d>4.f&&t%16<14)continue;
float h=t%3==2?.22f:.56f;
Q q=x.interpolate(r,std::min(1.f,h/std::max(1.e-6f,d)));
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
Q splice(Q a,Q b){
auto x=a.to_array(),y=b.to_array();
std::copy_n(y.begin()+7,7,x.begin()+7);
return read_q(x.data());
}
struct Arc{
const Path&p;
std::vector<float>t{0.f};
explicit Arc(const Path&path):p(path){
for(size_t i=1;i<p.size();++i)t.push_back(t.back()+p[i-1].distance(p[i]));
float d=t.back();
if(d>0)for(auto&u:t)u/=d;
t.back()=1.f;
}
Q at(float f)const{
if(f<=0)return p.front();
if(f>=1)return p.back();
size_t k=std::upper_bound(t.begin(),t.end(),f)-t.begin();
return p[k-1].interpolate(p[k],(f-t[k-1])/(t[k]-t[k-1]));
}
};
Path synchronize(const Path&left,const Path&right){
Arc a(left),b(right);
auto knots=a.t;
knots.insert(knots.end(),b.t.begin(),b.t.end());
std::sort(knots.begin(),knots.end());
knots.erase(std::unique(knots.begin(),knots.end()),knots.end());
Path p;
for(float f:knots)p.push_back(splice(a.at(f),b.at(f)));
return p;
}
Path transfer(const Q&a,const Q&b,const Env&e,Sampler&rng,bool&finished,int&used){
constexpr int budget=16384,limit=budget/6;
if(edge(a,b,e)){Path p;p.push_back(a);p.push_back(b);return p;}
for(int first:{0,1}){
Q c=first?splice(a,b):splice(b,a);
if(!edge(c,c,e))continue;
auto p=indexed(a,c,e,rng,first,limit,used);
if(p.empty())continue;
auto q=indexed(c,b,e,rng,1-first,limit,used);
if(q.empty())continue;
p=polish(p,e);
q=polish(q,e);
auto sync=first?synchronize(q,p):synchronize(p,q);
if(dense<320>(sync,e)){
finished=true;
return sync;
}
p.insert(p.end(),q.begin()+1,q.end());
if(dense<320>(p,e))return p;
}
return indexed(a,b,e,rng,-1,budget-used,used);
}
extern "C" int query(int kind,const float*start,const float*goal,const float*boxes,int n,
int seed,int budget_us,int capacity,float*out){
if(kind%100!=87||kind/100>3)return-4;
cutoff=Clock::now()+std::chrono::microseconds(budget_us);
Robot::payloads=kind/100;
auto a=read_q(start),b=read_q(goal);
auto e=protected_scene(boxes,n,a,b,.0007f);
if(!edge(a,a,e))return-1;
if(!edge(b,b,e))return-2;
Sampler rng;
for(int i=0;i<seed;i++)rng.next();
rng.dist.rng.seed(seed);
bool ready=false;
int used=0;
auto p=transfer(a,b,e,rng,ready,used);
if(used>16384)return-5;
if(!ready&&p.size()>2&&Clock::now()<cutoff)p=polish(p,e);
if(int(p.size())>capacity)return-3;
for(auto&v:p){
auto x=v.to_array();
std::copy_n(x.begin(),14,out);
out+=14;
}
return p.size();
}
