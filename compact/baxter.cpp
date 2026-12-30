#include <vamp/robots/baxter.hh>
using Robot=vamp::robots::Baxter;
#define DIM 14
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
Path polish(const Path&p,const Env&e){
if(p.size()<3)return p;
auto trial=tauten<false>(p,e);
if(dense<320>(trial,e))return trial;
return tauten<true>(p,e);
}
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
#include <queue>
#include <set>
Path release_arm(const Q&a,const Q&b,const Env&e,int side,int&used){
using Key=std::array<int,3>;
constexpr float step=.18f;
const int base=side*7,pitch=base+1;
auto origin=a.to_array(),goal=b.to_array();
if(origin[pitch]>=-M_PI_2||goal[pitch]<=-M_PI_2||used+4096>1000000)return{};
origin[base+3]=0.f;
Q start=read_q(origin.data());
++used;
if(!clear<true>(a,start,e))return{};
struct Node{Key key;Q q;int parent,depth;};
std::vector<Node>nodes{{{},start,-1,0}};
std::set<Key>seen{{0,0,0}};
std::priority_queue<std::pair<float,int>>open;
open.emplace(0.f,0);
int limit=used+4095;
while(!open.empty()){
int i=open.top().second;
open.pop();
auto node=nodes[i];
if(node.q.to_array()[pitch]>=std::min(-float(M_PI_2)*2/3,goal[pitch])){
Path path;
for(;i>=0;i=nodes[i].parent)path.push_back(nodes[i].q);
path.push_back(a);
std::reverse(path.begin(),path.end());
return polish(path,e);
}
for(int j=0;j<3;++j)for(int dir:{-1,1}){
auto key=node.key;
key[j]+=dir;
int k=base+j;
auto y=node.q.to_array();
float z=std::clamp(origin[k]+step*key[j],Robot::s_a[k],Robot::s_a[k]+Robot::s_m[k]);
if(z==y[k]||seen.count(key))continue;
if(used>=limit)return{};
++used;
y[k]=z;
auto q=read_q(y.data());
if(!clear<true>(node.q,q,e))continue;
seen.insert(key);
open.emplace(y[pitch]-.5f*step*(node.depth+1),int(nodes.size()));
nodes.push_back({key,q,i,node.depth+1});
}
}
return{};
}
Path release_approach(const Q&a,const Q&b,const Env&e,int&used){
Path full;
full.push_back(a);
for(int side:{0,1}){
auto p=release_arm(full.back(),b,e,side,used);
if(!p.empty())full.insert(full.end(),p.begin()+1,p.end());
}
return full;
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
Path transfer(const Q&a,const Q&b,const Env&e,Sampler&rng,bool&finished,int&used,bool rescue){
constexpr int budget=1000000;
if(edge(a,b,e)){Path p;p.push_back(a);p.push_back(b);return p;}
for(int first:{0,1}){
Q c=first?splice(a,b):splice(b,a);
if(!edge(c,c,e))continue;
auto p=indexed(a,c,e,rng,first,8192,used);
if(p.empty())continue;
auto q=indexed(c,b,e,rng,1-first,8192,used);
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
if(rescue){
auto from=release_approach(a,b,e,used),to=release_approach(b,a,e,used);
if(from.size()+to.size()>2){
bool ready=false;
auto mid=transfer(from.back(),to.back(),e,rng,ready,used,false);
if(mid.empty())return{};
from.insert(from.end(),mid.begin()+1,mid.end());
for(int i=int(to.size())-2;i>=0;--i)from.push_back(to[i]);
return from;
}
}
return indexed(a,b,e,rng,-1,budget-used,used);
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
auto safe=protected_scene(boxes,n,a,b,.0007f);
bool done=false;
int used=0;
if(edge(a,a,safe)&&edge(b,b,safe))path=transfer(a,b,safe,*rng,done,used,true);
if(used>1000000)return-5;
d[2]=used;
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
