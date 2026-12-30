Q hint(const Q&a,const Q&b,const Q&sample){
    auto x=a.interpolate(b,.5f).to_array(), r=sample.to_array();
    for(int i=0;i<DIM;i++){
        float spread=i<DIM-3?.75f:.10f;
        float noise=2.f*(r[i]-Robot::s_a[i])/Robot::s_m[i]-1.f;
        float shift=0.f;
        x[i]=std::clamp(x[i]+shift+spread*noise,Robot::s_a[i],Robot::s_a[i]+Robot::s_m[i]);
    }
    return read_q(x.data());
}

// Stable storage lets the same 14-D spatial index as VAMP reference the samples.
#include <deque>
struct IndexTree {
    struct Node { Robot::ConfigurationBuffer x; int parent; bool blocked; };
    std::deque<Node> nodes;
    vamp::planning::NN<DIM> index;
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

// Seed a trapped branch with a short straight hand withdrawal.
// Approximate fingertip centre from the same sphere model used for collision.
#include <Eigen/Cholesky>
using V3=Eigen::Vector3f;
V3 tip(const Q&q){
    Robot::ConfigurationBlock<W> x;
    for(int j=0;j<DIM;j++)x[j]=q.broadcast(j);
    Robot::Spheres<W> s;
    Robot::sphere_fk<W>(x,s);
    auto X=s.x.to_array(),Y=s.y.to_array(),Z=s.z.to_array();
    constexpr int first=DIM==8?98:55, count=DIM==8?12:4;
    V3 c=V3::Zero();
    for(int i=first;i<first+count;i++)c+=V3(X[i*W],Y[i*W],Z[i*W]);
    return c/count;
}
// On a blocked branch try to retract the hand while allowing elbow motion.
// Damped least squares projects the sampled joint step onto a small hand step.
Q glide(const Q&q,const Q&r,float distance){
    V3 x=tip(q);
    int axis=std::abs(x[0])>std::abs(x[1])?0:1;
    V3 shift=V3::Zero();
    shift[axis]=-std::copysign(.032f,x[axis]);
    Eigen::Matrix<float,3,DIM> J;
    auto v=q.to_array(),y=r.to_array();
    Eigen::Matrix<float,DIM,1> dq;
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

Path indexed(const Q&a,const Q&b,const Env&e,Sampler&rng,int,int limit,int& used){
    IndexTree tree[2];
    tree[0].add(a,-1);
    tree[1].add(b,-1);
    if(edge(a,b,e)){Path p;p.push_back(a);p.push_back(b);return p;}
    int draws=0;
    struct Charge {
        int& total;
        int& draws;
        IndexTree* tree;
        ~Charge(){
            total+=std::max(draws,int(tree[0].nodes.size()+tree[1].nodes.size()));
        }
    } charge{used,draws,tree};
    auto room=[&](){return tree[0].nodes.size()+tree[1].nodes.size()<size_t(limit);};
    for(int t=0;t<limit && room();t++){
        ++draws;
        int flip=t%2;
        if(tree[0].nodes.size()>tree[1].nodes.size()*2)flip=1;
        if(tree[1].nodes.size()>tree[0].nodes.size()*2)flip=0;
        auto &A=tree[flip],&B=tree[!flip];
        Q r=rng.next();
        if(t%8<6 && t<1024)r=hint(a,b,r).interpolate(r,t<80?0.f:.48f);
        int i=A.closest(r);
        Q x=A.point(i);
        float d=x.distance(r);
        bool slide=t<4096 && A.nodes[i].blocked && t%5==0;
        if(!slide && A.nodes[i].blocked && d>4.f && t%16<14)continue;
        float h=t%3==2?.22f:.56f;
        Q q=slide?glide(x,r,d):x.interpolate(r,std::min(1.f,h/std::max(1.e-6f,d)));
        if(!edge(x,q,e)){A.nodes[i].blocked=true;continue;}
        i=A.add(q,i);
        int j=B.closest(q);
        auto v=B.point(j);
        int n=std::max(1,int(std::ceil(v.distance(q)/.56f)));
        for(int k=1;k<=n && room();++k){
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
    return {};
}
