// Draw near a random point between endpoints. Use the nonmoving arm
// as the source of an independent coordinate on the Halton sequence.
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
    auto x=a.interpolate(b,.5f).to_array(), r=sample.to_array();
    for(int i=0;i<14;i++){
        float spread=i%7<4?.75f:.10f;
        float noise=2.f*(r[i]-Robot::s_a[i])/Robot::s_m[i]-1.f;
        float shift=(i%7==3) ? .52f : 0.f;
        x[i]=std::clamp(x[i]+shift+spread*noise,Robot::s_a[i],Robot::s_a[i]+Robot::s_m[i]);
    }
    return read_q(x.data());
}

// Stable storage lets the same 14-D spatial index as VAMP reference the samples.
#include <deque>
struct IndexTree {
    struct Node { Robot::ConfigurationBuffer x; int parent; bool blocked; };
    std::deque<Node> nodes;
    vamp::planning::NN<14> index;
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

Path indexed(const Q&a,const Q&b,const Env&e,Sampler&rng,int side,int limit,int& used){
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
        if((t&15)==0 && Clock::now()>=cutoff)return {};
        ++draws;
        int flip=t%2;
        if(tree[0].nodes.size()>tree[1].nodes.size()*2)flip=1;
        if(tree[1].nodes.size()>tree[0].nodes.size()*2)flip=0;
        auto &A=tree[flip],&B=tree[!flip];
        Q r=rng.next();
        if(side>=0 && t%8<6)r=corridor(a,b,r,side,t);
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
        if(A.nodes[i].blocked && d>4.f && t%16<14)continue;
        float h=t%3==2?.22f:.56f;
        Q q=x.interpolate(r,std::min(1.f,h/std::max(1.e-6f,d)));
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
