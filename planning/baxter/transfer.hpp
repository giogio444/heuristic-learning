Q splice(Q a,Q b){
    auto x=a.to_array(),y=b.to_array();
    std::copy_n(y.begin()+7,7,x.begin()+7);
    return read_q(x.data());
}

// With independent arm routes their shortest product path has equal normalized arc progress.
struct Arc {
    const Path& p;
    std::vector<float> t{0.f};
    explicit Arc(const Path& path):p(path){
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


// Each subproblem has a stationary arm. Keep the valid serial path as a fallback.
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
    // Try the reduced search only if BOTH ordinary arm orders failed.
    if(rescue){
        auto from=release_approach(a,b,e,used),to=release_approach(b,a,e,used);
        if(from.size()+to.size()>2){
            bool ready=false;
            auto mid=transfer(from.back(),to.back(),e,rng,ready,used,false);
            if(mid.empty())return {};
            from.insert(from.end(),mid.begin()+1,mid.end());
            for(int i=int(to.size())-2;i>=0;--i)from.push_back(to[i]);
            return from;
        }
    }
    return indexed(a,b,e,rng,-1,budget-used,used);
}
