// Alternate shortening from each side, using a single high-resolution acceptance pass.
template<int resolution> bool dense(const Path&p,const Env&e){
    for(size_t i=1;i<p.size();i++)
        if(!vamp::planning::validate_motion<Robot,W,resolution>(p[i-1],p[i],e))return false;
    return true;
}

// Never throw away a safe shortcut just because a later change grazes an obstacle.
template<bool safe> bool clear(const Q&a,const Q&b,const Env&e){
    if constexpr(safe)return vamp::planning::validate_motion<Robot,W,320>(a,b,e);
    return edge(a,b,e);
}
// When moving a bend would hit an obstacle, cut across the two incident
// segments. Both endpoints stay on the original path.
template<bool safe> Path round_edges(const Path& p,const Env& e){
    Path out;
    out.push_back(p.front());
    for(size_t i=1;i+1<p.size();++i){
        const auto &a=out.back(), &x=p[i], &b=p[i+1];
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
template<bool safe> Path tauten(Path p,const Env&e){
    if(p.size()<3)return p;
    {
        Path r;
        size_t i=0;
        r.push_back(p[i]);
        while(i+1<p.size()){
            size_t j=p.size()-1;
            while(j>i+1 && !clear<safe>(p[i],p[j],e)) j=i+(j-i)/2;
            r.push_back(p[i=j]);
        }
        p=std::move(r);
    }
    for(int pass=0;pass<3;pass++){
        for(size_t i=1;i+1<p.size();){
            auto a=p[i-1],x=p[i],b=p[i+1];
            if(clear<safe>(a,b,e)){p.erase(p.begin()+i);continue;}
            const float d=a.distance(x), f=d/std::max(1.e-6f,d+x.distance(b));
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
// Straighten the distal joints against whole-path arclength. Keeping the
// shoulder timestamps intact often removes wrist motion without losing reach.
Path cord(Path p,const Env&e){
    if(p.size()<3)return p;
    std::vector<float> d(p.size(),0);
    for(size_t i=1;i<p.size();++i)d[i]=d[i-1]+p[i-1].distance(p[i]);
    if(d.back()<1.e-5f)return p;
    for(size_t i=1;i+1<p.size();i++){
        auto a=p[i].to_array();
        auto goal=p.front().interpolate(p.back(),d[i]/d.back()).to_array();
        for(int j=DIM-3;j<DIM;j++)a[j]=goal[j];
        auto q=read_q(a.data());
        auto &u=p[i-1],&v=p[i+1];
        if(u.distance(q)+q.distance(v)<u.distance(p[i])+p[i].distance(v) && edge(u,q,e)&&edge(q,v,e))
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
