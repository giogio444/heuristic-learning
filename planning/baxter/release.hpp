#include <queue>
#include <set>

// At a shoulder pitch behind vertical, rotating all joints together may
// require an extremely unlikely full-arm sample. Straighten the elbow and
// search only the first three joints until the shoulder can swing forward.
Path release_arm(const Q& a,const Q& b,const Env& e,int side,int& used){
    using Key=std::array<int,3>;
    constexpr float step=.18f;
    const int base=side*7, pitch=base+1;
    auto origin=a.to_array(),goal=b.to_array();
    if(origin[pitch]>=-M_PI_2 || goal[pitch]<=-M_PI_2 || used+4096>1000000)return {};
    origin[base+3]=0.f;
    Q start=read_q(origin.data());
    ++used;
    if(!clear<true>(a,start,e))return {};
    struct Node {Key key; Q q; int parent,depth;};
    std::vector<Node> nodes{{{},start,-1,0}};
    std::set<Key> seen{{0,0,0}};
    std::priority_queue<std::pair<float,int>> open;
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
            if(z==y[k] || seen.count(key))continue;
            if(used>=limit)return {};
            ++used;
            y[k]=z;
            auto q=read_q(y.data());
            if(!clear<true>(node.q,q,e))continue;
            seen.insert(key);
            open.emplace(y[pitch]-.5f*step*(node.depth+1),int(nodes.size()));
            nodes.push_back({key,q,i,node.depth+1});
        }
    }
    return {};
}
Path release_approach(const Q& a,const Q& b,const Env& e,int& used){
    Path full;
    full.push_back(a);
    for(int side:{0,1}){
        auto p=release_arm(full.back(),b,e,side,used);
        if(!p.empty())full.insert(full.end(),p.begin()+1,p.end());
    }
    return full;
}
