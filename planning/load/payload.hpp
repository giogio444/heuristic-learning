// The gripped spheres are centered at the tool frames of the pinned Baxter model.
// The midpoint of opposite fingertip centers lies 5 mm behind the tool.
// Wrist sphere 1 lies 311.25 mm behind it, on the same axis (see wrist.py).
struct Robot : vamp::robots::Baxter {
    inline static thread_local unsigned payloads=0;
    template<size_t W>
    static bool fkcc(const vamp::collision::Environment<vamp::FloatVector<W>>&e,
                     const ConfigurationBlock<W>&q) noexcept {
        if(!Baxter::fkcc<W>(e,q))return false;
        if(!payloads)return true;
        Spheres<W> s;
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
            x[a]=tip(s.x); y[a]=tip(s.y); z[a]=tip(s.z);
            if(vamp::sphere_environment_in_collision(e,x[a],y[a],z[a],radius))return false;
            for(int k=0;k<75;k++){
                // Exclude the same weld and parent, matching this physical model.
                if(k>=offset+14 && k<=offset+38)continue;
                if(vamp::sphere_sphere_self_collision<V>(x[a],y[a],z[a],radius,
                     s.x[k],s.y[k],s.z[k],s.r[k])) return false;
            }
        }
        return payloads!=3 || !vamp::sphere_sphere_self_collision<V>(
            x[0],y[0],z[0],radius,x[1],y[1],z[1],radius);
    }
};
