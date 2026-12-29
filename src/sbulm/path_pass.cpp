// Each conditional pass integrates one link while traversing the sampled suffix.
#include <vector>
#include <algorithm>
#include <cmath>
#include <utility>
extern "C" int accumulate_paths(int n,int draws,const int *samples,const double *z,
                               const int *mask,double *out) {
    using Edge=std::pair<int,double>;
    std::vector<std::vector<Edge>> edges(2*n);
    for(int i=0;i<n;++i)
        for(int j=0;j<n;++j) {
            double a=z[i*(n+1)+j];
            if(!std::isfinite(a)) continue;
            if(mask[i]) edges[i].emplace_back(j,std::exp(a));
            if(mask[n+j]) edges[n+j].emplace_back(i,std::exp(a));
        }
    std::vector<int> parent(n);
    for(int b=0;b<draws;++b) {
        const int* child=samples+n*b;
        std::fill(parent.begin(),parent.end(),n);
        for(int i=0;i<n;++i) {
            int j=child[i];
            if(j<0 || j>n) return 1;
            if(j==n) continue;
            if(parent[j]!=n || !std::isfinite(z[i*(n+1)+j])) return 1;
            parent[j]=i;
        }
        for(int r=0;r<2;++r) {
            const int* next=r?parent.data():child;
            const int* owner=r?child:parent.data();
            for(int i=0;i<n;++i) {
                auto add=[&](int j,double w) {
                    for(;j!=n;j=next[j]) out[r?j*n+i:i*n+j]+=w;
                };
                if(!mask[r*n+i]) {add(next[i],1.); continue;}
                const auto& row=edges[r*n+i];
                double total=1.; // stop
                for(auto [j,w]:row) if(owner[j]==n || owner[j]==i) total+=w;
                for(auto [j,w]:row) if(owner[j]==n || owner[j]==i) add(j,w/total);
            }
        }
    }
    for(int i=0;i<n*n;++i) out[i]/=2.*draws;
    return 0;
}
