// For each potential outgoing update, change all connected prefix-suffix pairs.
#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>
extern "C" int controls(int n,int draws,const int *samples,const double *z,
                        const int *time,double *result) {
    using Edge=std::pair<int,double>;
    std::vector<std::vector<Edge>> edges(2*n);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        const double a=z[i*(n+1)+j];
        if(!std::isfinite(a)) continue;
        if(time[i]>=time[j]) return 1;
        edges[i].emplace_back(j,std::exp(a));
        edges[n+j].emplace_back(i,std::exp(a));
    }
    std::vector<int> parent(n);
    double *raw=result,*ends=raw+n*n,*delta=ends+n*n;
    for(int b=0;b<draws;++b) {
        const int* child=samples+n*b;
        std::fill(parent.begin(),parent.end(),n);
        for(int i=0;i<n;++i) {
            int j=child[i];
            if(j==n) continue;
            if(j<0 || j>n || parent[j]!=n || !std::isfinite(z[i*(n+1)+j])) return 1;
            parent[j]=i;
        }
        for(int r=0;r<2;++r) {
            const int* next=r?parent.data():child;
            const int* owner=r?child:parent.data();
            for(int i=0;i<n;++i) {
                const auto& row=edges[r*n+i];
                double total=1.;
                for(auto [j,w]:row) if(owner[j]==n || owner[j]==i) total+=w;
                for(auto [j,w]:row) if(owner[j]==n || owner[j]==i) {
                    const double p=w/total;
                    for(int t=j;t!=n;t=next[t]) {
                        ends[r?t*n+i:i*n+t]+=.5*p;
                        if(!r) {
                            if(child[i]==j) raw[i*n+t]+=1.;
                            for(int a=i;a!=n;a=parent[a])
                                delta[a*n+t]+=p-(child[i]==j);
                        }
                    }
                }
            }
        }
    }
    for(int i=0;i<3*n*n;++i) result[i]/=draws;
    return 0;
}
