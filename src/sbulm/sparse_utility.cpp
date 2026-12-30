// Sparse rectangular Hungarian algorithm with private stop columns.
// Dual labels satisfy u_i + v_j >= score_ij. A shortest augmenting
// path updates only reached columns and their matched rows.
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>
using namespace std;
extern "C" void match_util(int n,int m,const int* off,const int* j,const double* s,int* out,int greedy) {
    vector<int> owner(m+n,-1),col(n,-1),prev(m+n),choice(m+n);
    vector<double> u(n),v(m+n,0),d(m+n,INFINITY);
    vector<int> reached,seen;
    using P=pair<double,int>;
    for(int a=0;a<n;a++){
        if(greedy){
            int e=-1;
            for(int k=off[a];k<off[a+1];k++)
                if(owner[j[k]]<0 && s[k]>0 && (e<0||s[k]>s[e]))e=k;
            if(e>=0)owner[j[e]]=a;
            out[a]=e;
            continue;
        }
        u[a]=0;
        for(int k=off[a];k<off[a+1];k++)u[a]=max(u[a],s[k]-v[j[k]]);
        priority_queue<P,vector<P>,greater<P>> heap;
        auto expand=[&](int i,double cost){
            auto visit=[&](int b,int e,double value){
                double z=cost+max(0.,u[i]+v[b]-value);
                if(z<d[b]){
                    if(isinf(d[b]))seen.push_back(b);
                    d[b]=z;prev[b]=i;choice[b]=e;heap.emplace(z,b);
                }
            };
            for(int k=off[i];k<off[i+1];k++)visit(j[k],k,s[k]);
            visit(m+i,-1,0.);
        };
        expand(a,0.);
        while(!heap.empty()){
            auto [z,b]=heap.top();heap.pop();
            if(z>d[b])continue;
            if(owner[b]<0){
                u[a]-=z;
                for(int h:reached){
                    v[h]+=z-d[h];u[owner[h]]-=z-d[h];
                }
                while(b>=0){
                    int i=prev[b];owner[b]=i;out[i]=choice[b];
                    swap(col[i],b);
                }
                break;
            }
            reached.push_back(b);
            expand(owner[b],z);
        }
        for(int h:seen)d[h]=INFINITY;
        reached.clear();seen.clear();
    }
}
