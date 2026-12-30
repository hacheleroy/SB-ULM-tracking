// Exact weighted matching on the union of two bipartite matchings.
// Vertices of the conflict graph are candidate links.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

static double add(double x,double y) {
    return std::max(x,y)+std::log1p(std::exp(-std::abs(x-y)));
}

// Condition on the first bit when the component is a cycle. In either
// case eliminate the remaining path from right to left.
extern "C" double chain(int n, const int *a, const int *b, const double *s,
                        double *p, int draws, int seed, unsigned char *out) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> unif;
    std::vector<char> seen(n);
    std::vector<int> v;
    std::vector<double> take[2];
    double total=0;
    for(int pass=0;pass<2;pass++) for(int start=0;start<n;start++){
        if(seen[start]||(!pass && a[start]>=0 && b[start]>=0))continue;
        if(a[start]<0 && b[start]<0){
            double z=add(0,s[start]);
            total+=z;
            p[start]=std::exp(s[start]-z);
            for(int d=0;d<draws;d++)out[d*n+start]=unif(gen)<p[start];
            seen[start]=1;
            continue;
        }
        v.clear();
        int k=start;
        while(k>=0 && !seen[k]){
            seen[k]=1;
            v.push_back(k);
            k=(a[k]>=0 && !seen[a[k]])?a[k]:b[k];
        }
        int m=v.size();
        double logz[2]={0,0};
        for(int c=0;c<=pass;c++){
            take[c].resize(m);
            double next=0;
            for(int h=m-1;h>=0;h--){
                double diff=s[v[h]]-next;
                bool forbid=pass && (h==0 || (c && (h==1 || h==m-1)));
                next=forbid?0:add(0,diff);
                logz[c]+=next;
                take[c][h]=forbid?0:std::exp(diff-next);
            }
            if(c){logz[c]+=s[start];take[c][0]=1;}
        }
        double z=pass?add(logz[0],logz[1]):logz[0];
        total+=z;
        double q=pass?std::exp(logz[1]-z):0;
        double prev[2]={0,0};
        for(int h=0;h<m;h++){
            double mass=0;
            for(int c=0;c<=pass;c++){
                prev[c]=(1-prev[c])*take[c][h];
                mass+=(c?q:1-q)*prev[c];
            }
            p[v[h]]=mass;
        }
        for(int d=0;d<draws;d++){
            int c=pass && unif(gen)<q;
            bool last=false;
            for(int h=0;h<m;h++){
                last=!last && unif(gen)<take[c][h];
                out[d*n+v[h]]=last;
            }
        }
    }
    return total;
}
