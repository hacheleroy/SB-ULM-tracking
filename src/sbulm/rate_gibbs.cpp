// One path per seed. Zero is a shared miss. Each frame has three local slots.
#include <random>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cstdint>
extern "C" int draw(int n,int m,int classes,const double *w,const int *id,
                    const double *p,uint64_t seed,int sweeps,int burn,double *out,double *velocity){
    std::mt19937_64 rng(seed);
    auto u=[&](){return std::generate_canonical<double,53>(rng);};
    std::vector<int> order(n),x(n*8);
    std::iota(order.begin(),order.end(),0);
    std::vector<unsigned char> taken(classes*8);
    std::vector<double> mass(m*8),cdf(m);
    for(int r=0;r<sweeps;++r){
        std::shuffle(order.begin(),order.end(),rng);
        for(int i:order){
            for(int t=0;t<8;++t)taken[t*classes+x[i*8+t]]=0;
            double sum=0;
            for(int a=0;a<m;++a){
                double z=w[i*m+a];
                for(int t=0;t<8;++t){
                    int j=((i*m+a)*8+t)*3;
                    double b=1;
                    for(int h=j;h<j+3;++h)b-=p[h]*taken[t*classes+id[h]];
                    mass[8*a+t]=b;
                    z*=b;
                }
                sum+=z;
                cdf[a]=sum;
                if(r>=burn){
                    int j=((i*m+a)*8+7)*3;
                    double scale=z/mass[8*a+7];
                    for(int h=j;h<j+3;++h)
                        out[i*classes+id[h]]+=scale*p[h]*(1-taken[7*classes+id[h]]);
                }
            }
            if(!(sum>0))return -1;
            // Each visit has its own normalizer. Accumulate in a separate row.
            if(r>=burn){
                for(int a=0;a<m;++a)
                    velocity[i*m+a]+=(cdf[a]-(a?cdf[a-1]:0.))/sum;
                double hit=0;
                for(int c=1;c<classes;++c){
                    double z=out[i*classes+c]/sum;
                    hit+=z;
                    out[(n+i)*classes+c]+=z;
                    out[i*classes+c]=0;
                }
                out[(n+i)*classes]+=1-hit;
            }
            int a=std::min(int(std::upper_bound(cdf.begin(),cdf.end(),u()*sum)-cdf.begin()),m-1);
            for(int t=0;t<8;++t){
                double z=u()*mass[8*a+t];
                int chosen=0,j=((i*m+a)*8+t)*3;
                for(int h=j;h<j+3;++h){
                    if(taken[t*classes+id[h]])continue;
                    if((z-=p[h])<0){chosen=id[h];break;}
                }
                if(chosen)taken[t*classes+chosen]=1;
                x[8*i+t]=chosen;
            }
        }
    }
    return 0;
}
