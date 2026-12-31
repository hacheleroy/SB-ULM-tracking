// Fixed disjoint blocks learned from the conflict graph. No chain state
// enters block selection. Each visit integrates the same conditional it draws.
#include <algorithm>
#include <cstdint>
#include <random>
#include <time.h>

namespace {
using Mask = uint16_t;
constexpr int N=32, M=8;
int64_t now(){
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}
struct Edge { double score; int i,j; };
inline int size(int mask){return __builtin_popcount(unsigned(mask));}
int member(int mask, int rank){
    while(rank-->0)mask &= mask-1;
    return __builtin_ctz(mask);
}
}
extern "C" int run_paths(int n,const Mask *b,int mode,const double *theta,
        uint64_t seed,int64_t budget,double *out,double *info){
    if(n<1||n>N||mode<0||mode>2||!budget)return -1;
    auto start=now(),last=start;
    int deg[N]{},adj[N][N],mate[N],order[N],m=0,ne=0;
    Edge edges[N*N];
    std::mt19937_64 rng(seed);
    auto block=[&](int i,int a,int j){return b[(i*M+a)*n+j];};
    for(int i=0;i<n;++i){
        mate[i]=-1;
        for(int j=0;j<n;++j){
            int touched=0;
            for(int a=0;a<M;++a)touched|=block(i,a,j);
            if(touched)adj[i][deg[i]++]=j;
        }
    }
    if(mode)for(int i=0;i<n;++i)for(int r=0;r<deg[i];++r){
        int j=adj[i][r];
        if(i>=j)continue;
        int clashes=0,peak=0;
        for(int a=0;a<M;++a){
            clashes+=size(block(i,a,j));
            peak=std::max({peak,size(block(i,a,j)),size(block(j,a,i))});
        }
        double score=mode==1?clashes:clashes+theta[0]*peak+
            theta[1]*(deg[i]+deg[j]-2)-theta[2];
        if(score>0)edges[ne++]={score,i,j};
    }
    std::sort(edges,edges+ne,[](Edge a,Edge b){return a.score>b.score;});
    int pairs=0;
    for(int r=0;r<ne;++r){
        auto [s,i,j]=edges[r];
        if(mate[i]<0&&mate[j]<0){mate[i]=j;mate[j]=i;++pairs;}
    }
    for(int i=0;i<n;++i)if(mate[i]<0||mate[i]>i)order[m++]=i;
    int x[N]{},steps=0;
    auto available=[&](int i){
        int mask=255;
        for(int r=0;r<deg[i];++r){
            int j=adj[i][r];
            if(j!=mate[i])mask&=~block(j,x[j],i);
        }
        return mask;
    };
    double rb[N*M];
    for(;;){
        std::shuffle(order,order+m,rng);
        for(int r=0;r<m;++r){
            int i=order[r],j=mate[i],left=available(i);
            if(j<0){
                double p=1./size(left);
                x[i]=member(left,std::uniform_int_distribution<int>(0,size(left)-1)(rng));
                for(int a=0;a<M;++a)rb[i*M+a]=(left>>a&1)*p;
            }else{
                int right=available(j),total=0,rows[M];
                for(int a=0;a<M;++a){
                    rows[a]=(left>>a&1)?size(right&~block(i,a,j)):0;
                    total+=rows[a];
                }
                int rank=std::uniform_int_distribution<int>(0,total-1)(rng);
                int k=0;
                while(rank>=rows[k]){rank-=rows[k];++k;}
                x[i]=k;
                x[j]=member(right&~block(i,k,j),rank);
                double p=1./total;
                for(int a=0;a<M;++a){
                    rb[i*M+a]=rows[a]*p;
                    rb[j*M+a]=(right>>a&1)?size(left&~block(j,a,i))*p:0;
                }
            }
        }
        for(int k=0;k<n*M;++k)out[k]+=rb[k];
        auto stamp=now();
        if(budget>0&&stamp>start+budget){
            for(int k=0;k<n*M;++k)out[k]-=rb[k];
            break;
        }
        last=stamp;
        if(++steps==-budget)break;
    }
    info[0]=pairs;
    info[1]=(last-start)*1e-6;
    return steps;
}
