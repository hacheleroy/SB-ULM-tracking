// Whole-path independence MH on a fixed bank. A bit set in B[i,a,j]
// excludes the corresponding trajectory for j when i uses a.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <time.h>

namespace {
constexpr int N=32, M=8;
using Mask=uint16_t;
inline int count(Mask x){return __builtin_popcount(unsigned(x));}
inline int64_t cpu(){
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}

struct Policy{
    int n;
    int degree[N]{};
    int ahead[N]{};
    int next[N][N];
    const Mask *blocks;
    double score[M+1][M]{};
    int mode;
    Policy(int size,const Mask *b,int kind,const double *theta):n(size),blocks(b),mode(kind){
        for(int i=0;i<n;++i){
            for(int j=0;j<n;++j){
                Mask s=0;
                for(int a=0;a<M;++a)s|=b[(i*M+a)*n+j];
                if(s) next[i][degree[i]++]=j;
            }
            while(ahead[i]<degree[i] && next[i][ahead[i]]<i)++ahead[i];
        }
        for(int k=1;k<=M;++k) for(int c=1;c<k;++c){
            double f=double(c)/k;
            score[k][c]=std::log1p(-f)*(theta[0]+theta[1]*f+theta[2]*(1.-k/double(M)));
        }
    }
    Mask forbidden(int i,const int *x)const{
        Mask mask=0;
        for(int r=0;r<degree[i];++r){
            int j=next[i][r];
            mask|=blocks[(j*M+x[j])*n+i];
        }
        return mask;
    }
    double generate(int *x,std::mt19937_64 &rng)const{
        Mask used[N]{};
        double logq=0;
        for(int i=0;i<n;++i){
            double w[M]={},total=0;
            for(int a=0;a<M;++a){
                if(used[i]&(1<<a))continue;
                double s=0;
                if(mode!=0){
                    auto row=blocks+(i*M+a)*n;
                    for(int r=ahead[i];r<degree[i];++r){
                        int j=next[i][r];
                        if(!row[j])continue;
                        Mask busy=mode==1?0:used[j];
                        int c=count(row[j]&~busy);
                        s+=score[M-count(busy)][c];
                    }
                }
                // Bound the tilt. Every feasible path retains support.
                w[a]=std::exp(std::clamp(s,-20.,20.));
                total+=w[a];
            }
            double u=std::generate_canonical<double,53>(rng)*total;
            int chosen=0;
            for(int a=0;a<M;++a) if(w[a]){
                chosen=a;
                if((u-=w[a])<0)break;
            }
            logq+=std::log(w[chosen]/total);
            x[i]=chosen;
            for(int r=ahead[i];r<degree[i];++r){
                int j=next[i][r];
                used[j]|=blocks[(i*M+chosen)*n+j];
            }
        }
        return logq;
    }
};
}
// Modes 0,1,2 = sequential, static pair, adaptive pair. Mode 3 = random scan
// order Gibbs sweep. Accumulate exact one-site conditionals AFTER each sweep.
extern "C" int run_paths(int n,const Mask *b,int mode,const double *theta,
        uint64_t seed,int64_t budget,double *out,double *info){
    if(n<1||n>N||mode<0||mode>3||budget==0)return -1;
    int64_t start=cpu(),finish=start+budget,stamp=start;
    Policy policy(n,b,mode,theta);
    std::mt19937_64 rng(seed);
    int current[N]{},proposal[N]{},order[N];
    for(int i=0;i<n;++i)order[i]=i;
    double logq=0,acc=0,previous_acc=0;
    double rb[N*M]{};
    int steps=0;
    for(;;){
        if(mode==3){
            std::shuffle(order,order+n,rng);
            for(int r=0;r<n;++r){
                int i=order[r];
                unsigned free=(~policy.forbidden(i,current))&255u;
                int rank=std::uniform_int_distribution<int>(0,count(free)-1)(rng);
                while(rank-->0)free&=free-1;
                current[i]=__builtin_ctz(free);
            }
        }else{
            double q=policy.generate(proposal,rng);
            if(!steps || std::log(std::generate_canonical<double,53>(rng))<logq-q){
                logq=q;
                std::copy(proposal,proposal+n,current);
                if(steps)acc+=1;
            }
        }
        for(int i=0;i<n;++i){
            Mask mask=policy.forbidden(i,current);
            double mass=1./(M-count(mask));
            for(int a=0;a<M;++a)rb[i*M+a]=(mask&(1<<a))?0:mass;
        }
        for(int j=0;j<n*M;++j)out[j]+=rb[j];
        auto t=cpu();
        // Negative budget selects a deterministic number of proposals.
        if(budget>0 && t>finish){
            for(int j=0;j<n*M;++j)out[j]-=rb[j];
            break;
        }
        previous_acc=acc;
        stamp=t;
        ++steps;
        if(budget<0 && steps==-budget)break;
    }
    info[0]=previous_acc;
    info[1]=(stamp-start)*1e-6;
    return steps;
}
