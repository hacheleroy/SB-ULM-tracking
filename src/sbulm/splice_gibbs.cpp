// Multitrack heat bath over discrete bridge indices. Zero is a private miss.
#include <algorithm>
#include <random>
#include <numeric>
#include <vector>
#include <cstdint>
#include <time.h>
namespace {
int64_t now(){
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}
}
extern "C" int bridge(int n,int capacity,int ng,const int *ptr,const int *path,
    const int *group,const double *weight,uint64_t seed,int64_t budget,
    double *out,int *choice,double *elapsed){
    auto start=now(),last=start;
    std::mt19937_64 rng(seed);
    std::vector<int> order(n),previous(n);
    std::iota(order.begin(),order.end(),0);
    std::vector<unsigned char> used(capacity);
    std::vector<double> prob(ptr[n]),rb(ng);
    std::copy(ptr,ptr+n,choice);
    int count=0;
    auto mark=[&](int a,int v){
        for(int t=0;t<8;++t)used[path[a*8+t]]=v;
        used[0]=0;
    };
    for(;;){
        std::copy(choice,choice+n,previous.begin());
        std::shuffle(order.begin(),order.end(),rng);
        std::fill(rb.begin(),rb.end(),0.);
        for(int i:order){
            mark(choice[i],0);
            double total=0;
            for(int a=ptr[i];a<ptr[i+1];++a){
                auto x=path+a*8;
                int blocked=0;
                for(int t=0;t<8;++t)blocked|=used[x[t]];
                prob[a]=blocked?0.:weight[a];
                total+=prob[a];
            }
            if(!(total>0))return -1;
            double u=std::generate_canonical<double,53>(rng)*total;
            int select=ptr[i];
            for(int a=ptr[i];a<ptr[i+1];++a){
                rb[group[a]]+=prob[a]/total;
                if(u>=0 && (u-=prob[a])<0)select=a;
            }
            choice[i]=select;
            mark(select,1);
        }
        for(int g=0;g<ng;++g)out[g]+=rb[g];
        auto stop=now();
        if(budget>0&&stop-start>budget){
            for(int g=0;g<ng;++g)out[g]-=rb[g];
            std::copy(previous.begin(),previous.end(),choice);
            break;
        }
        last=stop;
        if(++count==-budget)break;
    }
    *elapsed=(last-start)*1.e-6;
    return count;
}
