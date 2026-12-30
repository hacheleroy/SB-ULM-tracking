// Sparse, consecutive-frame specialization of joint_transport and path_control.
// CSR rows end with a private stop represented by the sentinel m.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
extern "C" void features(int n,int m,const int *ptr,const int *dst,
                        const double *score,float *out) {
    for(int h=0;h<2;++h) {
        std::vector<double> free(m+1,1.);
        for(int i=n-1;i>=0;--i) {
            int begin=ptr[i],end=ptr[i+1];
            if(h && (i+1)%8==0)
                for(int l=begin;l<ptr[std::min(n,i+9)];++l) free[dst[l]]=1.;
            // Clear exactly the competition from the just-completed block.
            double mass=0.,plain=0.,mx=0.;
            for(int e=begin;e<end;e++) {
                double w=std::exp(score[e]);
                mass+=w*free[dst[e]]; plain+=w; mx=std::max(mx,w*free[dst[e]]);
            }
            for(int e=begin;e<end;e++) {
                int j=dst[e];
                double w=std::exp(score[e]),p=w*free[j]/mass;
                float *x=out+7*(h*ptr[n]+e);
                x[0]=score[e]/10; x[1]=std::log(std::max(1e-14,free[j]))/5;
                x[2]=p; x[3]=w/plain; x[4]=mx/mass; x[5]=1/mass;
                x[6]=j==m?0:.125;
                if(j!=m) free[j]*=1-p;
            }
        }
    }
}

extern "C" void draw(int n,int m,const int *ptr,const int *dst,
                     const double *score,const double *init,const double *kernel,
                     int seed,int draws,int sweeps,double *out) {
    std::mt19937 gen(seed);
    auto uniform=[&](){return std::generate_canonical<double,53>(gen);};
    int E=ptr[n];
    std::vector<int> old(n),proposed(n),used(m+1),rev(m+1);
    std::vector<double> den(m+1),w(E),q0(E),q(E);
    for(int e=0;e<E;e++) {
        w[e]=std::exp(score[e]); q0[e]=std::exp(init[e]); q[e]=std::exp(kernel[e]);
    }
    for(int rep=0;rep<draws;++rep) {
        std::fill(used.begin(),used.end(),0);
        std::fill(rev.begin(),rev.end(),0);
        for(int i=0;i<n;++i) old[i]=ptr[i+1]-1;
        for(int step=0;step<=sweeps;step++) {
            const auto &weights=step?q:q0;
            int block=step?8:n;
            for(int start=0;start<n;start+=block) {
                int end=std::min(n,start+block);
                for(int i=start;i<end;i++) used[dst[old[i]]]=rev[dst[old[i]]]=0;
                double ratio=0;
                for(int i=start;i<end;i++) {
                    double a=0,b=0;
                    for(int e=ptr[i];e<ptr[i+1];e++) {
                        if(!used[dst[e]]) a+=weights[e];
                        if(!rev[dst[e]]) b+=weights[e];
                    }
                    double u=uniform()*a;
                    int e=ptr[i];
                    while(e<ptr[i+1]-1 && (used[dst[e]] || (u-=weights[e])>=0)) ++e;
                    proposed[i]=e;
                    if(dst[e]!=m) used[dst[e]]=i+1;
                    if(dst[old[i]]!=m) rev[dst[old[i]]]=i+1;
                    if(step) ratio+=score[e]-score[old[i]]+kernel[old[i]]-kernel[e]+std::log(a/b);
                }
                bool accept=!step || std::log(uniform())<ratio;
                for(int i=start;i<end;i++) {
                    if(accept) rev[dst[old[i]]]=0;
                    else used[dst[proposed[i]]]=0;
                }
                for(int i=start;i<end;i++) {
                    if(accept) old[i]=proposed[i];
                    int j=dst[old[i]];
                    if(j!=m) used[j]=rev[j]=i+1;
                }
            }
        }
        // Row and column Gibbs means conditional on the rest of the matching.
        std::fill(den.begin(),den.end(),1.);
        for(int i=0;i<n;i++)
            for(int e=ptr[i];e<ptr[i+1]-1;e++)
                if(dst[old[i]]==m || e==old[i]) den[dst[e]]+=w[e];
        for(int i=0;i<n;i++) {
            out[old[i]]+=1.;
            double total=1.;
            for(int e=ptr[i];e<ptr[i+1]-1;e++)
                if(!used[dst[e]] || e==old[i]) total+=w[e];
            for(int e=ptr[i];e<ptr[i+1]-1;e++) {
                if(!used[dst[e]] || e==old[i]) out[E+e]+=w[e]/total;
                if(dst[old[i]]==m || e==old[i]) out[2*E+e]+=w[e]/den[dst[e]];
            }
        }
    }
}
