// The integrated complex gain likelihood and its conditional mean share a solve.
// Accumulate the posterior impulse image at each time before applying the PSF.
#include "moving_bridge.cpp"

extern "C" void decode(int count, const double *start, const double *vel,
    const double *dest, const int *time, const double *theta, const double *trust,
    const C *anchor, const C *data, const C *gram, const int *labels,
    const double *noise, const double *ratio, double *logw, C *maps) {
    const double zero[N*D*2*H]={};
    Target target{start,vel,dest,theta,trust,zero,zero,time,anchor,data,gram};
    double peak=-INFINITY, sum=0.;
    for(int r=0;r<count;++r) {
        State s;
        bool linked[N]={};
        for(int i=0;i<N;++i) {
            s.y[i]=labels[r*N+i];
            if(s.y[i]<N)linked[s.y[i]]=true;
            std::copy_n(noise+(r*N+i)*2*H,2*H,s.u[i].begin());
        }
        double path[N*H*2];
        C gains[M];
        logw[r]=target.logp(s,path,gains)+ratio[r];
        if(logw[r]>peak) {
            double factor=std::exp(peak-logw[r]);
            for(int i=0;i<H*L*L;++i)maps[i]*=factor;
            sum*=factor;
            peak=logw[r];
        }
        double w=std::exp(logw[r]-peak);
        sum+=w;
        int m=0;
        auto add=[&](int h,const double* pos,double amplitude){
            double z=pos[0]+12,x=pos[1]+12;
            int a=int(std::floor(z)),b=int(std::floor(x));
            C value=w*amplitude*gains[m++];
            z-=a; x-=b;
            for(int i=0;i<2;++i)for(int j=0;j<2;++j) {
                int u=((a+i)%L+L)%L, v=((b+j)%L+L)%L;
                maps[(h*L+u)*L+v]+=value*(i?z:1.-z)*(j?x:1.-x);
            }
        };
        for(int i=0;i<N;++i) {
            int d=target.duration(s.y[i]);
            for(int h=0;h<d;++h)
                add(h,path+2*(i*H+h),s.y[i]<N && h==d-1?5.:1.3);
        }
        for(int j=0;j<N;++j)if(!linked[j])add(time[j]-1,dest+2*j,5.);
    }
    for(int i=0;i<H*L*L;++i)maps[i]/=sum;
}
