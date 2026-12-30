// Predict frame one relative to the mean of frames two through six.
// The caller has removed frame one from both precision and score arrays.
#include "moving_bridge.cpp"

extern "C" void predict_native(int count, const double *start, const double *vel,
    const double *dest, const int *time, const double *theta, const double *trust,
    const C *anchor, const C *data, const C *gram, const int *labels,
    const double *noise, double *loglik, C *maps) {
    const double zero[N*D*2*H]={};
    Target target{start,vel,dest,theta,trust,zero,zero,time,anchor,data,gram};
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
        loglik[r]=target.logp(s,path,gains);
        int m=0;
        auto add=[&](const double* pos,double amplitude){
            double z=pos[0]+12,x=pos[1]+12;
            int a=int(std::floor(z)),b=int(std::floor(x));
            C value=amplitude*gains[m++];
            z-=a; x-=b;
            for(int i=0;i<2;++i)for(int j=0;j<2;++j) {
                int u=((a+i)%L+L)%L, v=((b+j)%L+L)%L;
                maps[(r*L+u)*L+v]+=value*(i?z:1.-z)*(j?x:1.-x);
            }
        };
        for(int i=0;i<N;++i) {
            int d=target.duration(s.y[i]);
            for(int h=0;h<d;++h)
                add(path+2*(i*H+h),(h==0?1.:-.2)*(s.y[i]<N && h==d-1?5.:1.3));
        }
        // All unclaimed events occur after the missing frame.
        for(int j=0;j<N;++j)if(!linked[j])add(dest+2*j,-1.);
    }
}
