// Reuse the collapsed complex Gaussian likelihood without changing the
// original sampler. The Python side draws independent exclusive covers.
#include "moving_bridge.cpp"

extern "C" void bridge_scores(int count, const double *start, const double *vel,
    const double *dest, const int *time, const double *theta, const double *trust,
    const C *anchor, const C *data, const C *gram, const int *labels,
    const double *epsilon, double *out) {
    const double zero[N*D*2*H]={};
    Target field{start,vel,dest,theta,trust,zero,zero,time,anchor,data,gram};
    State blank{};
    for(int& j:blank.y) j=N;
    const double birth=field.logp(blank);
    for(int r=0;r<count;r++){
        State s;
        double separate=0;
        for(int i=0;i<N;i++){
            int j=labels[r*N+i];
            s.y[i]=j;
            std::copy_n(epsilon+(r*N+i)*2*H,2*H,s.u[i].begin());
            if(j==N) continue;
            // Keep every bright arrival in the denominator. The numerator
            // changes its parent if linked and includes this source's weak path.
            blank.y[i]=j;
            blank.u[i]=s.u[i];
            separate+=field.logp(blank)-birth;
            blank.y[i]=N;
        }
        out[2*r]=field.logp(s)-birth;
        out[2*r+1]=separate;
    }
}
