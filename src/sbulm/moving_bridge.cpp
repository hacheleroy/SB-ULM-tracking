// Continuous first-return bridges. Fixed six-frame innovation vectors are
// retained even after exit, so every transition has a common base measure.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>
#include <random>

namespace {
using C=std::complex<double>;
constexpr int N=8, H=6, L=25, D=N+H+1, M=N*(H+1);
using Noise=std::array<double,2*H>;
struct State {
    int y[N];
    Noise u[N];
};
struct Term {
    int h,z,x;
    double a,b,scale;
    C score;
    void set(int time,double p,double q,double s,const C* data) {
        h=time; scale=s;
        p+=L/2; q+=L/2;
        z=int(std::floor(p)); x=int(std::floor(q));
        a=p-z; b=q-x;
        z=(z%L+L)%L; x=(x%L+L)%L;
        score=0.;
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)
            score+=s*(i?a:1-a)*(j?b:1-b)*data[(h*L+(z+i)%L)*L+(x+j)%L];
    }
    C cross(const Term& t,const C* gram) const {
        const C* k=gram+(h*H+t.h)*L*L;
        double w[]={(1-a)*t.a,(1-a)*(1-t.a)+a*t.a,a*(1-t.a)};
        double v[]={(1-b)*t.b,(1-b)*(1-t.b)+b*t.b,b*(1-t.b)};
        C r=0.;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)
            r+=w[i]*v[j]*k[((z-t.z+i+2*L-1)%L)*L+(x-t.x+j+2*L-1)%L];
        return r*(scale*t.scale);
    }
};

struct Target {
    const double *start,*vel,*dest,*theta,*trust,*prior,*shift;
    const int *time;
    const C *anchor,*data,*gram;
    int duration(int j)const{return j<N?time[j]:j-N;}
    double logp(const State &s,double *path=nullptr,C *gains=nullptr,
                std::mt19937 *engine=nullptr)const{
        Term terms[M];
        double diag[M]={},value=0;
        C sub[M]={},rhs[M]={};
        bool assigned[N]={};
        int m=0;
        for(int i=0;i<N;i++){
            int j=s.y[i],d=duration(j);
            if(j<N)assigned[j]=true;
            value+=prior[i*D+j];
            const double *mu=shift+(i*D+j)*H*2;
            double walk[2]={},prev[2]={start[2*i],start[2*i+1]};
            for(int k=0;k<2*H;k++){
                // Change of variables e = u + mu, relative to standard Gaussian u.
                value-=mu[k]*(s.u[i][k]+.5*mu[k]);
                if(k<2*d)walk[k%2]+=.48*(s.u[i][k]+mu[k]);
            }
            double offset[2]={};
            for(int h=0;h<d;h++){
                double r2=0,phase=theta[2];
                for(int l=0;l<2;l++){
                    int k=2*h+l;
                    offset[l]+=.48*(s.u[i][k]+mu[k]);
                    double slope=j<N?(dest[2*j+l]-start[2*i+l]-walk[l])/d:vel[2*i+l];
                    double pos=start[2*i+l]+(h+1)*slope+offset[l];
                    if(j<N && h+1==d)pos=dest[2*j+l];
                    double dx=pos-prev[l];
                    r2+=dx*dx; phase+=theta[3+l]*dx;
                    prev[l]=pos;
                    if(path)path[i*2*H+k]=pos;
                }
                double mag=theta[0]*std::exp(-theta[1]*r2)*(h?theta[5]:trust[i]);
                C rho=std::polar(mag,phase);
                double var=1-mag*mag,inv=1/var;
                value-=std::log(var);
                diag[m]+=inv;
                if(h==0){
                    C init=rho*anchor[i];
                    rhs[m]=init*inv; value-=std::norm(init)*inv;
                }else{
                    diag[m-1]+=mag*mag*inv;
                    sub[m]=-rho*inv;
                }
                terms[m++].set(h,prev[0],prev[1],j<N && h+1==d?5.:1.3,data);
            }
        }
        // Unclaimed bright events have independent zero-mean unit gains.
        for(int j=0;j<N;j++)if(!assigned[j]){
            diag[m]=1.;
            terms[m++].set(time[j]-1,dest[2*j],dest[2*j+1],5.,data);
        }
        // Cholesky of gain precision plus the projected observation Gram.
        // Store reciprocal diagonals and solve the lower triangular system.
        C A[M][M];
        for(int i=0;i<m;i++){
            C b=terms[i].score+rhs[i];
            double d=diag[i]+terms[i].cross(terms[i],gram).real();
            for(int j=0;j<i;j++){
                C r=terms[i].cross(terms[j],gram);
                if(j==i-1)r+=sub[i];
                for(int k=0;k<j;k++)r-=A[i][k]*std::conj(A[j][k]);
                A[i][j]=r*A[j][j].real();
                d-=std::norm(A[i][j]);
                b-=A[i][j]*rhs[j];
            }
            if(!(d>0))return NAN;
            A[i][i]=1./std::sqrt(d);
            rhs[i]=b*A[i][i].real();
            value+=std::norm(rhs[i])-std::log(d);
        }
        if(gains){
            std::normal_distribution<double> normal(0.,std::sqrt(.5));
            for(int i=m-1;i>=0;i--){
                C b=rhs[i];
                if(engine)b+=C(normal(*engine),normal(*engine));
                for(int j=i+1;j<m;j++)b-=std::conj(A[j][i])*gains[j];
                gains[i]=b*A[i][i].real();
            }
        }
        return value;
    }
};
}

extern "C" double run_moving(int burn,int keep,int seed,const double *start,
    const double *vel,const double *dest,const int *time,const double *theta,
    const double *trust,const C *anchor,const C *data,const C *gram,
    const double *prior,const double *logq,const double *shift,double *out,
    double *info,int *last,double *path,C *gain,double *moments){
    Target target{start,vel,dest,theta,trust,prior,shift,time,anchor,data,gram};
    State s;
    std::mt19937 rng(seed);
    auto U=[&](){return std::generate_canonical<double,32>(rng);};
    std::normal_distribution<double> normal;
    int order[N];
    for(int i=0;i<N;i++){
        order[i]=i;
        s.y[i]=N;
        for(auto &z:s.u[i])z=normal(rng);
    }
    if(!keep){
        for(int i=0;i<N;i++){
            s.y[i]=last[i];
            for(int k=0;k<2*H;k++)s.u[i][k]=path[2*H*i+k];
        }
        return target.logp(s,nullptr,gain);
    }
    double weight=target.logp(s);
    for(int it=0;it<burn+keep;it++){
        std::shuffle(order,order+N,rng);
        for(int i:order){
            State next=s;
            double u=U(),ratio=0;
            int kind=u<.6?0:(u<.8?1:2);
            if(kind==0){
                bool blocked[N]={};
                for(int l=0;l<N;l++)if(l!=i && s.y[l]<N)blocked[s.y[l]]=true;
                const double* q=logq+i*D;
                double weights[D],sum=0;
                for(int j=0;j<D;j++){
                    weights[j]=(j<N && blocked[j])?0:std::exp(q[j]);
                    sum+=weights[j];
                }
                double r=U()*sum;int j=0;
                while(j<D-1 && (r-=weights[j])>=0)j++;
                next.y[i]=j;
                ratio=q[s.y[i]]-q[j]; // exclusion normalizer cancels
            }else if(kind==1){
                int j=int(U()*(N-1));if(j>=i)j++;
                std::swap(next.y[i],next.y[j]);
            }
            if(kind!=1){
                double beta=kind==2?.4:.72;
                for(double &z:next.u[i])z=std::sqrt(1-beta*beta)*z+beta*normal(rng);
            }
            double proposed=target.logp(next);
            if(!std::isfinite(proposed))return NAN;
            bool accept=std::log(U())<proposed-weight+ratio;
            if(it>=burn){
                info[2*kind]+=1;
                info[2*kind+1]+=accept;
                info[6]+=(accept && next.y[i]!=s.y[i]);
            }
            if(accept){s=next;weight=proposed;}
        }
        if(it>=burn)for(int i=0;i<N;i++){
            int index=i*D+s.y[i];
            out[index]+=1./keep;
            if(moments)for(int k=0;k<2*H;k++){
                int a=index*2*H+k;
                moments[a]+=(s.u[i][k]+shift[a])/keep;
            }
        }
    }
    for(int i=0;i<N;i++)last[i]=s.y[i];
    target.logp(s,path,gain,&rng);
    return weight;
}

