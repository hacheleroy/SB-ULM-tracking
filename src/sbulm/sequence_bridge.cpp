// Pairwise forward filtering and backward sampling over a whole movie.
// A node is a complete frame or a visible tracklet / missing slot.
// Each switch is relative to the two current paths, so the state space
// is binary even for a large population. Identity at node zero is fixed.
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

extern "C" void draw_iq(const double* y, const int* t, const int* gap,
                     const double* params, const double* bridge,
                     int T, int n, int* h, int burn, int thin, int count,
                     unsigned seed, int* out, const double* links) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U;
    std::vector<int> order(n),sw(T),back(2*T);
    for(int j=0;j<n;j++)order[j]=j;
    const double a=params[0], b=params[1], w=0.5/(params[2]*params[2]);
    for(int it=0;it<burn+thin*count;it++){
        std::shuffle(order.begin(),order.end(),rng);
        for(int p=0;p+1<n;p+=2){
            int i=order[p],j=order[p+1];
            auto pos=[&](int k,int bit,int offset=0){
                return y+2*((t[k]+offset)*n+h[k*n+(bit?j:i)]);
            };
            // Optional log phase factors between consecutive visible observations.
            // Table 2*k is the edge into node k. Table 2*k+1 skips missing node k.
            auto edge=[&](int k,int left,int right,bool skip=false){
                int u=h[n*(k-1)+(left?j:i)], v=h[n*(k+skip)+(right?j:i)];
                return links[((2*k+skip)*n+u)*n+v];
            };
            auto loss=[](const double* x,const double* z,const double* u,double a,double b){
                double d=x[0]-a*z[0]-b*u[0],e=x[1]-a*z[1]-b*u[1];
                return d*d+e*e;
            };
            double f[2]={0,0};
            for(int d=0;d<2;d++)for(int s=0;s<2;s++)
                f[d]-=loss(pos(1,s^d),pos(0,s),pos(0,s),params[3],0)*params[4];
            if(links)for(int d=0;d<2;d++)for(int s=0;s<2;s++)
                f[d]+=edge(1,s,s^d);
            for(int k=2;k<T;){
                int len=gap[k]; // k is the compressed intermediate node if len>0
                int end=k+(len?2:0), choices=len?8:2;
                double next[2];
                for(int d=0;d<2;d++){
                    double score[8];
                    for(int enc=0;enc<choices;enc++){
                        int A=enc&1, B=(enc>>1)&1, C=enc>>2;
                        double z=f[A];
                        for(int s=0;s<2;s++){
                            auto x=pos(k-2,s^A),u=pos(k-1,s);
                            if(!len){
                                if(links)z+=edge(k,s,s^d);
                                z-=w*loss(pos(k,s^d),u,x,a,b);
                                continue;
                            }
                            auto v=pos(k,s^B),r=pos(k+1,s^B^C),q=pos(k+2,s^B^C^d);
                            if(links){
                                z+=edge(k+2,s^B^C,s^B^C^d);
                                z+=std::isnan(v[0]) ? edge(k,s,s^B^C,true)
                                    : edge(k,s,s^B)+edge(k+1,s^B,s^B^C);
                            }
                            if(std::isnan(v[0])){
                                // Analytic negative quadratic for both outgoing
                                // detections, marginalizing every hidden position.
                                const double* m=bridge+7*(len-1);
                                for(int l=0;l<2;l++){
                                    double e=r[l]-m[0]*u[l]-m[1]*x[l];
                                    double g=q[l]-m[2]*u[l]-m[3]*x[l];
                                    z-=m[4]*e*e+m[5]*e*g+m[6]*g*g;
                                }
                            }else{
                                for(int l=0;l<len;l++){
                                    auto v1=pos(k,s^B,l);
                                    z-=w*loss(v1,u,x,a,b);
                                    x=u;u=v1;
                                }
                                z-=w*(loss(r,u,x,a,b)+loss(q,r,u,a,b));
                            }
                        }
                        score[enc]=z;
                    }
                    double mx=*std::max_element(score,score+choices),total=0;
                    for(int e=0;e<choices;e++)total+=score[e]=std::exp(score[e]-mx);
                    next[d]=mx+std::log(total);
                    double z=U(rng)*total;
                    int e=0;
                    while(e<choices-1 && z>score[e])z-=score[e++];
                    back[2*end+d]=e;
                }
                f[0]=next[0];f[1]=next[1];
                k=end+1;
            }
            sw[T-1]=U(rng)<1./(1.+std::exp(f[0]-f[1]));
            for(int k=T-1;k>=2;){
                int e=back[2*k+sw[k]];
                if(gap[k-2]){
                    sw[k-1]=e>>2;sw[k-2]=(e>>1)&1;k-=2;
                }
                sw[--k]=e&1;
            }
            int flip=0;
            for(int k=1;k<T;k++){
                flip^=sw[k];
                if(flip)std::swap(h[k*n+i],h[k*n+j]);
            }
        }
        if(it>=burn&&(it-burn+1)%thin==0){
            std::copy(h,h+T*n,out);out+=T*n;
        }
    }
}

extern "C" void draw(const double* y, const int* t, const int* gap,
                     const double* params, const double* bridge,
                     int T, int n, int* h, int burn, int thin, int count,
                     unsigned seed, int* out) {
    draw_iq(y,t,gap,params,bridge,T,n,h,burn,thin,count,seed,out,nullptr);
}
