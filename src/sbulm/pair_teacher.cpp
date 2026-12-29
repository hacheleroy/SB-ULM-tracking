// Block Gibbs on disjoint pairs of tracks. The switch bit at each boundary
// describes straight or crossed continuation relative to the old paths.
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

extern "C" void draw(const double* y, int T,int n,int* h,int burn,int thin,int count,unsigned seed,int* out){
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U;
    std::vector<int> order(n),sw(T);
    for(int j=0;j<n;j++)order[j]=j;
    std::vector<double> forward(T),back(2*T);
    auto norm=[](double x,double z){return x*x+z*z;};
    auto logistic=[](double x){return 1./(1.+std::exp(-x));};
    auto add=[](double a,double b){return std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));};
    for(int it=0;it<burn+thin*count;it++){
        std::shuffle(order.begin(),order.end(),rng);
        for(int p=0;p+1<n;p+=2){
            int i=order[p],j=order[p+1];
            auto pos=[&](int t,int id){return y+2*(n*t+h[n*t+id]);};
            auto sq=[&](const double* a,const double* b){
                return norm(a[0]-b[0],a[1]-b[1]);
            };
            auto acc=[&](const double* a,const double* b,const double* c){
                return norm(a[0]+c[0]-2*b[0],a[1]+c[1]-2*b[1]);
            };
            for(int t=1;t<T;t++){
                auto a=pos(t-1,i),b=pos(t-1,j),c=pos(t,i),d=pos(t,j);
                double l=(sq(a,c)+sq(b,d)-sq(a,d)-sq(b,c))/(2*.16*.16);
                if(t>1){
                    auto e=pos(t-2,i),f=pos(t-2,j);
                    auto v=[&](int r,int s){
                        return -(acc(r?f:e,a,s?d:c)+acc(r?e:f,b,s?c:d))/(2*.096*.096);
                    };
                    double x=v(0,0),z=v(0,1),w=v(1,0)+forward[t-1],q=v(1,1)+forward[t-1];
                    back[2*t]=w-x;
                    back[2*t+1]=q-z;
                    l+=add(z,q)-add(x,w);
                }
                forward[t]=l;
            }
            sw[T-1]=U(rng)<logistic(forward[T-1]);
            for(int t=T-2;t>=1;t--)sw[t]=U(rng)<logistic(back[2*(t+1)+sw[t+1]]);
            int flip=0;
            for(int t=1;t<T;t++){
                flip^=sw[t];
                if(flip)std::swap(h[n*t+i],h[n*t+j]);
            }
        }
        if(it>=burn&&(it-burn+1)%thin==0){
            std::copy(h,h+T*n,out);
            out+=T*n;
        }
    }
}
