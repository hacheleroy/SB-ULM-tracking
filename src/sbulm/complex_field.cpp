// Collapsed single-source Gibbs updates for a complex Gaussian field.
// Coordinates, coefficients and Gram matrices have the conventions in complex_field.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>
#include <random>
#include <vector>

using C = std::complex<double>;
using Pair = std::array<double,2>;
constexpr int H=6, L=25;
constexpr double NEG=-1e100;
struct Atom {
    int z,x;
    double u,v;
    C score;
    Atom(const double *pos,const C *data){
        double a=pos[0]+12, b=pos[1]+12;
        z=int(std::floor(a)); x=int(std::floor(b)); u=a-z; v=b-x;
        z=(z%L+L)%L;x=(x%L+L)%L;
        score=0.;
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)
            score+=(i?u:1-u)*(j?v:1-v)*data[((z+i)%L)*L+(x+j)%L];
    }
    C inner(const Atom &b,const C *ker)const{
        // ker[delta] = <PSF shifted by delta, PSF> in the noise metric.
        double az[]={(1-u)*b.u,(1-u)*(1-b.u)+u*b.u,u*(1-b.u)};
        double ax[]={(1-v)*b.v,(1-v)*(1-b.v)+v*b.v,v*(1-b.v)};
        C sum=0.;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)
            sum+=az[i]*ax[j]*ker[((z-b.z+i+2*L-1)%L)*L+(x-b.x+j+2*L-1)%L];
        return sum;
    }
};
struct Frame {
    std::vector<Atom> atoms;
    std::vector<C> G;
    int add(const double *xy,const C *m){
        atoms.emplace_back(xy,m);
        return (int)atoms.size()-1;
    }
    void prepare(const C* ker) {
        int n=atoms.size();
        G.resize(n*n);
        for(int i=0;i<n;++i)for(int j=0;j<=i;++j){
            C a=atoms[i].inner(atoms[j],ker);
            G[i*n+j]=a; G[j*n+i]=std::conj(a);
        }
    }
};
struct Signal {int atom; C mean; double var;};
struct Projection {
    // Whiten against background and all fixed contributions by rank-one updates.
    const Frame &f;
    std::vector<Signal> fixed;
    std::vector<C> gain, lower;
    std::vector<double> scale;
    std::vector<C> row;
    Projection(const Frame &frame,const std::vector<Signal>&context):
        f(frame),fixed(context),row(context.size()){
        int n=fixed.size();
        lower.resize(n*n);
        for(int a=0;a<n;a++){
            auto s=fixed[a];
            auto p=project(s.atom,a);
            double den=1.+s.var*p.second;
            gain.push_back((s.var*p.first+s.mean)/den);
            scale.push_back(s.var/den);
            for(int j=0;j<a;j++)lower[a*n+j]=std::conj(row[j])*scale[j];
        }
    }
    std::pair<C,double> project(int i,int n) {
        int m=fixed.size();
        auto g=&f.G[i*f.atoms.size()];
        C z=f.atoms[i].score;
        double v=g[i].real();
        for(int a=0;a<n;a++){
            C b=g[fixed[a].atom];
            for(int j=0;j<a;j++)b-=row[j]*lower[a*m+j];
            row[a]=b;
            z-=b*gain[a];
            v-=scale[a]*std::norm(b);
        }
        return {z,std::max(v,0.)};
    }
    double ll(std::pair<C,double> p,C mu,double var)const{
        // Negative var is allowed for replacing the variance of a bright event.
        double d=1.+var*p.second;
        return -std::log(d)+(var*std::norm(p.first)+2.*(std::conj(mu)*p.first).real()
                    -p.second*std::norm(mu))/d;
    }
};
double lse(double a,double b){
    return std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));
}
struct Option {int j,k,d;double logw;std::array<Pair,H> forward;};
struct State {int j,k,d;std::array<int,H> phase;};

extern "C" void run_field(int n,int K,int burn,int keep,int chains,int seed,int mask,int independent,
    const int *time,const double *dest,const double *paths,const C *matched,const C *ker,
    const C *mean,const double *var,const double *prior,const double *init,const double *T,
    double hazard,double *marg,double *active,double *coherent,double *held,double *trace,C *recon) {
    // Frame indices are zero based. Durations and candidate times count from one.
    std::mt19937 gen(seed);
    auto randu=[&](){return std::generate_canonical<double,32>(gen);};
    auto index=[&](int i,int j,int k,int h){return ((i*(n+1)+j)*K+k)*H+h;};
    std::array<Frame,H> frames;
    std::vector<int> end(n),atom(n*(n+1)*K*H,-1);
    for(int j=0;j<n;j++){
        int h=time[j]-1;
        end[j]=frames[h].add(dest+2*j,matched+h*L*L);
    }
    for(int i=0;i<n;i++)for(int j=0;j<=n;j++)for(int k=0;k<K;k++)
        for(int h=0;h<(j<n?time[j]-1:H);h++){
            int a=index(i,j,k,h);
            atom[a]=frames[h].add(paths+2*a,matched+h*L*L);
        }
    for(auto &f:frames)f.prepare(ker);
    std::array<Pair,2> logT;
    for(int j=0;j<2;j++)for(int l=0;l<2;l++)logT[j][l]=std::log(T[2*j+l]);
    std::vector<int> order(n);
    std::iota(order.begin(),order.end(),0);
    std::vector<Option> options;
    options.reserve((n+H)*K+1);
    for(int chain=0;chain<chains;chain++){
        std::vector<State> s(n);
        for(auto &a:s)a={n+1,0,0,{}};
        for(int sweep=0;sweep<burn+keep;sweep++){
            std::shuffle(order.begin(),order.end(),gen);
            for(int i:order){
                std::vector<int> owner(n,-1);
                for(int l=0;l<n;l++)if(l!=i&&s[l].j<n)owner[s[l].j]=l;
                std::array<std::vector<Signal>,H> context;
                // All endpoints emit, even those without a parent.
                for(int j=0;j<n;j++){
                    int h=time[j]-1,l=owner[j];
                    bool known=(!independent && l>=0 && s[l].phase[h]);
                    context[h].push_back({end[j],known?mean[(l*H+h)*2+1]:C(0),known?var[h*4+3]:var[h*4+2]});
                }
                if(!independent)for(int l=0;l<n;l++)if(l!=i){
                    auto &a=s[l];
                    for(int h=0;h<a.d-(a.j<n);h++){
                        int c=a.phase[h];
                        context[h].push_back({atom[index(l,a.j,a.k,h)],c?mean[(l*H+h)*2]:C(0),var[4*h+c]});
                    }
                }
                std::vector<Projection> proj;
                proj.reserve(H);
                for(int h=0;h<H;h++)proj.emplace_back(frames[h],context[h]);
                options.clear();
                options.push_back({n+1,0,0,prior[i*(n+2)+n+1],{}});
                for(int j=0;j<=n;j++){
                    if(j<n && owner[j]>=0)continue;
                    int d=j<n?time[j]:H;
                    double bright=0;
                    if(j<n&&d-1!=mask){
                        int h=d-1;
                        auto p=proj[h].project(end[j],context[h].size());
                        bright=proj[h].ll(p,mean[(i*H+h)*2+1],var[4*h+3]-var[4*h+2]);
                    }
                    for(int k=0;k<K;k++){
                        Option opt={j,k,0,0,{}};
                        Pair a={std::log(1-init[i]),std::log(init[i])};
                        for(int h=0;h<d;h++){
                            if(h>0)a={lse(a[0]+logT[0][0],a[1]+logT[1][0]),
                                    lse(a[0]+logT[0][1],a[1]+logT[1][1])};
                            if(j<n&&h==d-1)a[1]+=bright;
                            else if(h!=mask){
                                auto p=proj[h].project(atom[index(i,j,k,h)],context[h].size());
                                a[0]+=proj[h].ll(p,0.,var[h*4]);
                                a[1]+=proj[h].ll(p,mean[(i*H+h)*2],var[h*4+1]);
                            }
                            opt.forward[h]=a;
                            if(j==n||h==d-1){
                                opt.d=h+1;
                                opt.logw=prior[i*(n+2)+j]-std::log(K)+lse(a[0],a[1]);
                                if(j==n)opt.logw+=h*std::log1p(-hazard)+(h==H-1?0:std::log(hazard));
                                options.push_back(opt);
                            }
                        }
                    }
                }
                double mx=NEG,total=0;
                for(auto &a:options)mx=std::max(mx,a.logw);
                for(auto &a:options){a.logw=std::exp(a.logw-mx);total+=a.logw;}
                double r=total*randu();
                int pick=0;
                for(auto &a:options){
                    if(sweep>=burn){
                        double w=a.logw/total/keep/chains;
                        marg[i*(n+2)+a.j]+=w;
                        trace[(chain*n+i)*(n+2)+a.j]+=w*chains;
                        for(int h=0;h<a.d;h++)active[i*H+h]+=w;
                    }
                    if((r-=a.logw)>0)pick++;
                }
                auto &chosen=options[std::min(pick,int(options.size())-1)];
                State b={chosen.j,chosen.k,chosen.d,{}};
                for(int h=b.d-1;h>=0;--h){
                    auto a=chosen.forward[h];
                    if(h+1<b.d)for(int l=0;l<2;l++)a[l]+=logT[l][b.phase[h+1]];
                    b.phase[h]=randu()<1./(1.+std::exp(a[0]-a[1]));
                }
                s[i]=b;
                if(sweep>=burn){
                    for(int h=0;h<b.d;h++)coherent[i*H+h]+=double(b.phase[h])/keep/chains;
                    if(mask>=0&&b.d>mask&&b.phase[mask])
                        held[index(i,b.j,b.k,mask)]+=1./keep/chains;
                }
            }

            // Predict the neighboring fields after conditioning complex gains
            // on all sources. Back substitution in the rank-one elimination.
            if(mask>=0 && sweep>=burn && !independent)for(int side=0;side<2;side++){
                int h=mask+2*side-1;
                if(h<0||h>=H)continue;
                std::vector<Signal> sig;
                for(int j=0;j<n;j++)if(time[j]==h+1){
                    int l=0;
                    while(l<n && s[l].j!=j)l++;
                    bool known=l<n&&s[l].phase[h];
                    sig.push_back({end[j],known?mean[(l*H+h)*2+1]:C(0),known?var[h*4+3]:var[h*4+2]});
                }
                for(int l=0;l<n;l++){
                    auto &a=s[l];
                    if(h>=a.d-(a.j<n))continue;
                    int c=a.phase[h];
                    sig.push_back({atom[index(l,a.j,a.k,h)],c?mean[(l*H+h)*2]:C(0),var[4*h+c]});
                }
                Projection fit(frames[h],sig);
                int m=sig.size();
                for(int l=m-1;l>=0;l--){
                    for(int j=l+1;j<m;j++)fit.gain[l]-=fit.lower[j*m+l]*fit.gain[j];
                    auto &a=frames[h].atoms[sig[l].atom];
                    for(int z=0;z<2;z++)for(int x=0;x<2;x++)
                        recon[(side*L+(a.z+z)%L)*L+(a.x+x)%L]+=fit.gain[l]*(z?a.u:1-a.u)*(x?a.v:1-a.v)/double(keep*chains);
                }
            }
        }
    }
}
