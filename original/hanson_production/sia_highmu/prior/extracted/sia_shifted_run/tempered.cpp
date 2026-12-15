// Sequential Monte Carlo in beta=-log(q), with exact Poisson-configuration
// Metropolis kernels. Equal-speed causality means an origin is accepted iff
// its past v-cone contains no earlier potential origin, including phantoms.
// Birth/death and coordinate moves maintain these predecessor counts exactly.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include <string>
#include <numeric>
#include <omp.h>

constexpr double kPi = 3.14159265358979323846;
struct E {double u,b,x,y,z; int n; double gw;};
struct State {std::vector<E> e; std::vector<size_t> actual,critical; int K=0,loc=0;double G=0,ga=0;};
std::vector<double> us,es; double e0,v=.5,smin=0,mu,umin=1e-12,L=-std::log(umin);
using RNG=std::mt19937_64;
// Keep the same draw if a library rounds the upper endpoint to one.
double unif(RNG& g) {
    const double u = std::generate_canonical<double, 53>(g);
    return u < 1.0 ? u : std::nextafter(1.0, 0.0);
}
double normal(RNG&g){std::normal_distribution<double>d;return d(g);}
double inv(double u){auto it=std::lower_bound(us.begin(),us.end(),u);size_t i=std::clamp<size_t>(it-us.begin(),1,us.size()-1);return es[i-1]+(es[i]-es[i-1])*(u-us[i-1])/(us[i]-us[i-1]);}
double calcg(const E& e){double rad=std::sqrt(e.x*e.x+e.y*e.y+e.z*e.z)/(e0-e.b);double w=(rad*rad*rad-smin)/(1-smin);return (.2+(e.u>=umin?.8/(L*e.u):0))*(.5+(w>=1e-9?.5/(-std::log(1e-9)*w):0));}
double gd(const E&e){return e.gw;}
bool covers(const E&a,const E&b){if(a.b>=b.b)return false;double rr=v*(b.b-a.b),dx=a.x-b.x,dy=a.y-b.y,dz=a.z-b.z;return dx*dx+dy*dy+dz*dz<rr*rr;}
bool local(const E&e){return e.x*e.x+e.y*e.y+e.z*e.z<v*v*(e0-e.b)*(e0-e.b);}
E draw(RNG&g,bool bias){double u=unif(g);if(bias&&unif(g)<.8)u=std::exp(-L*unif(g));double b=inv(u),w=unif(g);if(bias&&unif(g)<.5)w=std::exp(std::log(1e-9)*unif(g));double r=(e0-b)*std::cbrt(smin+(1-smin)*w);double ct=2*unif(g)-1,ph=2*kPi*unif(g),st=std::sqrt(1-ct*ct);E e={u,b,r*st*std::cos(ph),r*st*std::sin(ph),r*ct,0,0};e.gw=calcg(e);return e;}
void reindex(State&s){s.actual.clear();s.critical.clear();s.ga=0;s.G=0;for(size_t i=0;i<s.e.size();i++){s.G+=gd(s.e[i]);if(s.e[i].n<=1)s.critical.push_back(i);if(s.e[i].n==0){s.actual.push_back(i);s.ga+=gd(s.e[i]);}}}

State init(RNG&g){State s;std::poisson_distribution<int>d(mu);int N=d(g);s.e.reserve(N+100);std::vector<double>bs(N),xs(N),ys(N),zs(N);for(int i=0;i<N;i++){s.e.push_back(draw(g,false));auto&e=s.e.back();bs[i]=e.b;xs[i]=e.x;ys[i]=e.y;zs[i]=e.z;}for(int i=0;i<N;i++){auto&e=s.e[i];int n=0;double b=e.b,x=e.x,y=e.y,z=e.z,vv=v*v;
 #pragma omp simd reduction(+:n)
 for(int j=0;j<N;j++){double db=b-bs[j],dx=x-xs[j],dy=y-ys[j],dz=z-zs[j];n+=(db>0&&dx*dx+dy*dy+dz*dz<vv*db*db);}e.n=n;s.K+=n==0;s.loc+=local(e);s.G+=gd(e);}reindex(s);return s;}

void birth(State&s,RNG&g,double beta){E z=draw(g,true);int dk=1;double newga=gd(z);for(size_t i:s.actual){const E&e=s.e[i];if(covers(e,z))return;if(covers(z,e))dk--;else newga+=gd(e);}double logacc=std::log(mu/newga)-beta*dk;if(std::log(unif(g))>logacc)return;z.n=0;for(E&e:s.e)if(covers(z,e))e.n++;s.e.push_back(z);s.K+=dk;s.G+=gd(z);s.loc+=local(z);reindex(s);}
void death(State&s,RNG&g,double beta){if(s.actual.empty())return;double u=unif(g)*s.ga;size_t i=s.actual.back();for(auto k:s.actual){u-=gd(s.e[k]);if(u<=0){i=k;break;}}E z=s.e[i];int dk=-1;for(size_t k:s.critical){const E&e=s.e[k];if(e.n==1&&covers(z,e))dk++;}double logacc=std::log(s.ga/mu)-beta*dk;if(std::log(unif(g))>logacc)return;for(E&e:s.e)if(covers(z,e))e.n--;s.K+=dk;s.G-=gd(z);s.loc-=local(z);s.e[i]=s.e.back();s.e.pop_back();if(s.e.empty())s.G=0;reindex(s);}

void move(State&s,RNG&g,double beta){if(s.K==0)return;size_t i=s.actual.at(size_t(unif(g)*s.K));E old=s.e[i],z=old;double jac=0;
 if(unif(g)<.2){z=draw(g,true);jac=std::log(gd(old)/gd(z));}
 else if(unif(g)<.5){double lu=std::log(old.u)+(unif(g)<.8?.5:2.)*normal(g);if(lu>=0)return;z.u=std::exp(lu);z.b=inv(z.u);double ratio=(e0-z.b)/(e0-old.b);z.x*=ratio;z.y*=ratio;z.z*=ratio;jac=lu-std::log(old.u);}
 else{double step=(unif(g)<.8?.04:.2)*(e0-old.b);z.x+=step*normal(g);z.y+=step*normal(g);z.z+=step*normal(g);double r2=(z.x*z.x+z.y*z.y+z.z*z.z)/((e0-z.b)*(e0-z.b));if(r2>1||r2<std::pow(smin,2./3))return;}
 z.gw=calcg(z);
 int dk=0;for(size_t j:s.critical)if(j!=i){const E&e=s.e[j];if(covers(e,z))return;int dn=int(covers(z,e))-int(covers(old,e));if(e.n==0&&dn==1)dk--;else if(e.n==1&&dn==-1)dk++;}
 int newK=s.K+dk;if(newK<1)throw std::runtime_error("move K");double logacc=jac+std::log(double(s.K)/newK)-beta*dk;if(std::log(unif(g))>logacc)return;
 for(size_t j=0;j<s.e.size();j++)if(j!=i)s.e[j].n+=int(covers(z,s.e[j]))-int(covers(old,s.e[j]));
 s.G+=gd(z)-gd(old);s.loc+=int(local(z))-int(local(old));s.K=newK;s.e[i]=z;reindex(s);
}
void check(const State&s){int K=0,loc=0;double G=0;for(size_t i=0;i<s.e.size();i++){int n=0;for(size_t j=0;j<s.e.size();j++)if(covers(s.e[j],s.e[i]))n++;if(n!=s.e[i].n)throw std::runtime_error("predecessor invariant");K+=n==0;loc+=local(s.e[i]);G+=gd(s.e[i]);}if(K!=s.K||loc!=s.loc||std::abs(G-s.G)>1e-7*std::max(1.,G))throw std::runtime_error("state invariant");}
// Given actual origins, the suppressed potential events form an independent
// Poisson process on their future union. Refresh a fraction of that latent
// process without changing K. This exact Gibbs step prevents hidden counts
// from retaining the initial (unconditioned) Poisson distribution.
struct Coords {std::vector<double>b,x,y,z;void add(const E&e){b.push_back(e.b);x.push_back(e.x);y.push_back(e.y);z.push_back(e.z);}};
int pred(const Coords&a,const E&e){int num=0;int N=a.b.size();double vv=v*v;
 #pragma omp simd reduction(+:num)
 for(int i=0;i<N;i++){double db=e.b-a.b[i],dx=e.x-a.x[i],dy=e.y-a.y[i],dz=e.z-a.z[i];num+=(db>0&&dx*dx+dy*dy+dz*dz<vv*db*db);}return num;
}
void refresh(State&s,RNG&g,double frac){
 std::vector<E>ac,keep,add;Coords removed,added,all;
 for(auto&e:s.e){if(e.n==0)ac.push_back(e);if(e.n>0&&unif(g)<frac)removed.add(e);else keep.push_back(e);}
 std::poisson_distribution<int>d(mu*frac);int N=d(g);
 for(int k=0;k<N;k++){E z=draw(g,false);bool blocked=false;for(auto&a:ac)if(covers(a,z)){blocked=true;break;}if(blocked){add.push_back(z);added.add(z);}}
 for(auto&e:keep){e.n+=pred(added,e)-pred(removed,e);all.add(e);}for(auto&e:add)all.add(e);
 for(auto&e:add){e.n=pred(all,e);keep.push_back(e);}s.e.swap(keep);s.G=0;s.loc=0;for(auto&e:s.e){s.G+=gd(e);s.loc+=local(e);}reindex(s);
}

int main(int argc,char**argv){
 const bool extend = argc == 12 && std::string(argv[11]) == "--extend-small-q";
 if (argc < 9 || (argc > 11 && !extend)) {
     std::cerr << "tempered CDF output mu v smin particles moves seed [threads] "
                  "[schedule [--extend-small-q]]\n";
     return 1;
 }
 std::ifstream cf(argv[1]);
 if (!cf) { std::cerr << "Cannot open CDF " << argv[1] << "\n"; return 2; }
 double x, y;
 while (cf >> x) {
     if (!(cf >> y) || !std::isfinite(x) || !std::isfinite(y) ||
         (!us.empty() && (x <= us.back() || y < es.back()))) {
         std::cerr << "Invalid birth CDF in " << argv[1] << "\n";
         return 2;
     }
     us.push_back(x);
     es.push_back(y);
 }
 if (!cf.eof() || us.size() < 2 || us.front() != 0 || us.back() != 1) {
     std::cerr << "Incomplete birth CDF in " << argv[1] << "\n";
     return 2;
 }
 e0 = es.back();
 double totalmu=std::stod(argv[3]);v=std::stod(argv[4]);smin=std::stod(argv[5]);mu=totalmu*(1-smin);int P=std::stoi(argv[6]),moves=std::stoi(argv[7]);uint64_t seed=std::stoull(argv[8]);int threads=argc>9?std::stoi(argv[9]):8;omp_set_num_threads(threads);
 std::vector<double> fixed;
 if (argc > 10) {
     std::ifstream schedule(argv[10]);
     if (!schedule) { std::cerr << "Cannot open schedule " << argv[10] << "\n"; return 2; }
     double previous = 0;
     while (schedule >> x) {
         if (!std::isfinite(x) || x <= previous) {
             std::cerr << "Invalid temperature schedule " << argv[10] << "\n";
             return 2;
         }
         fixed.push_back(x);
         previous = x;
     }
     if (!schedule.eof() || fixed.empty() || std::abs(fixed.back() + std::log(.01)) > 1e-12) {
         std::cerr << "Incomplete temperature schedule " << argv[10] << "\n";
         return 2;
     }
     if (extend) {
         // Retain every original stage, then take 48 fixed steps in -log(q).
         // No adaptation to the production particles.
         constexpr int steps = 48;
         const double start = fixed.back(), end = -std::log(0.0001);
         for (int i = 1; i <= steps; ++i) {
             fixed.push_back(start + (end - start) * i / steps);
         }
     }
 }
 std::vector<RNG> rng;for(int i=0;i<P;i++)rng.emplace_back(seed+0x9e3779b97f4a7c15ULL*(i+1));RNG resrng(seed^0xDABACAAULL);
 std::vector<State> states(P);double beta=0,logZ=0;int stage=0;std::ofstream out(argv[2]);
 if (!out) { std::cerr << "Cannot open output " << argv[2] << "\n"; return 2; }
 out<<"beta\tq\tlogS\tmeanK\tmeanN\tP_J\tESS\n";out<<std::setprecision(17);
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<P;i++)states[i]=init(rng[i]);
 auto record=[&](double ess){double mk=0,mn=0,mj=0;for(auto&s:states){mk+=s.K;mn+=s.e.size();mj+=s.loc>0;}out<<beta<<'\t'<<std::exp(-beta)<<'\t'<<logZ-totalmu*smin<<'\t'<<mk/P<<'\t'<<mn/P<<'\t'<<mj/P<<'\t'<<ess<<'\n';out.flush();std::cerr<<"stage "<<stage<<" q="<<std::exp(-beta)<<" logS="<<logZ-totalmu*smin<<" K="<<mk/P<<'\n';};record(P);
 std::vector<double> targets={-std::log(.9999),-std::log(.999),-std::log(.99),-std::log(.9),-std::log(.5),-std::log(.05),-std::log(.01)};size_t ti=0,fi=0;
 while (fixed.empty() ? beta < targets.back() - 1e-12 : fi < fixed.size()) {
  double next=targets[ti];if(!fixed.empty()){next=fixed.at(fi++);}else{double mk=0,var=0;for(auto&s:states)mk+=s.K;mk/=P;for(auto&s:states)var+=(s.K-mk)*(s.K-mk);var/=P;next=std::min(next,beta+.35/std::sqrt(std::max(1.,var)));}
  double delta=next-beta,maxlw=-1e300;std::vector<double>w(P);for(int i=0;i<P;i++){w[i]=-delta*states[i].K;maxlw=std::max(maxlw,w[i]);}double sw=0,sw2=0;for(auto&z:w){z=std::exp(z-maxlw);sw+=z;sw2+=z*z;}logZ+=maxlw+std::log(sw/P);double ess=sw*sw/sw2;
  std::vector<State> ns;ns.reserve(P);double U=unif(resrng)/P,cum=w[0]/sw;int k=0;for(int i=0;i<P;i++){double z=U+double(i)/P;while(z>cum&&k<P-1)cum+=w[++k]/sw;ns.push_back(states[k]);}states.swap(ns);beta=next;stage++;
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<P;i++){for(int j=0;j<moves;j++){double u=unif(rng[i]);if(u<.25)birth(states[i],rng[i],beta);else if(u<.5)death(states[i],rng[i],beta);else move(states[i],rng[i],beta);}refresh(states[i],rng[i],.1);}
  if(stage%20==0)check(states[0]);
  record(ess);
  if(std::abs(beta-targets[ti])<1e-12&&ti+1<targets.size())ti++;
 }
 check(states[0]);
 out.close();
 if (!out) { std::cerr << "Cannot write " << argv[2] << "\n"; return 2; }
}
