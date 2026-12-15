#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <string>
#include <omp.h>

constexpr double kPi = 3.14159265358979323846;
struct Event{double b,x,y,z;};
struct Cell{double ulo,uhi,slo,shi,prob;};
double interp(const std::vector<double>& x,const std::vector<double>& y,double z){
 auto it=std::lower_bound(x.begin(),x.end(),z);size_t i=std::max<size_t>(1,it-x.begin());
 i=std::min(i,x.size()-1);return y[i-1]+(y[i]-y[i-1])*(z-x[i-1])/(x[i]-x[i-1]);
}
int main(int argc,char**argv){
 if(argc!=12){std::cerr<<"first_origin cells output mu theta smin v samples seed threads kappa prefix\n";return 1;}
 double mu=std::stod(argv[3]),theta=std::stod(argv[4]),smin=std::stod(argv[5]),v=std::stod(argv[6]);
 uint64_t samples=std::stoull(argv[7]),seed=std::stoull(argv[8]);int threads=std::stoi(argv[9]);
 double kap=std::stod(argv[10]);std::string pre=argv[11];
 std::vector<double> u,e,ex,h,x,w,pc;double xx,yy;
 std::ifstream f(pre+"first_birth_cdf.tsv");while(f>>xx>>yy){u.push_back(xx);e.push_back(yy);}
 std::ifstream fh(pre+"first_ha.tsv");while(fh>>xx>>yy){ex.push_back(xx);h.push_back(yy);}
 std::ifstream fq(pre+"first_quadrature.tsv");while(fq>>xx>>yy){x.push_back(xx);w.push_back(yy);}
 std::ifstream fc(argv[1]);Cell cc;std::vector<Cell> cells;double cum=0;
 while(fc>>cc.ulo>>cc.uhi>>cc.slo>>cc.shi>>cc.prob){cells.push_back(cc);cum+=cc.prob;pc.push_back(cum);}
 for(auto&z:pc)z/=cum;
 for(auto&c:cells)c.prob/=cum;
 if(u.empty()||h.empty()||x.empty()||cells.empty())return 2;
 double e0=e.back();
 auto covered=[&](double b,double r){
  double cut[]={b,(e0+v*b-r)/(1+v),(e0+v*b+r)/(1+v),v<1?(e0-v*b-r)/(1-v):e0,e0};
  for(double&z:cut)z=std::clamp(z,b,e0);
  std::sort(cut,cut+5);double ans=0;
  for(int seg=0;seg<4;seg++){
   double lo=cut[seg],hi=cut[seg+1];
   for(size_t k=0;k<x.size();k++){
    double z=(hi+lo)/2+(hi-lo)/2*x[k],R=e0-z,L=v*(z-b),inter;
    if(r>=R+L)inter=0;
    else if(r<=std::abs(R-L))inter=4*kPi/3*std::pow(std::min(R,L),3);
    else inter=kPi*std::pow(R+L-r,2)*(r*r+2*r*(R+L)-3*std::pow(R-L,2))/(12*r);
    ans+=(hi-lo)/2*w[k]*interp(ex,h,z)*std::max(0.,inter);
   }
  }return ans/kap;
 };
 omp_set_num_threads(threads);
 std::ofstream out(argv[2]);
 if (!out) { std::cerr << "Cannot open output " << argv[2] << "\n"; return 3; }
 out<<"K\tJ\tlog_importance_weight\tN\tu\ts\tM\n";
 const uint64_t blocksize=10000,blocks=(samples+blocksize-1)/blocksize;
 #pragma omp parallel for schedule(dynamic)
 for(uint64_t block=0;block<blocks;block++){
  std::mt19937_64 gen(seed+0x9e3779b97f4a7c15ULL*(block+1));std::uniform_real_distribution<double> unif(0,1);
  std::vector<Event> ev,ac;std::string buf;
  for(uint64_t i=block*blocksize;i<std::min(samples,(block+1)*blocksize);i++){
   size_t ci=std::lower_bound(pc.begin(),pc.end(),unif(gen))-pc.begin();ci=std::min(ci,cells.size()-1);
   auto c=cells[ci];double uu=c.ulo+unif(gen)*(c.uhi-c.ulo),ss=c.slo+unif(gen)*(c.shi-c.slo);
   double b=interp(u,e,uu),r=(e0-b)*std::cbrt(ss),M=mu*std::max(0.,(1-smin)*(1-uu)-covered(b,r));
   std::poisson_distribution<int> pois(theta*mu*(1-smin)*(1-uu));int NN=pois(gen),N=0;ev.clear();ac.clear();ac.push_back({b,0,0,r});
   for(int j=0;j<NN;j++){
    double eb=interp(u,e,uu+unif(gen)*(1-uu)),rr=(e0-eb)*std::cbrt(smin+unif(gen)*(1-smin));
    double ct=2*unif(gen)-1,phi=2*kPi*unif(gen),st=std::sqrt(1-ct*ct);
    Event z{eb,rr*st*std::cos(phi),rr*st*std::sin(phi),rr*ct};double reach=v*(eb-b);
    if(z.x*z.x+z.y*z.y+(z.z-r)*(z.z-r)<=reach*reach)continue;
    ev.push_back(z);N++;
   }
   std::sort(ev.begin(),ev.end(),[](const Event&lhs,const Event&rhs){return lhs.b<rhs.b;});
   bool J=r<=v*(e0-b);
   for(auto z:ev){bool blocked=false;for(size_t k=1;k<ac.size();k++){
     auto a=ac[k];double R=v*(z.b-a.b);if(std::pow(z.x-a.x,2)+std::pow(z.y-a.y,2)+std::pow(z.z-a.z,2)<=R*R){blocked=true;break;}}
    if(!blocked){ac.push_back(z);if(z.x*z.x+z.y*z.y+z.z*z.z<=std::pow(v*(e0-z.b),2))J=true;}
   }
   double lw=std::log(mu*(c.uhi-c.ulo)*(c.shi-c.slo)/c.prob)-mu*smin-mu*(1-smin)*uu-(1-theta)*M-N*std::log(theta);
   char line[300];std::snprintf(line,sizeof(line),"%zu\t%d\t%.17g\t%d\t%.17g\t%.17g\t%.17g\n",ac.size(),J,lw,N,uu,ss,M);buf+=line;
  }
  #pragma omp critical
  {out<<buf;}
 }
 out.close();
 if (!out) { std::cerr << "Cannot write output " << argv[2] << "\n"; return 3; }
}
