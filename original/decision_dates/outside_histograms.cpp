// Integrate outside-observer histories conditional on an original Poisson count.
// A conditional speed density proportional to (1-v^3)^n avoids rare-event rejection.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <omp.h>
using std::vector;
constexpr int scenarios = 15;
struct ScenarioRadii { double a[scenarios]; };
struct Direction{double x,y,z;};
struct Event{double r,x,y,z;int next;};
bool contains(const Event& a,const Event& b,double v){
 const double dx=a.x-b.x,dy=a.y-b.y,dz=a.z-b.z,dt=v*(a.r-b.r);
 return dx*dx+dy*dy+dz*dz<=dt*dt;
}
int launches(const vector<ScenarioRadii>& rr, const vector<Direction>& uu, int shape, double v,
             vector<Event>& points,vector<int>& heads,bool brute){
 const int n=uu.size();int num=0;
 const double extent=rr.front().a[shape];
 const int cells = std::max(1,(int)std::min(std::floor(2/std::max(1e-60,v)),
                                             std::ceil(std::cbrt(3.0*n))));
 if(!brute)heads.assign(cells*cells*cells,-1);
 const double inv=cells/(2*extent);
 for(int i=0;i<n;++i){
  double r=rr[i].a[shape]; const auto& u=uu[i];
  Event e{r,r*u.x,r*u.y,r*u.z,-1};
  bool blocked=false;
  if(brute){
   for(int j=0;j<num&&!blocked;++j)blocked=contains(points[j],e,v);
  }else{
   int xyz[3]={std::clamp(int((e.x+extent)*inv),0,cells-1),std::clamp(int((e.y+extent)*inv),0,cells-1),std::clamp(int((e.z+extent)*inv),0,cells-1)};
   double reach=v*(extent-r);
   int lo[3],hi[3]; const double pos[3]={e.x,e.y,e.z};
   for(int k=0;k<3;++k){
    lo[k]=std::max(0,int((pos[k]+extent-reach)*inv));
    hi[k]=std::min(cells-1,int((pos[k]+extent+reach)*inv));
   }
   for(int x=lo[0];x<=hi[0]&&!blocked;++x)for(int y=lo[1];y<=hi[1]&&!blocked;++y)for(int z=lo[2];z<=hi[2]&&!blocked;++z){
    for(int j=heads[(x*cells+y)*cells+z];j>=0;j=points[j].next)
     if(contains(points[j],e,v)){blocked=true;break;}
   }
   if(!blocked){int id=(xyz[0]*cells+xyz[1])*cells+xyz[2];e.next=heads[id];heads[id]=num;}
  }
  if(!blocked){points[num++]=e;}
 }
 return num;
}
int main(int argc,char**argv){
 if(argc<4)return 1;
 // Read the entire schedule before opening the destination. A missing,
 // truncated or inapplicable job list must never produce a successful CSV.
 std::ifstream jobs("inputs/jobs.csv");
 if(!jobs){
  std::cerr<<"Cannot open inputs/jobs.csv\n";
  return 2;
 }
 const int cap=argc>=6 ? std::stoi(argv[5]) : std::numeric_limits<int>::max();
 const double scaling=std::stod(argv[1]);
 const uint64_t seed=std::stoull(argv[2]);
 constexpr int batches=12;
 vector<std::pair<int,int>> schedule;
 std::string line;
 int previous=0;
 while(std::getline(jobs,line)){
  std::istringstream row(line);
  int n,repeats;
  std::string extra;
  if(!(row>>n>>repeats) || row>>extra || n<=previous || repeats<=0){
   std::cerr<<"Invalid entry in inputs/jobs.csv: "<<line<<'\n';
   return 2;
  }
  previous=n;
  if(n>cap)continue;
  const double count=std::ceil(repeats*scaling/batches);
  if(!(count>0 && count<=std::numeric_limits<int>::max())){
   std::cerr<<"Invalid scaled repeat count for n="<<n<<'\n';
   return 2;
  }
  schedule.emplace_back(n,std::max(2,static_cast<int>(count)));
 }
 if(jobs.bad() || schedule.empty()){
  std::cerr<<"Cannot read any usable jobs from inputs/jobs.csv\n";
  return 2;
 }
 std::ifstream input("radii.bin",std::ios::binary);vector<ScenarioRadii> radius(64001);
 input.read((char*)radius.data(),radius.size()*sizeof(ScenarioRadii));
 if(!input){
  std::cerr<<"Missing or incomplete radii.bin. Run python geometry.py first.\n";
  return 2;
 }
 std::ofstream out(argv[3]);
 if(!out){
  std::cerr<<"Cannot open output file "<<argv[3]<<'\n';
  return 3;
 }
 out << "n,batch,scenario,k,histories\n";
 for(const auto& job:schedule){
  const int n=job.first, count=job.second;
  #pragma omp parallel for schedule(dynamic,1)
  for(int batch=0;batch<batches;++batch){
   std::mt19937_64 rng(seed+0x9e3779b97f4a7c15ULL*(static_cast<uint64_t>(n)*4099+batch+1));
   std::uniform_real_distribution<double> uniform(0,1);
   std::exponential_distribution<double> exponential(1);
   std::gamma_distribution<double> g1(1.0/3),g2(n+1);
   const int stride=n+1;
   std::vector<int> histogram(scenarios*stride,0);
   vector<ScenarioRadii> rr(n);vector<Direction> uu(n);vector<double> cdf(n);vector<Event> points(n);vector<int> heads;
   for(int rep=0;rep<count;++rep){
    double a=g1(rng),b=g2(rng),vv=a/(a+b),v=std::cbrt(vv);
    if(argc>=5 && std::string(argv[4])!="uniform"){v=std::stod(argv[4]);vv=v*v*v;}
    double total=0;
    for(int i=0;i<n;++i){total+=exponential(rng);cdf[i]=total;}
    total+=exponential(rng);
    for(int i=0;i<n;++i){
     double u=cdf[i]/total;
     double x=std::clamp((std::log(u/(1-u))+32)*1000,0.,63999.999999999);
     int j=int(x);double f=x-j;
     for(int s=0;s<scenarios;++s)rr[i].a[s]=radius[j].a[s]+f*(radius[j+1].a[s]-radius[j].a[s]);
     double rad=std::cbrt(vv+(1-vv)*uniform(rng)),z=2*uniform(rng)-1,phi=6.283185307179586476925*uniform(rng),rho=rad*std::sqrt(std::max(0.,1-z*z));
     uu[i]={rho*std::cos(phi),rho*std::sin(phi),rad*z};
    }
    for(int s=0;s<scenarios;++s){
     int k=launches(rr,uu,s,v,points,heads,n<56);
     if(batch==0&&rep<3&&n>=56&&n<=4000){
      if(k!=launches(rr,uu,s,v,points,heads,true))std::abort();
     }
     ++histogram[s*stride+k];
    }
   }
   #pragma omp critical
   {
    for (int s=0;s<scenarios;++s) {
     for (int k=1;k<=n;++k) {
      const int reps=histogram[s*stride+k];
      if (reps>0) out<<n<<','<<batch<<','<<s<<','<<k<<','<<reps<<'\n';
     }
    }
   }
  }
  out.flush();
  if(!out)break;
 }
 out.close();
 if(!out){
  std::cerr<<"Failed to write "<<argv[3]<<'\n';
  return 3;
 }
}

