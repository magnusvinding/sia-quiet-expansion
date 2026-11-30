// Conditional-on-N Monte Carlo, re-used for every low-mu row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <omp.h>
struct RNG{uint64_t s;RNG(uint64_t z):s(z){} uint64_t next(){s+=0x9e3779b97f4a7c15ULL;uint64_t z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}double u(){return((next()>>11)+.5)*0x1.0p-53;}};
struct E{double x,y,z,e;};
int main(int argc,char**argv){if(argc<5)return 1;std::ifstream f(argv[1]);int knots,pow;f>>knots>>pow;std::vector<double>ee(knots),rr(knots);for(int i=0;i<knots;i++)f>>ee[i]>>rr[i];double e0=ee.back();int reps=std::stoi(argv[2]);uint64_t seed=std::stoull(argv[3]);int nmax=std::stoi(argv[4]);omp_set_num_threads(8);
 std::vector<std::vector<uint64_t>> hist(nmax+1,std::vector<uint64_t>(2*(nmax+1),0));
 #pragma omp parallel for schedule(dynamic)
 for(int n=1;n<=nmax;n++){RNG r(seed+1000003ULL*n);std::vector<E>a(n),actual;actual.reserve(n);for(int rep=0;rep<reps;rep++){
  for(auto&b:a){double z=std::sqrt(std::sqrt(std::sqrt(r.u())))*(knots-1);int j=int(z);b.e=ee[j]*(1-(z-j))+ee[j+1]*(z-j);double R=e0-b.e;do{b.x=2*r.u()-1;b.y=2*r.u()-1;b.z=2*r.u()-1;}while(b.x*b.x+b.y*b.y+b.z*b.z>=1);b.x*=R;b.y*=R;b.z*=R;}
  std::sort(a.begin(),a.end(),[](const E&a,const E&b){return a.e<b.e;});actual.clear();bool claimed=false;
  for(const auto&b:a){bool blocked=false;for(const auto&c:actual){double dx=b.x-c.x,dy=b.y-c.y,dz=b.z-c.z,rad=.5*(b.e-c.e);if(dx*dx+dy*dy+dz*dz<=rad*rad){blocked=true;break;}}if(!blocked){actual.push_back(b);double rad=.5*(e0-b.e);if(b.x*b.x+b.y*b.y+b.z*b.z<=rad*rad)claimed=true;}}
  hist[n][2*actual.size()+claimed]++;
 }}
 hist[0][0]=reps;
 std::cout<<"{\"reps\":"<<reps<<",\"seed\":"<<seed<<",\"hist\":[";for(int n=0;n<=nmax;n++){if(n)std::cout<<",";std::cout<<"[";for(int k=0;k<=2*n+1;k++){if(k)std::cout<<",";std::cout<<hist[n][k];}std::cout<<"]";}std::cout<<"]}\n";
}
