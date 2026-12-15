// Conditional-on-N Monte Carlo, re-used for every low-mu row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
struct RNG{uint64_t s;RNG(uint64_t z):s(z){} uint64_t next(){s+=0x9e3779b97f4a7c15ULL;uint64_t z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}double u(){return((next()>>11)+.5)*0x1.0p-53;}};
struct E{double x,y,z,e;};

// recompute.py prepare writes conformal time and remaining distance at
// power-8 quantiles. A short read must never turn missing knots into zeros.
bool read_lookup(const char* path, std::vector<double>& times) {
    std::ifstream input(path);
    int knots, power;
    if (!(input >> knots >> power) || knots < 2 || power != 8) return false;
    double span = 0;
    for (int i = 0; i < knots; ++i) {
        double t, remaining;
        if (!(input >> t >> remaining) || !std::isfinite(t) || !std::isfinite(remaining)) return false;
        if (i == 0) span = remaining;
        if (remaining < 0 || (i > 0 && t < times.back()) ||
            std::abs(t + remaining - span) > 1e-12 * span) return false;
        times.push_back(t);
    }
    std::string extra;
    return span > 0 && times.front() == 0 && std::abs(times.back() - span) <= 1e-12 * span
           && !(input >> extra) && !input.bad();
}

int main(int argc,char**argv){
 if(argc<5)return 1;
 std::vector<double> ee;
 if (!read_lookup(argv[1], ee)) {
     std::cerr << "Missing or invalid birth lookup " << argv[1] << ". Run python recompute.py prepare first.\n";
     return 2;
 }
 const int knots = static_cast<int>(ee.size());
 const double e0 = ee.back();
 const int reps = std::stoi(argv[2]);
 const uint64_t seed = std::stoull(argv[3]);
 const int nmax = std::stoi(argv[4]);
 if (reps <= 0 || nmax < 0) return 1;
 omp_set_num_threads(8);
 std::vector<std::vector<uint64_t>> hist(nmax+1,std::vector<uint64_t>(2*(nmax+1),0));
 #pragma omp parallel for schedule(dynamic)
 for(int n=1;n<=nmax;n++){RNG r(seed+1000003ULL*n);std::vector<E>a(n),actual;actual.reserve(n);for(int rep=0;rep<reps;rep++){
  for(auto&b:a){
   double z=std::sqrt(std::sqrt(std::sqrt(r.u())))*(knots-1);
   // The eighth root can round to one. Use the final interval at its endpoint.
   int j=std::min(int(z),knots-2);
   b.e=ee[j]*(1-(z-j))+ee[j+1]*(z-j);double R=e0-b.e;do{b.x=2*r.u()-1;b.y=2*r.u()-1;b.z=2*r.u()-1;}while(b.x*b.x+b.y*b.y+b.z*b.z>=1);b.x*=R;b.y*=R;b.z*=R;
  }
  std::sort(a.begin(),a.end(),[](const E&lhs,const E&rhs){return lhs.e<rhs.e;});actual.clear();bool claimed=false;
  for(const auto&b:a){bool blocked=false;for(const auto&c:actual){double dx=b.x-c.x,dy=b.y-c.y,dz=b.z-c.z,rad=.5*(b.e-c.e);if(dx*dx+dy*dy+dz*dz<=rad*rad){blocked=true;break;}}if(!blocked){actual.push_back(b);double rad=.5*(e0-b.e);if(b.x*b.x+b.y*b.y+b.z*b.z<=rad*rad)claimed=true;}}
  hist[n][2*actual.size()+claimed]++;
 }}
 hist[0][0]=reps;
 std::cout<<"{\"reps\":"<<reps<<",\"seed\":"<<seed<<",\"hist\":[";for(int n=0;n<=nmax;n++){if(n)std::cout<<",";std::cout<<"[";for(int k=0;k<=2*n+1;k++){if(k)std::cout<<",";std::cout<<hist[n][k];}std::cout<<"]";}std::cout<<"]}\n";
 if (!std::cout.flush()) {
     std::cerr << "Failed to write the histogram.\n";
     return 3;
 }
}
