// Exact chronological launch rejection, accelerated by kd tree and cell certificates.
// Candidates are sampled from the original inverse birth CDF, up to a cutoff
// with an independently calculated bound on E[number of later actual origins].
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include <chrono>
#include <omp.h>

constexpr double kPi = 3.14159265358979323846;
struct Event {double s,x[3];};
struct Node {std::array<double,3> lo,hi; double first=1e100; int left=-1,right=-1; std::vector<int> ids;};
struct Tree {
 std::vector<Event> accepted; std::vector<Node> nodes; double v;
 Tree(double extent,double speed):v(speed) {nodes.reserve(16384); accepted.reserve(32768);Node n;n.lo={-extent,-extent,-extent};n.hi={extent,extent,extent};nodes.push_back(n);}
 double dist2(int id,const Event& e)const{double d=0;for(int k=0;k<3;k++){double dd=std::max({nodes[id].lo[k]-e.x[k],0.,e.x[k]-nodes[id].hi[k]});d+=dd*dd;}return d;}
 bool contains(const Event& a,const Event& e)const{double d=0;for(int k=0;k<3;k++)d+=(a.x[k]-e.x[k])*(a.x[k]-e.x[k]);return d<=v*v*(e.s-a.s)*(e.s-a.s);}
 int blocker(const Event& e,int id=0)const{
  const Node& n=nodes[id];double R=v*(e.s-n.first);if(R<0||dist2(id,e)>R*R)return -1;
  if(n.left<0){for(int j:n.ids)if(contains(accepted[j],e))return j;return -1;}
  int a=n.left,b=n.right;
  // Visit the child with the smaller possible arrival time first.
  double da=nodes[a].first+std::sqrt(dist2(a,e))/v,db=nodes[b].first+std::sqrt(dist2(b,e))/v;
  if(db<da)std::swap(a,b);
  int hit=blocker(e,a);return hit>=0?hit:blocker(e,b);
 }
 void insert_id(int j,int id){
  nodes[id].first=std::min(nodes[id].first,accepted[j].s);
  if(nodes[id].left<0){
   nodes[id].ids.push_back(j);if(nodes[id].ids.size()<=12)return;
   int axis=0;for(int k=1;k<3;k++)if(nodes[id].hi[k]-nodes[id].lo[k]>nodes[id].hi[axis]-nodes[id].lo[axis])axis=k;
   const double split=(nodes[id].hi[axis]+nodes[id].lo[axis])/2;
   Node a,b;a.lo=b.lo=nodes[id].lo;a.hi=b.hi=nodes[id].hi;a.hi[axis]=split;b.lo[axis]=split;
   int l=nodes.size(),r=l+1;nodes.push_back(a);nodes.push_back(b);nodes[id].left=l;nodes[id].right=r;
   auto ids=std::move(nodes[id].ids);for(int i:ids)insert_id(i,accepted[i].x[axis]<split?l:r);return;
  }
  int l=nodes[id].left,r=nodes[id].right;
  bool inleft=true;for(int k=0;k<3;k++)if(accepted[j].x[k]>=nodes[l].hi[k]&&nodes[l].hi[k]<nodes[id].hi[k])inleft=false;
  insert_id(j,inleft?l:r);
 }
 void insert(const Event& e){accepted.push_back(e);insert_id(accepted.size()-1,0);}
};

// A certificate gives the time when one actual front covers an entire grid
// cell. It permits later queries to skip the kd tree without approximation.
struct Cache {
 double extent,cell,v;int n;std::vector<double>covered;
 Cache(double R,double speed,double meanK):extent(R),v(speed){
  double proposed=.75*std::cbrt((4*kPi/3)*R*R*R/std::max(10.,meanK));
  n=std::max(4,int(std::ceil(2*R/proposed)));cell=2*R/n;
  covered.assign(size_t(n)*n*n,1e100);
 }
 size_t locate(const Event&e,int ijk[3])const {
  for(int k=0;k<3;k++)ijk[k]=std::max(0,std::min(n-1,int((e.x[k]+extent)/cell)));
  return (size_t(ijk[0])*n+ijk[1])*n+ijk[2];
 }
 void update(size_t id,const int ijk[3],const Event&origin){
  double d2=0;for(int k=0;k<3;k++){double lo=-extent+ijk[k]*cell,hi=lo+cell;double d=std::max(std::abs(lo-origin.x[k]),std::abs(hi-origin.x[k]));d2+=d*d;}
  covered[id]=std::min(covered[id],origin.s+std::sqrt(d2)/v);
 }
};
int main(int argc,char**argv){
 if(argc!=11){std::cerr<<"cdf mu speed cdf_cut samples seed threads output check meanK\n";return 1;}
 std::vector<double>cdf,etas;std::ifstream f(argv[1]);double a,b;while(f>>a>>b){cdf.push_back(a);etas.push_back(b);}if(cdf.size()<2)return 2;
 double mu=std::stod(argv[2]),v=std::stod(argv[3]),cut=std::stod(argv[4]),e0=etas.back(),EK=std::stod(argv[10]);
 int n=std::stoi(argv[5]),threads=std::stoi(argv[7]),check=std::stoi(argv[9]);uint64_t seed=std::stoull(argv[6]);
 // Test writability before sampling without truncating a previous run.
 if (!std::ofstream(argv[8], std::ios::app)) {
     std::cerr << "Cannot open output " << argv[8] << "\n";
     return 3;
 }
 std::vector<int>ks(n),js(n),ns(n);omp_set_num_threads(threads);auto start=std::chrono::steady_clock::now();int completed=0;
 #pragma omp parallel for schedule(dynamic,1)
 for(int rep=0;rep<n;rep++){
  std::mt19937_64 gen(seed+0x9e3779b97f4a7c15ULL*(uint64_t(rep)+1));
  std::uniform_real_distribution<double>U(0,1);std::exponential_distribution<double>E(1);std::poisson_distribution<int>P(mu*cut);
  int N=P(gen);ns[rep]=N;std::vector<double>gaps(N+1);double total=0;for(double &g:gaps){g=E(gen);total+=g;}
  // Exponential spacings / total give the exact order statistics of N
  // uniform quantiles, avoiding a large sort and repeated binary searches.
  double cumulative=0;size_t ci=1;Tree tree(e0-etas.front(),v);Cache cache(e0-etas.front(),v,EK);bool J=false;
  for(int i=0;i<N;i++){
   cumulative+=gaps[i];double u=cut*cumulative/total;
   if(N<5000){ci=std::lower_bound(cdf.begin()+ci,cdf.end(),u)-cdf.begin();if(ci>=cdf.size())ci=cdf.size()-1;}else{while(ci<cdf.size()-1 && cdf[ci]<u)++ci;}
   double s=etas[ci-1]+(etas[ci]-etas[ci-1])*(u-cdf[ci-1])/(cdf[ci]-cdf[ci-1]);
   double r=(e0-s)*std::cbrt(check==3 ? v*v*v+(1-v*v*v)*U(gen) : U(gen)),z=2*U(gen)-1,phi=2*kPi*U(gen),w=std::sqrt(std::max(0.,1-z*z));
   Event ev{s,{r*w*std::cos(phi),r*w*std::sin(phi),r*z}};
   int ijk[3];size_t id=cache.locate(ev,ijk);int hit=-1;
   bool fromcache=(check!=2 && cache.covered[id]<=s);
   bool blocked=fromcache;
   if(!blocked){hit=tree.blocker(ev);blocked=hit>=0;}
   if(check==1){bool brute=false;for(const auto&pr:tree.accepted)if(tree.contains(pr,ev)){brute=true;break;}if(brute!=blocked){std::cerr<<"CACHE/TREE MISMATCH\n";std::abort();}}
   if(!blocked){tree.insert(ev);cache.update(id,ijk,ev);double r2=0;for(double xx:ev.x)r2+=xx*xx;if(r2<=v*v*(e0-ev.s)*(e0-ev.s))J=true;}
   else if(hit>=0)cache.update(id,ijk,tree.accepted[hit]);
  }
  ks[rep]=tree.accepted.size();js[rep]=J;
  #pragma omp critical
  {++completed;if(completed%100==0)std::cerr<<"mu="<<mu<<" finished="<<completed<<"/"<<n<<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";}
 }
 std::ofstream out(argv[8]);
 if (!out) { std::cerr << "Cannot open output " << argv[8] << "\n"; return 3; }
 out << "K\tJ\tN\n";
 for (int i = 0; i < n; ++i)
     out << ks[i] << '\t' << js[i] << '\t' << ns[i] << '\n';
 out.close();
 if (!out) { std::cerr << "Cannot write output " << argv[8] << "\n"; return 3; }
 double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();double mean=0;for(int k:ks)mean+=k/double(n);
 std::cout<<"mu="<<mu<<" n="<<n<<" meanK="<<std::setprecision(10)<<mean<<" seconds="<<secs<<" check="<<check<<"\n";
}
