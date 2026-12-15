// Label-free past-light-cone simulation, with optional piecewise Poisson
// importance sampling. All ancestors of a point in the past light cone are
// also in that cone for v <= c, so no outside boundary padding is required.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

constexpr double kPi = 3.14159265358979323846;

struct Event {double s,x,y,z;};
struct Job {
    double mu,v;
    uint64_t samples,seed;
    int nt,nr;
    std::vector<double> edges_t,edges_r,lambda;
};
int main(int argc,char** argv) {
    if(argc!=5 && argc!=6) {std::cerr<<"Usage: simulate birth_cdf.tsv job.txt output.tsv threads [compact]\n";return 1;}
    bool compact=(argc==6 && std::string(argv[5])=="compact");
    std::vector<double> cdf,eta;
    std::ifstream cinf(argv[1]); double xx,yy;
    while(cinf>>xx>>yy){cdf.push_back(xx);eta.push_back(yy);}
    if(cdf.size()<2){std::cerr<<"Missing CDF\n";return 2;}
    double eta0=eta.back();
    Job job; std::ifstream jf(argv[2]);
    jf>>job.mu>>job.v>>job.samples>>job.seed>>job.nt>>job.nr;
    job.edges_t.resize(job.nt+1);job.edges_r.resize(job.nr+1);
    for(auto& z:job.edges_t) jf>>z;
    for(auto& z:job.edges_r) jf>>z;
    int nc=job.nt*job.nr;
    job.lambda.resize(nc);for(auto& z:job.lambda)jf>>z;
    if(!jf){std::cerr<<"Bad job\n";return 3;}
    std::vector<double> target(nc),lr(nc);
    double logconst=-job.mu;
    for(int it=0;it<job.nt;++it)for(int ir=0;ir<job.nr;++ir){
        int k=it*job.nr+ir;
        target[k]=job.mu*(job.edges_t[it+1]-job.edges_t[it])*(job.edges_r[ir+1]-job.edges_r[ir]);
        if(job.lambda[k]<=0){std::cerr<<"Nonpositive proposal\n";return 4;}
        lr[k]=std::log(target[k]/job.lambda[k]);
        logconst+=job.lambda[k];
    }
    int threads=std::stoi(argv[4]); omp_set_num_threads(threads);
    // Each block has its own random stream. The output order determines the
    // two cross-fit halves and must not depend on OpenMP scheduling.
    const int blocksize=10000;
    uint64_t blocks=(job.samples+blocksize-1)/blocksize;
    std::vector<uint64_t> order(blocks);
    std::iota(order.begin(), order.end(), uint64_t{0});
    // An optional permutation records the archived cross-fit assignment.
    // Validate it before opening the output so no block can be lost or repeated.
    jf >> std::ws;
    if (!jf.eof()) {
        std::string tag;
        std::vector<bool> seen(blocks, false);
        if (!(jf >> tag) || tag != "block_order") {
            std::cerr << "Expected block_order after job parameters\n";
            return 3;
        }
        for (auto& index : order) {
            if (!(jf >> index) || index >= blocks || seen[index]) {
                std::cerr << "Invalid block_order permutation\n";
                return 3;
            }
            seen[index] = true;
        }
        if (jf >> tag) {
            std::cerr << "Unexpected data after block_order\n";
            return 3;
        }
    }
    std::ofstream out(argv[3]);
    if (!out) { std::cerr << "Cannot open output " << argv[3] << "\n"; return 5; }
    out<<"K\tJ\tlog_importance_weight";
    if(!compact)for(int k=0;k<nc;k++)out<<"\tN"<<k;
    out<<"\n";
    // The simulations run in parallel. Only the output is ordered.
    // N counts permit cross-entropy fitting of subsequent proposal rates.
    #pragma omp parallel for schedule(dynamic) ordered
    for(uint64_t position=0;position<blocks;position++){
        const uint64_t block = order[position];
        std::mt19937_64 gen(job.seed+0x9e3779b97f4a7c15ULL*(block+1));
        std::uniform_real_distribution<double> unif(0.0,1.0);
        std::vector<std::poisson_distribution<int>> pois;
        for(double l:job.lambda)pois.emplace_back(l);
        std::vector<Event> events,accepted;
        std::vector<int> counts(nc);
        std::string buffer; buffer.reserve(blocksize*(80+4*nc));
        uint64_t end=std::min(job.samples,(block+1)*blocksize);
        for(uint64_t sample=block*blocksize;sample<end;sample++){
            events.clear();accepted.clear();double logiw=logconst;
            for(int it=0;it<job.nt;it++)for(int ir=0;ir<job.nr;ir++){
                int k=it*job.nr+ir;
                int N=pois[k](gen);counts[k]=N;logiw+=N*lr[k];
                for(int ii=0;ii<N;ii++){
                    double u=job.edges_t[it]+unif(gen)*(job.edges_t[it+1]-job.edges_t[it]);
                    auto pos=std::lower_bound(cdf.begin(),cdf.end(),u);
                    size_t hi=std::max<size_t>(1,pos-cdf.begin());
                    if(hi>=cdf.size())hi=cdf.size()-1;
                    double w=(u-cdf[hi-1])/(cdf[hi]-cdf[hi-1]);
                    double s=eta[hi-1]+w*(eta[hi]-eta[hi-1]);
                    double volumeu=job.edges_r[ir]+unif(gen)*(job.edges_r[ir+1]-job.edges_r[ir]);
                    double r=(eta0-s)*std::cbrt(volumeu);
                    double costheta=2*unif(gen)-1,phi=2*kPi*unif(gen);
                    double sintheta=std::sqrt(std::max(0.0,1-costheta*costheta));
                    events.push_back({s,r*sintheta*std::cos(phi),r*sintheta*std::sin(phi),r*costheta});
                }
            }
            std::sort(events.begin(),events.end(),[](const Event& a,const Event& b){return a.s<b.s;});
            bool J=false;
            for(const auto& ev:events){
                bool blocked=false;
                for(const auto& prev:accepted){
                    double R=job.v*(ev.s-prev.s);
                    double dx=ev.x-prev.x,dy=ev.y-prev.y,dz=ev.z-prev.z;
                    if(dx*dx+dy*dy+dz*dz<=R*R){blocked=true;break;}
                }
                if(!blocked){
                    accepted.push_back(ev);
                    double R=job.v*(eta0-ev.s);
                    if(ev.x*ev.x+ev.y*ev.y+ev.z*ev.z<=R*R)J=true;
                }
            }
            buffer+=std::to_string(accepted.size())+"\t"+(J?"1":"0")+"\t";
            char num[64];std::snprintf(num,sizeof(num),"%.17g",logiw);buffer+=num;
            if(!compact)for(int c:counts)buffer+="\t"+std::to_string(c);
            buffer+="\n";
        }
        #pragma omp ordered
        {out<<buffer;}
    }
    out.close();
    if (!out) { std::cerr << "Cannot write output " << argv[3] << "\n"; return 5; }
    return 0;
}
