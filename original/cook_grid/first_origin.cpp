// Stratify the time and position of the first actual origin for small empty-sky weights.
#include "../../model/grid.hpp"
#include <map>

using sia::Random;
using sia::read_grid;
using sia::Lookup;
using sia::Event;
using sia::Domain;
using sia::sample_cone;
using std::vector;


int main(int argc, char** argv) try {
    if(argc!=5) return 2;
    Lookup table;
    const auto pp=read_grid().at(std::stoi(argv[1]));
    int reps=std::stoi(argv[2]);
    Random rng(std::stoull(argv[3]));
    Domain domain(table.R,pp.cell);
    const vector<double> birth={0,1e-5,1e-4,.001,.005,.02,.08,.25,.6,1};
    const vector<double> radial={0,.0005,.003,.015,.05,.125,.3,.6,1};
    std::ofstream out(argv[4]);
    if (!out) { std::cerr << "Cannot open output " << argv[4] << "\n"; return 2; }
    out.precision(17);
    out<<"time_bin,radius_bin,stratum_mass,K,J,count\n";
    for(size_t it=0;it+1<birth.size();++it) for(size_t ir=0;ir+1<radial.size();++ir){
        const double du=birth[it+1]-birth[it],dr=radial[ir+1]-radial[ir];
        std::map<std::pair<int,int>,int> hist;
        for(int n=0;n<reps;++n){
            domain.clear();
            double y=birth[it]+du*rng.uniform();
            const double f=-std::log1p(-y*(-std::expm1(-pp.mu)))/pp.mu;
            double s=table.quantile(f,0);
            double rs=std::cbrt(radial[ir]+dr*rng.uniform())*(table.R-2*s);
            domain.add({rs,0,0,s});
            for(double u=f+rng.exponential()/pp.mu;u<1.;u+=rng.exponential()/pp.mu){
                Event e=sample_cone(rng,table,table.quantile(u,0));
                if(!domain.blocked(e)) domain.add(e);
            }
            const bool reached=domain.blocked({0,0,0,table.smax});
            ++hist[{(int)domain.events.size(),(int)reached}];
        }
        for(auto& entry:hist)
            out<<it<<','<<ir<<','<<du*dr<<','<<entry.first.first<<','<<entry.first.second<<','<<entry.second<<'\n';
    }
    out.close();
    return out ? 0 : 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
