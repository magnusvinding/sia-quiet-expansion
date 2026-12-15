#include <array>
#include <cmath>
#include <iomanip>
#include <stdexcept>
// Spatial full histories with continuous neutral front speed.
// The retained cell simulator stores its internal clock in comoving Gly
// travelled, so changing the speed amounts to using s=v*u throughout.
#include "../../model/grid.hpp"
#include <chrono>
#include <iostream>

using sia::Random;
using sia::sq;
using sia::Lookup;
using sia::Event;
using sia::Domain;
using sia::sample_cone;


struct Cosmology {
    std::vector<std::array<double,5>> grid;
    Cosmology() {
        std::ifstream f("cell_geometry.bin",std::ios::binary|std::ios::ate);
        if(!f)throw std::runtime_error("missing cell geometry");
        const std::streamoff bytes=f.tellg();
        if (bytes<=0 || bytes%sizeof(grid[0])!=0) throw std::runtime_error("Invalid cell_geometry.bin");
        grid.resize(bytes/sizeof(grid[0]));
        f.seekg(0);f.read(reinterpret_cast<char*>(grid.data()),grid.size()*sizeof(grid[0]));
        if(!f) throw std::runtime_error("Incomplete cell_geometry.bin");
    }
    double at(double x,int from,int to)const {
        if(x<=grid.front()[from])return grid.front()[to];
        if(x>=grid.back()[from])return grid.back()[to];
        auto b=std::lower_bound(grid.begin(),grid.end(),x,[from](auto const& line,double val){return line[from]<val;});
        auto a=b-1;
        return (*a)[to]+(x-(*a)[from])/((*b)[from]-(*a)[from])*((*b)[to]-(*a)[to]);
    }
};
struct Result {std::size_t count;bool reached;double median;double birth=0., arrival=0., distance=0.;};
Result run(const Lookup& look,const Cosmology& g,double mu,double v,double m,double med_u, uint64_t seed){
    Random rng(seed);const double R=look.R,z=mu*v*v*v;
    double usplit=g.at(2./z,3,0),ustop=g.at(75./z,3,0);
    const double fsplit=g.at(usplit,0,1),gsplit=look.local_cdf(.5*usplit);
    constexpr double pi = 3.14159265358979323846;
    const double cell=std::cbrt((4*pi/3)*std::pow(R-med_u,3)/std::max(1.,m));
    Domain domain(R,cell);
    for(double f=rng.exponential()/mu;f<fsplit;f+=rng.exponential()/mu){
        const double old_s=look.quantile(f,0);Event event=sample_cone(rng,look,old_s);
        event.s=2*v*old_s;
        if(!domain.blocked(event))domain.add(event);
    }
    std::vector<Event> candidates;
    const double w=domain.width, half=.5*w, rsplit=R-usplit;
    const double step=1./(mu*look.Gmax*w*w*w);
    int low=domain.index(-rsplit), hi=domain.index(rsplit);
    for(int k=low;k<=hi;k++){
        double cz=(k+.5)*w-R,dz=sq(std::max(0.,std::abs(cz)-half));
        for(int j=low;j<=hi;j++){
            double cy=(j+.5)*w-R,dy=dz+sq(std::max(0.,std::abs(cy)-half));
            for(int i=low;i<=hi;i++){
                double cx=(i+.5)*w-R;
                double d2=dy+sq(std::max(0.,std::abs(cx)-half));
                if(d2>=rsplit*rsplit)continue;
                const auto& c=domain.cells[domain.cellid(i,j,k)];
                double stop=std::min({c.cover/v,ustop,R-std::sqrt(d2)});
                if(stop<=usplit)continue;
                double end=look.local_cdf(.5*stop);
                for(double s=gsplit+step*rng.exponential();s<end;s+=step*rng.exponential()){
                    double u=2*look.quantile(s,1);
                    Event e{cx+w*(rng.uniform()-.5),cy+w*(rng.uniform()-.5),cz+w*(rng.uniform()-.5),v*u};
                    if(sq(e.x)+sq(e.y)+sq(e.z)>sq(R-u))continue;
                    if(!domain.blocked(e))candidates.push_back(e);
                }
            }
        }
    }
    std::sort(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.s<b.s;});
    for(const auto& e:candidates)if(!domain.blocked(e))domain.add(e);
    const auto n=domain.events.size();
    const bool reached=domain.blocked({0,0,0,v*R});
    if(!n)return {n,reached,0.};
    double median=g.at(domain.events[n/2].e.s/v,0,4);
    if(n%2==0)median=.5*(median+g.at(domain.events[n/2-1].e.s/v,0,4));
    Result result={n,reached,median};
#ifdef DIAGNOSTIC_HOST
    double best=v*R, source=0., distance=0.;
    if(reached)for(const auto& record:domain.events){
        const auto& event=record.e;
        const double d=std::sqrt(sq(event.x)+sq(event.y)+sq(event.z));
        if(event.s+d<best){best=event.s+d;source=event.s;distance=d;}
    }
    if(reached){
        result.birth=g.at(source/v,0,4);result.arrival=g.at(best/v,0,4);
        result.distance=distance;
    }
#endif
    return result;
}
int main() try {
    Lookup look(.5, "spatial_inverse.bin");Cosmology g;
    double mu,v,m,median;uint64_t seed;int id;
    while(std::cin>>id>>mu>>v>>m>>median>>seed){
        auto start=std::chrono::steady_clock::now();
        auto r=run(look,g,mu,v,m,median,seed);
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<std::setprecision(15)<<id<<" "<<r.count<<" "<<r.reached<<" "<<r.median<<" "<<elapsed;
#ifdef DIAGNOSTIC_HOST
        std::cout<<" "<<r.birth<<" "<<r.arrival<<" "<<r.distance;
#endif
        std::cout<<"\n"<<std::flush;
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
