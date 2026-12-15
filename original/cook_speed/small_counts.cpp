// Conditional on N potential origins, generate iid positions in the past light cone.
// An origin is blocked if any earlier candidate can reach it. If that candidate
// is itself suppressed, its suppressor can also reach the origin by the triangle inequality.
// A common realization therefore gives exact K at every grid speed.
#include "../../model/grid.hpp"
#include <iomanip>

using sia::Random;
using sia::sq;
using sia::Lookup;
using sia::sample_cone;
using std::vector;


struct Point { double time, x, y, z, critical2 = 2.; int cut; };
struct Totals { int n=0; double k=0, k2=0, all=0, low=0; };
int main(int argc,char** argv) try {
    if(argc!=3) return 1;
    const int batch=std::stoi(argv[1]), maxn=208;
    std::ifstream in("speeds.txt");
    vector<double> speeds2; double v;
    while(in>>v) speeds2.push_back(v*v);
    const int nv=speeds2.size();
    if (!nv) return 2;
    vector<Totals> sums((maxn+1)*nv);
    vector<double> gu(maxn+1), gl(maxn+1);
    for(int k=0;k<=maxn;++k) {
        gu[k]=1./(k+1); gl[k]=std::pow(.9,k+1)*gu[k];
    }
    Random rng(285211093ULL + batch*21023363ULL);
    const Lookup table(.5);
    std::ofstream out(argv[2]);
    if (!out) { std::cerr << "Cannot open output " << argv[2] << "\n"; return 3; }
    vector<Point> points(maxn);
    vector<int> histogram(nv+1);
    // Nested prefix lengths share random draws while preserving the exact law for each N.
    for(int rep=0;rep<42000;++rep){
        int end= rep<4000 ? maxn : rep<16000 ? 64 : 24;
        std::fill(histogram.begin(),histogram.end(),0);
        for(int j=0;j<end;++j){
            auto e=sample_cone(rng,table,table.quantile(rng.uniform(),0));
            Point p{2*e.s,e.x,e.y,e.z,2.,nv};
            for(int i=0;i<j;++i) {
                auto &a=points[i]; double dt=p.time-a.time;
                auto &later= dt<0 ? a : p;
                double dist2=sq(p.x-a.x)+sq(p.y-a.y)+sq(p.z-a.z);
                if(dist2>=std::min(1.,later.critical2)*dt*dt) continue;
                later.critical2=dist2/(dt*dt);
                if(dt<0){
                    --histogram[a.cut];
                    a.cut=std::lower_bound(speeds2.begin(),speeds2.end(),a.critical2)-speeds2.begin();
                    ++histogram[a.cut];
                }
            }
            p.cut=std::lower_bound(speeds2.begin(),speeds2.end(),p.critical2)-speeds2.begin();
            ++histogram[p.cut]; points[j]=p;
            int k=j+1;
            for(int s=0;s<nv;++s){
                k-=histogram[s];
                auto& z=sums[(j+1)*nv+s]; ++z.n;z.k+=k;z.k2+=sq(k);
                z.all+=gu[k];z.low+=gl[k];
            }
        }
    }
    out<<"n,v,trials,sum_k,sum_k2,sum_all,sum_low\n"<<std::setprecision(17);
    for(int n=1;n<=maxn;++n)for(int s=0;s<nv;++s){
        const auto& z=sums[n*nv+s];
        out<<n<<','<<std::sqrt(speeds2[s])<<','<<z.n<<','<<z.k<<','<<z.k2<<','<<z.all<<','<<z.low<<'\n';
    }
    out.close();
    return out ? 0 : 3;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
