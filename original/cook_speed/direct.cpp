#include "../../model/grid.hpp"
#include <iomanip>

using sia::Parameters;
using sia::Simulation;
using sia::Lookup;


// Each input row describes a separate speed and emergence level. Keep results
// from four independent seeds so numerical sampling errors can be assessed.
int main(int argc, char** argv) try {
    if (argc != 4) return 1;
    std::ifstream config(sia::cli_path(argc, argv, 1));
    int id = std::stoi(argv[2]), job, reps;
    double speed;
    uint64_t seed;
    Parameters par{};
    while (config >> job >> speed >> par.lg >> par.mu >> par.mean >> par.cell
           >> par.Fsplit >> par.ssplit >> par.Gsplit >> par.sstop >> reps >> seed) {
        if (job != id) continue;
        const Lookup table(speed);
        sia::SampleOutput out(sia::cli_path(argc, argv, 3));
        for (int batch=0; batch<4; ++batch) {
            Simulation sim(table,par,seed + uint64_t(batch)*958246181ULL);
            for (int i=0; i<reps; ++i) {
                const auto z = sim.run();
                out.write(z >= 0 ? z : -1 - z);
            }
        }
        out.commit();
        return 0;
    }
    return 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
