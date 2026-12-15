#include "../../model/grid.hpp"
#include <iomanip>

using sia::Parameters;
using sia::Simulation;
using sia::Lookup;


// Each input row describes a separate speed and emergence level. Keep results
// from four independent seeds so numerical sampling errors can be assessed.
int main(int argc, char** argv) try {
    if (argc != 4) return 1;
    std::ifstream config(argv[1]);
    int id = std::stoi(argv[2]), job, reps;
    double speed;
    uint64_t seed;
    Parameters par{};
    while (config >> job >> speed >> par.lg >> par.mu >> par.mean >> par.cell
           >> par.Fsplit >> par.ssplit >> par.Gsplit >> par.sstop >> reps >> seed) {
        if (job != id) continue;
        const Lookup table(speed);
        std::ofstream out(argv[3], std::ios::binary);
        if (!out || table.R <= 0) return 3;
        for (int batch=0; batch<4; ++batch) {
            Simulation sim(table,par,seed + uint64_t(batch)*958246181ULL);
            for (int i=0; i<reps; ++i) {
                int z=sim.run();
                int32_t k=z>=0 ? z : -z-1;
                out.write(reinterpret_cast<const char*>(&k), sizeof k);
            }
        }
        out.close();
        return out ? 0 : 4;
    }
    return 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
