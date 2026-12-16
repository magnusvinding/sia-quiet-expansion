// Conditional on an unreached observer, the would-be points lie in the
// shell v*R < r < R. Use the same exact chronological acceptance test.
#include "../../model/grid.hpp"

using sia::Random;
using sia::sq;
using sia::Lookup;
using sia::Event;
using sia::sample_cone;
using sia::brute_trial;
using std::vector;


int main(int argc, char** argv) try {
    if (argc != 4) return 2;
    Lookup lookup;
    Random rng(sia::cli_integer<std::uint64_t>(argv[1]));
    const int batch = sia::cli_integer<int>(argv[2]);
    if (batch != 0 && batch != 1) return 2;
    sia::SampleOutput out(sia::cli_path(argc, argv, 3));
    out.write_text("N,K,histories,batch\n");
    for (int n = 2; n <= 208; ++n) {
        int repeats = n <= 12 ? 30000 : n <= 32 ? 10000 : n <= 64 ? 4400 : n <= 110 ? 1600 : 400;
        vector<int> hist(n+1);
        vector<Event> points(n), accepted;
        for (int i = 0; i < repeats; ++i) {
            for (auto& p : points) {
                const double s = lookup.quantile(rng.uniform(), 0);
                const double inner = lookup.smax-s;
                do {p = sample_cone(rng, lookup, s);}
                while (sq(p.x)+sq(p.y)+sq(p.z) <= sq(inner));
            }
            std::sort(points.begin(), points.end(), [](const Event& a, const Event& b){return a.s<b.s;});
            const int status = brute_trial(points, lookup, accepted);
            if (status >= 0) return 3;
            ++hist[-1-status];
        }
        for (int k = 1; k <= n; ++k)
            if (hist[k])
                out.write_text(std::to_string(n) + "," + std::to_string(k) + "," +
                               std::to_string(hist[k]) + "," + std::to_string(batch) + "\n");
    }
    out.commit();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
