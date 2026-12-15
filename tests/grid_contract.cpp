// Exercise boundary counts without allocating billions of simulated events.
#include "../model/grid.hpp"
#include <cassert>
#include <limits>

int main() {
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    assert(sia::encode_trial(0, false) == -1);
    assert(sia::encode_trial(limit, true) == limit);
    assert(sia::encode_trial(limit, false) == std::numeric_limits<std::int32_t>::min());
    for (bool reached : {false, true}) {
        try {
            sia::encode_trial(static_cast<std::size_t>(limit) + 1, reached);
            return 1;
        } catch (const std::overflow_error &) {
        }
    }

    for (double invalid :
         {0., -1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        try {
            sia::Domain grid(1., invalid);
            return 1;
        } catch (const std::invalid_argument &) {
        }
    }
    assert(sia::Domain(1., std::numeric_limits<double>::min()).depth == 6);
    assert(sia::Domain(1., std::numeric_limits<double>::max()).depth == 1);

    // Abandon an uncommitted write, both with and without a previous target.
    for (const char *name : {"previous.bin", "new.bin"}) {
        sia::SampleOutput staged(name);
        staged.write(7);
        assert(!std::filesystem::exists("new.bin"));
        assert(std::filesystem::file_size("previous.bin") == 3);
    }
}
