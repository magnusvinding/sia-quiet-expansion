// Exercise boundary counts without allocating billions of simulated events.
#include "../model/grid.hpp"
#include <cfenv>
#include <iostream>
#include <limits>
#include <stdexcept>

static void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Operation> void expect_rejection(Operation call) {
    try {
        call();
    } catch (const std::logic_error &) {
        return;
    }
    throw std::runtime_error("Invalid operation succeeded");
}

int main() try {
    expect_rejection([] { sia::cli_path(0, nullptr, 0); });
    expect_rejection([] { sia::cli_integer<int>("12abc"); });
    expect_rejection([] { sia::cli_integer<std::uint64_t>("-1"); });
    expect_rejection([] { sia::cli_integer<std::uint64_t>("18446744073709551616"); });
    require(sia::cli_integer<std::uint64_t>("18446744073709551615") == UINT64_MAX, "Wrong maximum seed");
    require(sia::path_text(std::filesystem::path(u"\u03bc\u2080")) == "\xce\xbc\xe2\x82\x80",
            "Path diagnostic lost UTF-8 bytes");
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    require(sia::encode_trial(0, false) == -1, "Wrong encoding for an unreached zero count");
    require(sia::encode_trial(limit, true) == limit, "Wrong encoding at maximum count");
    require(sia::encode_trial(limit, false) == std::numeric_limits<std::int32_t>::min(),
            "Wrong encoding at minimum signed record");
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
    std::feclearexcept(FE_OVERFLOW);
    require(sia::Domain(1., std::numeric_limits<double>::denorm_min()).depth == 6,
            "Wrong depth for a subnormal cell");
    require(sia::Domain(1., std::numeric_limits<double>::min()).depth == 6, "Wrong depth for a tiny cell");
    require(sia::Domain(1., std::numeric_limits<double>::max()).depth == 1, "Wrong depth for a large cell");

    require(std::fetestexcept(FE_OVERFLOW) == 0, "Grid depth computation overflowed");

    {
        sia::SampleOutput staged("committed.bin");
        staged.write_doubles({});
        staged.write(7);
        staged.write_text({});
        staged.commit();
        expect_rejection([&] { staged.commit(); });
        expect_rejection([&] { staged.write(8); });
        expect_rejection([&] { staged.write_doubles({}); });
        expect_rejection([&] { staged.write_text({}); });
        expect_rejection([&] { staged.write_history({}, {}, {}); });
        require(std::filesystem::file_size("committed.bin") == sizeof(std::int32_t),
                "Committed data changed");
    }
    // Abandon an uncommitted write, both with and without a previous target.
    for (const char *name : {"previous.bin", "new.bin"}) {
        sia::SampleOutput staged(name);
        staged.write(7);
        require(!std::filesystem::exists("new.bin"), "Uncommitted file appeared");
        require(std::filesystem::file_size("previous.bin") == 3,
                "Uncommitted write replaced a previous file");
    }
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
