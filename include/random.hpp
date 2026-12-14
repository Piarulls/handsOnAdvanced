#pragma once
#include "model.hpp"
#include <random>
#include <cstdint>
#include <numbers>
namespace nt {
class Random {
    std::mt19937_64 gen;

  public:
    Random(std::uint64_t seed, unsigned rank = 0, unsigned thread = 0) {
        std::seed_seq s{std::uint32_t(seed), std::uint32_t(seed >> 32), rank, thread};
        gen.seed(s);
    }
    double uniform() { // strictly between zero and one
        return (double(gen() >> 12) + 0.5) * 0x1p-52;
    }
    Vec direction() {
        double a = 2 * std::numbers::pi * uniform();
        return {std::cos(a), std::sin(a)};
    }
    double flight(double total) { return -std::log(uniform()) / total; }
};
} // namespace nt
