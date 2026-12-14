#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <cstddef>
namespace nt {
struct Vec {
    double x, y;
};
enum class Boundary { vacuum, reflective };
enum class Source { uniform, beam, left_isotropic };
struct Model {
    double lx = 4, ly = 2, scatter = 0.8, absorb = 0.2;
    int nx = 20, ny = 10;
    std::array<Boundary, 4> bc{}; // left, right, bottom, top
    Source source = Source::uniform;
    double split_x = 0.0, cutoff = 0.0, survival = 0.5;
    int copies = 1;
    double total() const { return scatter + absorb; }
    double area() const { return lx * ly / (nx * ny); }
    std::size_t bins() const { return std::size_t(nx) * ny; }
    void validate() const {
        if (!(std::isfinite(lx) && std::isfinite(ly) && lx > 0 && ly > 0 && nx > 0 && ny > 0 &&
              nx <= 1000 && ny <= 1000 && scatter >= 0 && absorb >= 0 && std::isfinite(total()) &&
              total() > 0))
            throw std::invalid_argument("invalid geometry or cross sections");
        if (!(cutoff >= 0 && std::isfinite(cutoff) && survival > 0 && survival <= 1 &&
              copies >= 1 && copies <= 64 && (copies == 1 || (split_x > 0 && split_x < lx))))
            throw std::invalid_argument("invalid variance reduction");
        bool closed = true;
        for (auto b : bc)
            closed &= b == Boundary::reflective;
        if (closed && absorb == 0)
            throw std::invalid_argument("closed nonabsorbing domain never terminates");
    }
};
} // namespace nt
