#pragma once

#include "model.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace nt {

inline int index(double x, double length, int n) {
    // Clamp the result to the grid domain in case x falls outside [0, length].
    return std::clamp(int(x / length * n), 0, n - 1);
}

inline std::size_t cell(const Model& m, Vec p) {
    return std::size_t(index(p.y, m.ly, m.ny)) * m.nx +
           index(p.x, m.lx, m.nx);
}

struct Hit {
    double distance;
    // 0 = left, 1 = right, 2 = bottom, 3 = top.
    int side;
};

inline Hit wall(const Model& m, Vec p, Vec d) {
    double a = std::numeric_limits<double>::infinity(), b = a;
    int i = d.x < 0 ? 0 : 1;
    int j = d.y < 0 ? 2 : 3;

    if (d.x != 0) {
        a = ((i == 0 ? 0 : m.lx) - p.x) / d.x;
    }
    if (d.y != 0) {
        b = ((j == 2 ? 0 : m.ly) - p.y) / d.y;
    }

    return a <= b ? Hit{std::max(0., a), i}
                   : Hit{std::max(0., b), j};
}

inline void advance(Vec& p, Vec d, double l) {
    p.x += l * d.x;
    p.y += l * d.y;
}

inline void reflect(const Model& m, Vec& p, Vec& d, int side) {
    if (side < 2) {
        p.x = side == 0 ? 0 : m.lx;
        d.x = -d.x;
    } else {
        p.y = side == 2 ? 0 : m.ly;
        d.y = -d.y;
    }
}

// Traverse the crossed cells in order and score each segment in its own cell.
inline void track(const Model &m, Vec p, Vec d, double l, double w, std::vector<double> &out) {
    if (l <= 0)
        return;
    const double inf = std::numeric_limits<double>::infinity();
    const double hx = m.lx / m.nx, hy = m.ly / m.ny;
    int i = index(p.x, m.lx, m.nx), j = index(p.y, m.ly, m.ny);
    // Distance along the ray to the next grid line in each axis, and the spacing between them.
    double tx = d.x > 0 ? ((i + 1) * hx - p.x) / d.x : d.x < 0 ? (i * hx - p.x) / d.x : inf;
    double ty = d.y > 0 ? ((j + 1) * hy - p.y) / d.y : d.y < 0 ? (j * hy - p.y) / d.y : inf;
    const double sx = d.x != 0 ? hx / std::abs(d.x) : inf, sy = d.y != 0 ? hy / std::abs(d.y) : inf;
    for (double done = 0;;) {
        double next = std::min({tx, ty, l});
        out[std::size_t(j) * m.nx + i] += w * (next - done);
        if (next >= l)
            return;
        done = next;
        // Step into the neighbouring cell across whichever grid line came first.
        if (tx <= ty) {
            i += d.x > 0 ? 1 : -1;
            tx += sx;
        } else {
            j += d.y > 0 ? 1 : -1;
            ty += sy;
        }
        // l never exceeds the distance to the domain wall, so leaving the grid is a
        // rounding excursion only; clamping keeps the deposit in the edge cell.
        i = std::clamp(i, 0, m.nx - 1);
        j = std::clamp(j, 0, m.ny - 1);
    }
}
} // namespace nt
