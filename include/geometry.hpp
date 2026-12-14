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

// Split a segment at all internal grid crossings. The midpoint of each
// subsegment identifies the bin where the weight is accumulated.
inline void track(const Model& m, Vec p, Vec d, double l, double w,
                   std::vector<double>& out) {
    if (l <= 0) {
        return;
    }

    std::vector<double> cuts{0, l};

    if (d.x != 0) {
        for (int i = 1; i < m.nx; ++i) {
            double t = (m.lx * i / m.nx - p.x) / d.x;
            if (t > 0 && t < l) {
                cuts.push_back(t);
            }
        }
    }

    if (d.y != 0) {
        for (int j = 1; j < m.ny; ++j) {
            double t = (m.ly * j / m.ny - p.y) / d.y;
            if (t > 0 && t < l) {
                cuts.push_back(t);
            }
        }
    }

    std::sort(cuts.begin(), cuts.end());
    for (std::size_t i = 1; i < cuts.size(); ++i) {
        double a = cuts[i - 1];
        double b = cuts[i];
        Vec mid = p;
        advance(mid, d, (a + b) / 2);
        out[cell(m, mid)] += w * (b - a);
    }
}

} // namespace nt