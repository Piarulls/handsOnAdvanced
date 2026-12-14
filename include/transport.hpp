#pragma once

#include "geometry.hpp"
#include "random.hpp"
#include "tally.hpp"

namespace nt {

struct Particle {
    Vec p, d;
    double w = 1, remaining = 0;
    bool split = false;
};

inline Particle source(const Model& m, Random& rng) {
    Particle a{{rng.uniform() * m.lx, rng.uniform() * m.ly}, rng.direction()};

    if (m.source != Source::uniform) {
        a.p.x = 0;
        if (m.source == Source::beam) {
            a.d = {1, 0};
        } else {
            a.d.x = std::abs(a.d.x);
        }
    }

    if (m.copies > 1 && a.p.x >= m.split_x) {
        a.split = true;
    }

    return a;
}

inline bool roulette(Particle& a, const Model& m, Random& rng) {
    if (a.w >= m.cutoff) {
        return true;
    }
    if (rng.uniform() >= m.survival) {
        return false;
    }

    // Increase surviving particle weight to preserve its expected contribution.
    a.w /= m.survival;
    return true;
}

inline void simulate(const Model& m, Random& rng, History& h) {
    h.clear();
    std::vector<Particle> pending{source(m, rng)};

    while (!pending.empty()) {
        Particle a = pending.back();
        pending.pop_back();
        if (!roulette(a, m, rng)) {
            continue;
        }

        while (true) {
            if (a.remaining <= 0) {
                a.remaining = rng.flight(m.total());
            }

            Hit b = wall(m, a.p, a.d);
            double split = std::numeric_limits<double>::infinity();
            if (m.copies > 1 && !a.split && a.d.x > 0 && a.p.x < m.split_x) {
                split = (m.split_x - a.p.x) / a.d.x;
            }

            double l = std::min({a.remaining, b.distance, split});
            track(m, a.p, a.d, l, a.w, h.track);
            advance(a.p, a.d, l);
            a.remaining -= l;

            if (split <= b.distance && split <= l) {
                a.p.x = m.split_x;
                a.split = true;
                a.w /= m.copies;
                // Exponential memorylessness lets each descendant resample its residual flight.
                a.remaining = 0;
                for (int i = 0; i < m.copies; ++i) {
                    pending.push_back(a);
                }
                break;
            }

            if (b.distance <= l) {
                if (m.bc[b.side] == Boundary::vacuum) {
                    h.leaked += a.w;
                    break;
                }
                reflect(m, a.p, a.d, b.side);
                continue;
            }

            a.remaining = 0;
            h.collision[cell(m, a.p)] += a.w / m.total();
            if (rng.uniform() < m.absorb / m.total()) {
                h.absorbed += a.w;
                break;
            }
            a.d = rng.direction();
        }
    }
}

}
