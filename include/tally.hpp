#pragma once

#include "model.hpp"

#include <vector>
#include <algorithm>
#include <limits>
#include <numeric>

namespace nt {

struct History {
    // Accumulated score and reaction count for a single history.
    std::vector<double> track, collision;
    double leaked = 0, absorbed = 0;

    explicit History(std::size_t n) : track(n), collision(n) {}

    void clear() {
        std::fill(track.begin(), track.end(), 0);
        std::fill(collision.begin(), collision.end(), 0);
        leaked = absorbed = 0;
    }
};

struct Estimate { double mean, se, relative; };

struct Moments {
    // Running sums of the scores and their squares for statistical estimates.
    std::vector<double> sum, sq;

    explicit Moments(std::size_t n) : sum(n), sq(n) {}

    void add(std::size_t i, double x) {
        sum[i] += x;
        sq[i] += x * x;
    }

    void merge(const Moments& other) {
        for (std::size_t i = 0; i < sum.size(); ++i) {
            sum[i] += other.sum[i];
            sq[i] += other.sq[i];
        }
    }

    Estimate estimate(std::size_t i, long long n, double scale = 1) const {
        // n is the number of histories; scale applies the normalization.
        double mean = sum[i] / n;
        double var = std::max(0., (sq[i] - sum[i] * mean) / (n - 1));
        double se = std::sqrt(var / n);
        return {
            mean * scale,
            se * scale,
            mean == 0
                ? std::numeric_limits<double>::quiet_NaN()
                : se / std::abs(mean)
        };
    }
};

struct Tallies {
    // The first n track entries hold per-cell values; the last three hold
    // domain-average flux, leakage, and absorption.
    Moments track, collision;

    explicit Tallies(std::size_t n) : track(n + 3), collision(n) {}

    void add(const History& h) {
        auto n = h.track.size();
        double total = 0;

        for (std::size_t i = 0; i < n; ++i) {
            track.add(i, h.track[i]);
            collision.add(i, h.collision[i]);
            total += h.track[i];
        }

        track.add(n, total);
        track.add(n + 1, h.leaked);
        track.add(n + 2, h.absorbed);
    }

    void merge(const Tallies& o) {
        track.merge(o.track);
        collision.merge(o.collision);
    }
    // Parallelise over bins and sum each bin's partial tallies in a fixed order.
    void merge_all(const std::vector<Tallies> &parts) {
        const std::ptrdiff_t nt = std::ptrdiff_t(track.sum.size()),
                             nc = std::ptrdiff_t(collision.sum.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t i = 0; i < nt; ++i) {
            double s = 0, q = 0;
            for (const auto &p : parts) {
                s += p.track.sum[std::size_t(i)];
                q += p.track.sq[std::size_t(i)];
            }
            track.sum[std::size_t(i)] += s;
            track.sq[std::size_t(i)] += q;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t i = 0; i < nc; ++i) {
            double s = 0, q = 0;
            for (const auto &p : parts) {
                s += p.collision.sum[std::size_t(i)];
                q += p.collision.sq[std::size_t(i)];
            }
            collision.sum[std::size_t(i)] += s;
            collision.sq[std::size_t(i)] += q;
        }
    }
};

}
