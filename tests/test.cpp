#include "parallel.hpp"
#include <iostream>
#include <stdexcept>
void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
using namespace nt;
static void run_checks() {
    Model m;
    m.lx = 4;
    m.ly = 2;
    m.nx = 4;
    m.ny = 2;
    std::vector<double> a(m.bins());
    track(m, {0, 0.5}, {1, 0}, 4, 2, a);
    for (int i = 0; i < 4; ++i)
        check(std::abs(a[i] - 2) < 1e-12, "horizontal track");
    std::fill(a.begin(), a.end(), 0);
    track(m, {4, 2}, {-1, 0}, 4, 1, a);
    for (int i = 4; i < 8; ++i)
        check(std::abs(a[i] - 1) < 1e-12, "negative track");
    Vec p{4, 1}, d{1, 0};
    reflect(m, p, d, 1);
    check(d.x == -1 && wall(m, p, d).distance == 4, "reflection");
    Moments v(1);
    v.add(0, 1);
    v.add(0, 3);
    auto e = v.estimate(0, 2);
    check(e.mean == 2 && e.se == 1, "sample variance");
    Random r(3, 1, 2), s(3, 1, 2), q(3, 2, 1);
    check(r.uniform() == s.uniform() && r.uniform() != q.uniform(), "seeding");
    check(local_count(11, 0, 3) == 4 && local_count(11, 2, 3) == 3, "partition");
    m.scatter = 0;
    m.absorb = 0.7;
    m.source = Source::beam;
    long long n = 80000;
    auto t = run(m, n, 42, 0, 1);
    auto l = t.track.estimate(m.bins() + 1, n);
    check(std::abs(l.mean - std::exp(-m.absorb * m.lx)) < 5 * l.se, "analytic leakage");
    for (int i = 0; i < m.nx; ++i) {
        double dx = m.lx / m.nx;
        double expected =
            (std::exp(-m.absorb * i * dx) - std::exp(-m.absorb * (i + 1) * dx)) / m.absorb;
        double actual = (t.track.sum[i] + t.track.sum[i + m.nx]) / n;
        check(std::abs(actual - expected) < 0.012, "analytic bin flux");
    }
    auto repeat = run(m, n, 42, 0, 1);
    check(t.track.sum == repeat.track.sum && t.track.sq == repeat.track.sq, "repeatability");
    m.copies = 4;
    m.split_x = 2;
    m.cutoff = 0.3;
    auto vr = run(m, n, 42, 0, 1);
    auto lv = vr.track.estimate(m.bins() + 1, n);
    check(std::abs(l.mean - lv.mean) < 5 * std::hypot(l.se, lv.se), "unbiased variance reduction");
    m.copies = 1;
    m.cutoff = 0;
    m.source = Source::uniform;
    m.scatter = 1;
    m.absorb = 0;
    auto sc = run(m, 2000, 7, 0, 1);
    check(sc.track.sum[m.bins() + 1] == 2000 && sc.track.sum[m.bins() + 2] == 0,
          "scattering conservation");
    m.absorb = 0.5;
    m.bc.fill(Boundary::reflective);
    auto re = run(m, n, 11, 0, 1);
    auto f = re.track.estimate(m.bins(), n);
    check(std::abs(f.mean - 2) < 5 * f.se, "reflective mean path");
    check(re.track.sum[m.bins() + 2] == n, "closed absorption");
#ifdef _OPENMP
    auto par = run(m, n, 11, 0, 2);
    auto g = par.track.estimate(m.bins(), n);
    check(std::abs(f.mean - g.mean) < 5 * std::hypot(f.se, g.se), "parallel agreement");
#endif
    // Both estimators measure the same flux in each bin.
    {
        Model c;
        c.nx = 4;
        c.ny = 2;
        long long cn = 200000;
        auto ct = run(c, cn, 9, 0, 1);
        for (std::size_t k = 0; k < c.bins(); ++k) {
            auto ta = ct.track.estimate(k, cn), co = ct.collision.estimate(k, cn);
            check(std::abs(ta.mean - co.mean) < 4 * std::hypot(ta.se, co.se), "estimators agree");
        }
        // In analog transport each history leaks or is absorbed with unit weight.
        check(ct.track.sum[c.bins() + 1] + ct.track.sum[c.bins() + 2] == double(cn),
              "weight balance");
    }
    // Relative error falls as N^(-1/2): quadrupling the histories must halve it. Both runs
    // share a seed, so the larger one extends the smaller one's stream and the ratio is stable.
    {
        Model c;
        long long few = 20000, many = 4 * few;
        double rf = run(c, few, 5, 0, 1).track.estimate(c.bins(), few).relative;
        double rm = run(c, many, 5, 0, 1).track.estimate(c.bins(), many).relative;
        check(std::abs(rf / rm - 2) < 0.2, "inverse square root convergence");
    }
#ifdef NT_MPI
    {
        int rank = 0, size = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        // Exact check on the reduction itself: rank r contributes a known multiple of r+1 to
        // every moment array, so the pooled value has a closed form independent of physics.
        Tallies probe(1);
        probe.track.sum[0] = rank + 1;
        probe.track.sq[0] = 2 * (rank + 1);
        probe.collision.sum[0] = rank + 1;
        probe.collision.sq[0] = 3 * (rank + 1);
        allreduce(probe);
        const double expect = 0.5 * size * (size + 1);
        check(probe.track.sum[0] == expect && probe.track.sq[0] == 2 * expect,
              "allreduce track moments");
        check(probe.collision.sum[0] == expect && probe.collision.sq[0] == 3 * expect,
              "allreduce collision moments");
        long long covered = 0;
        for (int r = 0; r < size; ++r)
            covered += local_count(n, r, size);
        check(covered == n, "rank partition covers every history exactly once");
        // Check the pooled leakage against the analytic result.
        Model dm;
        dm.lx = 4;
        dm.ly = 2;
        dm.nx = 4;
        dm.ny = 2;
        dm.scatter = 0;
        dm.absorb = 0.7;
        dm.source = Source::beam;
        auto dist = run(dm, local_count(n, rank, size), 42, rank, 1);
        allreduce(dist);
        auto dl = dist.track.estimate(dm.bins() + 1, n);
        check(std::abs(dl.mean - std::exp(-dm.absorb * dm.lx)) < 5 * dl.se,
              "distributed analytic leakage");
    }
#endif
}
int main(int argc, char **argv) {
#ifdef NT_MPI
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "MPI provides thread level " << provided << ", need MPI_THREAD_FUNNELED\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#else
    (void)argc;
    (void)argv;
#endif
    int rank = 0;
#ifdef NT_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    try {
        run_checks();
    } catch (const std::exception &e) {
        std::cerr << "FAILED on rank " << rank << ": " << e.what() << '\n';
#ifdef NT_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
    if (rank == 0)
        std::cout << "All transport checks passed\n";
#ifdef NT_MPI
    MPI_Finalize();
#endif
}
