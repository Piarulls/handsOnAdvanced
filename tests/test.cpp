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
