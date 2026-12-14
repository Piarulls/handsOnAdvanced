#include "parallel.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
using namespace nt;

namespace {

[[noreturn]] void bad(const std::string& k, const std::string& v) {
    throw std::invalid_argument("invalid value for " + k + ": '" + v + "'");
}

// stoll/stod stop at the first character they cannot use and report no error, so --nx 8.9
// would silently mean 8 and --n 1e6 would silently mean 1. Require the whole token to be
// consumed: a typo in a sweep script must fail loudly rather than run the wrong problem.
long long whole_int(const std::string& k, const std::string& v) {
    std::size_t used = 0; long long r = 0;
    try { r = std::stoll(v, &used); } catch (const std::exception&) { bad(k, v); }
    if (used != v.size()) bad(k, v);
    return r;
}

int whole_index(const std::string& k, const std::string& v) {
    long long r = whole_int(k, v);
    if (r < std::numeric_limits<int>::min() || r > std::numeric_limits<int>::max()) bad(k, v);
    return int(r);
}

std::uint64_t whole_seed(const std::string& k, const std::string& v) {
    if (v.empty() || v[0] == '-') bad(k, v);   // stoull wraps a negative instead of failing
    std::size_t used = 0; unsigned long long r = 0;
    try { r = std::stoull(v, &used); } catch (const std::exception&) { bad(k, v); }
    if (used != v.size()) bad(k, v);
    return std::uint64_t(r);
}

double whole_real(const std::string& k, const std::string& v) {
    std::size_t used = 0; double r = 0;
    try { r = std::stod(v, &used); } catch (const std::exception&) { bad(k, v); }
    if (used != v.size()) bad(k, v);
    return r;
}

const char* source_name(Source s) {
    return s == Source::uniform ? "uniform" : s == Source::beam ? "beam" : "left";
}

std::string reflect_flags(const Model& m) {
    std::string s = "0000";
    for (int i = 0; i < 4; ++i) if (m.bc[i] == Boundary::reflective) s[i] = '1';
    return s;
}

void usage(std::ostream& o) {
    o << "neutron - Monte Carlo neutron transport in a 2D slab\n\n"
         "Usage: neutron [options]\n\n"
         "Sampling\n"
         "  --n <int>          histories in total, across all ranks   (default 100000)\n"
         "  --seed <uint>      base seed                              (default 42)\n"
         "  --threads <int>    OpenMP threads per rank, 1..256        (default 1)\n"
         "  --out <path>       per-cell CSV output                    (default flux.csv)\n\n"
         "Geometry and material\n"
         "  --lx, --ly <real>  slab dimensions                        (default 4, 2)\n"
         "  --nx, --ny <int>   tally bins per axis, at most 1000      (default 20, 10)\n"
         "  --scatter <real>   scattering cross section               (default 0.8)\n"
         "  --absorb <real>    absorption cross section               (default 0.2)\n"
         "  --source <name>    uniform | beam | left                  (default uniform)\n"
         "  --reflect <bbbb>   binary flags: left right bottom top    (default 0000)\n\n"
         "Variance reduction\n"
         "  --split-x <real>   splitting surface, 0 < x < lx\n"
         "  --copies <int>     descendants per split, 1..64           (default 1)\n"
         "  --cutoff <real>    roulette weight threshold              (default 0)\n"
         "  --survival <real>  roulette survival probability          (default 0.5)\n\n"
         "A one-row summary goes to stdout and the per-cell tallies to --out. The summary\n"
         "repeats the full configuration, so a sweep's rows identify the run that made them.\n";
}

}  // namespace

int main(int argc, char** argv) {
    int rank = 0, size = 1;
#ifdef NT_MPI
    // Hybrid run: OpenMP threads exist, but only the main thread ever calls MPI (every call
    // site here is outside a parallel region), which is exactly MPI_THREAD_FUNNELED. Plain
    // MPI_Init would request MPI_THREAD_SINGLE and make the threaded program non-conforming.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) std::cerr << "MPI provides thread level " << provided
                                 << ", need MPI_THREAD_FUNNELED (" << MPI_THREAD_FUNNELED << ")\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#endif
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--help" || k == "-h") {
            if (rank == 0) usage(std::cout);
#ifdef NT_MPI
            MPI_Finalize();
#endif
            return 0;
        }
    }
    int status = 0;
    try {
        Model m; long long n = 100000; std::uint64_t seed = 42; int threads = 1;
        std::string file = "flux.csv";
        for (int i = 1; i < argc; ++i) {
            std::string k = argv[i];
            if (i + 1 == argc) throw std::invalid_argument("missing value for " + k);
            std::string v = argv[++i];
            if      (k == "--n")        n          = whole_int(k, v);
            else if (k == "--seed")     seed       = whole_seed(k, v);
            else if (k == "--threads")  threads    = whole_index(k, v);
            else if (k == "--out")      file       = v;
            else if (k == "--lx")       m.lx       = whole_real(k, v);
            else if (k == "--ly")       m.ly       = whole_real(k, v);
            else if (k == "--nx")       m.nx       = whole_index(k, v);
            else if (k == "--ny")       m.ny       = whole_index(k, v);
            else if (k == "--scatter")  m.scatter  = whole_real(k, v);
            else if (k == "--absorb")   m.absorb   = whole_real(k, v);
            else if (k == "--split-x")  m.split_x  = whole_real(k, v);
            else if (k == "--copies")   m.copies   = whole_index(k, v);
            else if (k == "--cutoff")   m.cutoff   = whole_real(k, v);
            else if (k == "--survival") m.survival = whole_real(k, v);
            else if (k == "--source") {
                if (v == "uniform")   m.source = Source::uniform;
                else if (v == "beam") m.source = Source::beam;
                else if (v == "left") m.source = Source::left_isotropic;
                else bad(k, v);
            } else if (k == "--reflect") {
                if (v.size() != 4 || v.find_first_not_of("01") != std::string::npos) bad(k, v);
                for (int j = 0; j < 4; ++j)
                    m.bc[j] = v[j] == '1' ? Boundary::reflective : Boundary::vacuum;
            } else throw std::invalid_argument("unknown option " + k + " (try --help)");
        }
        m.validate();
        if (n < 2 || threads < 1 || threads > 256)
            throw std::invalid_argument("require n>=2, 1<=threads<=256");

        // Open the output before simulating: a bad path should cost nothing, not a whole run.
        std::ofstream out;
        if (rank == 0) {
            out.open(file);
            if (!out) throw std::runtime_error("cannot open output: " + file);
        }
#ifdef NT_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        auto start = std::chrono::steady_clock::now();
        auto t = run(m, local_count(n, rank, size), seed, rank, threads);
#ifdef NT_MPI
        allreduce(t);
#endif
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
#ifdef NT_MPI
        double maximum = 0;
        MPI_Reduce(&seconds, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) seconds = maximum;
#endif
        if (rank == 0) {
            out << std::setprecision(16)
                << "x,y,flux,se,ci_low,ci_high,relative,collision,collision_se,"
                   "absorption,absorption_se,scattering,scattering_se\n";
            for (int j = 0; j < m.ny; ++j) for (int i = 0; i < m.nx; ++i) {
                auto k = std::size_t(j) * m.nx + i;
                auto e = t.track.estimate(k, n, 1 / m.area());
                auto c = t.collision.estimate(k, n, 1 / m.area());
                out << (i + .5) * m.lx / m.nx << ',' << (j + .5) * m.ly / m.ny << ','
                    << e.mean << ',' << e.se << ','
                    << e.mean - 1.96 * e.se << ',' << e.mean + 1.96 * e.se << ',' << e.relative << ','
                    << c.mean << ',' << c.se << ','
                    << m.absorb * e.mean << ',' << m.absorb * e.se << ','
                    << m.scatter * e.mean << ',' << m.scatter * e.se << '\n';
            }
            auto f = t.track.estimate(m.bins(), n, 1 / (m.lx * m.ly));
            auto l = t.track.estimate(m.bins() + 1, n);
            auto a = t.track.estimate(m.bins() + 2, n);
            // The configuration is repeated here so that a row from a parameter sweep is
            // self-describing: the results alone cannot say which problem produced them.
            std::cout << std::setprecision(16)
                << "n,ranks,threads,seed,seconds,flux,se,relative,fom,"
                   "leakage,leakage_se,absorption,absorption_se,"
                   "lx,ly,nx,ny,scatter,absorb,source,reflect,split_x,copies,cutoff,survival\n"
                << n << ',' << size << ',' << threads << ',' << seed << ',' << seconds << ','
                << f.mean << ',' << f.se << ',' << f.relative << ','
                << 1 / (f.relative * f.relative * seconds) << ','
                << l.mean << ',' << l.se << ',' << a.mean << ',' << a.se << ','
                << m.lx << ',' << m.ly << ',' << m.nx << ',' << m.ny << ','
                << m.scatter << ',' << m.absorb << ','
                << source_name(m.source) << ',' << reflect_flags(m) << ','
                << m.split_x << ',' << m.copies << ',' << m.cutoff << ',' << m.survival << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; status = 1;
#ifdef NT_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }
#ifdef NT_MPI
    MPI_Finalize();
#endif
    return status;
}
