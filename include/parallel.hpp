#pragma once
#include "transport.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef NT_MPI
#include <mpi.h>
#endif
namespace nt {

// Give one extra history to each of the first n % size ranks.
inline long long local_count(long long n, int rank, int size) {
    return n / size + (rank < n % size);
}
inline Tallies run(const Model &m, long long n, std::uint64_t seed, int rank, int threads) {
#ifndef _OPENMP
    if (threads != 1)
        throw std::invalid_argument("OpenMP not enabled");
#else
    omp_set_dynamic(0);
#endif
    std::vector<Tallies> partial;
    for (int t = 0; t < threads; ++t)
        partial.emplace_back(m.bins());
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
#endif
        Random rng(seed, rank, t);
        History h(m.bins());
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long i = 0; i < n; ++i) {
            simulate(m, rng, h);
            partial[t].add(h);
        }
    }
    Tallies result(m.bins());
    result.merge_all(partial);
    return result;
}
#ifdef NT_MPI
inline void allreduce(Tallies &t) {
    // Pool both moments before computing the global standard error.
    for (auto *a : {&t.track.sum, &t.track.sq, &t.collision.sum, &t.collision.sq})
        MPI_Allreduce(MPI_IN_PLACE, a->data(), int(a->size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
#endif
} // namespace nt
