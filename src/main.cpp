#include "parallel.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
using namespace nt;
int main(int argc,char** argv) {
    int rank=0,size=1;
#ifdef NT_MPI
    // Hybrid run: OpenMP threads exist, but only the main thread ever calls MPI (every call
    // site here is outside a parallel region), which is exactly MPI_THREAD_FUNNELED. Plain
    // MPI_Init would request MPI_THREAD_SINGLE and make the threaded program non-conforming.
    int provided=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    if(provided<MPI_THREAD_FUNNELED) {
        if(rank==0) std::cerr<<"MPI provides thread level "<<provided<<", need MPI_THREAD_FUNNELED ("<<MPI_THREAD_FUNNELED<<")\n";
        MPI_Abort(MPI_COMM_WORLD,1);
    }
#endif
    int status=0;
    try {
        Model m; long long n=100000; std::uint64_t seed=42; int threads=1; std::string file="flux.csv";
        for(int i=1;i<argc;++i) {
            std::string k=argv[i]; if(i+1==argc) throw std::invalid_argument("missing value for "+k);
            std::string v=argv[++i];
            if(k=="--n") n=std::stoll(v); else if(k=="--seed") seed=std::stoull(v);
            else if(k=="--threads") threads=std::stoi(v); else if(k=="--out") file=v;
            else if(k=="--lx") m.lx=std::stod(v); else if(k=="--ly") m.ly=std::stod(v);
            else if(k=="--nx") m.nx=std::stoi(v); else if(k=="--ny") m.ny=std::stoi(v);
            else if(k=="--scatter") m.scatter=std::stod(v); else if(k=="--absorb") m.absorb=std::stod(v);
            else if(k=="--split-x") m.split_x=std::stod(v); else if(k=="--copies") m.copies=std::stoi(v);
            else if(k=="--cutoff") m.cutoff=std::stod(v); else if(k=="--survival") m.survival=std::stod(v);
            else if(k=="--source") {
                if(v=="uniform") m.source=Source::uniform; else if(v=="beam") m.source=Source::beam;
                else if(v=="left") m.source=Source::left_isotropic; else throw std::invalid_argument("unknown source");
            } else if(k=="--reflect") {
                if(v.size()!=4||v.find_first_not_of("01")!=std::string::npos) throw std::invalid_argument("reflect requires four binary flags");
                for(int j=0;j<4;++j) m.bc[j]=v[j]=='1'?Boundary::reflective:Boundary::vacuum;
            } else throw std::invalid_argument("unknown option "+k);
        }
        m.validate(); if(n<2||threads<1||threads>256) throw std::invalid_argument("require n>=2, 1<=threads<=256");
#ifdef NT_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        auto start=std::chrono::steady_clock::now();
        auto t=run(m,local_count(n,rank,size),seed,rank,threads);
#ifdef NT_MPI
        allreduce(t);
#endif
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
#ifdef NT_MPI
        double maximum=0; MPI_Reduce(&seconds,&maximum,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD); if(rank==0) seconds=maximum;
#endif
        if(rank==0) {
            std::ofstream out(file); if(!out) throw std::runtime_error("cannot open output");
            out<<std::setprecision(16)<<"x,y,flux,se,ci_low,ci_high,relative,collision,collision_se,absorption,scattering\n";
            for(int j=0;j<m.ny;++j) for(int i=0;i<m.nx;++i) {
                auto k=std::size_t(j)*m.nx+i; auto e=t.track.estimate(k,n,1/m.area()); auto c=t.collision.estimate(k,n,1/m.area());
                out<<(i+.5)*m.lx/m.nx<<','<<(j+.5)*m.ly/m.ny<<','<<e.mean<<','<<e.se<<','<<e.mean-1.96*e.se<<','<<e.mean+1.96*e.se<<','<<e.relative<<','<<c.mean<<','<<c.se<<','<<m.absorb*e.mean<<','<<m.scatter*e.mean<<'\n';
            }
            auto f=t.track.estimate(m.bins(),n,1/(m.lx*m.ly)); auto l=t.track.estimate(m.bins()+1,n); auto a=t.track.estimate(m.bins()+2,n);
            std::cout<<std::setprecision(16)<<"n,ranks,threads,seed,seconds,flux,se,relative,fom,leakage,leakage_se,absorption,absorption_se\n"
                <<n<<','<<size<<','<<threads<<','<<seed<<','<<seconds<<','<<f.mean<<','<<f.se<<','<<f.relative<<','<<1/(f.relative*f.relative*seconds)<<','<<l.mean<<','<<l.se<<','<<a.mean<<','<<a.se<<'\n';
        }
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';status=1;
#ifdef NT_MPI
        MPI_Abort(MPI_COMM_WORLD,1);
#endif
    }
#ifdef NT_MPI
    MPI_Finalize();
#endif
    return status;
}
