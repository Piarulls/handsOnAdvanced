#include "parallel.hpp"
#include <iostream>
#include <stdexcept>
void check(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
using namespace nt;
int main() {
    Model m; m.lx=4;m.ly=2;m.nx=4;m.ny=2;
    std::vector<double> a(m.bins()); track(m,{0,0.5},{1,0},4,2,a);
    for(int i=0;i<4;++i) check(std::abs(a[i]-2)<1e-12,"horizontal track");
    std::fill(a.begin(),a.end(),0); track(m,{4,2},{-1,0},4,1,a);
    for(int i=4;i<8;++i) check(std::abs(a[i]-1)<1e-12,"negative track");
    Vec p{4,1},d{1,0}; reflect(m,p,d,1); check(d.x==-1&&wall(m,p,d).distance==4,"reflection");
    Moments v(1);v.add(0,1);v.add(0,3);auto e=v.estimate(0,2);check(e.mean==2&&e.se==1,"sample variance");
    Random r(3,1,2),s(3,1,2),q(3,2,1);check(r.uniform()==s.uniform()&&r.uniform()!=q.uniform(),"seeding");
    check(local_count(11,0,3)==4&&local_count(11,2,3)==3,"partition");
    m.scatter=0;m.absorb=0.7;m.source=Source::beam; long long n=80000;
    auto t=run(m,n,42,0,1);auto l=t.track.estimate(m.bins()+1,n);
    check(std::abs(l.mean-std::exp(-m.absorb*m.lx))<5*l.se,"analytic leakage");
    for(int i=0;i<m.nx;++i) {
        double dx=m.lx/m.nx; double expected=(std::exp(-m.absorb*i*dx)-std::exp(-m.absorb*(i+1)*dx))/m.absorb;
        double actual=(t.track.sum[i]+t.track.sum[i+m.nx])/n;
        check(std::abs(actual-expected)<0.012,"analytic bin flux");
    }
    auto repeat=run(m,n,42,0,1);check(t.track.sum==repeat.track.sum&&t.track.sq==repeat.track.sq,"repeatability");
    m.copies=4;m.split_x=2;m.cutoff=0.3;auto vr=run(m,n,42,0,1);auto lv=vr.track.estimate(m.bins()+1,n);
    check(std::abs(l.mean-lv.mean)<5*std::hypot(l.se,lv.se),"unbiased variance reduction");
    m.copies=1;m.cutoff=0;m.source=Source::uniform;m.scatter=1;m.absorb=0;auto sc=run(m,2000,7,0,1);
    check(sc.track.sum[m.bins()+1]==2000&&sc.track.sum[m.bins()+2]==0,"scattering conservation");
    m.absorb=0.5;m.bc.fill(Boundary::reflective);auto re=run(m,n,11,0,1);
    auto f=re.track.estimate(m.bins(),n);check(std::abs(f.mean-2)<5*f.se,"reflective mean path");
    check(re.track.sum[m.bins()+2]==n,"closed absorption");
#ifdef _OPENMP
    auto par=run(m,n,11,0,2);auto g=par.track.estimate(m.bins(),n);
    check(std::abs(f.mean-g.mean)<5*std::hypot(f.se,g.se),"parallel agreement");
#endif
    std::cout<<"All transport checks passed\n";
}
