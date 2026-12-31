#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <time.h>

enum { N = 512, FLOWS = 30 };
typedef struct { double w, u, v; } Flow;
static double loading(double a, double t) { return -expm1(-a*t)/a; }

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}

int main(void) {
    const double sx = .012*sqrt(loading(.16,5));
    const double sy = .009*sqrt(loading(.8,5));
    const double proj = -.55*.012*.009*loading(.48,5)/sx;
    const double residual = sqrt(sy*sy-proj*proj);
    const double discount = exp(-.15);
    Flow f[FLOWS];
    for (int j=0; j<FLOWS; ++j) {
        double t=j+1, u=sx*loading(.08,t)+proj*loading(.4,t);
        double v=residual*loading(.4,t);
        double cash=.03+(j==FLOWS-1);
        f[j]=(Flow){cash*exp(-.03*t)*exp(-.5*(u*u+v*v)),u,v};
    }
    double x[N], w[N], dx=16./N;
    for (int i=0; i<N; ++i) {
        x[i]=(i+.5)*dx-8.;
        w[i]=dx*exp(-.5*x[i]*x[i])/sqrt(2*acos(-1.));
    }
    for (int run=0; run<10; ++run) {
        __asm__ volatile("" : : "r"(f) : "memory");
        double start=seconds(), sum=0;
        double row[N], ys[FLOWS][N];
        for (int k=0; k<FLOWS; ++k)
            for (int j=0; j<N; ++j) ys[k][j]=exp(-f[k].v*x[j]);
        for (int i=0; i<N; ++i) {
            for (int j=0; j<N; ++j) row[j]=0;
            for (int k=0; k<FLOWS; ++k) {
                double a=f[k].w*exp(-f[k].u*x[i]);
                for (int j=0; j<N; ++j) row[j]=fma(a,ys[k][j],row[j]);
            }
            for (int j=0; j<N; ++j)
                sum+=w[i]*w[j]*fmax(1.-row[j],0.);
        }
        sum*=discount;
        __asm__ volatile("" : : "m"(sum) : "memory");
        double ns=(seconds()-start)*1e9;
        if (run) printf("%.0f %.17g\n",ns,sum);
    }
}
