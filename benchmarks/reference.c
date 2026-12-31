#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NX = 32, NY = 1024, MAX_ROWS = 20000 };
static const double dy = 20. / NY;
static double df[MAX_ROWS][10], out[9][MAX_ROWS];
static size_t rows;
static double loading(double a, double t) { return -expm1(-a*t)/a; }
static double density(double x) { return exp(-.5*x*x)/sqrt(2*acos(-1.)); }
static double tail(double x) { return .5*erfc(x/sqrt(2.)); }

typedef struct {
    double u[9], v[9], wx[NX], cash[NX][9], bonds[NY+1][9], mass[NY+1], pdf[NY+1], pv[NY+1][9];
} Table;
static Table tables[9];

static void setup(int k) {
    Table *t = &tables[k-1];
    double sx=.012*sqrt(loading(.16,k)), sy=.009*sqrt(loading(.8,k));
    double proj=-.55*.012*.009*loading(.48,k)/sx;
    for (int j=0; j<10-k; j++) {
        double u=sqrt(sy*sy-proj*proj)*loading(.4,j+1);
        double v=sx*loading(.08,j+1)+proj*loading(.4,j+1);
        t->u[j]=u;
        t->v[j]=v;
        for (int i=0; i<NX; i++) {
            double x=(i+.5)*.5-8;
            t->wx[i]=.5*density(x);
            t->cash[i][j]=(.03+(j==9-k))*exp(-u*x-.5*(u*u+v*v));
        }
        for (int i=0; i<=NY; i++) {
            double y=i*dy-10.;
            t->mass[i]=tail(y);
            t->pdf[i]=density(y);
            t->bonds[i][j]=exp(-v*y);
            t->pv[i][j]=exp(.5*v*v)*tail(y+v);
        }
    }
}

static inline __attribute__((always_inline))
double payoff(double p, const double *a, const double *b, int n) {
    for (int j=0; j<n; j++) p=fma(-a[j],b[j],p);
    return p;
}

static inline __attribute__((always_inline))
int lower(const Table *table, double d, const double *cash, int n) {
    int lo=0;
    for (int step=NY/2; step; step/=2) {
        int m=lo+step;
        if (payoff(d,cash,table->bonds[m],n)<0) lo=m;
    }
    return lo;
}

static inline __attribute__((always_inline)) void price(int k, size_t first, size_t end) {
    const Table *t=&tables[k-1];
    int n=10-k;
    int idx=NY/2;
    for (size_t r=first; r<end; r++) {
        double sum=0, d=df[r][k-1];
        double cash[9];
        for (int j=0; j<n; j++) cash[j]=df[r][k+j]*t->cash[NX/2][j];
        double y=-d, deriv=0;
        for (int j=0; j<n; j++) {
            double w=cash[j]*t->bonds[idx][j];
            y+=w;
            deriv+=w*t->v[j];
        }
        double estimate=idx+y/(deriv*dy);
        idx=estimate<0?0:estimate>=NY?NY-1:(int)estimate;
        double residual=-d, sx=0, sy=0;
        for (int j=0; j<n; j++) {
            double w=cash[j]*t->bonds[idx][j];
            residual+=w;
            sx+=w*t->u[j];
            sy+=w*t->v[j];
        }
        double base=idx+residual/(sy*dy), slope=.5*sx/(sy*dy);
        for (int i=0; i<NX; i++) {
            for (int j=0; j<n; j++) cash[j]=df[r][k+j]*t->cash[i][j];
            double guess=base-slope*(i-NX/2);
            int a=guess<0?0:guess>=NY?NY-1:(int)guess;
            double p=payoff(d,cash,t->bonds[a],n);
            double q=payoff(d,cash,t->bonds[a+1],n);
            if (q<0 && a+1<NY) {
                a++;
                p=q;
                q=payoff(d,cash,t->bonds[a+1],n);
            } else if (p>0 && a>0) {
                a--;
                q=p;
                p=payoff(d,cash,t->bonds[a],n);
            }
            if ((q<0 && a+1<NY) || (p>0 && a>0)) {
                a=lower(t,d,cash,n);
                p=payoff(d,cash,t->bonds[a],n);
                q=payoff(d,cash,t->bonds[a+1],n);
            }
            int b=a+1;
            double z=p>=0?0:q<=0?1:-p/(q-p);
            double l=payoff(d*t->mass[a],cash,t->pv[a],n);
            double h=payoff(d*t->mass[b],cash,t->pv[b],n);
            double pv=l+(h-l)*z*z*(3-2*z)+dy*z*(1-z)*(z*q*t->pdf[b]-(1-z)*p*t->pdf[a]);
            sum+=pv*t->wx[i];
        }
        out[k-1][r]=fmax(0,sum);
    }
}

static void *job(void *arg) {
    size_t width=(rows+8)/9;
    size_t first=*(size_t*)arg*width, end=first+width;
    if (end>rows) end=rows;
    #pragma clang loop unroll(full)
    for (int k=1; k<=9; k++) price(k,first,end);
    return NULL;
}
static long long now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
int main(void) {
    FILE *file=fopen("data/gsw.csv","r");
    char line[1024];
    if (!file || !fgets(line,sizeof line,file)) return 1;
    while (fgets(line,sizeof line,file)) {
        if (strstr(line,",NA")) continue;
        if (rows>=MAX_ROWS) return 1;
        char *p=strchr(line,',');
        for (int i=0; i<10; i++) {
            if (!p || *p!=',') return 1;
            double rate=strtod(p+1,&p);
            df[rows][i]=exp(-rate*(i+1)/100.);
        }
        rows++;
    }
    fclose(file);
    size_t ids[]={0,1,2,3,4,5,6,7,8};
    for (int i=1; i<=9; i++) setup(i);
    for (int run=0; run<10; run++) {
        pthread_t threads[9];
        long long start=now();
        for (int i=0; i<9; i++)
            if (pthread_create(&threads[i],NULL,job,&ids[i])) return 1;
        for (int i=0; i<9; i++) if (pthread_join(threads[i],NULL)) return 1;
        long long ns=now()-start;
        double sum=0;
        for (int i=0; i<9; i++)
            for (size_t j=0; j<rows; j++) sum+=out[i][j];
        if (run) printf("%lld %.17g\n",ns,sum);
    }
    file=fopen("target/clang.bin","wb");
    if (!file) return 1;
    for (int i=0; i<9; i++) if (fwrite(out[i],sizeof(double),rows,file)!=rows) return 1;
    return fclose(file)!=0;
}
