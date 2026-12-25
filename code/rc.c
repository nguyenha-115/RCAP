// Robust (s,a)-rectangular TV evaluation + planner. CSR rows k = s*A + a.
#include <stdlib.h>
#include <math.h>
#include <string.h>
static void rowsort(int n,int*ix,double*p,const double*h){ // insertion sort, descending h (warm)
  for(int i=1;i<n;i++){int a=ix[i];double q=p[i],v=h[a];int j=i-1;
    while(j>=0&&h[ix[j]]<v){ix[j+1]=ix[j];p[j+1]=p[j];j--;} ix[j+1]=a;p[j+1]=q;}}
// robust relative value iteration; f (S*A) returned at final h. returns iterations
int reval(int S,int A,const int*ptr,int*idx,double*p,const double*c,const double*pi,double sigma,
          double*h,double*f,double tol,int maxit,double*g){
  double*Th=malloc(sizeof(double)*S);int it;double hi=0,lo=0;
  for(it=0;it<maxit;it++){
    double mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
    hi=-1e300;lo=1e300;
    for(int s=0;s<S;s++){double v=0;
      for(int a=0;a<A;a++){int k=s*A+a,b=ptr[k],n=ptr[k+1]-b;double sm=0,rem=sigma;
        if(sigma>0){rowsort(n,idx+b,p+b,h);
          for(int i=0;i<n;i++){double q=p[b+i];double t=rem<q?rem:q;rem-=t;sm+=(q-t)*h[idx[b+i]];}
          sm+=(sigma-rem)*mn;}
        else for(int i=0;i<n;i++)sm+=p[b+i]*h[idx[b+i]];
        f[k]=sm;v+=pi[k]*(c[k]+sm);}
      Th[s]=v;double d=v-h[s];if(d>hi)hi=d;if(d<lo)lo=d;}
    if(hi-lo<tol)break;
    double z=Th[0];for(int s=0;s<S;s++)h[s]=Th[s]-z;}
  *g=0.5*(hi+lo);free(Th);return it+1;}
static double u01(unsigned long long*s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return (*s>>11)*(1.0/9007199254740992.0);}
static double nrm(unsigned long long*s){return sqrt(-2*log(u01(s)+1e-300))*cos(6.283185307179586*u01(s));}
// RAL-NPG: returns all iterates (gr,gu,pi) in pool. pool sizes starts*T
void plan(int S,int A,const int*ptr,int*idx,double*p,const double*R,const double*U,double sigma,double tau,
          int T,int starts,double eta,double rho,double beta,unsigned long long seed,int constrained,
          double*GR,double*GU,double*PI,double*Hmax){
  int n=S*A;double*th=malloc(8*n),*hr=malloc(8*S),*hu=malloc(8*S),*fr=malloc(8*n),*fu=malloc(8*n);
  unsigned long long rs=seed*2654435761ULL+88172645463325252ULL;*Hmax=0;
  for(int k=0;k<starts;k++){
    for(int i=0;i<n;i++)th[i]=k?2*nrm(&rs):0;
    memset(hr,0,8*S);memset(hu,0,8*S);double mu=0;
    for(int t=0;t<T;t++){double*pi=PI+(size_t)(k*T+t)*n;
      for(int s=0;s<S;s++){double m=-1e300,z=0;for(int a=0;a<A;a++)if(th[s*A+a]>m)m=th[s*A+a];
        for(int a=0;a<A;a++){pi[s*A+a]=exp(th[s*A+a]-m);z+=pi[s*A+a];}for(int a=0;a<A;a++)pi[s*A+a]/=z;}
      double gr,gu;reval(S,A,ptr,idx,p,R,pi,sigma,hr,fr,1e-8,20000,&gr);reval(S,A,ptr,idx,p,U,pi,sigma,hu,fu,1e-8,20000,&gu);
      GR[k*T+t]=gr;GU[k*T+t]=gu;
      double a1=1e300,b1=-1e300,a2=1e300,b2=-1e300;for(int s=0;s<S;s++){if(hr[s]<a1)a1=hr[s];if(hr[s]>b1)b1=hr[s];if(hu[s]<a2)a2=hu[s];if(hu[s]>b2)b2=hu[s];}
      if(b1-a1>*Hmax)*Hmax=b1-a1;if(b2-a2>*Hmax)*Hmax=b2-a2;
      double cc=0;if(constrained){cc=mu+rho*(tau-gu);if(cc<0)cc=0;}
      for(int s=0;s<S;s++){double mr=0,mq=0;for(int a=0;a<A;a++){int j=s*A+a;mr+=pi[j]*(R[j]+fr[j]);mq+=pi[j]*(U[j]+fu[j]);}
        for(int a=0;a<A;a++){int j=s*A+a;th[j]+=eta*((R[j]+fr[j]-mr)+cc*(U[j]+fu[j]-mq))/(1+cc);}}
      if(constrained){mu+=beta*(tau-gu);if(mu<0)mu=0;}}}
  free(th);free(hr);free(hu);free(fr);free(fu);}
void batch(int S,int A,const int*ptr,int*idx,double*p,const double*R,const double*U,double sigma,int M,const double*PI,double tol,double*GR,double*GU){
  double*h=calloc(S,8),*h2=calloc(S,8),*f=malloc(8*S*A);
  for(int i=0;i<M;i++){reval(S,A,ptr,idx,p,R,PI+(size_t)i*S*A,sigma,h,f,tol,100000,GR+i);reval(S,A,ptr,idx,p,U,PI+(size_t)i*S*A,sigma,h2,f,tol,100000,GU+i);}
  free(h);free(h2);free(f);}
