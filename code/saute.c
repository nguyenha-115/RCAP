// Sauté RL [38] dạng quy hoạch động: mỗi lượt T bước có ngân sách chi phí d = T(1-tau1), chi phí mỗi bước 1-u.
// Mức ngân sách còn lại k*dz, k = 0..K-1; k = K là "đã cạn". Biên dịch: gcc -O3 -march=native -shared -fPIC -o libsaute.so saute.c -lm
#include <stdlib.h>
#include <string.h>
static double tv(int m,const double*p,const double*H,double sg,double mn){
  double e=0,left=sg;char u[m];memset(u,0,m);for(int i=0;i<m;i++)e+=p[i]*H[i];
  while(left>1e-15){int j=-1;for(int i=0;i<m;i++)if(!u[i]&&p[i]>0&&(j<0||H[i]>H[j]))j=i;if(j<0||H[j]<=mn)break;double x=p[j]<left?p[j]:left;e-=x*(H[j]-mn);left-=x;u[j]=1;}
  return e;}
// Các bước t = t1-1..t0 (tính lùi) từ W (K+1 x S, ghi đè). plan = 1: chọn hành động tối đa, ghi pol[t]; plan = 0: chơi pol[t]. pen: phạt mỗi bước khi đã cạn; safe[s]: hành động khi đã cạn.
void saute(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*c,const double*u,int K,double dz,double pen,const int*safe,int t0,int t1,double*W,signed char*pol,int plan){
  size_t N=(size_t)S*(K+1);double*v=malloc(8*N),*lo=malloc(8*(K+1)),H[S];
  for(int t=t1-1;t>=t0;t--){
    for(int k=0;k<=K;k++)for(int s=0;s<S;s++){double best=-1e300;int bo=0;int a0=0,a1=A;if(k==K){a0=safe[s];a1=a0+1;}else if(!plan){a0=pol[(size_t)t*K*S+(size_t)k*S+s];a1=a0+1;}
      for(int a=a0;a<a1;a++){int r=s*A+a,m=ptr[r+1]-ptr[r];const int*ix=idx+ptr[r];int j=K;double w=0,R=c[r];
        if(k<K){double y=k-(1-u[r])/dz;if(y>=-1e-9){if(y<0)y=0;j=(int)y;if(j>K-2)j=K-2;w=y-j;}}
        else if(plan)R=-pen;
        const double*x0=W+(size_t)j*S,*x1=j<K?x0+S:x0;double mn=1e300;for(int q=0;q<S;q++){double g=(1-w)*x0[q]+w*x1[q];if(g<mn)mn=g;}
        for(int e=0;e<m;e++)H[e]=(1-w)*x0[ix[e]]+w*x1[ix[e]];
        double g=R+tv(m,p+ptr[r],H,sg,mn);if(g>best+1e-12){best=g;bo=a;}}
      v[(size_t)k*S+s]=best;if(plan&&k<K)pol[(size_t)t*K*S+(size_t)k*S+s]=bo;}
    memcpy(W,v,8*N);}
  free(v);free(lo);}
