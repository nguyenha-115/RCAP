// Lá chắn nợ đã bù bias (Định lý 29). Biên dịch: gcc -O3 -march=native -shared -fPIC -o libshield.so shield.c -lm
#include <stdlib.h>
#include <string.h>
// min_q q.H với q cách p không quá sg (TV): dời sg xác suất từ các giá trị lớn nhất sang mn, giá trị nhỏ nhất trên mọi trạng thái
static double tv(int m,const double*p,double*H,double sg,double mn){
  double e=0,left=sg;char u[m];memset(u,0,m);for(int i=0;i<m;i++)e+=p[i]*H[i];
  while(left>1e-15){int j=-1;for(int i=0;i<m;i++)if(!u[i]&&p[i]>0&&(j<0||H[i]>H[j]))j=i;if(j<0||H[j]<=mn)break;double x=p[j]<left?p[j]:left;e-=x*(H[j]-mn);left-=x;u[j]=1;}
  return e;}
// f[k] = min_q q.h cho từng cặp k
void frob(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*h,double*f){
  double mn=1e300,H[S];for(int s=0;s<S;s++)if(h[s]<mn)mn=h[s];
  for(int k=0;k<S*A;k++){int m=ptr[k+1]-ptr[k];for(int e=0;e<m;e++)H[e]=h[idx[ptr[k]+e]];f[k]=tv(m,p+ptr[k],H,sg,mn);}}
// Một bước quy hoạch động trên hệ (mức nợ, trạng thái). Mức z = j*dz, j = 0..K-1, đỉnh B = (K-1)*dz.
// ell, f: xem Định lý 29. act >= 0: đánh giá luật cho trước (mã 2a + dùng theta?); act = NULL: tối ưu, ghi luật vào out.
// W, v: K x S. Trả về v = max_a [c + min_q E W(s', z')].
void sstep(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*c,const double*h,const double*f,const double*ell,int K,double dz,const double*W,double*v,const int*act,int*out){
  double B=(K-1)*dz,mnh=1e300;for(int s=0;s<S;s++)if(h[s]<mnh)mnh=h[s];
  double*G=malloc(8*S),*H=malloc(8*S),*lo=malloc(8*K);
  for(int k=0;k<K;k++){lo[k]=1e300;for(int s=0;s<S;s++)if(W[(size_t)k*S+s]<lo[k])lo[k]=W[(size_t)k*S+s];}
  for(int k=0;k<K;k++)for(int s=0;s<S;s++){size_t i=(size_t)k*S+s;double best=-1e300;int bo=-1;
    for(int a=0;a<A;a++){int r=s*A+a;double z=k*dz+ell[r];if(z>B+1e-9)continue;if(act&&act[i]/2!=a)continue;
      double dn=f[r]-mnh,th=dn>1e-12?(B-z)/dn:1;if(th>1)th=1;if(th<0)th=0;
      for(int t=0;t<2;t++){if(act&&act[i]%2!=t)continue;if(t&&th<=0&&!act)continue;double q=t?th:0,mn=1e300;int m=ptr[r+1]-ptr[r];const int*ix=idx+ptr[r];
        if(t==0){double y=z/dz;if(y<0)y=0;if(y>K-1)y=K-1;int j=(int)y;if(j>K-2)j=K-2;double w=y-j;const double*x=W+(size_t)j*S;for(int e=0;e<m;e++)H[e]=(1-w)*x[ix[e]]+w*x[ix[e]+S];for(int u=0;u<S;u++){double g=(1-w)*x[u]+w*x[u+S];if(g<mn)mn=g;}}
        else{for(int u=0;u<S;u++){double y=(z-q*(h[u]-f[r]))/dz;if(y<0)y=0;if(y>K-1)y=K-1;int j=(int)y;if(j>K-2)j=K-2;double w=y-j;G[u]=(1-w)*W[(size_t)j*S+u]+w*W[(size_t)(j+1)*S+u];if(G[u]<mn)mn=G[u];}for(int e=0;e<m;e++)H[e]=G[ix[e]];}
        double g=c[r]+tv(m,p+ptr[r],H,sg,mn);if(g>best){best=g;bo=2*a+t;}}}
    v[i]=best;if(out)out[i]=bo;}
  free(G);free(H);free(lo);}
// Lặp tối ưu tới khi khoảng phần dư < tol hoặc hết n bước. best: cận dưới tốt nhất của gain và luật đạt nó; up: cận trên tốt nhất trong lớp.
int sopt(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*c,const double*h,const double*f,const double*ell,int K,double dz,double*W,int*pol,int n,double tol,double*res){
  size_t N=(size_t)S*K;double*v=malloc(8*N);int*o=malloc(4*N),t;res[0]=-1e300;res[1]=1e300;
  for(t=0;t<n;t++){int ck=t%10==9;sstep(S,A,ptr,idx,p,sg,c,h,f,ell,K,dz,W,v,0,ck?o:0);
    if(ck){double l=1e300,u=-1e300;for(size_t i=0;i<N;i++){double e=v[i]-W[i];if(e<l)l=e;if(e>u)u=e;}if(l>res[0]){res[0]=l;memcpy(pol,o,4*N);}if(u<res[1])res[1]=u;}
    double b=v[0];for(size_t i=0;i<N;i++)W[i]=v[i]-b;if(ck&&res[1]-res[0]<tol)break;}
  free(v);free(o);return t;}
void sfin(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*c,const double*h,const double*f,const double*ell,int K,double dz,double*W,const int*pol,int T){
  size_t N=(size_t)S*K;double*v=malloc(8*N);for(int t=0;t<T;t++){sstep(S,A,ptr,idx,p,sg,c,h,f,ell,K,dz,W,v,pol,0);memcpy(W,v,8*N);}free(v);}
// Giá trị dài hạn xấu nhất của luật pol trên mô hình (P): res = cận dưới, cận trên từ phần dư
int sval(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*c,const double*h,const double*f,const double*ell,int K,double dz,double*W,const int*pol,int n,double tol,double*res){
  size_t N=(size_t)S*K;double*v=malloc(8*N);int t;res[0]=-1e300;res[1]=1e300;
  for(t=0;t<n;t++){sstep(S,A,ptr,idx,p,sg,c,h,f,ell,K,dz,W,v,pol,0);double l=1e300,u=-1e300;for(size_t i=0;i<N;i++){double e=v[i]-W[i];if(e<l)l=e;if(e>u)u=e;}
    if(l>res[0])res[0]=l;if(u<res[1])res[1]=u;double b=v[0];for(size_t i=0;i<N;i++)W[i]=v[i]-b;if(res[1]-res[0]<tol)break;}
  free(v);return t;}
// T bước quy hoạch động max-min của phần thưởng c, xuất phát từ h (ghi đè)
void block(int S,int A,const int*ptr,const int*idx,const double*p,double sg,const double*c,long T,double*h){
  double f[S*A];for(long t=0;t<T;t++){frob(S,A,ptr,idx,p,sg,h,f);for(int s=0;s<S;s++){double b=-1e300;for(int a=0;a<A;a++){double x=c[s*A+a]+f[s*A+a];if(x>b)b=x;}h[s]=b;}}}
