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
// Discounted robust evaluation: V = r_pi + gam*min_p p.V. Iterates on V minus a constant (span contraction), f = gam*worst-case expectation of h.
// returns the value averaged over a uniform initial state
static double deval(int S,int A,const int*ptr,int*idx,double*p,const double*c,const double*pi,double sigma,double gam,double*h,double*f,double tol,int maxit,double*Th){
  double hi=0,lo=0;
  for(int it=0;it<maxit;it++){
    double mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
    hi=-1e300;lo=1e300;
    for(int s=0;s<S;s++){double v=0;
      for(int a=0;a<A;a++){int k=s*A+a,b=ptr[k],n=ptr[k+1]-b;double sm=0,rem=sigma;
        rowsort(n,idx+b,p+b,h);
        for(int i=0;i<n;i++){double q=p[b+i];double t=rem<q?rem:q;rem-=t;sm+=(q-t)*h[idx[b+i]];}
        sm+=(sigma-rem)*mn;f[k]=gam*sm;v+=pi[k]*(c[k]+f[k]);}
      Th[s]=v;double d=v-h[s];if(d>hi)hi=d;if(d<lo)lo=d;}
    if(hi-lo<tol)break;
    double z=Th[0];for(int s=0;s<S;s++)h[s]=Th[s]-z;}
  double m=0;for(int s=0;s<S;s++)m+=h[s];
  return m/S+.5*(hi+lo)/(1-gam);}
// RNPG (Ganguly et al., arXiv 2505.19238, Algorithm 1), written from the paper, with a TV ball and costs c0=1-r, c1=1-u, b=(1-tau)/(1-gam):
// surrogate max{J_c0/lam, J_c1-b+xi}; mirror descent on the active index; returns the best iterate by the surrogate.
double rnpg(int S,int A,const int*ptr,int*idx,double*p,const double*R,const double*U,double sigma,double tau,double gam,double lam,double xi,double alpha,int T,double*th,double*PI){
  int n=S*A;double*hr=calloc(S,8),*hu=calloc(S,8),*fr=malloc(8*n),*fu=malloc(8*n),*Th=malloc(8*S),*pi=malloc(8*n),best=1e300,H=1/(1-gam);
  for(int t=0;t<T;t++){
    for(int s=0;s<S;s++){double m=-1e300,z=0;for(int a=0;a<A;a++)if(th[s*A+a]>m)m=th[s*A+a];
      for(int a=0;a<A;a++){th[s*A+a]-=m;pi[s*A+a]=exp(th[s*A+a]);z+=pi[s*A+a];}for(int a=0;a<A;a++)pi[s*A+a]/=z;}
    double j0=(H-deval(S,A,ptr,idx,p,R,pi,sigma,gam,hr,fr,1e-8,20000,Th))/lam,j1=tau*H-deval(S,A,ptr,idx,p,U,pi,sigma,gam,hu,fu,1e-8,20000,Th)+xi;
    double v=j0>j1?j0:j1;if(v<best){best=v;memcpy(PI,pi,8*n);}
    if(j0>=j1)for(int k=0;k<n;k++)th[k]+=alpha/lam*(R[k]+fr[k]);
    else for(int k=0;k<n;k++)th[k]+=alpha*(U[k]+fu[k]);}
  free(hr);free(hu);free(fr);free(fu);free(Th);free(pi);return best;}
// Kỳ vọng nhỏ nhất của H trong bán kính TV: bỏ sigma khối lượng ở phần H cao nhất, dồn vào mn = min H trên mọi trạng thái. q nhận phần khối lượng còn lại.
static double tvmin(int n,const int*ix,const double*p,const double*H,double sigma,double mn,double*q){
  double sm=0,rem=sigma;memcpy(q,p,8*n);
  while(rem>1e-15){int b=-1;double m=-1e300;for(int i=0;i<n;i++)if(q[i]>0&&H[ix[i]]>m){m=H[ix[i]];b=i;}
    if(b<0)break;double t=q[b]<rem?q[b]:rem;q[b]-=t;rem-=t;if(q[b]<=1e-18)q[b]=0;}
  for(int i=0;i<n;i++)sm+=q[i]*H[ix[i]];
  return sm+(sigma-rem)*mn;}
// Thuật toán 1 của Satheesh và cs. [17] (POCAC): như rnpg nhưng theo trung bình dài hạn, và cập nhật bằng bước Euclid rồi chiếu về đơn hình thay cho softmax.
// Hàm mục tiêu F = max{(1-g_r)/lam, tau-g_u+xi}; trả về F nhỏ nhất gặp được, PI = chính sách ứng với nó.
static void simplex(int A,double*x,double*w){          // chiếu x về đơn hình xác suất
  memcpy(w,x,8*A);for(int i=1;i<A;i++){double t=w[i];int j=i-1;while(j>=0&&w[j]<t){w[j+1]=w[j];j--;}w[j+1]=t;}
  double c=0,th=0;for(int i=0;i<A;i++){c+=w[i];double t=(c-1)/(i+1);if(w[i]>t)th=t;else break;}
  for(int a=0;a<A;a++)x[a]=x[a]>th?x[a]-th:0;}
double pocac(int S,int A,const int*ptr,int*idx,double*p,const double*R,const double*U,double sigma,double tau,double lam,double xi,double eta0,double eta,int T,double*pi,double*PI){
  int n=S*A;double*hr=calloc(S,8),*hu=calloc(S,8),*q=malloc(8*(n>S?n:S)),*w=malloc(8*(A+1)),best=1e300,gr,gu;
  for(int t=0;t<T;t++){
    reval(S,A,ptr,idx,p,R,pi,sigma,hr,q,1e-8,20000,&gr);reval(S,A,ptr,idx,p,U,pi,sigma,hu,q,1e-8,20000,&gu);
    double j0=(1-gr)/lam,j1=tau-gu+xi,v=j0>j1?j0:j1;if(v<best){best=v;memcpy(PI,pi,8*n);}
    const double*c=j0>=j1?R:U,*h=j0>=j1?hr:hu;double st=j0>=j1?eta0:eta,g=j0>=j1?gr:gu,mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
    for(int s=0;s<S;s++){for(int a=0;a<A;a++){int k=s*A+a;pi[k]+=st*(c[k]-g-h[s]+tvmin(ptr[k+1]-ptr[k],idx+ptr[k],p+ptr[k],h,sigma,mn,q));}simplex(A,pi+s*A,w);}}
  free(hr);free(hu);free(q);free(w);return best;}
// ---------------------------------------------------------------------------------------------------------------------------
// RCAP-M: chính sách nhớ một con số, "nợ an toàn" Y (memory.py). Trạng thái mở rộng là (s, mức nợ k), đánh số i = k*S + s.
// act[i]: hành động. nx[i] = j + w: mức nợ kế tiếp là j với xác suất 1-w, j+1 với xác suất w (làm tròn ngẫu nhiên, giữ đúng kỳ vọng).
// lặp giá trị bền vững tối ưu cho phần thưởng c: h, chính sách tham lam act (hòa thì lấy chỉ số nhỏ nhất). Trả về gain tối ưu.
double rvi(int S,int A,const int*ptr,const int*idx,const double*p,const double*c,double sigma,double*h,int*act,double tol,int maxit){
  double*Th=malloc(8*S),*q=malloc(8*S);double hi=0,lo=0;
  for(int it=0;it<maxit;it++){double mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
    hi=-1e300;lo=1e300;
    for(int s=0;s<S;s++){double b=-1e300;for(int a=0;a<A;a++){int k=s*A+a;double v=c[k]+tvmin(ptr[k+1]-ptr[k],idx+ptr[k],p+ptr[k],h,sigma,mn,q);if(v>b+1e-12){b=v;act[s]=a;}}
      Th[s]=b;double d=b-h[s];if(d>hi)hi=d;if(d<lo)lo=d;}
    if(hi-lo<tol)break;
    double z=Th[0];for(int s=0;s<S;s++)h[s]=Th[s]-z;}
  free(Th);free(q);return .5*(hi+lo);}
// H = giá trị h ở bước sau, trung bình theo cách làm tròn; mn, im: giá trị nhỏ nhất và nơi đạt
static double blend(int S,int K,double y,const double*h,double*H,int*j,int*im){
  *j=(int)y;if(*j>K-2)*j=K-2;double w=y-*j,mn=1e300;const double*h0=h+(size_t)*j*S,*h1=h0+S;
  for(int t=0;t<S;t++){double x=(1-w)*h0[t]+w*h1[t];H[t]=x;if(x<mn-1e-13){mn=x;*im=t;}}
  return mn;}
// một bước của đối thủ khi biết h: v = c + min_q q.h. Nếu rows != NULL thì ghi ma trận chuyển W của nước đi này dạng (hàng, cột, giá trị); trả về số phần tử.
long mstep(int S,int A,const int*ptr,const int*idx,const double*p,const double*c,double sigma,int K,const int*act,const double*nx,const double*h,double*v,int*rows,int*cols,double*vals){
  double*H=malloc(8*S),*q=malloc(8*S);long z=0;
  for(int i=0;i<S*K;i++){int k=i%S*A+act[i],m=ptr[k+1]-ptr[k],j,im=0;double mn=blend(S,K,nx[i],h,H,&j,&im),w=nx[i]-j;
    v[i]=c[k]+tvmin(m,idx+ptr[k],p+ptr[k],H,sigma,mn,q);
    if(rows){double r=1;
      for(int e=0;e<=m;e++){int t=e<m?idx[ptr[k]+e]:im;double x=e<m?q[e]:r;r-=x;if(x<=1e-15)continue;
        if(w<1){rows[z]=i;cols[z]=j*S+t;vals[z++]=(1-w)*x;} if(w>0){rows[z]=i;cols[z]=(j+1)*S+t;vals[z++]=w*x;}}}}
  free(H);free(q);return z;}
// chạy thử hệ (s,k) dưới nước đi của đối thủ ứng với h; trả về trạng thái được thăm nhiều nhất ở nửa sau (làm mốc khi giải hệ tuyến tính).
long mvisit(int S,int A,const int*ptr,const int*idx,const double*p,double sigma,int K,const int*act,const double*nx,const double*h,long i,long steps,unsigned long long seed){
  double*H=malloc(8*S),*q=malloc(8*S);int*cnt=calloc((size_t)S*K,4);unsigned long long rs=seed*2654435761ULL+88172645463325252ULL;
  for(long t=0;t<steps;t++){int k=i%S*A+act[i],m=ptr[k+1]-ptr[k],j,im=0;double mn=blend(S,K,nx[i],h,H,&j,&im),w=nx[i]-j;
    tvmin(m,idx+ptr[k],p+ptr[k],H,sigma,mn,q);double x=u01(&rs);int s=im;for(int e=0;e<m;e++){x-=q[e];if(x<0){s=idx[ptr[k]+e];break;}}
    if(u01(&rs)<w)j++;i=(long)j*S+s;if(2*t>steps)cnt[i]++;}
  long b=0;for(long e=0;e<(long)S*K;e++)if(cnt[e]>cnt[b])b=e;
  free(H);free(q);free(cnt);return b;}
// tổng xấu nhất sau đúng T bước (không chuẩn hóa), tính lùi từ h = 0
void mfinite(int S,int A,const int*ptr,const int*idx,const double*p,const double*c,double sigma,int K,const int*act,const double*nx,long T,double*h){
  double*v=malloc(8*(size_t)S*K);
  for(long t=0;t<T;t++){mstep(S,A,ptr,idx,p,c,sigma,K,act,nx,h,v,0,0,0);memcpy(h,v,8*(size_t)S*K);}
  free(v);}
// Bản nhanh của phép lặp mstep cho bài lớn: chỉ nội suy h ở các trạng thái kế tiếp có trong hàng, và chỉ tìm min trên những trạng thái có thể đạt min giữa hai mức nợ liền nhau.
// Lặp `steps` bước từ h (ghi đè). lo[t], hi[t]: phần dư nhỏ nhất, lớn nhất ở bước t. Mọi lo[t] đều là cận dưới của giá trị dài hạn xấu nhất.
void mlow(int S,int A,const int*ptr,const int*idx,const double*p,const double*c,double sigma,int K,const int*act,const double*nx,double*h,long steps,double*lo,double*hi){
  int m0=0;for(int k=0;k<S*A;k++)if(ptr[k+1]-ptr[k]>m0)m0=ptr[k+1]-ptr[k];
  double*v=malloc(8*(size_t)S*K),*H=malloc(8*m0),*q=malloc(8*m0);int*id=malloc(4*m0),*nc=malloc(4*K);int**cd=malloc(sizeof(int*)*K);
  for(int i=0;i<m0;i++)id[i]=i;for(int j=0;j<K;j++)cd[j]=malloc(4*S);
  for(long t=0;t<steps;t++){
    for(int j=0;j<K-1;j++){const double*h0=h+(size_t)j*S,*h1=h0+S;int a=0,b=0;for(int s=1;s<S;s++){if(h0[s]<h0[a])a=s;if(h1[s]<h1[b])b=s;}
      // đường của t (tuyến tính theo w) chỉ có thể thấp hơn cả hai đường a, b ở quanh giao điểm w của chúng: ở w = 0 và w = 1 thì a và b đã nhỏ nhất
      int n=0;cd[j][n++]=a;if(b!=a){cd[j][n++]=b;double da=h1[a]-h0[a],db=h1[b]-h0[b];if(da>db){double w=(h0[b]-h0[a])/(da-db),x=h0[a]+w*da;for(int s=0;s<S;s++)if(s!=a&&s!=b&&(1-w)*h0[s]+w*h1[s]<x+1e-12)cd[j][n++]=s;}}
      nc[j]=n;}
    double L=1e300,G=-1e300;
    for(int k=0;k<K;k++)for(int s=0;s<S;s++){size_t i=(size_t)k*S+s;int r=s*A+act[i],m=ptr[r+1]-ptr[r],j=(int)nx[i];if(j>K-2)j=K-2;double w=nx[i]-j,mn=1e300;const double*h0=h+(size_t)j*S,*h1=h0+S;const int*ix=idx+ptr[r];
      for(int e=0;e<m;e++)H[e]=(1-w)*h0[ix[e]]+w*h1[ix[e]];
      for(int e=0;e<nc[j];e++){int u=cd[j][e];double x=(1-w)*h0[u]+w*h1[u];if(x<mn)mn=x;}
      v[i]=c[r]+tvmin(m,id,p+ptr[r],H,sigma,mn,q);double d=v[i]-h[i];if(d<L)L=d;if(d>G)G=d;}
    lo[t]=L;hi[t]=G;memcpy(h,v,8*(size_t)S*K);if(t%64==63){double z=h[0];for(size_t i=0;i<(size_t)S*K;i++)h[i]-=z;}}
  for(int j=0;j<K;j++)free(cd[j]);free(cd);free(v);free(H);free(q);free(id);free(nc);}

// ---------------------------------------------------------------------------------------------------------------------------
// Chứng chỉ bằng hàm thế (certify.py). Mẫu chia hai nửa: nửa đầu chọn hàm thế h, mức cắt b và hệ số cược lam; nửa sau chỉ để kiểm tra.
// Mức cắt tối ưu: bỏ sigma khối lượng ở phần H cao nhất thì phần còn lại không vượt b.
static double cutof(int n,const double*p,const double*H,double sigma,double mn,double*w){
  double rem=sigma;memcpy(w,p,8*n);
  for(;;){int b=-1;double m=-1e300;for(int i=0;i<n;i++)if(w[i]>0&&H[i]>m){m=H[i];b=i;}
    if(b<0||m<=mn)return mn;
    if(w[b]>=rem)return m;
    rem-=w[b];w[b]=0;}}
// Ước lượng trên nửa đầu của f(H) = max_b { E min(H,b) - sigma (b - mn) } và của độ rộng khoảng tin cậy sẽ gặp ở nửa sau (N mẫu, L = ln(1/xác suất sai)).
static double fhat(int n,const int*ix,const double*p,const double*h,double sigma,double mn,double L,double N,double*H,double*w,double*b,double*bet,double*wid){
  double m=0,v=0;for(int i=0;i<n;i++)H[i]=h[ix[i]];
  *b=cutof(n,p,H,sigma,mn,w);
  for(int i=0;i<n;i++){double x=H[i]<*b?H[i]:*b;m+=p[i]*x;}
  for(int i=0;i<n;i++){double x=(H[i]<*b?H[i]:*b)-m;v+=p[i]*x*x;}
  *wid=L>0?sqrt(2*v*L/N)+(*b-mn)*L/(3*N):0;
  if(bet){double c=m-mn>1e-12?.9/(m-mn):1e12,d=v>1e-18?sqrt(2*L/(N*v)):1e12;*bet=c<d?c:d;}
  return m-sigma*(*b-mn);}
// Lặp giá trị bền vững với khoản trừ (sign = -1) hoặc cộng (sign = +1) bằng độ rộng nói trên, lấy max theo hành động. Khoản này làm toán tử có thể không co,
// nên giữ lại h tốt nhất gặp được: phần dư nhỏ nhất lớn nhất (sign <= 0), hoặc phần dư lớn nhất nhỏ nhất (sign > 0). Trả về phần dư đó.
double bvi(int S,int A,const int*ptr,const int*idx,const double*p,const double*c,double sigma,double L,double N,double sign,double*h,int*act,double tol,int maxit){
  int m0=0;for(int k=0;k<S*A;k++)if(ptr[k+1]-ptr[k]>m0)m0=ptr[k+1]-ptr[k];
  double*Th=malloc(8*S),*H=malloc(8*m0),*w=malloc(8*m0),*bh=malloc(8*S),best=sign>0?1e300:-1e300,b,wid;int*ba=malloc(4*S),*a1=malloc(4*S),old=0;
  for(int it=0;it<maxit;it++){double mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
    double lo=1e300,hi=-1e300;
    for(int s=0;s<S;s++){double t=-1e300;
      for(int a=0;a<A;a++){int k=s*A+a;if(c[k]<-1e8)continue;
        double v=c[k]+fhat(ptr[k+1]-ptr[k],idx+ptr[k],p+ptr[k],h,sigma,mn,L,N,H,w,&b,0,&wid)+sign*wid;if(v>t+1e-12){t=v;a1[s]=a;}}
      Th[s]=t;double d=t-h[s];if(d<lo)lo=d;if(d>hi)hi=d;}
    if(sign>0?hi<best-1e-13:lo>best+1e-13){best=sign>0?hi:lo;memcpy(bh,h,8*S);memcpy(ba,a1,4*S);old=it;}
    if(hi-lo<tol||it-old>400)break;
    double z=Th[0],f=it<200?1:.5;for(int s=0;s<S;s++)h[s]=f*(Th[s]-z)+(1-f)*(h[s]-h[0]);}
  memcpy(h,bh,8*S);memcpy(act,ba,4*S);free(Th);free(H);free(w);free(bh);free(ba);free(a1);return best;}
// n phép thử, phép thứ i ứng với hàng row[i] và hàm H = nội suy của h giữa hai mức nợ quanh nx[i]. Ghi f ước lượng trên nửa đầu, độ rộng, mức cắt, hệ số cược, và min H.
void mhalf(int S,const int*ptr,const int*idx,const double*p,double sigma,int K,const double*h,long n,const int*row,const double*nx,double L,double N,double*f,double*wid,double*cut,double*bet,double*mns){
  double*G=malloc(8*S),*H=malloc(8*S),*w=malloc(8*S);int j,im=0;
  for(long i=0;i<n;i++){int k=row[i];mns[i]=blend(S,K,nx[i],h,G,&j,&im);f[i]=fhat(ptr[k+1]-ptr[k],idx+ptr[k],p+ptr[k],G,sigma,mns[i],L,N,H,w,cut+i,bet+i,wid+i);}
  free(G);free(H);free(w);}
// Cận dưới của trung bình bằng cách đặt cược: X_1..X_N độc lập, X >= mn. Với lam chọn trước, tích của 1 + lam (X_i - m) là siêu martingale khi E X <= m,
// nên với xác suất >= 1 - exp(-L), E X lớn hơn số m có sum_i ln(1 + lam (X_i - m)) = L. cnt là số lần mỗi giá trị x xuất hiện.
// Chỉ xét m <= mn + 1/lam: khi đó 1 + lam (X - m) >= 0 với MỌI giá trị X có thể nhận, kể cả giá trị chưa gặp trong mẫu. Thiếu điều kiện này thì cận có thể sai.
static double betting(int n,const double*x,const double*cnt,double lam,double L,double mn){
  double lo=mn,hi=0,N=0;for(int i=0;i<n;i++){hi+=cnt[i]*x[i];N+=cnt[i];}hi/=N;if(mn+1/lam<hi)hi=mn+1/lam;if(hi<=mn)return mn;
  double z=0;for(int i=0;i<n;i++)z+=cnt[i]*log1p(lam*(x[i]-mn));if(z<L)return mn;
  for(int t=0;t<50&&hi-lo>1e-12*(1+fabs(hi));t++){double m=.5*(lo+hi);z=0;int bad=0;
    for(int i=0;i<n;i++){double y=lam*(x[i]-m);if(y<=-1){bad=1;break;}z+=cnt[i]*log1p(y);}
    if(!bad&&z>=L)lo=m;else hi=m;}
  return lo;}
// Kiểm tra trên nửa sau (N mẫu mỗi hàng): out[i] = cận dưới của f(H_i) trên mô hình thật, đúng với xác suất >= 1 - exp(-L) cho từng phép.
void mtest(int S,const int*ptr,const int*idx,const double*p,double sigma,int K,const double*h,long n,const int*row,const double*nx,double L,double N,const double*cut,const double*bet,double*out){
  double*G=malloc(8*S),*x=malloc(8*S),*c=malloc(8*S);int j,im=0;
  for(long i=0;i<n;i++){int k=row[i],m=ptr[k+1]-ptr[k];double mn=blend(S,K,nx[i],h,G,&j,&im);
    for(int e=0;e<m;e++){double v=G[idx[ptr[k]+e]];x[e]=v<cut[i]?v:cut[i];c[e]=p[ptr[k]+e]*N;}
    out[i]=betting(m,x,c,bet[i],L,mn)-sigma*(cut[i]-mn);}
  free(G);free(x);free(c);}
// Cận trên của f(h) ở mọi hàng: f = max theo b của một hàm lõm, gãy khúc tại các giá trị của h, nên chỉ cần cận trên của E min(h,b) tại từng giá trị đó.
// p1: nửa đầu (chọn hệ số cược), p2: nửa sau. Mức cắt đạt max trên mô hình thật là cố định nên mỗi mức chỉ cần đúng với xác suất 1 - exp(-L). out[k] cho hàng k.
void mupper(int S,int n,const int*p1t,const int*i1,const double*p1,const int*p2t,const int*i2,const double*p2,double sigma,const double*h,double L,double N,double*out){
  double*B=malloc(8*S),*x=malloc(8*S),*c=malloc(8*S);int nb=0;double mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
  for(int s=0;s<S;s++){int d=0;for(int e=0;e<nb;e++)if(fabs(B[e]-h[s])<1e-14){d=1;break;}if(!d)B[nb++]=h[s];}
  for(int k=0;k<n;k++){double best=-1e300;
    for(int e=0;e<nb;e++){double b=B[e],m=0,v=0;                       // Y = b - min(h,b) >= 0; cận dưới của E Y cho cận trên của E min(h,b)
      for(int i=p1t[k];i<p1t[k+1];i++){double y=h[i1[i]]<b?b-h[i1[i]]:0;m+=p1[i]*y;v+=p1[i]*y*y;}
      v-=m*m;double q=m>1e-12?.9/m:1e12,d=v>1e-18?sqrt(2*L/(N*v)):1e12,lam=q<d?q:d;if(lam>1e9)lam=b>mn?.9/(b-mn):1;
      int t=0;for(int i=p2t[k];i<p2t[k+1];i++){double y=h[i2[i]]<b?b-h[i2[i]]:0;x[t]=y;c[t++]=p2[i]*N;}
      double z=b-betting(t,x,c,lam,L,0.)-sigma*(b-mn);if(z>best)best=z;}
    out[k]=best;}
  free(B);free(x);free(c);}
// Như bvi nhưng cho một chính sách ngẫu nhiên pi cố định. Các hành động khác nhau dùng mẫu độc lập nên phương sai của trung bình có trọng số là tổng pi^2 v.
double beval(int S,int A,const int*ptr,const int*idx,const double*p,const double*c,const double*pi,double sigma,double L,double N,double*h,double tol,int maxit){
  int m0=0;for(int k=0;k<S*A;k++)if(ptr[k+1]-ptr[k]>m0)m0=ptr[k+1]-ptr[k];
  double*Th=malloc(8*S),*H=malloc(8*m0),*w=malloc(8*m0),*bh=malloc(8*S),best=-1e300,b,wid;int old=0;
  for(int it=0;it<maxit;it++){double mn=h[0];for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
    double lo=1e300,hi=-1e300;
    for(int s=0;s<S;s++){double t=0,v=0,D=0;
      for(int a=0;a<A;a++){int k=s*A+a;double q=pi[k];if(q<=0)continue;double f=fhat(ptr[k+1]-ptr[k],idx+ptr[k],p+ptr[k],h,sigma,mn,0,N,H,w,&b,0,&wid),m=f+sigma*(b-mn),z=0;
        for(int i=0;i<ptr[k+1]-ptr[k];i++){double x=(H[i]<b?H[i]:b)-m;z+=p[ptr[k]+i]*x*x;}
        t+=q*(c[k]+f);v+=q*q*z;if(q*(b-mn)>D)D=q*(b-mn);}
      Th[s]=t-sqrt(2*L*v/N)-D*L/(2*N);double d=Th[s]-h[s];if(d<lo)lo=d;if(d>hi)hi=d;}
    if(lo>best+1e-13){best=lo;memcpy(bh,h,8*S);old=it;}
    if(hi-lo<tol||it-old>400)break;
    double z=Th[0],f=it<200?1:.5;for(int s=0;s<S;s++)h[s]=f*(Th[s]-z)+(1-f)*(h[s]-h[0]);}
  memcpy(h,bh,8*S);free(Th);free(H);free(w);free(bh);return best;}
// Cận dưới trên nửa sau của tổng_a pi_a f(h; P_sa) ở từng trạng thái, đúng với xác suất >= 1 - exp(-L) mỗi trạng thái (siêu martingale Bernstein thực nghiệm:
// exp{lam (W - EW) - psi(lam) (W - w0)^2} có kỳ vọng <= 1 với W trong [0,1], w0 chọn trước, psi(lam) = -ln(1-lam) - lam). p1: nửa đầu chọn mức cắt, w0, lam.
void etest(int S,int A,const int*p1t,const int*i1,const double*p1,const int*p2t,const int*i2,const double*p2,const double*pi,double sigma,const double*h,double L,double N,double*out){
  double*H=malloc(8*S),*w=malloc(8*S),*b=malloc(8*A),*m1=malloc(8*A);double mn=h[0],wid;for(int s=1;s<S;s++)if(h[s]<mn)mn=h[s];
  for(int s=0;s<S;s++){double D=0,v=0,pen=0,mean=0,sq=0;
    for(int a=0;a<A;a++){int k=s*A+a;if(pi[k]<=0)continue;double f=fhat(p1t[k+1]-p1t[k],i1+p1t[k],p1+p1t[k],h,sigma,mn,0,N,H,w,b+a,0,&wid);m1[a]=f+sigma*(b[a]-mn);
      double z=0;for(int i=0;i<p1t[k+1]-p1t[k];i++){double x=(H[i]<b[a]?H[i]:b[a])-m1[a];z+=p1[p1t[k]+i]*x*x;}
      v+=pi[k]*pi[k]*z;pen+=pi[k]*sigma*(b[a]-mn);if(pi[k]*(b[a]-mn)>D)D=pi[k]*(b[a]-mn);}
    if(D<=1e-14){out[s]=mn;continue;}
    v/=D*D;double lam=v>1e-12?sqrt(2*L/(N*v)):.95;if(lam>.95)lam=.95;double psi=-log1p(-lam)-lam;
    for(int a=0;a<A;a++){int k=s*A+a;if(pi[k]<=0)continue;
      for(int i=p2t[k];i<p2t[k+1];i++){double x=h[i2[i]]<b[a]?h[i2[i]]:b[a];mean+=p2[i]*pi[k]*(x-mn);double y=pi[k]*(x-m1[a])/D;sq+=p2[i]*y*y;}}
    out[s]=mn+mean-D*(psi*sq/lam+L/(lam*N))-pen;}
  free(H);free(w);free(b);free(m1);}
#include "cont.c"
