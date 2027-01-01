// Bài toán có không gian trạng thái liên tục [0,1]^d (e23_continuous.py). rc.c gộp tệp này ở cuối.
// p = 0: hồ chứa (d = 1, 4 mức xả). p = 1: hai máy có độ mòn liên tục (d = 2; 0 chạy cả hai, 1 và 2 là bảo dưỡng một máy).
// Bước chuyển là s' = F(s,a,xi) với xi hữu hạn giá trị; F co hoặc giữ khoảng cách theo chuẩn max (hằng số Lipschitz 1).
#define CM 9
static const double xi0[5]={0,.04,.08,.16,.32},px0[5]={.2,.3,.25,.15,.1},xi1[3]={.02,.08,.2},px1[3]={.5,.35,.15};
static double c01(double x){return x<0?0:x>1?1:x;}
static int cnext(int p,const double*s,int a,double*X,double*w){
  if(p==0){double y=s[0]-.08*a;if(y<0)y=0;for(int i=0;i<5;i++){X[i]=c01(y+xi0[i]);w[i]=px0[i];}return 5;}
  int m=0;double z[2][3],q[2][3];int n[2];
  for(int i=0;i<2;i++){if(a==i+1){n[i]=2;z[i][0]=.1*s[i];q[i][0]=.9;z[i][1]=s[i];q[i][1]=.1;}else{n[i]=3;for(int j=0;j<3;j++){z[i][j]=c01(s[i]+xi1[j]);q[i][j]=px1[j];}}}
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++){X[2*m]=z[0][i];X[2*m+1]=z[1][j];w[m++]=q[0][i]*q[1][j];}
  return m;}
static double crew(int p,const double*s,int a,double*u){
  if(p==0){double q=.08*a;*u=c01(1-c01((s[0]-.6)/.3)-c01((.25-s[0])/.25));return (q<s[0]?q:s[0])/.24*(.4+.6*s[0]);}
  double r=0;*u=0;for(int i=0;i<2;i++){if(a!=i+1)r+=.5*c01((1-s[i])/.3);*u+=.5*c01((.8-s[i])/.4);}return r;}
static const double LR[2]={2.9,3.34},LU[2]={4,2.5};            // hằng số Lipschitz của r, u theo chuẩn max
void ctab(int p,int d,int A,int n,const double*Z,double*X,double*w,int*m,double*R,double*U){
  for(int i=0;i<n;i++)for(int a=0;a<A;a++){int k=i*A+a;m[k]=cnext(p,Z+i*d,a,X+(size_t)k*CM*d,w+(size_t)k*CM);R[k]=crew(p,Z+i*d,a,U+k);}}
// nội suy đa tuyến tính trên lưới K nút mỗi chiều; ô = chỉ số ô lưới chứa điểm
static double interp(int d,int K,const double*h,const double*x,int*cell){
  double f=x[0]*(K-1);int i=(int)f;if(i>K-2)i=K-2;f-=i;if(d==1){*cell=i;return h[i]*(1-f)+h[i+1]*f;}
  double g=x[1]*(K-1);int j=(int)g;if(j>K-2)j=K-2;g-=j;*cell=i*(K-1)+j;const double*b=h+i*K+j;
  return (1-f)*((1-g)*b[0]+g*b[1])+f*((1-g)*b[K]+g*b[K+1]);}
// độ dốc (theo chuẩn max của x) lớn nhất trong ô và các ô kề
static void slopes(int d,int K,const double*h,double*L){
  int c=K-1;
  if(d==1){double*t=malloc(8*c);for(int i=0;i<c;i++)t[i]=fabs(h[i+1]-h[i])*c;for(int i=0;i<c;i++){L[i]=t[i];if(i&&t[i-1]>L[i])L[i]=t[i-1];if(i<c-1&&t[i+1]>L[i])L[i]=t[i+1];}free(t);return;}
  double*t=malloc(8*c*c);
  for(int i=0;i<c;i++)for(int j=0;j<c;j++){const double*b=h+i*K+j;double x=fabs(b[K]-b[0]),y=fabs(b[K+1]-b[1]),z=fabs(b[1]-b[0]),v=fabs(b[K+1]-b[K]);t[i*c+j]=((x>y?x:y)+(z>v?z:v))*c;}
  for(int i=0;i<c;i++)for(int j=0;j<c;j++){double m=0;for(int e=-1;e<2;e++)for(int f=-1;f<2;f++){int a=i+e,b=j+f;if(a>=0&&a<c&&b>=0&&b<c&&t[a*c+b]>m)m=t[a*c+b];}L[i*c+j]=m;}
  free(t);}
// chính sách: ở mỗi ô vuông cạnh 1/np, chơi hành động tham lam tại tâm ô theo c(z,a)+F(z,a), F nội suy từ các nút
void cpolicy(int p,int d,int A,int K,const double*F,double x,int np,int*act){
  int n=d==1?np:np*np,cl;
  for(int i=0;i<n;i++){double z[2]={((d==1?i:i/np)+.5)/np,(i%np+.5)/np},b=-1e300;
    for(int a=0;a<A;a++){double u,r=crew(p,z,a,&u),v=(1-x)*r+x*u+interp(d,K,F+(size_t)a*(d==1?K:K*K),z,&cl);if(v>b+1e-12){b=v;act[i]=a;}}}}
// Cận đúng cho MỌI trạng thái của phần dư c_x(s,a)+f(h;P_sa)-h(s), tính ở tâm các ô cạnh 1/nv rồi trừ (cộng) sai lệch Lipschitz trong ô.
// act != NULL: cận dưới của min_s với a = act[ô chính sách]. act == NULL: cận trên của max_{s,a}. nv phải là bội của np.
double ccheck(int p,int d,int A,int K,const double*h,double x,double sigma,int np,const int*act,int nv){
  int n=d==1?nv:nv*nv,nk=d==1?K:K*K,nc=d==1?K-1:(K-1)*(K-1),cl,id[CM];double*L=malloc(8*nc),mn=h[0],mx=h[0],del=.5/nv,best=act?1e300:-1e300,X[2*CM],w[CM],H[CM],q[CM];
  slopes(d,K,h,L);for(int i=1;i<nk;i++){if(h[i]<mn)mn=h[i];if(h[i]>mx)mx=h[i];}for(int i=0;i<CM;i++)id[i]=i;
  double sg=act?-1:1,ec=((1-x)*LR[p]+x*LU[p])*del;
  for(int i=0;i<n;i++){int i0=d==1?i:i/nv,i1=i%nv;double z[2]={(i0+.5)/nv,(i1+.5)/nv},hs=interp(d,K,h,z,&cl);hs-=sg*L[cl]*del;
    int a0=0,a1=A;if(act){a0=act[d==1?i0/(nv/np):i0/(nv/np)*np+i1/(nv/np)];a1=a0+1;}
    for(int a=a0;a<a1;a++){double u,r=crew(p,z,a,&u);int m=cnext(p,z,a,X,w);
      for(int e=0;e<m;e++){double v=interp(d,K,h,X+e*d,&cl);v+=sg*L[cl]*del;H[e]=v<mn?mn:v>mx?mx:v;}
      double v=(1-x)*r+x*u+sg*ec+tvmin(m,id,w,H,sigma,mn,q)-hs;if(act?v<best:v>best)best=v;}}
  free(L);return best;}
// mô phỏng: trung bình của r và u qua T bước khi đối thủ cứ mỗi bước dồn sigma khối lượng theo hàm thế hq (mức nợ gần nhất); xem e23_continuous.py
