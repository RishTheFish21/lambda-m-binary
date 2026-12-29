/* Block annealing on the true softmax loss (macOS, uses Accelerate).
 * cc -O3 -ffast-math -mcpu=native -DACCELERATE_NEW_LAPACK train.c -framework Accelerate -o train
 * ./train 22 2 BYTES SECONDS SEED THREADS train.features TRAIN_ROWS 4e-3 [test.features]
 * Labels are read from mnist/train.lab and mnist/test.lab (idx1 files without their 8-byte header).
 * With fewer than 60000 TRAIN_ROWS and no test file, the remaining rows are the evaluation set. */
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
typedef float F;
static uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ull;x=(x^x>>30)*0xbf58476d1ce4e5b9ull;x=(x^x>>27)*0x94d049bb133111ebull;return x^x>>31;}
static void*rd(const char*f,size_t*n){FILE*h=fopen(f,"rb");if(!h){perror(f);exit(1);}fseek(h,0,2);*n=ftell(h);rewind(h);void*p=malloc(*n);fread(p,1,*n,h);fclose(h);return p;}
static int M,BF,K,NB,DB,NTR,NH;static F*X,*XH,*C;static unsigned char*Y,*YH;static double secs,T0;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{int id,q[256];double s,loss,acc;long st;}J;
static void W_(F*W,const int*q,double s){for(int j=0;j<NB;j++)for(int d=0;d<DB;d++)W[j*DB+d]=s*C[((size_t)j*K+q[j])*DB+d];}
static inline F fx(F x){x=x<-80?-80:x;F t=x*1.44269504f,f=__builtin_floorf(t);F r=(t-f)*.69314718f;F p=1+r*(1+r*(.5f+r*(.16666667f+r*(.04166667f+r*(.00833333f+r*.00138889f)))));union{int i;F f;}u;u.i=((int)f+127)<<23;return p*u.f;}
static double soft(F*restrict z,F*restrict p,const unsigned char*y,int n,double*acc){double L=0;int ok=0;enum{B=512};F sm[B],mx[B],t[B*10];
 for(int o=0;o<n;o+=B){int c=n-o<B?n-o:B;F*Z=z+10*o;
  for(int i=0;i<c;i++){F m=Z[10*i];for(int k=1;k<10;k++)m=Z[10*i+k]>m?Z[10*i+k]:m;mx[i]=m;for(int k=0;k<10;k++)t[10*i+k]=Z[10*i+k]-m;}
  for(int i=0;i<c*10;i++)t[i]=fx(t[i]);
  for(int i=0;i<c;i++){F s=0;for(int k=0;k<10;k++)s+=t[10*i+k];sm[i]=s;}
  if(p)for(int i=0;i<c;i++){F r=1/sm[i];for(int k=0;k<10;k++)p[10*(o+i)+k]=t[10*i+k]*r;}
  F lg[B];vvlogf(lg,sm,&c);for(int i=0;i<c;i++){F g=mx[i]-Z[10*i+y[o+i]];ok+=g==0;L+=lg[i]+g;}}
 if(acc)*acc=(double)ok/n;return L/n;}
static void full(const F*x,const unsigned char*y,int n,const int*q,double s,double*l,double*a){F W[NB*DB];W_(W,q,s);F*z=malloc(4l*n*10);cblas_sgemm(101,111,111,n,10,M,1,x,M,W,10,0,z,10);*l=soft(z,0,y,n,a);free(z);}
static void*run(void*v){J*J_=v;uint64_t rs=mix(J_->id);
#define U() ((mix(rs++)>>11)*0x1p-53)
 int n=8000,np=BF*(BF+1)/2,TOP=8;F*z=malloc(4l*n*10),*z2=malloc(4l*n*10),*p=malloc(4l*n*10),*xx=malloc(4l*n*np),*pp=malloc(4l*n*55),*hh=malloc(4l*np*55),*xb=malloc(4l*n*BF),*e=malloc(4l*K),*t=malloc(4l*K*DB);
 F g[DB],H[DB*DB],W[NB*DB],d[DB],lin[DB];int q[256];double s=J_->s;for(int j=0;j<NB;j++)q[j]=U()*K;
 double st0=now(),bl=1e9;long st=0;const F*x=0;const unsigned char*y=0;int per[256];
 for(;;st++){double fr=(now()-st0)/secs;if(fr>=1)break;double T=T0*pow(.004,fr);
  if(st%NB==0){for(int j=0;j<NB;j++)per[j]=j;for(int j=NB-1;j;j--){int k=U()*(j+1),a=per[j];per[j]=per[k];per[k]=a;}
   int o=U()*(NTR-n+1);x=X+(size_t)o*M;y=Y+o;double b=1e9,bs=s;
   for(int k=-1;k<2;k++){double c=s*pow(1.04,k);W_(W,q,c);cblas_sgemm(101,111,111,n,10,M,1,x,M,W,10,0,z2,10);double l=soft(z2,0,y,n,0);if(l<b)b=l,bs=c;}
   s=bs;W_(W,q,s);cblas_sgemm(101,111,111,n,10,M,1,x,M,W,10,0,z,10);
   if(fr>.75){double l,a;full(X,Y,NTR,q,s,&l,&a);if(l<J_->loss){J_->loss=l;J_->acc=a;J_->s=s;memcpy(J_->q,q,sizeof q);}}}
  int j=per[st%NB];double l0=soft(z,p,y,n,0);
  for(int i=0;i<n;i++){const F*a=x+(size_t)i*M+j*BF;F*P=p+10*i;int c=0;for(int f=0;f<BF;f++){xb[i*BF+f]=a[f];for(int h=0;h<=f;h++)xx[i*np+c++]=a[f]*a[h];}
   c=0;F*Q=pp+55*i;for(int k=0;k<10;k++)for(int l=0;l<=k;l++)Q[c++]=k==l?P[k]*(1-P[k]):-P[k]*P[l];P[y[i]]-=1;}
  cblas_sgemm(101,112,111,BF,10,n,1.f/n,xb,BF,p,10,0,g,10);cblas_sgemm(101,112,111,np,55,n,1.f/n,xx,np,pp,55,0,hh,55);
  {int c=0;for(int f=0;f<BF;f++)for(int h=0;h<=f;h++,c++){int r=0;for(int k=0;k<10;k++)for(int l=0;l<=k;l++,r++){F a=hh[c*55+r];
     H[(f*10+k)*DB+h*10+l]=H[(f*10+l)*DB+h*10+k]=H[(h*10+k)*DB+f*10+l]=H[(h*10+l)*DB+f*10+k]=a;}}}
  const F*Cj=C+(size_t)j*K*DB,*c0=Cj+(size_t)q[j]*DB;
  for(int a=0;a<DB;a++){F r=g[a]*s;for(int b=0;b<DB;b++)r-=H[a*DB+b]*s*s*c0[b];lin[a]=r;}
  cblas_sgemm(101,111,111,K,DB,DB,.5*s*s,Cj,DB,H,DB,0,t,DB);
  F base=0;for(int b=0;b<K;b++){F r=0;const F*cb=Cj+(size_t)b*DB,*tb=t+(size_t)b*DB;for(int a=0;a<DB;a++)r+=(tb[a]+lin[a])*cb[a];e[b]=r;}base=e[q[j]];(void)base;
  // Gumbel-perturbed shortlist from the local model, then exact loss for each
  int top[16];double sc[16];int m=0;for(int b=0;b<K;b++){double r=e[b];if(m<TOP||r<sc[m-1]){int k=m<TOP?m++:m-1;while(k&&sc[k-1]>r){sc[k]=sc[k-1];top[k]=top[k-1];k--;}sc[k]=r;top[k]=b;}}
  int cur=0;for(int k=0;k<m;k++)cur|=top[k]==q[j];if(!cur)top[m-1]=q[j];
  double ex[16],mn=1e9;for(int k=0;k<m;k++){if(top[k]==q[j]){ex[k]=l0;}else{const F*cb=Cj+(size_t)top[k]*DB;for(int a=0;a<DB;a++)d[a]=s*(cb[a]-c0[a]);memcpy(z2,z,4l*n*10);cblas_sgemm(101,111,111,n,10,BF,1,xb,BF,d,10,1,z2,10);ex[k]=soft(z2,0,y,n,0);}if(ex[k]<mn)mn=ex[k];}
  double Z=0;for(int k=0;k<m;k++)Z+=exp(-(ex[k]-mn)/T);double u=U()*Z;int k=0;while(k<m-1&&(u-=exp(-(ex[k]-mn)/T))>0)k++;
  if(top[k]!=q[j]){const F*cb=Cj+(size_t)top[k]*DB;for(int a=0;a<DB;a++)d[a]=s*(cb[a]-c0[a]);cblas_sgemm(101,111,111,n,10,BF,1,xb,BF,d,10,1,z,10);q[j]=top[k];}}
 J_->st=st;return 0;}
int main(int c,char**v){M=atoi(v[1]);BF=atoi(v[2]);int bytes=atoi(v[3]);secs=atof(v[4]);int seed=atoi(v[5]),th=atoi(v[6]);size_t z;F*x=rd(v[7],&z);int N=z/4/M;Y=rd("mnist/train.lab",&z);NTR=c>8?atoi(v[8]):50000;T0=c>9?atof(v[9]):4e-3;
 // pad features so blocks are full
 int M2=(M+BF-1)/BF*BF;X=calloc((size_t)N*M2,4);for(int i=0;i<N;i++)memcpy(X+(size_t)i*M2,x+(size_t)i*M,4*M);NH=N-NTR;XH=X+(size_t)NTR*M2;YH=Y+NTR;
 if(c>10){x=rd(v[10],&z);NH=z/4/M;XH=calloc((size_t)NH*M2,4);for(int i=0;i<NH;i++)memcpy(XH+(size_t)i*M2,x+(size_t)i*M,4*M);YH=rd("mnist/test.lab",&z);}
 double sq=0;for(size_t i=0;i<(size_t)NTR*M2;i++)sq+=X[i]*X[i];sq=sqrt(sq/((double)NTR*M));
 int Mr=M;M=M2;DB=BF*10;NB=M/BF;K=(int)floor(pow(2,(8.*bytes-3)/NB));double lk=log2(K);C=malloc(4l*NB*K*DB);
 for(int j=0;j<NB;j++)for(int b=0;b<K;b++){F*a=C+((size_t)j*K+b)*DB;double ss=0;for(int f=0;f<BF;f++){double m=0;for(int k=0;k<10;k++){uint64_t h=mix(mix(mix(j)+b)+f*10+k),h2=mix(h);m+=a[f*10+k]=j*BF+f<Mr?sqrt(-2*log((h>>11)*0x1p-53+1e-18))*cos(6.283185307179586*(h2>>11)*0x1p-53):0;}for(int k=0;k<10;k++)a[f*10+k]-=m/10,ss+=a[f*10+k]*a[f*10+k];}
  ss=1/sqrt(ss/DB);for(int k=0;k<DB;k++)a[k]*=ss;}
 J js[16]={0};pthread_t t[16];for(int i=0;i<th;i++){js[i]=(J){.id=seed*100+i,.s=.3/sq,.loss=1e9};pthread_create(t+i,0,run,js+i);}
 int b=0;for(int i=0;i<th;i++){pthread_join(t[i],0);if(js[i].loss<js[b].loss)b=i;}
 double l,a;full(XH,YH,NH,js[b].q,js[b].s,&l,&a);
 printf("M=%d BF=%d K=%d bits=%.1f bytes=%d loss %.4f acc %.4f | eval %.4f acc %.4f | steps %ld runs",Mr,BF,K,NB*lk+3,bytes,js[b].loss,js[b].acc,l,a,js[b].st);for(int i=0;i<th;i++)printf(" %.4f",js[i].loss);
 printf("\nsol %.6f",js[b].s);for(int i=0;i<NB;i++)printf(" %d",js[b].q[i]);puts("");}
