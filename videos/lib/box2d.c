#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* Return the launch count, -1 for a full launch buffer or -2 for invalid inputs. */
int box2d(int n,const double*x,const double*y,const double*u,const unsigned char*gflag,const unsigned char*eflag,const unsigned char*need,double v,
          int*status,unsigned char*sky,int maxL,double*Lx,double*Ly,double*Lu,unsigned char*Lg,int*Lev){
  if(n<0 || maxL<0 || !(v>0 && v<=1) ||
     (size_t)n>SIZE_MAX/sizeof(*x) || (size_t)maxL>SIZE_MAX/sizeof(*Lx))return -2;
  if(n && (!x || !y || !u || !gflag || !eflag || !need || !status || !sky))return -2;
  if(maxL && (!Lx || !Ly || !Lu || !Lg || !Lev))return -2;
  int nL=0; double v2=v*v;
  for(int i=0;i<n;i++){
    if(!need[i]&&!eflag[i]){status[i]=-1;continue;}
    if(need[i]){
      double best=1e300;int ow=-1;int seen=0;
      for(int j=0;j<nL;j++){ double dx=x[i]-Lx[j],dy=y[i]-Ly[j];double d=sqrt(dx*dx+dy*dy);double T=Lu[j]+d/v;
        if(T<=u[i]&&T<best){best=T;ow=j;} if(Lg[j]&&Lu[j]+d<=u[i])seen=1; }
      sky[i]=!seen;
      if(ow>=0){status[i]=Lg[ow]?2:0;continue;}
      if(!eflag[i]){status[i]=3;continue;}
    } else {
      int blocked=0;
      for(int j=0;j<nL;j++){ double du=u[i]-Lu[j],dx=x[i]-Lx[j],dy=y[i]-Ly[j]; if(dx*dx+dy*dy<=v2*du*du){blocked=1;break;} }
      if(blocked){status[i]=9;continue;}
    }
    if(nL>=maxL)return -1;
    Lx[nL]=x[i];Ly[nL]=y[i];Lu[nL]=u[i];Lg[nL]=gflag[i];Lev[nL]=i;nL++;status[i]=1;
  }
  return nL;
}
