
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/* 3D first-come expansion among points sorted by time (u = conformal time). A point launches unless an earlier
   launch has already reached it: |xi-xj| <= v (ui-uj). Launches are kept in a uniform hash grid. */
int sim3d(int n,const float*x,const float*y,const float*z,const double*u,double v,
          double xmin,double ymin,double zmin,double g,int nx,int ny,int nz,int*head,int*nxt,int maxL,int*Lidx){
  if(n<0 || maxL<0 || !(v>0 && v<=1) || !(g>0) || !isfinite(g) ||
     !isfinite(xmin) || !isfinite(ymin) || !isfinite(zmin) || nx<=0 || ny<=0 || nz<=0 || (size_t)nx>SIZE_MAX/ny/nz/sizeof(*head))return -1;
  size_t ncell=(size_t)nx*ny*nz; for(size_t c=0;c<ncell;c++)head[c]=-1;
  int nL=0; double umin=0,v2=v*v,ig=1.0/g;
  for(int i=0;i<n;i++){
    double xi=x[i],yi=y[i],zi=z[i],ui=u[i];
    if(!isfinite(xi) || !isfinite(yi) || !isfinite(zi) || !isfinite(ui))return -1;
    int cx=(int)fmin(nx-1,fmax(0.,(xi-xmin)*ig));
    int cy=(int)fmin(ny-1,fmax(0.,(yi-ymin)*ig));
    int cz=(int)fmin(nz-1,fmax(0.,(zi-zmin)*ig));
    int blocked=0;
    if(nL>0){
      double r=v*(ui-umin);
      if(!(r>=0))return -1;
      int rc=(int)fmin(fmax(nx,fmax(ny,nz)),floor(r*ig)+1.);
      int X0=cx-rc<0?0:cx-rc, X1=rc>=nx-cx?nx-1:cx+rc;
      int Y0=cy-rc<0?0:cy-rc, Y1=rc>=ny-cy?ny-1:cy+rc;
      int Z0=cz-rc<0?0:cz-rc, Z1=rc>=nz-cz?nz-1:cz+rc;
      for(int pass=0;pass<2&&!blocked;pass++){
        int a0,a1,b0,b1,c0,c1;
        if(pass==0){ a0=cx-1<X0?X0:cx-1; a1=cx+1>X1?X1:cx+1; b0=cy-1<Y0?Y0:cy-1; b1=cy+1>Y1?Y1:cy+1; c0=cz-1<Z0?Z0:cz-1; c1=cz+1>Z1?Z1:cz+1; }
        else { if(rc<=1)break; a0=X0;a1=X1;b0=Y0;b1=Y1;c0=Z0;c1=Z1; }
        for(int kz=c0;kz<=c1&&!blocked;kz++) for(int ky=b0;ky<=b1&&!blocked;ky++){
          size_t base=((size_t)kz*ny+ky)*nx;
          int inner=(pass==1&&kz>=cz-1&&kz<=cz+1&&ky>=cy-1&&ky<=cy+1);
          for(int kx=a0;kx<=a1;kx++){
            if(inner&&kx>=cx-1&&kx<=cx+1)continue;
            for(int j=head[base+kx];j>=0;j=nxt[j]){
              double du=ui-u[j],dx=xi-x[j],dy=yi-y[j],dz=zi-z[j];
              if(dx*dx+dy*dy+dz*dz<=v2*du*du){blocked=1;break;}
            }
            if(blocked)break;
          }
        }
      }
    }
    if(!blocked){
      if(nL>=maxL)return -1;
      if(nL==0)umin=ui;
      size_t c=((size_t)cz*ny+cy)*nx+cx; nxt[i]=head[c]; head[c]=i; Lidx[nL++]=i;
    }
  }
  return nL;
}
/* Owner of each pixel of the plane z=0 today: earliest arrival u_j + d/v. Each launch only needs to be tried within
   rho_j = v (uF - u_j), where uF is a time by which space is certainly full (or today). */
int raster(int nL,const int*Lidx,const float*x,const float*y,const float*z,const double*u,double v,double uF,double u0,
            int npx,double W,float*Tb,int*own){
  if(nL<0 || !(v>0 && v<=1) || !(W>0) || !isfinite(W) || !isfinite(uF) || !isfinite(u0) ||
     npx<=0 || (size_t)npx>SIZE_MAX/npx/sizeof(*Tb) || (size_t)npx>SIZE_MAX/npx/sizeof(*own))return -1;
  size_t np2=(size_t)npx*npx; for(size_t k=0;k<np2;k++){Tb[k]=1e30f;own[k]=-1;}
  double s=npx/W,iv=1.0/v,h=W/2;
  for(int a=0;a<nL;a++){
    int j=Lidx[a];
    if(j<0 || !isfinite(x[j]) || !isfinite(y[j]) || !isfinite(z[j]) || !isfinite(u[j]))return -1;
    double uj=u[j],rho=v*(uF-uj); if(rho<=0)continue;
    double zj=z[j]; if(fabs(zj)>=rho)continue;
    double rin=sqrt(rho*rho-zj*zj),xj=x[j],yj=y[j];
    int ix0=(int)fmin(npx,fmax(0.,floor((xj-rin+h)*s)));
    int ix1=(int)fmin(npx-1,fmax(-1.,ceil((xj+rin+h)*s)));
    int iy0=(int)fmin(npx,fmax(0.,floor((yj-rin+h)*s)));
    int iy1=(int)fmin(npx-1,fmax(-1.,ceil((yj+rin+h)*s)));
    if(ix0>ix1||iy0>iy1)continue;
    double z2=zj*zj,rho2=rho*rho;
    for(int iy=iy0;iy<=iy1;iy++){
      double dy=(-h+(iy+0.5)/s)-yj,c=dy*dy+z2; if(c>rho2)continue;
      float*tb=Tb+(size_t)iy*npx; int*ow=own+(size_t)iy*npx;
      for(int ix=ix0;ix<=ix1;ix++){
        double dx=(-h+(ix+0.5)/s)-xj,d2=dx*dx+c; if(d2>rho2)continue;
        float T=(float)(uj+sqrt(d2)*iv);
        if(T<tb[ix]){tb[ix]=T;ow[ix]=a;}
      }
    }
  }
  float u0f=(float)u0; for(size_t k=0;k<np2;k++) if(Tb[k]>u0f)own[k]=-1;
  return 0;
}
/* colours: pal[0]=unclaimed, [1]=territory launched in O's past light cone, [2]=other territory,
   [3]=line between territories, [4]=outline of in-cone territory against unclaimed space, [5]=same for other territory */
void colorize(int npx,const int*own,const unsigned char*flag,const unsigned char*pal,unsigned char*rgb){
  if(npx<=0 || (size_t)npx>SIZE_MAX/npx/sizeof(*own) || (size_t)npx>SIZE_MAX/npx/3)return;
  for(int iy=0;iy<npx;iy++)for(int ix=0;ix<npx;ix++){
    size_t k=(size_t)iy*npx+ix; int o=own[k]; int diff=0,un=0;
    for(int d=1;d<=2;d++){
      int nb[4]; int m=0;
      if(ix-d>=0)nb[m++]=own[k-d];
      if(ix+d<npx)nb[m++]=own[k+d];
      if(iy-d>=0)nb[m++]=own[k-(size_t)d*npx];
      if(iy+d<npx)nb[m++]=own[k+(size_t)d*npx];
      for(int q=0;q<m;q++){ if(nb[q]!=o){ if(d==1)diff=1; if(nb[q]<0||o<0)un=1; } }
    }
    int c;
    if(o<0) c=0;
    else if(un) c=flag[o]?4:5;
    else if(diff) c=3;
    else c=flag[o]?1:2;
    rgb[3*k]=pal[3*c]; rgb[3*k+1]=pal[3*c+1]; rgb[3*k+2]=pal[3*c+2];
  }
}
