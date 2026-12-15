#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>
namespace {
double ink(double d,double radius){return std::clamp(radius+.5-d,0.,1.);}
void face(const double* a,const double* b,const double* c,int w,int h,double dpi,double maxz,
          const double* palette,double* depth,std::uint8_t* pixels) {
    double det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
    if(!std::isfinite(det) || std::abs(det)<1e-12) return;
    auto pixel=[](double position,int extent){
        return static_cast<int>(std::clamp(position,0.,static_cast<double>(extent-1)));
    };
    int x0=pixel(std::floor(std::min({a[0],b[0],c[0]})),w);
    int x1=pixel(std::ceil(std::max({a[0],b[0],c[0]})),w);
    int y0=pixel(std::floor(std::min({a[1],b[1],c[1]})),h);
    int y1=pixel(std::ceil(std::max({a[1],b[1],c[1]})),h);
    double ux=(c[1]-a[1])/det,uy=(a[0]-c[0])/det;
    double vx=(a[1]-b[1])/det,vy=(b[0]-a[0])/det;
    auto grad=[&](int k){
        double db=b[k]-a[k],dc=c[k]-a[k];
        return std::max(1e-12,std::hypot(ux*db+vx*dc,uy*db+vy*dc));
    };
    double gx=grad(4),gy=grad(5),pt=dpi/72.;
    for(int py=y0;py<=y1;++py)for(int px=x0;px<=x1;++px){
        double dx=px+.5-a[0],dy=py+.5-a[1];
        double u=ux*dx+uy*dy,v=vx*dx+vy*dy,t=1-u-v;
        if(std::min({u,v,t})<-1e-8)continue;
        double z=t*a[2]+u*b[2]+v*c[2];
        const auto index=static_cast<std::size_t>(py)*w+px;
        if(!std::isfinite(z) || z>=depth[index])continue;
        double wa=t*a[3],wb=u*b[3],wc=v*c[3],sum=wa+wb+wc;
        if(!std::isfinite(sum) || sum==0.)continue;
        const double scale=1/sum;
        auto coord=[&](int k){return (wa*a[k]+wb*b[k]+wc*c[k])*scale;};
        double x=coord(4),y=coord(5),height=coord(6);
        if(!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(height))continue;
        depth[index]=z;
        double lx=ink(std::abs(x-std::round(2*x)/2)/gx,.15*pt);
        double ly=ink(std::abs(y-std::round(y))/gy,.175*pt);
        double back=ink(std::abs(10-y)/gy,.6*pt);
        double shade=1-std::max({.18*lx,.23*ly,.53*back});
        double idx=std::clamp(height/maxz*255.,0.,255.);
        int lo=(int)std::floor(idx),hi=std::min(lo+1,255);
        double f=idx-lo;
        auto dest=pixels+index*4;
        for(int k=0;k<3;++k){
            double rgb=(1-f)*palette[3*lo+k]+f*palette[3*hi+k];
            dest[k]=(std::uint8_t)std::clamp(std::round(255*shade*rgb),0.,255.);
        }
        dest[3]=255;
    }
}
}
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
int render_surface(int w,int h,int ny,int nx,const double* vert,const double* palette,
                               double maxz,double dpi,std::uint8_t* pixels){
    if(w<=0 || h<=0 || nx<2 || ny<2 || !vert || !palette || !pixels) return 1;
    if(!(maxz>0 && dpi>0) || !std::isfinite(maxz) || !std::isfinite(dpi)) return 3;
    const auto width=static_cast<std::size_t>(w), columns=static_cast<std::size_t>(nx);
    std::vector<double> depth;
    if(width>depth.max_size()/h || columns>std::numeric_limits<std::size_t>::max()/sizeof(double)/7/ny)
        return 1;
    auto finite=[](double x){return std::isfinite(x);};
    if(!std::all_of(vert,vert+columns*ny*7,finite) || !std::all_of(palette,palette+256*3,finite))
        return 3;
    try {
        depth.assign(width*h,1e30);
    } catch (const std::bad_alloc&) {
        return 2;
    }
    for(int iy=0;iy<ny-1;++iy)for(int ix=0;ix<nx-1;++ix){
        auto a=vert+7*(iy*columns+ix);
        auto b=a+7,c=a+7*columns,d=c+7;
        face(a,b,d,w,h,dpi,maxz,palette,depth.data(),pixels);
        face(a,d,c,w,h,dpi,maxz,palette,depth.data(),pixels);
    }
    return 0;
}
