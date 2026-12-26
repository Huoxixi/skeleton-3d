// SPDX-License-Identifier: GPL-3.0-only
// CPU rasterizer for interleaving Qt background / depth-tested mesh / bone X-ray.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
struct V {float x,y,z;};
static V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static float norm(V v){return std::sqrt(dot(v,v)+1.e-25f);}
// Same four linear blend weights as rig._Skin. Deform a single frame only.
extern "C" __declspec(dllexport) void skin(const V* offsets,const uint8_t* ids,
 const float* weights,int n,const V* rotations,const V* positions,const V* shift,V* out) {
    for(int i=0;i<n;i++) {
        V p{};
        for(int k=i*4;k<i*4+4;k++){
            float w=weights[k];
            if(w==0.f)continue;
            int j=ids[k];
            const V* r=rotations+j*3;
            V v=offsets[k], a=positions[j];
            p.x+=(dot(r[0],v)+a.x)*w;
            p.y+=(dot(r[1],v)+a.y)*w;
            p.z+=(dot(r[2],v)+a.z)*w;
        }
        out[i]={-p.x-shift->x,p.y+shift->y,-p.z-shift->z};
    }
}
extern "C" __declspec(dllexport) void surface(const V* view, int n, const int* f, int m,
 int w,int h,float focal, uint32_t* rgba, float* zbuf, const float* tint) {
    std::vector<V> normals(n),screen(n);
    std::vector<float> light(n);
    for(int i=0;i<3*m;i+=3){
        int a=f[i],b=f[i+1],c=f[i+2];
        V v=cross(view[b]-view[a],view[c]-view[a]);
        normals[a]=normals[a]+v;normals[b]=normals[b]+v;normals[c]=normals[c]+v;
    }
    for(int i=0;i<n;i++){
        V p=view[i], v=normals[i];
        float inv=1/norm(v);
        // Camera coordinates are left-handed (positive depth points away).
        float key=dot(v,{.42f,-.73f,.54f})*inv;
        float fill=dot(v,{-.79f,-.04f,.61f})*inv;
        float rim=1.f-std::min(1.f,std::abs(v.z*inv));
        light[i]=std::clamp(.47f+.57f*std::max(0.f,key)+.19f*std::max(0.f,fill)
                            +.19f*rim*rim-.09f*std::max(0.f,v.y*inv),.25f,1.23f);
        float s=focal/std::max(.04f,p.z);
        screen[i]={w*.5f+p.x*s,h*.5f-p.y*s,p.z};
    }
    for(int i=0;i<3*m;i+=3){
        int a=f[i],b=f[i+1],c=f[i+2];
        V p=screen[a], q=screen[b], r=screen[c];
        if(std::min({p.z,q.z,r.z})<.04f)continue;
        float ax=q.x-p.x,ay=q.y-p.y,bx=r.x-p.x,by=r.y-p.y;
        float den=ax*by-ay*bx;
        if(std::abs(den)<1.e-6f)continue;
        // Only pixel centres within the triangle's bounds can contribute.
        int x0=(int)std::clamp(std::min(p.x,std::min(q.x,r.x))+.4999f,0.f,(float)w);
        int x1=(int)std::clamp(std::max(p.x,std::max(q.x,r.x))+.5001f,0.f,(float)w);
        int y0=(int)std::clamp(std::min(p.y,std::min(q.y,r.y))+.4999f,0.f,(float)h);
        int y1=(int)std::clamp(std::max(p.y,std::max(q.y,r.y))+.5001f,0.f,(float)h);
        if(x0>=x1 || y0>=y1)continue;
        ax/=den;ay/=den;bx/=den;by/=den;
        for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
            float dx=x+.5f-p.x,dy=y+.5f-p.y;
            float u=by*dx-bx*dy,v=ax*dy-ay*dx,t=1.f-u-v;
            if(std::min(u,std::min(v,t))<-.00001f)continue;
            int k=y*w+x;
            float z=p.z*t+q.z*u+r.z*v;
            if(z>=zbuf[k])continue;
            zbuf[k]=z;
            float l=light[a]*t+light[b]*u+light[c]*v;
            auto ch=[&](int j){return (uint32_t)std::min(255.f,tint[j]*l);};
            rgba[k]=0xff000000u | (ch(0)<<16) | (ch(1)<<8) | ch(2);
        }
    }
}
