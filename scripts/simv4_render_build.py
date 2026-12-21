"""Build a one-thread CPU rasterizer for Windows x64. Requires ziglang 0.13.0 in the local cache."""

from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/simv4-render"
SOURCE = r"""
#ifdef SIMV4_AVX2
#include <immintrin.h>
#endif

// No operating system calls or external libraries. All arrays are caller-owned.
typedef unsigned char byte;
typedef struct { float x,y,z,u,v,l; } Point;
typedef struct {
    byte* rgb; float* depth; byte* labels;
    int w,h;
    float focal,near;
    const byte* tex;
    int tw,th;
    int id;
    float red,green,blue;
} Scene;

int _fltused = 1;
static inline float fmin2(float a,float b) {return a<b?a:b;}
static inline float fmax2(float a,float b) {return a>b?a:b;}
static inline int hi(int a,int b){return a>b?a:b;}
static inline int lo(int a,int b){return a<b?a:b;}
static inline byte color(float x) {return (byte)fmin2(fmax2(x+0.5f,0.f),255.f);}

static inline Point project(Point v,const Scene* c){
    float r=1.f/v.z;
    v.x=v.x*c->focal*r+(.5f*c->w-.5f);
    v.y=v.y*c->focal*r+(.5f*c->h-.5f);
    v.z=r;
    v.u=(v.u*c->tw-.5f)*r;
    v.v=((1.f-v.v)*c->th-.5f)*r;
    v.l=v.l*r;
    return v;
}
static inline Point intersect(Point a, Point b, float z){
    float t=(z-a.z)/(b.z-a.z);
    return (Point){a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),z,
                   a.u+t*(b.u-a.u),a.v+t*(b.v-a.v),a.l+t*(b.l-a.l)};
}

#ifdef SIMV4_AVX2
static inline void raster_one(Scene* s, Point a,float u,float v,float bz,float cz,float bu,float cu,float bv,float cv,float bl,float cl,int k){
    const byte* tex=s->tex; int tw=s->tw, th=s->th;
    if (u<-.000002f||v<-.000002f||u+v>1.000002f) return;
    float z=a.z+bz*u+cz*v;

    if(z<=s->depth[k]) return;
    s->depth[k]=z;
    s->labels[k]=(byte)s->id;
    byte* pixel=s->rgb+3*k;
    if(!tex) {
        pixel[0]=(byte)s->red; pixel[1]=(byte)s->green; pixel[2]=(byte)s->blue;
        return;
    }
    float r=1.f/z;
    float xtex=(a.u+bu*u+cu*v)*r,ytex=(a.v+bv*u+cv*v)*r;
    float lit=(a.l+bl*u+cl*v)*r;
    xtex=fmin2(fmax2(xtex,0.f),(float)tw-1.001f);
    ytex=fmin2(fmax2(ytex,0.f),(float)th-1.001f);
    int tx=(int)xtex,ty=(int)ytex;
    float wx=xtex-tx,wy=ytex-ty;
    const byte* p=tex+3*(ty*tw+tx);
    const byte* n=p+3*tw;
    for(int j=0;j<3;j++){
        float upper=p[j]+wx*(p[3+j]-p[j]);
        float lower=n[j]+wx*(n[3+j]-n[j]);
        pixel[j]=color((upper+wy*(lower-upper))*lit);
    }
}

#endif
static inline void draw(Scene* s,Point a,Point b,Point c) {
    float left=fmin2(a.x,fmin2(b.x,c.x)),right=fmax2(a.x,fmax2(b.x,c.x));
    float top=fmin2(a.y,fmin2(b.y,c.y)),bottom=fmax2(a.y,fmax2(b.y,c.y));
    if (left>s->w-1||right<0.f||top>s->h-1||bottom<0.f) return;
    int x0=hi(0,(int)__builtin_ceilf(left)),x1=lo(s->w-1,(int)right);
    int y0=hi(0,(int)__builtin_ceilf(top)),y1=lo(s->h-1,(int)bottom);
    if(x0>x1||y0>y1) return;
    float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
#ifdef SIMV4_AVX2
    float area=bx*cy-by*cx;
    if((s->id>=4 && area>0.f) || __builtin_fabsf(area)<1.e-8f) return;
#else
    float area=bx*cy-by*cx;
    if(__builtin_fabsf(area)<1.e-8f) return;
#endif
    float inv=1.f/area;
    float ux=cy*inv,uy=-cx*inv,vx=-by*inv,vy=bx*inv;
    float e0=ux*(x0-a.x)+uy*(y0-a.y);
    float e1=vx*(x0-a.x)+vy*(y0-a.y);
    float bz=b.z-a.z,cz=c.z-a.z,bu=b.u-a.u,cu=c.u-a.u;
    float bv=b.v-a.v,cv=c.v-a.v,bl=b.l-a.l,cl=c.l-a.l;
    const byte* tex=s->tex;
#ifdef SIMV4_AVX2
    int tw=s->tw, th=s->th;
    int wide=(x1-x0+1)*(y1-y0+1)>512;
    float wx0=-ux-vx, iu=ux!=0.f?1.f/ux:0.f, iv=vx!=0.f?1.f/vx:0.f, iw=wx0!=0.f?1.f/wx0:0.f;
    for(int y=y0;y<=y1;y++){
        float wa=e0+uy*(y-y0),wb=e1+vy*(y-y0);
        int row=y*s->w;
        int leftx=x0, rightx=x1;
        if(wide){
            float xl=0.f, xr=(float)(x1-x0), u0=-wa-.000002f, v0=-wb-.000002f, w0=wa+wb-1.000002f;
            if(ux>0.f) xl=fmax2(xl,u0*iu); else if(ux<0.f)xr=fmin2(xr,u0*iu); else if(u0>0.f)continue;
            if(vx>0.f) xl=fmax2(xl,v0*iv); else if(vx<0.f)xr=fmin2(xr,v0*iv); else if(v0>0.f)continue;
            if(wx0>0.f) xl=fmax2(xl,w0*iw); else if(wx0<0.f)xr=fmin2(xr,w0*iw); else if(w0>0.f)continue;
            if(xr<xl-.01f)continue;
            leftx=hi(x0,x0+(int)xl-1); rightx=lo(x1,x0+(int)xr+1);
        }
        int x=leftx;
        if(wide && s->id!=4 && rightx-x>=7) {
            const __m256 eps=_mm256_set1_ps(-.000002f);
            const __m256i mask255=_mm256_set1_epi32(255);
            const __m128i gather3=_mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1);
            const __m128i label8=_mm_set1_epi8((char)s->id);
            for(;x<=rightx-7;){
                int k=row+x;
                __m256 col=_mm256_add_ps(_mm256_set1_ps((float)(x-x0)),_mm256_setr_ps(0,1,2,3,4,5,6,7));
                __m256 u=wa+ux*col, v=wb+vx*col;
                __m256 z=a.z+bz*u+cz*v;
                __m256 mask=_mm256_and_ps(
                    _mm256_and_ps(_mm256_cmp_ps(u,eps,_CMP_GE_OQ),_mm256_cmp_ps(v,eps,_CMP_GE_OQ)),
                    _mm256_and_ps(_mm256_cmp_ps(u+v,_mm256_set1_ps(1.000002f),_CMP_LE_OQ),
                                  _mm256_cmp_ps(z,_mm256_loadu_ps(s->depth+k),_CMP_GT_OQ)));
                unsigned bits=(unsigned)_mm256_movemask_ps(mask);
                if(bits==0){x+=8;continue;}
                if(bits!=255){
                    // A scalar step through partial or occluded blocks leaves the
                    // depth test identical at all mesh boundaries.
                    if(bits&1u) raster_one(s,a,wa+ux*(x-x0),wb+vx*(x-x0),bz,cz,bu,cu,bv,cv,bl,cl,k);
                    x++;
                    continue;
                }
                _mm256_storeu_ps(s->depth+k,z);
                _mm_storel_epi64((__m128i*)(s->labels+k),label8);
                byte* dst=s->rgb+3*k;
                if(!tex) {
                    const __m128i fill=_mm_set1_epi8((char)(byte)s->red);
                    _mm_storeu_si128((__m128i*)dst,fill);
                    _mm_storel_epi64((__m128i*)(dst+16),fill);
                    x+=8; continue;
                }
                __m256 r=_mm256_div_ps(_mm256_set1_ps(1.f),z);
                __m256 xx=(a.u+bu*u+cu*v)*r, yy=(a.v+bv*u+cv*v)*r;
                __m256 lit=(a.l+bl*u+cl*v)*r;
                xx=_mm256_min_ps(_mm256_max_ps(xx,_mm256_setzero_ps()),_mm256_set1_ps((float)tw-1.001f));
                // Every 32-bit texture read stays inside the 3-channel array.
                yy=_mm256_min_ps(_mm256_max_ps(yy,_mm256_setzero_ps()),_mm256_set1_ps((float)th-2.001f));
                __m256i tx=_mm256_cvttps_epi32(xx),ty=_mm256_cvttps_epi32(yy);
                __m256 wx=xx-_mm256_cvtepi32_ps(tx),wy=yy-_mm256_cvtepi32_ps(ty);
                __m256i offset=_mm256_add_epi32(tx,_mm256_mullo_epi32(ty,_mm256_set1_epi32(tw)));
                offset=_mm256_mullo_epi32(offset,_mm256_set1_epi32(3));
                __m256i p00=_mm256_i32gather_epi32((const int*)tex,offset,1);
                __m256i p10=_mm256_i32gather_epi32((const int*)(tex+3),offset,1);
                __m256i p01=_mm256_i32gather_epi32((const int*)(tex+3*tw),offset,1);
                __m256i p11=_mm256_i32gather_epi32((const int*)(tex+3*tw+3),offset,1);
                __m256i packed=_mm256_setzero_si256();
                #pragma clang loop unroll(full)
                for(int j=0;j<3;j++) {
                    __m256 A=_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p00,j*8),mask255));
                    __m256 B=_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p10,j*8),mask255));
                    __m256 C=_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p01,j*8),mask255));
                    __m256 D=_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p11,j*8),mask255));
                    __m256 upper=A+wx*(B-A),lower=C+wx*(D-C);
                    __m256i c=_mm256_cvttps_epi32(.5f+(upper+wy*(lower-upper))*lit);
                    packed=_mm256_or_si256(packed,_mm256_slli_epi32(c,j*8));
                }
                __m128i low=_mm_shuffle_epi8(_mm256_castsi256_si128(packed),gather3);
                __m128i high=_mm_shuffle_epi8(_mm256_extracti128_si256(packed,1),gather3);
                _mm_storeu_si128((__m128i*)dst,_mm_or_si128(low,_mm_slli_si128(high,12)));
                _mm_storel_epi64((__m128i*)(dst+16),_mm_srli_si128(high,4));
                x+=8;
            }
        }
        for(;x<=rightx;x++){
#else
    int tw=s->tw, th=s->th;
    for(int y=y0;y<=y1;y++){
        float wa=e0+uy*(y-y0),wb=e1+vy*(y-y0);
        int row=y*s->w;
        for(int x=x0;x<=x1;x++){
#endif
            float u=wa+ux*(x-x0),v=wb+vx*(x-x0);
            if (u<-.000002f||v<-.000002f||u+v>1.000002f) continue;
            float z=a.z+bz*u+cz*v;
            int k=row+x;
            if(z<=s->depth[k]) continue;
            s->depth[k]=z;
            s->labels[k]=(byte)s->id;
            byte* pixel=s->rgb+3*k;
            if(!tex) {
                pixel[0]=(byte)s->red; pixel[1]=(byte)s->green; pixel[2]=(byte)s->blue;
                continue;
            }
            float r=1.f/z;
            float xtex=(a.u+bu*u+cu*v)*r,ytex=(a.v+bv*u+cv*v)*r;
            float lit=(a.l+bl*u+cl*v)*r;
            xtex=fmin2(fmax2(xtex,0.f),(float)tw-1.001f);
            ytex=fmin2(fmax2(ytex,0.f),(float)th-1.001f);
            int tx=(int)xtex,ty=(int)ytex;
            float wx=xtex-tx,wy=ytex-ty;
            const byte* p=tex+3*(ty*tw+tx);
            const byte* n=p+3*tw;
            for(int j=0;j<3;j++){
                float upper=p[j]+wx*(p[3+j]-p[j]);
                float lower=n[j]+wx*(n[3+j]-n[j]);
                pixel[j]=color((upper+wy*(lower-upper))*lit);
            }
        }
    }
}

__declspec(dllexport)
void render(byte* rgb, float* depth, byte* labels, int w,int h,float focal,float near,
        const float* matrix, const float* light, const float* vertices, int nverts,
        const int* indices,int nfaces,const byte* tex,int tw,int th,
        int id,const float* color_lighting,Point* tmp,Point* raw){
    Scene target={rgb,depth,labels,w,h,focal,near,tex,tw,th,id,
                  color_lighting[0],color_lighting[1],color_lighting[2]};
    int partly=0;
    for(int i=0;i<nverts;i++){
        const float *p=vertices+8*i;
        float x=matrix[0]*p[0]+matrix[1]*p[1]+matrix[2]*p[2]+matrix[3];
        float y=matrix[4]*p[0]+matrix[5]*p[1]+matrix[6]*p[2]+matrix[7];
        float z=matrix[8]*p[0]+matrix[9]*p[1]+matrix[10]*p[2]+matrix[11];
        float lightness=color_lighting[3]+light[0]*p[5]+light[1]*p[6]+light[2]*p[7];
        Point v={x,y,z,p[3],p[4],lightness};
        raw[i]=v;
        if(z>=near) tmp[i]=project(v,&target);
        else partly++;
    }
    if(partly==nverts) return;
    for(int i=0;i<nfaces;i++){
        const int* f=indices+3*i;
        int ia=f[0], ib=f[1], ic=f[2];
        if(!partly||(raw[ia].z>=near&&raw[ib].z>=near&&raw[ic].z>=near)){
            draw(&target,tmp[ia],tmp[ib],tmp[ic]);
        } else if(raw[ia].z>=near||raw[ib].z>=near||raw[ic].z>=near){
            Point clipped[5];
            int count=0;
            for(int m=0;m<3;m++){
                Point a=raw[f[m]],b=raw[f[(m+1)%3]];
                int in_a=(a.z>=near),in_b=(b.z>=near);
                if(in_a) clipped[count++]=project(a,&target);
                if(in_a!=in_b) clipped[count++]=project(intersect(a,b,near),&target);
            }
            if(count>=3)draw(&target,clipped[0],clipped[1],clipped[2]);
            if(count==4)draw(&target,clipped[0],clipped[2],clipped[3]);
        }
    }
}

"""


def build(fast=False):
    compiler = CACHE / "compiler/ziglang/zig.exe"
    if not compiler.is_file():
        raise RuntimeError(f"Missing {compiler}. Install ziglang==0.13.0 in {CACHE / 'compiler'}")
    stem = "raster_fast" if fast else "raster"
    source = CACHE / (stem + ".c")
    source.write_text(SOURCE, encoding="utf-8")
    env = dict(
        os.environ,
        ZIG_GLOBAL_CACHE_DIR=str(CACHE / "zig-global"),
        ZIG_LOCAL_CACHE_DIR=str(CACHE / "zig"),
        TMP=str(CACHE),
        TEMP=str(CACHE),
    )

    def invoke(*argv):
        subprocess.run([str(compiler), *argv], check=True, env=env, cwd=CACHE)

    # SSE4.1 has scalar ceilf in hardware. No C runtime and no DLL startup shim.
    flags = (
        [
            "clang",
            "-target",
            "x86_64-pc-windows-msvc",
            "-march=haswell",
            "-Icompiler/ziglang/lib/include",
            "-DSIMV4_AVX2",
        ]
        if fast
        else ["cc", "-target", "x86_64-windows-gnu", "-msse4.1"]
    )
    invoke(
        *flags,
        "-ffast-math",
        "-ffreestanding",
        "-O3",
        "-fno-stack-protector",
        "-c",
        source.name,
        "-o",
        stem + ".obj",
    )
    invoke(
        "lld-link",
        "/dll",
        "/nodefaultlib",
        "/noentry",
        "/machine:x64",
        "/threads:2",
        "/out:" + stem + ".dll",
        stem + ".obj",
    )
    print("Built", (CACHE / (stem + ".dll")).relative_to(ROOT))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="Build the optional AVX2 rasterizer")
    build(parser.parse_args().fast)
