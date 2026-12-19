// The native Metal backend (TTT2_GPU=metal, macOS): renders the command
// processor's work with Metal directly, with no Vulkan and no MoltenVK in
// between. Built up in milestones next
// to the Vulkan renderer (gpu/vulkan/*), whose structure and fixes it ports:
//
//   1. the window, render targets, clears, scan-buffer copies and
//      presentation, paced like gpu/vulkan/metal_present.mm;
//   2. textures from guest memory (gpu/tiling.h detiling) and from render
//      targets, samplers;
//   3. draws: our Latte translator's GLSL -> SPIR-V (shaderc, with the
//      Vulkan renderer's disk cache) -> MSL (SPIRV-Cross, in process) ->
//      MTLLibrary; pipelines and depth-stencil states keyed on the register
//      state. Shaders read guest memory through device addresses (latte/
//      shader_abi.h): guest memory is one MTLBuffer per region here
//      (newBufferWithBytesNoCopy) and its gpuAddress is what they get.
//
// Not yet (the Vulkan renderer's files to port next): surface copies
// (copy_surface, resolve, depth conversion), depth/stencil read as
// textures (shadows), write-backs (exposure), stream-out video-memory
// shadows and the overlay.
//
// Synchronous with the command processor like the Vulkan renderer: work is
// encoded into one command buffer, committed at flush() and waited for at
// sync()/wait_for(), so whatever the guest can observe follows the GPU work
// it depends on.

#include "gpu/backend.h"
#include "gpu/gpu.h"
#include "gpu/latte.h"
#include "gpu/replay_register_filter.h"
#include "gpu/tiling.h"
#include "gpu/vulkan/formats.h" // the GX2 -> format rules, shared with the Vulkan renderer
#include "latte/position_transform.h"
#include "latte/program.h"
#include "latte/shader_abi.h"
#include "latte/translate.h"
#include "os/guest_lock.h"

#include "cafe/layout.h"
#include "cafe/runtime.h"
#include "gx2/internal.h"
#include "gx2/types.h"
#include "host/display_settings.h"
#include "host/window.h"
#include "host/thread_name.h"
#include "nfs_aspect.h"
#include "nfs_graphics.h"

#include <shaderc/shaderc.h>
#include <spirv_cross/spirv_cross_c.h>

extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void*);

namespace cafe::gpu::vk {
uint32_t slice_base(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg, uint32_t slice); // targets.cpp
}

#import <Metal/Metal.h>
#if __has_include(<MetalFX/MetalFX.h>)
#import <MetalFX/MetalFX.h>
#endif
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#import <MetalFX/MTLFXFrameInterpolator.h>
// The spatial-only runtime predates the camera publisher. No symbol is used on that build.
struct NfsCameraSnapshot;
NfsCameraSnapshot nfs_camera_latest();
#endif
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <dispatch/dispatch.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <time.h> // (clock_gettime: NFS_REPLAY60 timing)
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <execinfo.h>
#include <vector>

namespace cafe::gpu {
namespace mtl {
namespace {

using namespace latte;
namespace abi = latte::abi;

// TEST 8: CPU-built sprites. Keep two real ticks on the command processor.
// The source is always big-endian VB0. Never write through a guest pointer.
struct Sprites4 {
    static bool enabled(const char* name) {
        const char* s = std::getenv(name);
        return s && s[0] == '1' && !s[1];
    }
    const bool extended=enabled("NFS_REPLAY60_T10_LIGHTS");
    const bool lights = enabled("NFS_REPLAY60_TRAFFIC_GLOW") || extended;
    const bool lamps = enabled("NFS_REPLAY60_T9_LAMPS");
    const bool clouds = enabled("NFS_REPLAY60_T9_DUST");
    unsigned fixed=0, halos=0, large=0, reshaped=0, cameraOnly=0;
    unsigned seen32[5]{}, paired32[5]{};
    static unsigned family(uint64_t vs) {
        switch(vs) {
        case 0x62b06ddb4c9b0b95ull:return 0;
        case 0xe903dcbca7096d18ull:return 1;
        case 0xac6c3453ed67bc9bull:return 2;
        case 0x59024a4118ad29abull:return 3;
        default:return 4; // b031
        }
    }
    const bool dust = enabled("NFS_REPLAY60_PARTICLES");
    enum Kind { None, Glow, Probe, Particle, Layer };
    struct V {
        float x,y,z;
        V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
        V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
        V operator*(float k) const { return {x*k,y*k,z*k}; }
        float dot(V b) const { return x*b.x+y*b.y+z*b.z; }
        float len2() const { return dot(*this); }
        V cross(V b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    };
    struct Camera {
        V row[3], t, inv[3];
        bool load(const void* p) {
            float a[12];
            std::memcpy(a,p,sizeof a);
            for (float x : a) if (!std::isfinite(x)) return false;
            for (int i=0;i<3;++i) row[i]={a[4*i],a[4*i+1],a[4*i+2]};
            t={a[3],a[7],a[11]};
            float det=row[0].dot(row[1].cross(row[2]));
            if (!(std::abs(det)>.05f && std::abs(det)<100.f)) return false;
            for (int i=0;i<3;++i) inv[i]=row[(i+1)%3].cross(row[(i+2)%3])*(1.f/det);
            return true;
        }
        V project(V x) const { return V{row[0].dot(x),row[1].dot(x),row[2].dot(x)}+t; }
        V world(V x) const {
            x=x-t;
            return inv[0]*x.x+inv[1]*x.y+inv[2]*x.z;
        }
    };
    static V xyz(const uint8_t* v) {
        uint32_t w[3]; std::memcpy(w,v,12);
        return {std::bit_cast<float>(__builtin_bswap32(w[0])),std::bit_cast<float>(__builtin_bswap32(w[1])),
                std::bit_cast<float>(__builtin_bswap32(w[2]))};
    }
    static void put(uint8_t* dst,V p) {
        uint32_t w[]={__builtin_bswap32(std::bit_cast<uint32_t>(p.x)),__builtin_bswap32(std::bit_cast<uint32_t>(p.y)),
                      __builtin_bswap32(std::bit_cast<uint32_t>(p.z))};
        std::memcpy(dst,w,12);
    }
    static unsigned word(const uint8_t* v) { return (unsigned(v[0])<<8)|v[1]; }
    struct Batch {
        Kind kind;
        unsigned draw, stride, base, count, offset;
        uint64_t vs;
        uint32_t target;
        float sx, sy;
        unsigned output=~0u;
        float vp[16]{};
    };
    struct Frame {
        uint64_t tick=~uint64_t{0};
        std::vector<Batch> draws;
        std::vector<uint8_t> bytes;
    } frames[2];
    uint64_t built=~uint64_t{0}, hits[5]{}, samples=0;
    std::vector<uint8_t> output;
    Kind classify(uint64_t vs,uint64_t ps,uint32_t target,unsigned stride) const {
        if (lights && target==0xf4b20000 && stride==28 && vs==0x23defead966fcec4ull && ps==0x4943077eb2dbca71ull) return Glow;
        if (lights && target==0xf5f68000 && stride==16 && vs==0xb32221b6e0bcba9eull && ps==0x317666b76e8eff8cull) return Probe;
        if (lights && target==0xf5570000 && stride==28 && vs==0x0ecc97fae0d09012ull && ps==0x112cba32d25f39e9ull) return Layer;
        if (lights && (lamps || extended) && target==0xf4b20000 && stride==28 &&
            vs==0x0ecc97fae0d09012ull && ps==0x1a6170eb2608d643ull) return Layer;
        if (!dust || (target!=0xf4b20000 && target!=0xf5570000)) return None;
        if (stride==52 && vs==0xb0311b79c91b0900ull && ps==0x0c7f8b22be5542a1ull) return Particle;
        if (stride!=44) return None;
        if ((vs==0x62b06ddb4c9b0b95ull && ps==0x14375b2c1b3bca4eull) ||
            (vs==0xe903dcbca7096d18ull && ps==0xf583791b87cfa997ull) ||
            ((vs==0xac6c3453ed67bc9bull || vs==0x59024a4118ad29abull) && ps==0xa49cd0209e67dd09ull)) return Particle;
        return None;
    }
    void record(uint64_t tick,unsigned draw,Kind kind,uint64_t vs,uint32_t target,unsigned stride,
                unsigned base,unsigned count,const uint8_t* data,const void* regs) {
        auto& f=frames[tick&1];
        if (f.tick!=tick) { f.draws.clear(); f.bytes.clear(); f.tick=tick; }
        if (f.draws.size()>=256 || f.bytes.size()+count*stride>256*1024) return;
        float sx=1,sy=1;
        if (kind!=Particle) {
            float p[16];
            std::memcpy(p,static_cast<const uint8_t*>(regs)+(kind==Probe?16:32),sizeof p);
            sx=p[0]; sy=p[5];
            if (!(sx>.1f && sx<10 && sy>.1f && sy<10 && p[11]==1 && p[15]==0 && p[3]==0 && p[7]==0)) return;
        }
        f.draws.push_back({kind,draw,stride,base,count,unsigned(f.bytes.size()),vs,target,sx,sy});
        if (kind==Particle) {
            const unsigned first=vs==0x62b06ddb4c9b0b95ull ? 4 : 5;
            std::memcpy(f.draws.back().vp,static_cast<const uint8_t*>(regs)+first*16,64);
        }
        f.bytes.insert(f.bytes.end(),data,data+count*stride);
    }
    struct Quad {
        unsigned batch, first;
        V center, world, edge, rgb;
        uint64_t key;
        int mate=-1;
        float best=100, second=100;
        void consider(int i,float d) {
            if (d<best) {second=best;best=d;mate=i;}
            else if (d<second) second=d;
        }
        bool clear() const { return mate>=0 && second>best*1.18f+.0004f; }
    };
    std::vector<Quad> quads[2];
    struct Lamp { unsigned batch,first; V center,world; bool front; };
    std::vector<Lamp> layers, fixtures;
    // Stopped cars need the camera correction too. Require a pair of -1
    // sprites and two zero-tagged sprites forming the other end of a car.
    bool stoppedPair(V pos) const {
        for (size_t i=1;i<layers.size();++i) {
            const auto& p=layers[i-1]; const auto& q=layers[i];
            if (!p.front || !q.front || p.batch!=q.batch || p.first+4!=q.first ||
                ((p.world-pos).len2()>.000025f && (q.world-pos).len2()>.000025f)) continue;
            V width=q.world-p.world;
            if (width.len2()<1.f || width.len2()>4.f || std::abs(width.y)>.15f) continue;
            for (size_t j=1;j<layers.size();++j) {
                const auto& r=layers[j-1]; const auto& s=layers[j];
                if (r.front || s.front || r.batch!=s.batch || r.first+4!=s.first) continue;
                V side=r.world-p.world;
                if (side.len2()>=6.25f && side.len2()<=20.f && std::abs(side.y)<=.55f &&
                    std::abs(side.dot(width))<=.45f && (s.world-r.world-width).len2()<.01f) return true;
            }
        }
        return false;
    }
    void collect(Frame& f,const Camera& cam,std::vector<Quad>& out) {
        out.clear();
        layers.clear();
        fixtures.clear();
        for (unsigned j=0;j<f.draws.size();++j) {
            const auto& d=f.draws[j];
            if (d.kind==Probe) continue;
            if (d.kind==Particle) {
                // The same emitter can also be rendered from a different camera.
                const auto* p=d.vp;
                if ((V{p[0],p[4],p[8]}-cam.row[0]).len2()!=0 ||
                    (V{p[1],p[5],p[9]}-cam.row[1]).len2()!=0 ||
                    (V{p[3],p[7],p[11]}-cam.row[2]).len2()!=0 ||
                    (V{p[12],p[13],p[15]}-cam.t).len2()!=0) continue;
            }
            for (unsigned k=0;k+3<d.count && out.size()<1536;k+=4) {
                const auto* v=f.bytes.data()+d.offset+k*d.stride;
                V p=xyz(v),u=xyz(v+d.stride),q=xyz(v+2*d.stride),w=xyz(v+3*d.stride);
                V center=(p+u+q+w)*.25f, edge=u-p, world=center, rgb{};
                if (!(center.len2()<1.e9f && edge.len2()>.000001f && edge.len2()<10000 &&
                      ((p+q)-(u+w)).len2()<.01f)) continue;
                uint64_t key=d.vs ^ d.target;
                if (d.kind==Layer) {
                    if (d.target==0xf5570000 && layers.size()<512 && word(v+14)==0 && (word(v+12)==0xbf80 || !word(v+12)))
                        layers.push_back({j,k,center,cam.world({center.x*d.sx,center.y*d.sy,center.z}),word(v+12)!=0});
                    if (lamps && fixtures.size()<512 && !word(v+14)) {
                        unsigned tag=word(v+12);
                        if ((d.target==0xf5570000 && (tag==0xc040 || tag==0xc120 || tag==0xc080)) ||
                            (d.target==0xf4b20000 && tag==0xbfc0))
                            fixtures.push_back({j,k,center,{},false});
                    }
                    continue;
                }
                if (d.kind==Glow) {
                    if (center.z<1 || center.z>180 || std::abs(p.z-q.z)>.01f) continue;
                    world=cam.world({center.x*d.sx,center.y*d.sy,center.z});
                    rgb={float(word(v+12)),float(word(v+14)),float(word(v+16))};
                    if (!(rgb.len2()>0)) continue;
                    rgb=rgb*(1.f/std::sqrt(rgb.len2()));
                } else {
                    // Match atlas corner and emitter fields across ring rotation.
                    // +24 is stable on the two-sided sheets, animated on smoke.
                    for (int off : {20,22,30,34,42}) key=(key^word(v+off))*1099511628211ull;
                    if (word(v+42)==0xe99a || word(v+42)==0x1666)
                        key=(key^word(v+24))*1099511628211ull;
                }
                out.push_back({j,k,center,world,edge,rgb,key});
            }
        }
    }
    uint8_t* edit(Frame& f,Batch& d) {
        if (d.output==~0u) {
            d.output=unsigned(output.size());
            auto* v=f.bytes.data()+d.offset;
            output.insert(output.end(),v,v+d.stride*d.count);
        }
        return output.data()+d.output;
    }
    void prepare(uint64_t tick,const void* prev,const void* cur) {
        if (built==tick) return;
        if (samples && samples%300==0) {
            std::fprintf(stderr,"nfs: sprites4 traffic %d particles %d planned/300 glows %llu probes %llu particles %llu layers %llu\n",
                lights,dust,(unsigned long long)hits[Glow],(unsigned long long)hits[Probe],(unsigned long long)hits[Particle],
                (unsigned long long)hits[Layer]);
            hits[Glow]=hits[Probe]=hits[Particle]=hits[Layer]=0;
            if (lamps) {
                std::fprintf(stderr,"nfs: t32 lamps/300 staticProbePairs=%u halos=%u\n",fixed,halos);
                fixed=halos=0;
            }
            if (clouds) {
                std::fprintf(stderr,"nfs: t32 dust/300 paired/TV 62b0=%u/%u e903=%u/%u ac6c=%u/%u 5902=%u/%u b031=%u/%u shape=%u cameraOnly=%u dense=%u\n",
                    paired32[0],seen32[0],paired32[1],seen32[1],paired32[2],seen32[2],
                    paired32[3],seen32[3],paired32[4],seen32[4],reshaped,cameraOnly,large);
                for(int i=0;i<5;++i) paired32[i]=seen32[i]=0;
                reshaped=cameraOnly=large=0;
            }
        }
        ++samples;
        built=tick;
        output.clear();
        Frame &a=frames[(tick^1)&1], &b=frames[tick&1];
        if (!tick || a.tick!=tick-1 || b.tick!=tick) return;
        Camera ca,cb;
        if (!ca.load(prev) || !cb.load(cur)) return;
        auto& left=quads[0]; auto& right=quads[1];
        collect(a,ca,left); collect(b,cb,right);
        // Bound search including degenerate frames with hundreds of identical keys.
        std::array<int,1024> head;
        std::array<int,1536> link;
        head.fill(-1);
        auto bucket=[](uint64_t k){return (k^(k>>17)^(k>>31))&1023;};
        if (left.size()>link.size() || right.size()>link.size()) return;
        if (left.size()>1024 || right.size()>1024) {
            if (!clouds || !dust) return;
            ++large;
        }
        for (unsigned i=0;i<left.size();++i) {
            auto& h=head[bucket(left[i].key)]; link[i]=h; h=int(i);
        }
        for (unsigned j=0;j<right.size();++j) {
            auto& y=right[j];
            const auto& db=b.draws[y.batch];
            for (int i=head[bucket(y.key)];i>=0;i=link[i]) {
                auto& x=left[i];
                const auto& da=a.draws[x.batch];
                if (y.key!=x.key || db.vs!=da.vs || db.target!=da.target) continue;
                float dist=(y.world-x.world).len2();
                if (!(dist<6.25f)) continue;
                if (db.kind==Glow) {
                    if (dist>.000625f && x.rgb.dot(y.rgb)<.96f) continue;
                } else {
                    const auto* vb=b.bytes.data()+db.offset+y.first*db.stride;
                    const bool sheet=word(vb+42)==0xe99a || word(vb+42)==0x1666;
                    if (dist>(sheet ? 1.44f : .36f)) continue;
                    float la=x.edge.len2(),lb=y.edge.len2();
                    if (la>lb*2.25f || lb>la*2.25f || x.edge.dot(y.edge)<.65f*std::sqrt(la*lb)) continue;
                }
                x.consider(int(j),dist); y.consider(i,dist);
            }
        }
        Batch* probe=nullptr;
        unsigned probes=0;
        for (auto& d:b.draws) if (d.kind==Probe) {probe=&d;++probes;}
        for (unsigned j=0;j<right.size();++j) {
            auto& y=right[j];
            auto& db=b.draws[y.batch];
            const auto* v=b.bytes.data()+db.offset+y.first*db.stride;
            const bool tracked=clouds && db.kind==Particle;
            const bool cloud=tracked && family(db.vs)!=0 && word(v+42)!=0xe99a && word(v+42)!=0x1666;
            if (tracked) ++seen32[family(db.vs)];
            if (!y.clear() || !left[y.mate].clear() || left[y.mate].mate!=int(j)) {
                // Untracked births have no velocity, but the TV camera is known.
                if (cloud) {
                    V h=(ca.project(y.world)+cb.project(y.world))*.5f;
                    if (!(h.z>.5f && h.len2()<1.e8f)) continue;
                    V delta=cb.world(h)-y.center;
                    if (!(delta.len2()<100.f)) continue;
                    auto* dst=edit(b,db)+y.first*db.stride;
                    for (unsigned k=0;k<4;++k) put(dst+k*db.stride,xyz(v+k*db.stride)+delta);
                    ++cameraOnly;
                }
                continue;
            }
            auto& x=left[y.mate];
            V mid=(x.world+y.world)*.5f;
            V clip=(ca.project(mid)+cb.project(mid))*.5f;
            if (!(clip.z>.5f && clip.len2()<1.e8f)) continue;
            V g{};
            if (db.kind==Glow) {
                if (probes!=1) continue;
                const bool stationary=y.best<.000625f && !stoppedPair(y.world);
                if (stationary) {
                    if (!lamps || y.best>.000225f || x.rgb.dot(y.rgb)<.98f) continue;
                    // Hold the fixture in world space, never hold its B screen position.
                    clip=(ca.project(y.world)+cb.project(y.world))*.5f;
                    if (!(clip.z>.5f && clip.len2()<1.e8f)) continue;
                }
                // UV selects a visibility texel, not a stable light ID. Cross-check
                // against the current 3D light and the half-metre depth bias.
                unsigned u=word(v+24),t=word(v+26);
                if (u%128!=64 || t%128!=64 || u>=4096 || t>=4096) continue;
                unsigned slot=(t/128)*32+u/128;
                if (slot>=probe->count || probe->sx!=db.sx || probe->sy!=db.sy) continue;
                V old=xyz(b.bytes.data()+probe->offset+slot*16);
                V expect=y.center*(1.f-.5f/std::sqrt(y.center.len2()));
                if (!((old-expect).len2()<.0004f)) continue;
                g={clip.x/db.sx,clip.y/db.sy,clip.z};
                if (!((g-y.center).len2()<100.f)) continue;
                put(edit(b,*probe)+slot*16,g*(1.f-.5f/std::sqrt(g.len2())));
                ++hits[Probe];
                if (stationary) {
                    ++fixed;
                    for (const auto& l:fixtures) {
                        auto& d=b.draws[l.batch];
                        if (d.sx!=db.sx || d.sy!=db.sy || !((l.center-y.center).len2()<.000025f)) continue;
                        const auto* src=b.bytes.data()+d.offset+l.first*d.stride;
                        auto* dst=edit(b,d)+l.first*d.stride;
                        for (unsigned k=0;k<4;++k) put(dst+k*d.stride,xyz(src+k*d.stride)+(g-y.center));
                        ++halos;
                    }
                }
                for (const auto& l:layers) {
                    auto& d=b.draws[l.batch];
                    if (!l.front || d.sx!=db.sx || d.sy!=db.sy || !((l.center-y.center).len2()<.000025f)) continue;
                    const auto* src=b.bytes.data()+d.offset+l.first*d.stride;
                    auto* dst=edit(b,d)+l.first*d.stride;
                    for (unsigned k=0;k<4;++k) put(dst+k*d.stride,xyz(src+k*d.stride)+(g-y.center));
                    ++hits[Layer];
                }
            } else {
                // Particle c4/c5 holds transposed B VP. Express the half-camera
                // center in that basis. Only the optional cloud path moves births.
                g=cb.world(clip);
                if (!((g-y.center).len2()<100.f)) continue;
            }
            V delta=g-y.center;
            auto* dst=edit(b,db)+y.first*db.stride;
            float scale=1.f;
            if (tracked) ++paired32[family(db.vs)];
            if (cloud) {
                // Interpolate expansion only for uniformly growing/shrinking quads.
                // Keep B orientation, colour, UV, age and all packed fields.
                const auto& da=a.draws[x.batch];
                const auto* u=a.bytes.data()+da.offset+x.first*da.stride;
                V ax=xyz(u+3*da.stride)-xyz(u), ay=xyz(v+3*db.stride)-xyz(v);
                float r=std::sqrt(x.edge.len2()/y.edge.len2());
                if (r>.8f && r<1.25f && std::abs(r-1.f)>.001f && ay.len2()>.000001f &&
                    std::abs(ax.len2()-r*r*ay.len2())<.025f*ay.len2() &&
                    ax.dot(ay)>.95f*r*ay.len2() && x.edge.dot(y.edge)>.95f*r*y.edge.len2()) {
                    scale=(1.f+r)*.5f;
                    ++reshaped;
                }
            }
            for (unsigned k=0;k<4;++k) {
                V p=xyz(v+k*db.stride);
                put(dst+k*db.stride,scale==1.f ? p+delta : g+(p-y.center)*scale);
            }
            ++hits[db.kind];
        }
    }
};


double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t fnv(const void* data, size_t size, uint64_t h = 0xCBF29CE484222325ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

void report_once(const char* what, uint32_t value) {
    static std::vector<std::pair<std::string, uint32_t>> seen;
    for (const auto& s : seen) {
        if (s.first == what && s.second == value) return;
    }
    seen.emplace_back(what, value);
    std::fprintf(stderr, "ttt2: gpu: %s (0x%X) (Metal)\n", what, value);
}

// The title's size in image pixels at `scale`, as gpu/vulkan/renderer.h's scaled().
uint32_t scaled(uint32_t n, float scale) {
    const double v = static_cast<double>(n) * scale;
    const double r = std::round(v);
    return std::fabs(v - r) < 1e-3 ? static_cast<uint32_t>(r) : static_cast<uint32_t>(std::ceil(v));
}

// Address of the level a color/depth buffer view renders to (gpu/vulkan/targets.cpp).
uint32_t view_address(const gx2::Surface& s, uint32_t view_mip) {
    uint32_t address = s.image;
    if (view_mip != 0) {
        address = s.mipmaps;
        if (view_mip > 1) address += s.mip_level_offset[view_mip - 1];
    }
    if (gx2::is_macro_tiled(s.tile_mode) && view_mip < ((s.swizzle >> 16) & 0xFF)) address ^= s.swizzle & 0xFFFF;
    return address;
}

uint32_t strip_swizzle(uint32_t address, uint32_t tile_mode) {
    return gx2::is_macro_tiled(tile_mode) ? address & ~0x700u : address;
}

uint32_t field(uint32_t v, uint32_t shift, uint32_t bits) { return (v & ((1u << bits) - 1)) << shift; }

// The color buffer registers of a surface's level (gpu/vulkan/targets.cpp).
void surface_level_registers(const gx2::Surface& s, uint32_t level, uint32_t& base, uint32_t& size, uint32_t& info) {
    const gx2::SurfaceInfo li = gx2::surface_info(s, level);
    base = view_address(s, level) >> 8;
    size = field(li.pitch / 8 - 1, 0, 10) | field(li.pitch * li.height / 64 - 1, 10, 20);
    const uint32_t type = gx2::surface_format::type(s.format);
    uint32_t number = 0;
    switch (type) {
    case gx2::surface_format::kTypeSnorm: number = 1; break;
    case gx2::surface_format::kTypeUint: number = 4; break;
    case gx2::surface_format::kTypeSint: number = 5; break;
    case gx2::surface_format::kTypeSrgb: number = 6; break;
    case gx2::surface_format::kTypeFloat: number = 7; break;
    default: break;
    }
    info = field(s.format & 0x3F, 2, 6) | field(li.tile_mode, 8, 4) | field(number, 12, 3);
}

uint32_t db_format_of(uint32_t format) {
    switch (format) {
    case gx2::surface_format::kUnormR16: return 1;
    case gx2::surface_format::kFloatR32: return 6;
    case gx2::surface_format::kFloatD24S8: return 5;
    case gx2::surface_format::kFloatX8X24: return 7;
    default: return 3;
    }
}

// The Vulkan format the shared rules chose, as Metal's (MoltenVK's mapping, for the formats GX2 surfaces use).
MTLPixelFormat metal_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: return MTLPixelFormatR8Unorm;
    case VK_FORMAT_R8_SNORM: return MTLPixelFormatR8Snorm;
    case VK_FORMAT_R8_UINT: return MTLPixelFormatR8Uint;
    case VK_FORMAT_R8_SINT: return MTLPixelFormatR8Sint;
    case VK_FORMAT_R8_SRGB: return MTLPixelFormatR8Unorm_sRGB;
    case VK_FORMAT_R8G8_UNORM: return MTLPixelFormatRG8Unorm;
    case VK_FORMAT_R8G8_SNORM: return MTLPixelFormatRG8Snorm;
    case VK_FORMAT_R8G8_UINT: return MTLPixelFormatRG8Uint;
    case VK_FORMAT_R8G8_SINT: return MTLPixelFormatRG8Sint;
    case VK_FORMAT_R8G8_SRGB: return MTLPixelFormatRG8Unorm_sRGB;
    case VK_FORMAT_B5G6R5_UNORM_PACK16: return MTLPixelFormatB5G6R5Unorm;
    case VK_FORMAT_A1R5G5B5_UNORM_PACK16: return MTLPixelFormatA1BGR5Unorm;
    case VK_FORMAT_R4G4B4A4_UNORM_PACK16: return MTLPixelFormatABGR4Unorm;
    case VK_FORMAT_R16_UNORM: return MTLPixelFormatR16Unorm;
    case VK_FORMAT_R16_SNORM: return MTLPixelFormatR16Snorm;
    case VK_FORMAT_R16_UINT: return MTLPixelFormatR16Uint;
    case VK_FORMAT_R16_SINT: return MTLPixelFormatR16Sint;
    case VK_FORMAT_R16_SFLOAT: return MTLPixelFormatR16Float;
    case VK_FORMAT_R32_UINT: return MTLPixelFormatR32Uint;
    case VK_FORMAT_R32_SINT: return MTLPixelFormatR32Sint;
    case VK_FORMAT_R32_SFLOAT: return MTLPixelFormatR32Float;
    case VK_FORMAT_R16G16_UNORM: return MTLPixelFormatRG16Unorm;
    case VK_FORMAT_R16G16_SNORM: return MTLPixelFormatRG16Snorm;
    case VK_FORMAT_R16G16_UINT: return MTLPixelFormatRG16Uint;
    case VK_FORMAT_R16G16_SINT: return MTLPixelFormatRG16Sint;
    case VK_FORMAT_R16G16_SFLOAT: return MTLPixelFormatRG16Float;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return MTLPixelFormatRG11B10Float;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLPixelFormatRGB10A2Unorm;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return MTLPixelFormatRGB10A2Uint;
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLPixelFormatRGBA8Unorm;
    case VK_FORMAT_R8G8B8A8_SNORM: return MTLPixelFormatRGBA8Snorm;
    case VK_FORMAT_R8G8B8A8_UINT: return MTLPixelFormatRGBA8Uint;
    case VK_FORMAT_R8G8B8A8_SINT: return MTLPixelFormatRGBA8Sint;
    case VK_FORMAT_R8G8B8A8_SRGB: return MTLPixelFormatRGBA8Unorm_sRGB;
    case VK_FORMAT_R32G32_UINT: return MTLPixelFormatRG32Uint;
    case VK_FORMAT_R32G32_SINT: return MTLPixelFormatRG32Sint;
    case VK_FORMAT_R32G32_SFLOAT: return MTLPixelFormatRG32Float;
    case VK_FORMAT_R16G16B16A16_UNORM: return MTLPixelFormatRGBA16Unorm;
    case VK_FORMAT_R16G16B16A16_SNORM: return MTLPixelFormatRGBA16Snorm;
    case VK_FORMAT_R16G16B16A16_UINT: return MTLPixelFormatRGBA16Uint;
    case VK_FORMAT_R16G16B16A16_SINT: return MTLPixelFormatRGBA16Sint;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLPixelFormatRGBA16Float;
    case VK_FORMAT_R32G32B32A32_UINT: return MTLPixelFormatRGBA32Uint;
    case VK_FORMAT_R32G32B32A32_SINT: return MTLPixelFormatRGBA32Sint;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return MTLPixelFormatRGBA32Float;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return MTLPixelFormatBC1_RGBA;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return MTLPixelFormatBC1_RGBA_sRGB;
    case VK_FORMAT_BC2_UNORM_BLOCK: return MTLPixelFormatBC2_RGBA;
    case VK_FORMAT_BC2_SRGB_BLOCK: return MTLPixelFormatBC2_RGBA_sRGB;
    case VK_FORMAT_BC3_UNORM_BLOCK: return MTLPixelFormatBC3_RGBA;
    case VK_FORMAT_BC3_SRGB_BLOCK: return MTLPixelFormatBC3_RGBA_sRGB;
    case VK_FORMAT_BC4_UNORM_BLOCK: return MTLPixelFormatBC4_RUnorm;
    case VK_FORMAT_BC4_SNORM_BLOCK: return MTLPixelFormatBC4_RSnorm;
    case VK_FORMAT_BC5_UNORM_BLOCK: return MTLPixelFormatBC5_RGUnorm;
    case VK_FORMAT_BC5_SNORM_BLOCK: return MTLPixelFormatBC5_RGSnorm;
    // Depth: Apple GPUs have no 24-bit depth; the shared rules already pick 32-bit float for it.
    case VK_FORMAT_D16_UNORM: return MTLPixelFormatDepth16Unorm;
    case VK_FORMAT_D32_SFLOAT: return MTLPixelFormatDepth32Float;
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return MTLPixelFormatDepth32Float_Stencil8;
    default: return MTLPixelFormatInvalid;
    }
}

bool has_stencil(MTLPixelFormat f) { return f == MTLPixelFormatDepth32Float_Stencil8; }

bool is_integer(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
    case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint: case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint:
    case MTLPixelFormatRGB10A2Uint:
        return true;
    default: return false;
    }
}

MTLBlendFactor blend_factor(uint32_t f) {
    switch (f) {
    case 0: return MTLBlendFactorZero;
    case 1: return MTLBlendFactorOne;
    case 2: return MTLBlendFactorSourceColor;
    case 3: return MTLBlendFactorOneMinusSourceColor;
    case 4: return MTLBlendFactorSourceAlpha;
    case 5: return MTLBlendFactorOneMinusSourceAlpha;
    case 6: return MTLBlendFactorDestinationAlpha;
    case 7: return MTLBlendFactorOneMinusDestinationAlpha;
    case 8: return MTLBlendFactorDestinationColor;
    case 9: return MTLBlendFactorOneMinusDestinationColor;
    case 10: return MTLBlendFactorSourceAlphaSaturated;
    case 13: return MTLBlendFactorBlendColor;
    case 14: return MTLBlendFactorOneMinusBlendColor;
    case 15: return MTLBlendFactorSource1Color;
    case 16: return MTLBlendFactorOneMinusSource1Color;
    case 17: return MTLBlendFactorSource1Alpha;
    case 18: return MTLBlendFactorOneMinusSource1Alpha;
    case 19: return MTLBlendFactorBlendAlpha;
    case 20: return MTLBlendFactorOneMinusBlendAlpha;
    default:
        report_once("unsupported blend factor", f);
        return MTLBlendFactorOne;
    }
}

MTLBlendOperation blend_op(uint32_t f) {
    switch (f) {
    case 1: return MTLBlendOperationSubtract;
    case 2: return MTLBlendOperationMin;
    case 3: return MTLBlendOperationMax;
    case 4: return MTLBlendOperationReverseSubtract;
    default: return MTLBlendOperationAdd;
    }
}

// ---------------------------------------------------------------- texture resources (gpu/vulkan/textures.cpp)

struct Resource {
    uint32_t dim, tile_mode, width, height, depth, format, base, mips, base_level, last_level, first_slice, last_slice;
    uint32_t pitch;
    bool depth_tiles;
    uint32_t sel[4];
};

Resource decode_resource(const uint32_t* w) {
    Resource r{};
    r.dim = w[0] & 7;
    r.tile_mode = (w[0] >> 3) & 0xF;
    r.depth_tiles = (w[0] >> 7) & 1;
    r.width = ((w[0] >> 19) & 0x1FFF) + 1;
    r.pitch = (((w[0] >> 8) & 0x7FF) + 1) * 8;
    r.height = (w[1] & 0x1FFF) + 1;
    r.depth = ((w[1] >> 13) & 0x1FFF) + 1;
    r.format = vk::texture_surface_format(w[1], w[4]);
    r.base = w[2] << 8;
    r.mips = w[3] << 8;
    for (int i = 0; i < 4; ++i) r.sel[i] = (w[4] >> (16 + 3 * i)) & 7;
    r.base_level = (w[4] >> 28) & 0xF;
    r.last_level = w[5] & 0xF;
    r.first_slice = (w[5] >> 4) & 0x1FFF;
    r.last_slice = (w[5] >> 17) & 0x1FFF;
    if (r.dim == gx2::kDim1D || r.dim == gx2::kDim1DArray) r.height = 1;
    if (r.dim == gx2::kDimCube) r.depth *= 6;
    if (r.dim == gx2::kDim1D || r.dim == gx2::kDim2D || r.dim == gx2::kDim2DMsaa) r.depth = 1;
    if (r.dim == gx2::kDim2DMsaa || r.dim == gx2::kDim2DMsaaArray) r.last_level = 0;
    return r;
}

gx2::Surface surface_of(const Resource& r) {
    gx2::Surface s{};
    s.dim = r.dim == gx2::kDim2DMsaa ? gx2::kDim2D : r.dim == gx2::kDim2DMsaaArray ? gx2::kDim2DArray : r.dim;
    s.width = r.width;
    s.height = r.height;
    s.depth = r.depth;
    s.mip_levels = r.last_level + 1;
    s.format = r.format;
    s.use = gx2::surface_use::kTexture | (r.depth_tiles ? gx2::surface_use::kDepthBuffer : 0);
    s.tile_mode = r.tile_mode;
    s.swizzle = gx2::is_macro_tiled(r.tile_mode) ? (r.base & 0x700) : 0;
    s.image = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
    s.mipmaps = gx2::is_macro_tiled(r.tile_mode) ? r.mips & ~0x700u : r.mips;
    gx2::calc_surface_size_and_alignment(s);
    if (r.tile_mode <= 1 && r.pitch > s.pitch) {
        const uint32_t slices = r.dim == gx2::kDimCube ? std::max(6u, r.depth) : std::max(1u, r.depth);
        const uint32_t bpp = gx2::surface_info(s, 0).bpp;
        s.image_size = std::max<uint32_t>(s.image_size, r.pitch * r.height * slices * (bpp / 8));
        s.pitch = r.pitch;
    }
    return s;
}

MTLTextureType texture_type(uint32_t dim) {
    switch (dim) {
    case gx2::kDim1D: return MTLTextureType1D;
    case gx2::kDim3D: return MTLTextureType3D;
    case gx2::kDimCube: return MTLTextureTypeCube;
    case gx2::kDim1DArray: return MTLTextureType1DArray;
    case gx2::kDim2DArray: case gx2::kDim2DMsaaArray: return MTLTextureType2DArray;
    default: return MTLTextureType2D;
    }
}

MTLTextureSwizzle swizzle_of(const vk::FormatInfo& f, uint32_t sel) {
    const auto from_vk = [](VkComponentSwizzle c, MTLTextureSwizzle identity) {
        switch (c) {
        case VK_COMPONENT_SWIZZLE_R: return MTLTextureSwizzleRed;
        case VK_COMPONENT_SWIZZLE_G: return MTLTextureSwizzleGreen;
        case VK_COMPONENT_SWIZZLE_B: return MTLTextureSwizzleBlue;
        case VK_COMPONENT_SWIZZLE_A: return MTLTextureSwizzleAlpha;
        case VK_COMPONENT_SWIZZLE_ZERO: return MTLTextureSwizzleZero;
        case VK_COMPONENT_SWIZZLE_ONE: return MTLTextureSwizzleOne;
        default: return identity;
        }
    };
    static constexpr MTLTextureSwizzle kRgba[] = {MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue,
                                                  MTLTextureSwizzleAlpha};
    switch (sel) {
    case 0: return from_vk(f.swizzle.r, kRgba[0]);
    case 1: return from_vk(f.swizzle.g, kRgba[1]);
    case 2: return from_vk(f.swizzle.b, kRgba[2]);
    case 3: return from_vk(f.swizzle.a, kRgba[3]);
    case 4: return MTLTextureSwizzleZero;
    default: return MTLTextureSwizzleOne;
    }
}

// ---------------------------------------------------------------- shader cache (gpu/vulkan/draw.cpp's)

std::filesystem::path cache_directory() {
    static const std::filesystem::path dir = [] {
        std::filesystem::path d;
        if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) d = x;
        else if (const char* h = std::getenv("HOME")) d = std::filesystem::path(h) / ".cache";
        else return std::filesystem::path();
        d /= "ttt2";
        std::error_code ec;
        std::filesystem::create_directories(d / "spirv", ec);
        std::filesystem::create_directories(d / "msl", ec);
        return d;
    }();
    return dir;
}

std::vector<uint32_t> load_cached_spirv(uint64_t key) {
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.spv", static_cast<unsigned long long>(key));
    std::ifstream in(cache_directory() / "spirv" / name, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() < 20 || in.tellg() % 4 != 0) return {};
    std::vector<uint32_t> code(static_cast<size_t>(in.tellg()) / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(code.size() * 4));
    return in && code[0] == 0x07230203u ? code : std::vector<uint32_t>{};
}

// Background utility-QoS shader disk cache writer (used only when NFS_THREAD_QOS=1).
struct ShaderDiskWriter {
    struct Entry {
        std::filesystem::path path;
        std::string data;
    };
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Entry> queue;
    bool started = false;

    void enqueue(std::filesystem::path path, std::string data) {
        std::lock_guard lock(mutex);
        if (!started) {
            started = true;
            std::thread([this] { run(); }).detach();
        }
        if (queue.size() >= 256) return;
        queue.push_back({std::move(path), std::move(data)});
        cv.notify_one();
    }

    void run() {
        cafe_set_thread_name("shader cache");
        cafe_set_thread_qos("shader cache", CafeThreadQos::kUtility);
        for (;;) {
            Entry e;
            {
                std::unique_lock lock(mutex);
                cv.wait(lock, [this] { return !queue.empty(); });
                e = std::move(queue.front());
                queue.pop_front();
            }
            std::error_code ec;
            auto tmp = e.path;
            tmp += ".tmp";
            {
                std::ofstream out(tmp, std::ios::binary);
                if (!out.write(e.data.data(), static_cast<std::streamsize>(e.data.size()))) continue;
            }
            std::filesystem::rename(tmp, e.path, ec);
            if (ec) std::filesystem::remove(tmp, ec);
        }
    }
};

ShaderDiskWriter& shader_disk_writer() {
    static ShaderDiskWriter* w = new ShaderDiskWriter{};
    return *w;
}

void store_cached_spirv(uint64_t key, const std::vector<uint32_t>& code) {
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.spv", static_cast<unsigned long long>(key));
    const auto path = cache_directory() / "spirv" / name;
    if (cafe_thread_qos_enabled()) {
        std::string bytes(reinterpret_cast<const char*>(code.data()), code.size() * 4);
        shader_disk_writer().enqueue(path, std::move(bytes));
        return;
    }
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(code.data()), static_cast<std::streamsize>(code.size() * 4));
}

// NFS_METAL_SPIRV_OPT=1: optimized SPIR-V (own disk-cache keys).
bool spirv_optimized() {
    static const bool on = std::getenv("NFS_METAL_SPIRV_OPT") != nullptr;
    return on;
}

std::vector<uint32_t> compile_spirv(shaderc_compiler_t compiler, bool vertex, const std::string& glsl, uint64_t hash) {
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    shaderc_compile_options_set_optimization_level(
        options, spirv_optimized() ? shaderc_optimization_level_performance : shaderc_optimization_level_zero);
    shaderc_compilation_result_t result =
        shaderc_compile_into_spv(compiler, glsl.data(), glsl.size(), vertex ? shaderc_vertex_shader : shaderc_fragment_shader,
                                 vertex ? "vs" : "ps", "main", options);
    shaderc_compile_options_release(options);
    std::vector<uint32_t> spirv;
    if (shaderc_result_get_compilation_status(result) == shaderc_compilation_status_success) {
        const auto* bytes = reinterpret_cast<const uint32_t*>(shaderc_result_get_bytes(result));
        spirv.assign(bytes, bytes + shaderc_result_get_length(result) / 4);
    } else {
        std::fprintf(stderr, "ttt2: gpu: cannot compile %s %016llx (Metal):\n%s\n", vertex ? "vs" : "ps",
                     static_cast<unsigned long long>(hash), shaderc_result_get_error_message(result));
    }
    shaderc_result_release(result);
    return spirv;
}

// SPIR-V -> MSL with our binding layout as Metal indices (latte/shader_abi.h): buffer 0 the draw constants,
// buffer 1 the stage's uniform registers, texture/sampler n the stage's slot n. `points`: the vertex stage
// writes the point size (only allowed for point pipelines).
std::string spirv_to_msl(const std::vector<uint32_t>& spirv, bool vertex, bool points, std::string& entry) {
    spvc_context ctx = nullptr;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) return {};
    std::string out;
    spvc_parsed_ir ir = nullptr;
    spvc_compiler comp = nullptr;
    spvc_compiler_options opts = nullptr;
    const SpvExecutionModel model = vertex ? SpvExecutionModelVertex : SpvExecutionModelFragment;
    if (spvc_context_parse_spirv(ctx, spirv.data(), spirv.size(), &ir) == SPVC_SUCCESS &&
        spvc_context_create_compiler(ctx, SPVC_BACKEND_MSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) == SPVC_SUCCESS &&
        spvc_compiler_create_compiler_options(comp, &opts) == SPVC_SUCCESS) {
        spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_MSL_VERSION, SPVC_MAKE_MSL_VERSION(3, 1, 0));
        spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, SPVC_TRUE); // (as MoltenVK)
        spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_MSL_ENABLE_POINT_SIZE_BUILTIN, points ? SPVC_TRUE : SPVC_FALSE);
        spvc_compiler_install_compiler_options(comp, opts);
        const auto bind = [&](uint32_t binding, uint32_t buffer, uint32_t texture, uint32_t sampler) {
            spvc_msl_resource_binding_2 b;
            spvc_msl_resource_binding_init_2(&b);
            b.stage = model;
            b.desc_set = 0;
            b.binding = binding;
            b.msl_buffer = buffer;
            b.msl_texture = texture;
            b.msl_sampler = sampler;
            spvc_compiler_msl_add_resource_binding_2(comp, &b);
        };
        bind(abi::kDrawConstantsBinding, 0, 0, 0);
        bind(vertex ? abi::kVsRegistersBinding : abi::kPsRegistersBinding, 1, 0, 0);
        for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
            bind((vertex ? abi::kVsTextureBinding : abi::kPsTextureBinding) + slot, 0, slot, slot);
        }
        const char* source = nullptr;
        if (spvc_compiler_compile(comp, &source) == SPVC_SUCCESS && source != nullptr) {
            out = source;
            entry = spvc_compiler_get_cleansed_entry_point_name(comp, "main", model);
        } else {
            std::fprintf(stderr, "ttt2: gpu: SPIRV-Cross: %s\n", spvc_context_get_last_error_string(ctx));
        }
    }
    spvc_context_destroy(ctx);
    return out;
}

// ---------------------------------------------------------------- state

// A color or depth buffer the GPU renders into (gpu/vulkan/renderer.h's Target, growing per milestone).
struct Target {
    uint32_t address = 0, format = 0, pitch = 0, height = 0, tile_mode = 0, base_reg = 0;
    bool depth = false;
    bool ever_drawn = false, cube_face = false, drc_observed = false;
    mutable bool cube_depth = false, shared_depth = false;
    float scale_x = 1, scale_y = 1;
    id<MTLTexture> texture = nil;
    Target* copy_peer = nullptr;        // an exclusive pair, with one original allocation held in reserve
    id<MTLTexture> copy_spare = nil;
    int shadow_band = -1;
    bool band_live = false;             // the atlas holds this target's current pixels
    uint64_t written = 0, overwritten = 0;
    mutable uint64_t sampled_in_pass = 0; // direct texture reads, for learning wide pass transitions
    uint32_t end = 0;
    bool pending_clear = false;
    bool clear_depth = false, clear_stencil = false;
    MTLClearColor clear_color{};
    double clear_depth_value = 1;
    uint32_t clear_stencil_value = 0;
    std::unordered_map<uint32_t, id<MTLTexture>> views; // the image read as another format of its size
    bool write_back = false;        // small and stored as in guest memory: copied back after it is drawn
    bool write_back_queued = false;
};

struct Attachments {
    std::array<Target*, 8> colors{};
    Target* depth = nullptr;
    bool operator==(const Attachments&) const = default;

    std::array<uint32_t, 2> extent() const {
        std::array<uint32_t, 2> size{UINT32_MAX, UINT32_MAX};
        const auto include = [&](Target* t) {
            if (!t) return;
            size[0] = std::min<uint32_t>(size[0], t->texture.width);
            size[1] = std::min<uint32_t>(size[1], t->texture.height);
        };
        for (Target* t : colors) include(t);
        include(depth);
        if (size[0] == UINT32_MAX) return {1, 1};
        return size;
    }

    // Metal fixes both the attachment slots and the render area for the lifetime of an encoder.
    bool can_extend(const Attachments& smaller, uint64_t previous_pass = 0) const {
        const auto slot_ok = [previous_pass](Target* physical, Target* logical) {
            if (logical) return physical == logical;
            return !physical || (!physical->pending_clear &&
                                 (!previous_pass || physical->sampled_in_pass != previous_pass));
        };
        if (!slot_ok(depth, smaller.depth)) return false;
        for (size_t i = 0; i < colors.size(); ++i) {
            if (!slot_ok(colors[i], smaller.colors[i])) return false;
        }
        const auto size = extent();
        return size[0] >= 1024 && size == smaller.extent();
    }
};

struct Texture {
    std::array<uint32_t, 7> words{};
    id<MTLTexture> texture = nil; // the image
    id<MTLTexture> view = nil;    // with the resource's component selects, levels and slices
    uint32_t memory[2][2] = {};
    std::array<uint32_t, 14> level_address{};
    uint64_t loaded = 0, hash = 0;
    uint64_t used_cb = 0; // the command buffer (submitted_ + 1 then) that last read or wrote `texture`
    // Per (level, slice) copied from a target: which target and its `written` stamp then (copy only what changed).
    std::vector<std::pair<const void*, uint64_t>> slice_from;
    id<MTLTexture> slice_image = nil;
    uint64_t cubeEpoch30 = 0, cubeLoad30 = 0;
    bool cubeWhole30 = false;
    bool dirty = true;
    const Target* source = nullptr;
    float scale_x = 1, scale_y = 1;
    id<MTLTexture> direct = nil;      // a depth buffer sampled as is
    id<MTLTexture> direct_root = nil; // root parent MTLTexture of `direct` (avoids per-draw parentTexture objc_msgSend)
    id<MTLTexture> stack = nil;       // depth buffers that follow each other in memory, as one image
    bool alias = false;               // `direct` is a render target sampled in place (no copy)
};

struct Shader {
    bool reads_frag_coord = false;
    TranslatedShader info;
    std::vector<uint32_t> spirv;
    uint64_t glsl_hash = 0;
    ProofReason original_reason = ProofReason::NoRegisters, selected_reason = ProofReason::NoRegisters;
    uint64_t replay_draw_count = 0;
    ReplayRows replay_live;
    id<MTLFunction> function[2] = {nil, nil}; // [points]: made on first use
    bool failed[2] = {false, false};
};

struct PipelineKey {
    const Shader* vs;
    const Shader* ps;
    uint32_t colors[8]; // MTLPixelFormat
    uint32_t depth;
    uint32_t color_count;
    uint32_t blend[8];
    uint32_t write_mask;
    uint32_t topology_class;
    uint32_t discard;
};

// Draws the scan buffer into the window's drawable, letterboxed.
const char* kPresentSource = R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
vertex V present_vs(uint id [[vertex_id]]) {
    const float2 p = float2((id << 1) & 2, id & 2);
    V o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
// NFS_SHARPEN=0..1: AMD FSR1 RCAS (contrast-adaptive sharpening, no ringing on HUD edges), as the Vulkan present.
fragment float4 present_fs(V in [[stage_in]], texture2d<float> scan [[texture(0)]], sampler s [[sampler(0)]],
                           constant float& sharpness [[buffer(0)]]) {
    const float3 e = scan.sample(s, in.uv).rgb;
    if (sharpness <= 0.0) return float4(e, 1.0);
    const float2 inv = 1.0 / float2(scan.get_width(), scan.get_height());
    const float3 b = scan.sample(s, clamp(in.uv + float2(0.0, -inv.y), 0.0, 1.0)).rgb;
    const float3 d = scan.sample(s, clamp(in.uv + float2(-inv.x, 0.0), 0.0, 1.0)).rgb;
    const float3 f = scan.sample(s, clamp(in.uv + float2(inv.x, 0.0), 0.0, 1.0)).rgb;
    const float3 h = scan.sample(s, clamp(in.uv + float2(0.0, inv.y), 0.0, 1.0)).rgb;
    const float3 mn = min(min(b, d), min(f, h)), mx = max(max(b, d), max(f, h));
    const float3 mn2 = min(mn, e), mx2 = max(mx, e);
    const float3 hit_min = mn2 / (4.0 * mx2 + 1e-5);
    const float3 hit_max = (1.0 - mx2) / (4.0 * mn2 - 4.0 - 1e-5);
    const float3 lobe_rgb = max(-hit_min, hit_max);
    const float lobe = max(-0.1875, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * sharpness;
    return float4(clamp((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 0.0, 1.0), 1.0);
}

// NFS_AA=fxaa: FXAA 3.11 Quality at render resolution (before upscaling), as the Vulkan present's compute pass.
// Reads the game's TV target, writes the scan image.
float fxaa_luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }
float fxaa_l(texture2d<float, access::sample> t, sampler s, float2 p) { return fxaa_luma(t.sample(s, p, level(0)).rgb); }
kernel void fxaa_cs(texture2d<float, access::sample> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]],
                    sampler smp [[sampler(0)]], constant uint4& size [[buffer(0)]], uint2 xy [[thread_position_in_grid]]) {
    if (xy.x >= size.x || xy.y >= size.y) return;
    const float2 inv = 1.0 / float2(size.zw);
    const float2 uv = (float2(xy) + 0.5) * inv;
    const float3 rgb_m = src.sample(smp, uv, level(0)).rgb;
    const float lm = fxaa_luma(rgb_m);
    const float ln = fxaa_l(src, smp, uv + float2(0.0, -inv.y)), ls = fxaa_l(src, smp, uv + float2(0.0, inv.y));
    const float lw = fxaa_l(src, smp, uv + float2(-inv.x, 0.0)), le = fxaa_l(src, smp, uv + float2(inv.x, 0.0));
    const float lmin = min(lm, min(min(ln, ls), min(lw, le))), lmax = max(lm, max(max(ln, ls), max(lw, le)));
    const float lrange = lmax - lmin;
    if (lrange < max(0.0833, lmax * 0.166)) { dst.write(float4(rgb_m, 1.0), xy); return; }
    const float lnw = fxaa_l(src, smp, uv + float2(-inv.x, -inv.y)), lne = fxaa_l(src, smp, uv + float2(inv.x, -inv.y));
    const float lsw = fxaa_l(src, smp, uv + float2(-inv.x, inv.y)), lse = fxaa_l(src, smp, uv + float2(inv.x, inv.y));
    const float lns = ln + ls, lwe = lw + le;
    const float edge_h = abs(-2.0 * lw + lnw + lsw) + abs(-2.0 * lm + lns) * 2.0 + abs(-2.0 * le + lne + lse);
    const float edge_v = abs(-2.0 * ln + lnw + lne) + abs(-2.0 * lm + lwe) * 2.0 + abs(-2.0 * ls + lsw + lse);
    const bool horiz = edge_h >= edge_v;
    const float l1 = horiz ? ln : lw, l2 = horiz ? ls : le;
    const float g1 = abs(l1 - lm), g2 = abs(l2 - lm);
    const bool first_steep = g1 >= g2;
    const float g_scaled = 0.25 * max(g1, g2);
    float step_len = horiz ? inv.y : inv.x;
    float l_local_avg;
    if (first_steep) { step_len = -step_len; l_local_avg = 0.5 * (l1 + lm); }
    else l_local_avg = 0.5 * (l2 + lm);
    float2 cur = uv;
    if (horiz) cur.y += step_len * 0.5; else cur.x += step_len * 0.5;
    const float2 off = horiz ? float2(inv.x, 0.0) : float2(0.0, inv.y);
    const float steps[5] = {1.0, 1.5, 2.0, 4.0, 12.0};
    float2 uv1 = cur - off, uv2 = cur + off;
    float d1 = fxaa_l(src, smp, uv1) - l_local_avg, d2 = fxaa_l(src, smp, uv2) - l_local_avg;
    bool done1 = abs(d1) >= g_scaled, done2 = abs(d2) >= g_scaled;
    for (int i = 0; i < 5 && !(done1 && done2); ++i) {
        if (!done1) { uv1 -= off * steps[i]; d1 = fxaa_l(src, smp, uv1) - l_local_avg; done1 = abs(d1) >= g_scaled; }
        if (!done2) { uv2 += off * steps[i]; d2 = fxaa_l(src, smp, uv2) - l_local_avg; done2 = abs(d2) >= g_scaled; }
    }
    const float dist1 = horiz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    const float dist2 = horiz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    const bool dir1 = dist1 < dist2;
    const float dist_min = min(dist1, dist2), span = max(dist1 + dist2, 1e-6);
    const bool good_span = ((dir1 ? d1 : d2) < 0.0) != (lm < l_local_avg);
    const float pix_off = good_span ? (0.5 - dist_min / span) : 0.0;
    const float l_avg = (2.0 * (lns + lwe) + (lnw + lne + lsw + lse)) * (1.0 / 12.0);
    const float sub1 = clamp(abs(l_avg - lm) / lrange, 0.0, 1.0);
    const float sub2 = (-2.0 * sub1 + 3.0) * sub1 * sub1;
    const float final_off = max(pix_off, sub2 * sub2 * 0.50);
    float2 fuv = uv;
    if (horiz) fuv.y += final_off * step_len; else fuv.x += final_off * step_len;
    dst.write(float4(src.sample(smp, fuv, level(0)).rgb, 1.0), xy);
}
)";

#if __has_include(<MetalFX/MetalFX.h>)
id<MTLTexture> make_private_tex(id<MTLDevice> dev, MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = usage;
    return [dev newTextureWithDescriptor:td];
}

bool blit_copy_2d(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst, uint32_t w, uint32_t h) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return false;
    [blit copyFromTexture:src
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                toTexture:dst
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    return true;
}

#endif

#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
struct MvUniforms {
    float row0[4];
    float row1[4];
    float row2[4];
    float row3[4];
    uint32_t width;
    uint32_t height;
    uint32_t clip_space_dx;
    uint32_t depth_reversed;
    float near_plane;
    float far_plane;
    float near_damp;
    uint32_t src_height;
};

// 4x4 matrix inverse in double precision (Gauss-Jordan with partial pivoting).
bool invert_mat4(const float src[16], double inv[16]) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = static_cast<double>(src[r * 4 + c]);
        a[r][4 + r] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double best = std::fabs(a[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const double v = std::fabs(a[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = 0; c < 8; ++c) std::swap(a[col][c], a[piv][c]);
        }
        const double inv_p = 1.0 / a[col][col];
        for (int c = col; c < 8; ++c) a[col][c] *= inv_p;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            if (f == 0.0) continue;
            for (int c = col; c < 8; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) inv[r * 4 + c] = a[r][4 + c];
    }
    return true;
}

// Row-vector reprojection matrix M = inv(cur_vp) * prev_vp so prev_clip = cur_clip * M.
bool build_reproj_matrix(const float cur_vp[16], const float prev_vp[16], MvUniforms& u) {
    double inv_cur[16];
    if (!invert_mat4(cur_vp, inv_cur)) return false;
    float out[16];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += inv_cur[r * 4 + k] * static_cast<double>(prev_vp[k * 4 + c]);
            if (!std::isfinite(s)) return false;
            out[r * 4 + c] = static_cast<float>(s);
        }
    }
    std::memcpy(u.row0, &out[0], 16);
    std::memcpy(u.row1, &out[4], 16);
    std::memcpy(u.row2, &out[8], 16);
    std::memcpy(u.row3, &out[12], 16);
    return true;
}

static const char* kInterpShadersMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MvUniforms {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
    uint width;
    uint height;
    uint clip_space_dx;
    uint depth_reversed;
    float near_plane;
    float far_plane;
    float near_damp;
    uint src_height;
};

vertex float4 nfs_depth_vs(uint vid [[vertex_id]]) {
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    return float4(p, 0.0f, 1.0f);
}

fragment float4 nfs_resample_fs(float4 pos [[position]],
                                texture2d<float, access::sample> src [[texture(0)]],
                                constant float2& inv_dst [[buffer(0)]]) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    return src.sample(lin, pos.xy * inv_dst);
}

struct DepthOut {
    float d [[depth(any)]];
};

fragment DepthOut nfs_depth_fs(float4 pos [[position]],
                               depth2d<float, access::read> src_depth [[texture(0)]],
                               constant MvUniforms& u [[buffer(0)]]) {
    const uint sw = src_depth.get_width();
    const uint sh = src_depth.get_height();
    const uint full_h = max(u.src_height, 1u);
    const uint sx = min(uint(pos.x * float(sw) / max(1.0f, float(u.width))), sw - 1u);
    float d = 1.0f;
    if (sh < full_h && (full_h - sh) <= 64u) {
        // NFS MW U renders 704 active rows centered in a 720-row scan buffer (8-line bars).
        const float src_y = pos.y * float(full_h) / max(1.0f, float(u.height));
        const float bar = float(full_h - sh) * 0.5f;
        const int sy = int(floor(src_y - bar));
        if (sy >= 0 && sy < int(sh)) d = src_depth.read(uint2(sx, uint(sy)));
    } else {
        const uint sy = min(uint(pos.y * float(sh) / max(1.0f, float(u.height))), sh - 1u);
        d = src_depth.read(uint2(sx, sy));
    }
    DepthOut o;
    o.d = saturate(d);
    return o;
}

kernel void nfs_mv_cs(depth2d<float, access::read> depth_tex [[texture(0)]],
                      texture2d<float, access::write> motion_tex [[texture(1)]],
                      constant MvUniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    const float d = depth_tex.read(gid);
    const float u_cur = (float(gid.x) + 0.5f) / float(u.width);
    const float v_cur = (float(gid.y) + 0.5f) / float(u.height);
    const float ndc_x = u_cur * 2.0f - 1.0f;
    const float ndc_y = 1.0f - v_cur * 2.0f;
    const float ndc_z = (u.clip_space_dx != 0u) ? d : (d * 2.0f - 1.0f);
    const float4 prev_clip = u.row0 * ndc_x + u.row1 * ndc_y + u.row2 * ndc_z + u.row3;
    float2 mv = float2(0.0f);
    if (abs(prev_clip.w) > 1e-6f) {
        const float2 prev_ndc = prev_clip.xy / prev_clip.w;
        const float prev_u = prev_ndc.x * 0.5f + 0.5f;
        const float prev_v = 0.5f - prev_ndc.y * 0.5f;
        // MetalFX backward motion vectors in pixels: previous_pixel - current_pixel.
        mv = float2((prev_u - u_cur) * float(u.width), (prev_v - v_cur) * float(u.height));
        const float2 lim = float2(float(u.width), float(u.height));
        mv = clamp(mv, -lim, lim);
        if (!isfinite(mv.x) || !isfinite(mv.y)) mv = float2(0.0f);
    }
    if (u.near_damp > 0.0f) {
        const float d_std = (u.depth_reversed != 0u) ? (1.0f - d) : d;
        const float n = u.near_plane;
        const float f = u.far_plane;
        float z_view;
        if (u.clip_space_dx != 0u) {
            z_view = (n * f) / max(1e-5f, f - d_std * (f - n));
        } else {
            const float z_ndc = d_std * 2.0f - 1.0f;
            z_view = (2.0f * n * f) / max(1e-5f, f + n - z_ndc * (f - n));
        }
        // Smoothly damp false radial camera MVs on the chase-cam player car (z <= near_damp m)
        // from 0 at <= 0.70*near_damp up to 1 at >= near_damp.
        mv *= smoothstep(u.near_damp * 0.70f, u.near_damp, z_view);
    }
    motion_tex.write(float4(mv, 0.0f, 0.0f), gid);
}
)MSL";

void copy_or_resample_2d(id<MTLCommandBuffer> cb, id<MTLRenderPipelineState> resample_pso, id<MTLTexture> src,
                         id<MTLTexture> dst) {
    if (src.width == dst.width && src.height == dst.height) {
        blit_copy_2d(cb, src, dst, static_cast<uint32_t>(dst.width), static_cast<uint32_t>(dst.height));
        return;
    }
    if (resample_pso == nil) return;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = dst;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> ren = [cb renderCommandEncoderWithDescriptor:rpd];
    [ren setRenderPipelineState:resample_pso];
    [ren setFragmentTexture:src atIndex:0];
    const float inv_dst[2] = {1.0f / static_cast<float>(dst.width), 1.0f / static_cast<float>(dst.height)};
    [ren setFragmentBytes:inv_dst length:sizeof(inv_dst) atIndex:0];
    [ren drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [ren endEncoding];
}

#endif

class Renderer final : public Backend {
public:
    Renderer() {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) fatal("Metal: no GPU device");
        queue_ = [device_ newCommandQueue];
        queue_.label = @"ttt2 gpu";
        const char* scale_env = std::getenv("TTT2_SCALE");
        if (const float hd = nfs_hd60_scale(scale_env); hd > 0.0f) {
            scale_ = hd;
        } else if (const float sub = nfs_sub1_scale(scale_env); sub > 0.0f) {
            scale_ = sub;
        } else if ((scale_env == nullptr || scale_env[0] == '\0') && nfs_metalfx_preset_scale() > 0.0f) {
            scale_ = nfs_metalfx_preset_scale();
        } else if (const float chosen = host::display::active().scale; chosen > 0) {
            scale_ = chosen;
        } else {
            uint32_t dw = 0, dh = 0;
            host::display_size(dw, dh);
            scale_ = host::display::auto_scale(dh);
        }
        nfs_aspect_scales(scale_, scale_x_, scale_y_);
        compiler_ = shaderc_compiler_initialize();
        init_guest_memory();
        if (gather30_) initGather30();
        if (depth_views_) initDepthViews();
        if (draw_cache_) std::fprintf(stderr, "nfs: draw_cache: NFS_DRAW_CACHE=1 active\n");
        if (n60_present_) std::fprintf(stderr, "nfs: n60_present: NFS_N60_PRESENT=1 active\n");
        if (n60_fast_draw_) std::fprintf(stderr, "nfs: n60_fast_draw: NFS_N60_FAST_DRAW=1 active\n");
        if (n60_half_world_) std::fprintf(stderr, "nfs: n60_half_world: NFS_N60_HALF_WORLD=1 active\n");
        if (hd60_metalfx_) {
            std::fprintf(stderr, "nfs: hd60_metalfx: NFS_HD60_METALFX=1 active (scale=%.2f, spatial=%d)\n",
                         static_cast<double>(scale_), int(spatial_requested_));
        }
        if (hd60_copies_) std::fprintf(stderr, "nfs: hd60_copies: NFS_HD60_COPIES=1 active\n");
        if (hd60_tiles_) std::fprintf(stderr, "nfs: hd60_tiles: NFS_HD60_TILES=1 active\n");
        if (hd60_cube_chain_) std::fprintf(stderr, "nfs: hd60_cube_chain: NFS_HD60_CUBE_CHAIN=1 active\n");
        if (gpu1080_half_fx_) std::fprintf(stderr, "nfs: gpu1080_half_fx: NFS_GPU1080_HALF_FX=1 active (k=0 full scale, k>=1 blurry pyramid at 1x)\n");
        if (gpu1080_fast_cube_) std::fprintf(stderr, "nfs: gpu1080_fast_cube: NFS_GPU1080_FAST_CUBE=1 active (incremental cube/mip slice blits + single mipgen)\n");
        if (gpu1080_half_refl_) std::fprintf(stderr, "nfs: gpu1080_half_refl: NFS_GPU1080_HALF_REFL=1 active (30 Hz cube + chain + 512x128 road refl; shadows stay 60 Hz)\n");
        if (gpu1080_blit_present_) std::fprintf(stderr, "nfs: gpu1080_blit_present: NFS_GPU1080_BLIT_PRESENT=1 active (1:1 blit copy to drawable when format/size match)\n");
        if (pres_ded_queue_) {
            present_queue_ = [device_ newCommandQueue];
            present_queue_.label = @"ttt2 present";
            present_event_ = [device_ newEvent];
            std::fprintf(stderr, "nfs: pres_ded_queue: NFS_PRES_DEDICATED_QUEUE=1 active (dedicated present queue + MTLEvent)\n");
        }
        if (pres_pacing_) {
            std::fprintf(stderr, "nfs: pres_pacing: NFS_PRES_PACING=1 active (CP->GPU back-pressure, max_inflight=%d)\n",
                         pres_max_inflight_);
        }
        if (bt_cp_opt_) {
            std::fprintf(stderr, "nfs: bt_cp_opt: NFS_BT_CP_OPT=1 active (zero-ARC Bound + env/alu gen cache + no small write-back)\n");
        } else {
            bt_arc_guard_.reserve(128);
        }
        if (n60_times_) {
            init_n60_gpu_timer();
            n60_gpu_begin_frame();
        }
        init_presentation();
        warm_shader_cache();
        draws_on_ = std::getenv("NFS_METAL_NO_DRAWS") == nullptr;
        std::fprintf(stderr, "ttt2: GPU: native Metal on %s, rendering at %ux%u (milestone 3: draws, textures; no "
                             "surface copies, shadows or write-backs yet)\n",
                     device_.name.UTF8String, scaled(1280, scale_x_), scaled(720, scale_y_));
        window_start_ = now_seconds();
        sampleProcessCpu(window_start_, true);
        if (async24_) reset24();
        if (async24_) streamEvent24_ = [device_ newEvent];
        if (option23("NFS_REPLAY60_ASYNC") == 1) {
            std::fprintf(stderr, "nfs: t24 async %d budget %d POSONLY %u spatial %d async-spatial %d\n",
                         int(async24_), budget23_, position_only_, int(spatial_requested_), int(asyncSpatial28_));
        }
        replay60_frame_start_ = thread_cpu_seconds();
    }

    ~Renderer() override {
        if (async24_) worker24_.stop();
        if (present_thread_.joinable()) {
            {
                std::lock_guard lock(present_mutex_);
                present_stop_ = true;
            }
            present_cv_.notify_all();
            present_thread_.join();
            // Shutdown only. Slot callbacks still use the renderer.
            id<MTLCommandBuffer> drain = [queue_ commandBuffer];
            [drain commit];
            [drain waitUntilCompleted];
            if (present_queue_ != nil) {
                id<MTLCommandBuffer> pdrain = [present_queue_ commandBuffer];
                [pdrain commit];
                [pdrain waitUntilCompleted];
            }
        }
        report_position_coverage();
    }
    const char* name() const override { return "Metal (native)"; }

    // ------------------------------------------------------------------ draws
    void draw(const Registers& regs, const Draw& d) override;

    void clear_color(const Registers&, const gx2::ColorBuffer& buffer, const float rgba[4]) override {
        Target* t = color_target(buffer);
        if (t == nullptr) return;
        if (replaying_ && producer26(t)) return;
        if (n60_skip_target(t)) { ++n60_half_clears_; return; }
        if (hd60_skip_cube_chain_target(t)) { ++hd60_cube_clears_; return; }
        if (gpu1080_skip_refl_target(t)) { ++gpu1080_refl_clears_; return; }
        if (hidden_drc(t) || (t->cube_face && reuse_cube(t))) return;
        materialize_hd60_scan(t);
        if (pass_uses(t)) end_pass("clear");
        t->pending_clear = true;
        if (trace_replay_frame()) trace_op("color-clear", 0, t->address);
        t->clear_color = MTLClearColorMake(rgba[0], rgba[1], rgba[2], rgba[3]);
        t->written = ++events_;
        note_written(t);
        ++clears_;
    }

    void clear_depth_stencil(const Registers&, const gx2::DepthBuffer& buffer, uint32_t flags, float depth,
                             uint32_t stencil) override {
        Target* t = depth_target(buffer);
        if (t == nullptr) return;
        const bool d = (flags & 1) != 0, s = (flags & 2) != 0 && has_stencil(t->texture.pixelFormat);
        if (!d && !s) return;
        if (replaying_ && producer26(t)) return;
        if (n60_skip_target(t)) { ++n60_half_clears_; return; }
        if (gpu1080_skip_refl_target(t)) { ++gpu1080_refl_clears_; return; }
        if (t->cube_depth && !t->shared_depth && reuse_cube(t)) return;
        if (trace_replay_frame()) trace_op("depth-clear", 0, t->address, flags);
        if (pass_uses(t)) end_pass();
        t->pending_clear = true;
        if (d) {
            t->clear_depth = true;
            t->clear_depth_value = std::clamp(depth, 0.0f, 1.0f);
        }
        if (s) {
            t->clear_stencil = true;
            t->clear_stencil_value = stencil & 0xFF;
        }
        t->written = ++events_;
        ++clears_;
    }

    // Target to target (gpu/vulkan/targets.cpp); copies of memory no target holds are not done yet.
    void copy_surface(const gx2::Surface& src, uint32_t src_level, uint32_t src_slice, const gx2::Surface& dst,
                      uint32_t dst_level, uint32_t dst_slice) override {
        ++copies_;
        if (trace_replay_frame()) trace_op("copy-request", view_address(src, src_level), view_address(dst, dst_level));
        uint32_t sb, ss, si, db, ds, di;
        surface_level_registers(src, src_level, sb, ss, si);
        surface_level_registers(dst, dst_level, db, ds, di);
        const bool src_depth = (src.use & gx2::surface_use::kDepthBuffer) != 0;
        Target* from = find_target(strip_swizzle(sb << 8, (si >> 8) & 0xF), src.format, src_depth);
        if (from == nullptr) {
            report_once("surface copy from memory (not done yet), fmt", src.format);
            return;
        }
        if (src_slice != 0 || dst_slice != 0) {
            report_once("surface copy of a slice (not done yet), fmt", src.format);
            return;
        }
        Target* to = src_depth ? depth_target(db, ds, db_format_of(dst.format) | field(gx2::surface_info(dst, dst_level).tile_mode, 15, 4))
                               : color_target(db, ds, di);
        if (to == nullptr) return;
        if (gpu1080_skip_refl_copy(to)) { ++gpu1080_refl_copies_; return; }
        if (src_depth) copy_target_region(*from, *to, from->pitch, from->height, "copy_surface");
        else copy_target_region(*from, *to, std::max(1u, src.width >> src_level), std::max(1u, src.height >> src_level), "copy_surface");
    }
    void resolve_color(const gx2::ColorBuffer& src, const gx2::Surface& dst, uint32_t dst_level, uint32_t) override {
        ++copies_;
        if (trace_replay_frame()) trace_op("resolve-request", view_address(src.surface, src.view_mip), view_address(dst, dst_level));
        Target* from = color_target(src);
        if (from == nullptr) return;
        uint32_t db, ds, di;
        surface_level_registers(dst, dst_level, db, ds, di);
        if (Target* to = color_target(db, ds, di)) {
            if (gpu1080_skip_refl_copy(to)) { ++gpu1080_refl_copies_; return; }
            copy_target_region(*from, *to, src.surface.width, src.surface.height, "resolve_color");
        }
    }
    void expand_depth(const gx2::DepthBuffer& src) override {
        if (trace_replay_frame()) trace_op("expand-noop", view_address(src.surface, src.view_mip), 0);
    }
    void convert_depth(const gx2::DepthBuffer& src, const gx2::Surface& dst, uint32_t dst_level, uint32_t) override {
        ++copies_;
        if (trace_replay_frame()) trace_op("convert-request", view_address(src.surface, src.view_mip), view_address(dst, dst_level));
        Target* from = depth_target(src);
        if (from == nullptr) return;
        const gx2::SurfaceInfo li = gx2::surface_info(dst, dst_level);
        const uint32_t base = view_address(dst, dst_level) >> 8;
        const uint32_t size = field(li.pitch / 8 - 1, 0, 10) | field(li.pitch * li.height / 64 - 1, 10, 20);
        if (Target* to = depth_target(base, size, db_format_of(dst.format) | field(li.tile_mode, 15, 4))) {
            if (gpu1080_skip_refl_copy(to)) { ++gpu1080_refl_copies_; return; }
            copy_target_region(*from, *to, src.surface.width, src.surface.height, "convert_depth");
        }
    }

    void copy_to_scan_buffer(const gx2::ColorBuffer& buffer, uint32_t scan_target) override {
        if (trace_replay_frame()) trace_op("scan-request", view_address(buffer.surface, buffer.view_mip), 0, scan_target);
        if (replaying_) {
            // NFS_REPLAY60: the replay's TV image goes to replay_scan_ (shown before the real frame's);
            // the real frame's scan buffer and its present bookkeeping stay as the real frame left them.
            if (scan_target == gx2::kScanDrc) return;
            const bool keep_new = new_tv_scan_, keep_pre = pre_hud_scan_valid_;
            std::swap(scan_[0], replay_scan_);
            copy_to_scan_now(buffer, scan_target);
            std::swap(scan_[0], replay_scan_);
            new_tv_scan_ = keep_new;
            pre_hud_scan_valid_ = keep_pre;
            replay_scan_valid_ = replay_scan_ != nil;
            return;
        }
        copy_to_scan_now(buffer, scan_target);
    }
    void copy_to_scan_now(const gx2::ColorBuffer& buffer, uint32_t scan_target) {
        const int index = scan_target == gx2::kScanDrc ? 1 : 0;
        Target* t = color_target(buffer);
        if (t == nullptr) return;
        if (index == 1 && skip_drc_) {
            drc_target_ = t;
            if (hidden_drc(t)) return;
        }
        flush_clear(t);
        const uint32_t width = std::min<uint32_t>(scaled(buffer.surface.width, t->scale_x), t->texture.width);
        const uint32_t height = std::min<uint32_t>(scaled(buffer.surface.height, t->scale_y), t->texture.height);
        if (hd60_copies_ && n60_present_ && !replay60_ && !interp_requested_ && !fxaa_ && !pre_hud_wanted() &&
            index == 0 && width == t->texture.width && height == t->texture.height &&
            (display_format(t->texture.pixelFormat) == t->texture.pixelFormat ||
             (t->texture.usage & MTLTextureUsagePixelFormatView))) {
            end_encoders("scan defer");
            tv_targets_.insert(t);
            pre_hud_scan_valid_ = false;
            hd60_scan_target_ = t;
            hd60_scan_tex_ = t->texture;
            new_tv_scan_ = true;
            return;
        }
        __strong id<MTLTexture>& scan = scan_[index];
        if (scan == nil || scan.width != width || scan.height != height || scan.pixelFormat != t->texture.pixelFormat) {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t->texture.pixelFormat
                                                                                         width:width
                                                                                        height:height
                                                                                     mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead |
                      (index == 0 && fxaa_ && fxaa_writable(t->texture.pixelFormat) ? MTLTextureUsageShaderWrite : 0);
            d.storageMode = MTLStorageModePrivate;
            scan = [device_ newTextureWithDescriptor:d];
        }
        if (index == 0 && fxaa_ && scan && fxaa_writable(scan.pixelFormat) && !(scan.usage & MTLTextureUsageShaderWrite)) {
            scan = nil; // made again with ShaderWrite
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t->texture.pixelFormat
                                                                                         width:width height:height mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            d.storageMode = MTLStorageModePrivate;
            if (display_format(d.pixelFormat) != d.pixelFormat) d.usage |= MTLTextureUsagePixelFormatView;
            scan = [device_ newTextureWithDescriptor:d];
        }
        id<MTLBlitCommandEncoder> blit = blit_encoder("scan copy");
        if (index == 0 && scan && blit) new_tv_scan_ = true;
        if (index == 0) {
            tv_targets_.insert(t);
            pre_hud_scan_valid_ = false;
            if (pre_hud_valid_ && t == tv_active_ && pre_hud_ && blit && pre_hud_.width >= width && pre_hud_.height >= height) {
                if (pre_hud_scan_ == nil || pre_hud_scan_.width != width || pre_hud_scan_.height != height ||
                    pre_hud_scan_.pixelFormat != t->texture.pixelFormat) {
                    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t->texture.pixelFormat
                                                                                                 width:width height:height mipmapped:NO];
                    d.usage = MTLTextureUsageShaderRead |
                              (fxaa_ && fxaa_writable(t->texture.pixelFormat) ? MTLTextureUsageShaderWrite : 0);
                    d.storageMode = MTLStorageModePrivate;
                    if (display_format(d.pixelFormat) != d.pixelFormat) d.usage |= MTLTextureUsagePixelFormatView;
                    pre_hud_scan_ = [device_ newTextureWithDescriptor:d];
                }
                if (fxaa_copy(pre_hud_, pre_hud_scan_, width, height)) {
                    blit = blit_encoder("scan copy"); // (FXAA ended the blit encoder)
                } else {
                    [blit copyFromTexture:pre_hud_ sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(width, height, 1) toTexture:pre_hud_scan_ destinationSlice:0
                         destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                }
                pre_hud_scan_valid_ = pre_hud_scan_ != nil;
            }
        }
        const bool aa = index == 0 && fxaa_copy(t->texture, scan, width, height);
        if (index == 0 && tape24_) {
            tape24_->copy(Op24::Scan, t->texture, nil, width, height);
            if (aa) {
                tape24_->aa = fxaa_pipeline_;
                tape24_->aaSampler = fxaa_sampler_;
            }
        }
        if (aa) return;
        [blit copyFromTexture:t->texture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(width, height, 1)
                    toTexture:scan
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
    }

    // The command thread is a plain std::thread with no Cocoa run loop, so every autoreleased Metal object
    // (blit/compute encoders, drawables, descriptors) it creates was never freed: ~11 MB/min growth, measured on M1
    // 2026-12-14 with `heap` (AGXG13GFamilyBlitContext +950/s). Drain a pool once per frame on that thread.
    void* frame_pool_ = nullptr;
    std::thread::id frame_pool_thread_{};
    void cycle_frame_pool() {
        const auto self = std::this_thread::get_id();
        if (frame_pool_ && frame_pool_thread_ == self) objc_autoreleasePoolPop(frame_pool_);
        else if (frame_pool_) return; // (another thread swapped: leave that pool alone)
        frame_pool_thread_ = self;
        frame_pool_ = objc_autoreleasePoolPush();
    }
    void swap() override {
        cycle_frame_pool();
        if (replay60_) {
            real23_ = (thread_cpu_seconds() - replay60_frame_start_) * 1000;
            replay60_real_cpu_ += real23_ * .001;
            if (flare34_ || noStall34_) logFlare34();
            if (measure23_) {
                replay_scan_valid_ = false;
                const double t23 = now_seconds();
                period23_ = (t23 - swap23_) * 1000;
                swap23_ = t23;
                prepared23_ = false;
                planned23_ = 0;
            }
            present_pending_ = true; // (frame_shown: the replay's image first, then this one)
        } else {
            present();
            if (n60_times_) {
                n60_gpu_end_frame();
                n60_gpu_resolve();
                n60_gpu_begin_frame();
            }
        }
        if (!pfv_retired_.empty()) pfv_retired_.clear();
        tv_scene_written_ = false;
        tv_active_ = nullptr;
        pre_hud_valid_ = false;
        previous_growth_.swap(frame_growth_);
        frame_growth_.clear();
        last_logical_ = {};
        ++frames_; ++total_frames_;
        ++frame_number_;
        const double t = now_seconds();
        if (t - window_start_ >= 10.0) {
            sampleProcessCpu(t, false);
            const double n = std::max<uint64_t>(frames_, 1);
            if (std::getenv("NFS_METAL_PASS_STATS"))
                std::fprintf(stderr, "ttt2: gpu: skipped %.1f cube and %.1f DRC draws/frame, %llu native shader warm hits total\n",
                             cube_skips_ / n, drc_skips_ / n, static_cast<unsigned long long>(warm_hits_));
            cube_skips_ = drc_skips_ = 0;
            if (depth_views_) {
                const uint64_t g_stencils = g_stencil_views_ ? g_stencil_views_->exchange(0, std::memory_order_relaxed) : 0;
                std::fprintf(stderr,
                             "nfs: depth_views: views_used=%llu (depth=%llu ro_depth=%llu stencil=%llu) "
                             "fallbacks=%llu (depth=%llu stencil=%llu) g_stencil_views=%llu\n",
                             static_cast<unsigned long long>(depth_views_used_ + stencil_views_used_),
                             static_cast<unsigned long long>(depth_views_used_),
                             static_cast<unsigned long long>(depth_views_ro_used_),
                             static_cast<unsigned long long>(stencil_views_used_),
                             static_cast<unsigned long long>(depth_views_fallback_ + stencil_views_fallback_),
                             static_cast<unsigned long long>(depth_views_fallback_),
                             static_cast<unsigned long long>(stencil_views_fallback_),
                             static_cast<unsigned long long>(g_stencils));
                depth_views_used_ = depth_views_ro_used_ = depth_views_fallback_ = 0;
                stencil_views_used_ = stencil_views_fallback_ = 0;
            }
            if (draw_cache_) {
                std::fprintf(stderr,
                             "nfs: draw_cache: binds skipped=%llu done=%llu (tex=%llu/%llu const=%llu/%llu) "
                             "lookups_skipped shader=%llu/%llu pipe=%llu/%llu dss=%llu/%llu bytes_saved=%.2f MB\n",
                             static_cast<unsigned long long>(dc_tex_skipped_ + dc_const_skipped_),
                             static_cast<unsigned long long>(dc_tex_done_ + dc_const_done_),
                             static_cast<unsigned long long>(dc_tex_skipped_),
                             static_cast<unsigned long long>(dc_tex_done_),
                             static_cast<unsigned long long>(dc_const_skipped_),
                             static_cast<unsigned long long>(dc_const_done_),
                             static_cast<unsigned long long>(dc_shader_hits_),
                             static_cast<unsigned long long>(dc_shader_hits_ + dc_shader_misses_),
                             static_cast<unsigned long long>(dc_pipe_hits_),
                             static_cast<unsigned long long>(dc_pipe_hits_ + dc_pipe_misses_),
                             static_cast<unsigned long long>(dc_dss_hits_),
                             static_cast<unsigned long long>(dc_dss_hits_ + dc_dss_misses_),
                             static_cast<double>(dc_bytes_saved_) / 1e6);
                dc_tex_skipped_ = dc_tex_done_ = dc_const_skipped_ = dc_const_done_ = 0;
                dc_shader_hits_ = dc_shader_misses_ = dc_pipe_hits_ = dc_pipe_misses_ = 0;
                dc_dss_hits_ = dc_dss_misses_ = dc_bytes_saved_ = 0;
            }
            if (bt_cp_opt_) {
                std::fprintf(stderr,
                             "nfs: bt_cp_opt: env_hits=%llu/%llu alu_gen_hits=%llu wb_suppressed=%llu\n",
                             static_cast<unsigned long long>(bt_env_hits_),
                             static_cast<unsigned long long>(bt_env_hits_ + bt_env_misses_),
                             static_cast<unsigned long long>(bt_alu_gen_hits_),
                             static_cast<unsigned long long>(bt_wb_suppressed_));
                bt_env_hits_ = bt_env_misses_ = bt_alu_gen_hits_ = 0;
            }
            const double win_sec = std::max(t - window_start_, 1e-6);
            const uint64_t shown_real = shown_ ? shown_->real.exchange(0) : 0;
            const uint64_t shown_gen = shown_ ? shown_->generated.exchange(0) : 0;
            const uint64_t pres_gpu_ns = pres_gpu_ns_.exchange(0, std::memory_order_relaxed);
            const uint64_t pres_gpu_n = pres_gpu_samples_.exchange(0, std::memory_order_relaxed);
            const double pres_gpu_ms = pres_gpu_n ? (pres_gpu_ns * 1e-6) / pres_gpu_n : 0.0;
            const uint64_t draw_wait_ns = pres_drawable_wait_ns_.exchange(0, std::memory_order_relaxed);
            const uint64_t draw_wait_n = pres_drawable_calls_.exchange(0, std::memory_order_relaxed);
            const double draw_wait_ms = draw_wait_n ? (draw_wait_ns * 1e-6) / draw_wait_n : 0.0;
            const uint64_t win_n60_queued = n60_present_queued_;
            const uint64_t win_n60_dropped = n60_present_dropped_;
            const uint64_t win_n60_drop_busy = n60_present_dropped_busy_;
            const uint64_t win_n60_drop_evict = n60_present_dropped_evict_;
            if (n60_present_) {
                std::fprintf(stderr,
                             "nfs: n60_present: made=%llu (%.1f/s) shown=%llu (%.1f/s) queued=%llu dropped=%llu "
                             "(busy=%llu evict=%llu) | pres_gpu=%.2f ms drawable_wait=%.2f ms pace_wait=%.2f ms "
                             "(waits=%llu timeouts=%llu reclaimed=%llu)\n",
                             static_cast<unsigned long long>(frames_), frames_ / win_sec,
                             static_cast<unsigned long long>(shown_real), shown_real / win_sec,
                             static_cast<unsigned long long>(win_n60_queued),
                             static_cast<unsigned long long>(win_n60_dropped),
                             static_cast<unsigned long long>(win_n60_drop_busy),
                             static_cast<unsigned long long>(win_n60_drop_evict),
                             pres_gpu_ms, draw_wait_ms, (pres_pace_wait_ns_ * 1e-6) / n,
                             static_cast<unsigned long long>(pres_pace_waits_),
                             static_cast<unsigned long long>(pres_pace_timeouts_),
                             static_cast<unsigned long long>(pres_pace_reclaimed_));
                n60_present_queued_ = n60_present_dropped_ = 0;
                n60_present_dropped_busy_ = n60_present_dropped_evict_ = 0;
                pres_pace_wait_ns_ = pres_pace_waits_ = pres_pace_timeouts_ = pres_pace_reclaimed_ = 0;
            }
            if (pres_ded_queue_) {
                std::fprintf(stderr, "nfs: pres_ded_queue: submitted=%llu\n",
                             static_cast<unsigned long long>(pres_ded_queue_submitted_.exchange(0, std::memory_order_relaxed)));
            }
            if (n60_fast_draw_) {
                std::fprintf(stderr,
                             "nfs: n60_fast_draw: tex_hits=%llu/%llu samp_hits=%llu/%llu tgt_hits=%llu/%llu "
                             "dc_slots_skipped=%llu fast_idx=%llu\n",
                             static_cast<unsigned long long>(n60_tex_hits_),
                             static_cast<unsigned long long>(n60_tex_hits_ + n60_tex_misses_),
                             static_cast<unsigned long long>(n60_samp_hits_),
                             static_cast<unsigned long long>(n60_samp_hits_ + n60_samp_misses_),
                             static_cast<unsigned long long>(n60_tgt_hits_),
                             static_cast<unsigned long long>(n60_tgt_hits_ + n60_tgt_misses_),
                             static_cast<unsigned long long>(n60_dc_slots_skipped_),
                             static_cast<unsigned long long>(n60_fast_idx_));
                n60_tex_hits_ = n60_tex_misses_ = n60_samp_hits_ = n60_samp_misses_ = 0;
                n60_tgt_hits_ = n60_tgt_misses_ = n60_dc_slots_skipped_ = n60_fast_idx_ = 0;
            }
            if (n60_half_world_) {
                std::fprintf(stderr, "nfs: n60_half_world: skipped_draws shadow=%llu probe=%llu skipped_clears=%llu\n",
                             static_cast<unsigned long long>(n60_half_draws_[1]),
                             static_cast<unsigned long long>(n60_half_draws_[2]),
                             static_cast<unsigned long long>(n60_half_clears_));
                n60_half_draws_[1] = n60_half_draws_[2] = n60_half_clears_ = 0;
            }
            if (hd60_metalfx_) {
                std::fprintf(stderr, "nfs: hd60_metalfx: spatial_frames=%llu direct_slot=%llu\n",
                             static_cast<unsigned long long>(hd60_fx_frames_),
                             static_cast<unsigned long long>(hd60_fx_direct_));
                hd60_fx_frames_ = hd60_fx_direct_ = 0;
            }
            if (hd60_copies_) {
                std::fprintf(stderr, "nfs: hd60_copies: cow_aliases=%llu clears_before_copy=%llu scan_blits_elided=%llu\n",
                             static_cast<unsigned long long>(hd60_cow_aliases_),
                             static_cast<unsigned long long>(hd60_clears_before_copy_),
                             static_cast<unsigned long long>(hd60_scan_elided_));
                hd60_cow_aliases_ = hd60_clears_before_copy_ = hd60_scan_elided_ = 0;
            }
            if (hd60_tiles_) {
                std::fprintf(stderr, "nfs: hd60_tiles: present_dontcare=%llu predict_kept=%llu predict_candidates=%llu\n",
                             static_cast<unsigned long long>(hd60_present_dontcare_.exchange(0, std::memory_order_relaxed)),
                             static_cast<unsigned long long>(wide_kept_),
                             static_cast<unsigned long long>(prediction_candidates_));
            }
            if (hd60_cube_chain_) {
                std::fprintf(stderr, "nfs: hd60_cube_chain: skipped_draws mips=%llu cube_filt=%llu irrad32=%llu skipped_clears=%llu\n",
                             static_cast<unsigned long long>(hd60_cube_draws_[1]),
                             static_cast<unsigned long long>(hd60_cube_draws_[2]),
                             static_cast<unsigned long long>(hd60_cube_draws_[3]),
                             static_cast<unsigned long long>(hd60_cube_clears_));
                hd60_cube_draws_[1] = hd60_cube_draws_[2] = hd60_cube_draws_[3] = hd60_cube_clears_ = 0;
            }
            if (gpu1080_half_fx_) {
                std::fprintf(stderr, "nfs: gpu1080_half_fx: scaled_full=%llu kept_1x=%llu\n",
                             static_cast<unsigned long long>(gpu1080_half_fx_scaled_),
                             static_cast<unsigned long long>(gpu1080_half_fx_kept_1x_));
            }
            if (gpu1080_fast_cube_) {
                std::fprintf(stderr, "nfs: gpu1080_fast_cube: slices_skipped=%llu slices_copied=%llu mipgen_skipped=%llu mipgen_done=%llu\n",
                             static_cast<unsigned long long>(gpu1080_fc_slices_skipped_),
                             static_cast<unsigned long long>(gpu1080_fc_slices_copied_),
                             static_cast<unsigned long long>(gpu1080_fc_mipgen_skipped_),
                             static_cast<unsigned long long>(gpu1080_fc_mipgen_done_));
                gpu1080_fc_slices_skipped_ = gpu1080_fc_slices_copied_ = 0;
                gpu1080_fc_mipgen_skipped_ = gpu1080_fc_mipgen_done_ = 0;
            }
            if (gpu1080_half_refl_) {
                std::fprintf(stderr, "nfs: gpu1080_half_refl: skipped_draws cube=%llu chain=%llu road=%llu skipped_clears=%llu skipped_copies=%llu\n",
                             static_cast<unsigned long long>(gpu1080_refl_draws_[1]),
                             static_cast<unsigned long long>(gpu1080_refl_draws_[2]),
                             static_cast<unsigned long long>(gpu1080_refl_draws_[3]),
                             static_cast<unsigned long long>(gpu1080_refl_clears_),
                             static_cast<unsigned long long>(gpu1080_refl_copies_));
                gpu1080_refl_draws_[1] = gpu1080_refl_draws_[2] = gpu1080_refl_draws_[3] = 0;
                gpu1080_refl_clears_ = gpu1080_refl_copies_ = 0;
            }
            if (gpu1080_blit_present_) {
                std::fprintf(stderr, "nfs: gpu1080_blit_present: blits=%llu fallbacks=%llu\n",
                             static_cast<unsigned long long>(gpu1080_blit_present_hits_.exchange(0, std::memory_order_relaxed)),
                             static_cast<unsigned long long>(gpu1080_blit_present_fallbacks_.exchange(0, std::memory_order_relaxed)));
            }
            double win_gpu_hw_ms = -1.0;
            if (n60_times_) {
                auto& gt = gpu::n60_times();
                auto& lt = os::glock::n60_glock_times();
                const uint64_t exec_ns = gt.cp_exec_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t flush_ns = gt.cp_flush_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t idle_ns = gt.cp_idle_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t submits = gt.cp_submits.exchange(0, std::memory_order_relaxed);
                const uint64_t flip_ns = gt.flip_wait_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t ts_ns = gt.gpu_ts_wait_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t vsync_ns = gt.vsync_wait_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t c12_ns = lt.hold_ns[0].exchange(0, std::memory_order_relaxed);
                const uint64_t c0_ns = lt.hold_ns[1].exchange(0, std::memory_order_relaxed);
                const uint64_t c2_ns = lt.hold_ns[2].exchange(0, std::memory_order_relaxed);
                const uint64_t gwait_ns = lt.wait_ns.exchange(0, std::memory_order_relaxed);
                const uint64_t draw_ns = n60_draw_ns_;
                const uint64_t pres_ns = n60_present_ns_;
                n60_draw_ns_ = n60_present_ns_ = 0;
                const uint64_t gpu_n = n60_gpu_samples_;
                const double gpu_render_ms = gpu_n ? (n60_gpu_render_ns_ * 1e-6) / gpu_n : -1.0;
                const double gpu_blit_ms = gpu_n ? (n60_gpu_blit_ns_ * 1e-6) / gpu_n : -1.0;
                const double gpu_total_ms = gpu_n ? ((n60_gpu_render_ns_ + n60_gpu_blit_ns_) * 1e-6) / gpu_n : -1.0;
                win_gpu_hw_ms = gpu_total_ms;
                n60_gpu_render_ns_ = n60_gpu_blit_ns_ = n60_gpu_samples_ = 0;
                const double to_ms = 1e-6 / n;
                const double wall_ms = (t - window_start_) * 1000.0 / n;
                const double fps_w = frames_ / (t - window_start_);
                const double pm4_ms = exec_ns > draw_ns + pres_ns ? (exec_ns - draw_ns - pres_ns) * to_ms : 0.0;
                const double cp_ms = (exec_ns + flush_ns) * to_ms;
                char c2_buf[24]{};
                if (c2_ns > 0) std::snprintf(c2_buf, sizeof(c2_buf), " c2=%.2f", c2_ns * to_ms);
                std::fprintf(stderr,
                             "nfs: n60_times: wall=%.2f ms (%.1f fps) | logic c12=%.2f c0=%.2f%s | "
                             "cp=%.2f (pm4=%.2f encode=%.2f flush=%.2f present=%.2f idle=%.2f submits=%.1f) | "
                             "wait flip=%.2f gpu_ts=%.2f vsync=%.2f glock=%.2f | "
                             "gpu_hw=%.2f ms (render=%.2f blit=%.2f, n=%llu)\n",
                             wall_ms, fps_w, c12_ns * to_ms, c0_ns * to_ms, c2_buf, cp_ms, pm4_ms, draw_ns * to_ms,
                             flush_ns * to_ms, pres_ns * to_ms, idle_ns * to_ms, submits / n,
                             flip_ns * to_ms, ts_ns * to_ms, vsync_ns * to_ms, gwait_ns * to_ms,
                             gpu_total_ms, gpu_render_ms, gpu_blit_ms, static_cast<unsigned long long>(gpu_n));
            }
            if (interp_requested_) {
                std::fprintf(stderr, "ttt2: GPU: native present queued %llu real, %llu generated in %.1f s\n",
                             (unsigned long long)real_presents_, (unsigned long long)extra_presents_, t - window_start_);
                if (shown_) std::fprintf(stderr, "ttt2: GPU: native interpolation missing fresh camera %llu, missing scene depth %llu, HUD layer %llu/%llu\n",
                                         (unsigned long long)missing_camera_, (unsigned long long)missing_depth_,
                                         (unsigned long long)hud_frames_, (unsigned long long)(hud_frames_ + nohud_frames_));
            }
            if (shown_) std::fprintf(stderr, "ttt2: GPU: native display %.1f real/s + %.1f generated/s\n",
                                     shown_real / win_sec, shown_gen / win_sec);
            if (shown_) {
                std::lock_guard lock(shown_->m);
                const uint64_t* b = shown_->bins;
                std::fprintf(stderr, "ttt2: GPU: native pacing: <12ms %llu, ~16.7 %llu, 21-29 %llu, ~33 %llu, >38 %llu; max %.1f ms%c",
                             (unsigned long long)b[0], (unsigned long long)b[1], (unsigned long long)b[2],
                             (unsigned long long)b[3], (unsigned long long)b[4], shown_->max_gap, 10);
                std::fill(std::begin(shown_->bins), std::end(shown_->bins), 0);
                shown_->max_gap = 0;
            }
            if (real_presents_) {
                std::fprintf(stderr, "ttt2: GPU: present CPU ms/frame: drawable1 %.2f, interpolate %.2f, drawable2 %.2f, final flush %.2f, total present %.2f%c",
                             present_wait_[0] * 1000 / real_presents_, present_wait_[1] * 1000 / real_presents_,
                             present_wait_[2] * 1000 / real_presents_, present_wait_[3] * 1000 / real_presents_,
                             present_wait_[4] * 1000 / real_presents_, 10);
            }
            for (double& w : present_wait_) w = 0;
            if (replay60_) {
                if (reuse26_) log26();
                if (stats23_) {
                    std::fprintf(stderr, "nfs: replay costs pipelines +%zu compile-ms %.2f max-pipeline-ms %.2f "
                        "capture copies-skipped %llu depth-stores-skipped %llu state-cache %d pm4-log %d\n",
                        pipelines_.size() - prior_pipelines_, (compile_seconds_ - prior_compile_) * 1000,
                        max_pipeline_ * 1000, (unsigned long long)savedCopies_, (unsigned long long)savedStores_,
                        int(async24_ && cacheState_), int(needs_frame_log_data()));
                    prior_pipelines_ = pipelines_.size();
                    prior_compile_ = compile_seconds_;
                    max_pipeline_ = 0;
                    savedCopies_ = savedStores_ = 0;
                }
                if (async24_) log24(t - window_start_);
                if (measure23_) log23(t - window_start_);
                const double f = std::max<uint64_t>(frames_, 1);
                std::fprintf(stderr, "nfs: replay60: command processor per title frame: real %.2f ms CPU, replay %.2f ms CPU "
                                     "(%.2f ms wall); %llu replays, %llu queued with a replay image in %.1f s\n",
                             replay60_real_cpu_ * 1000 / f, replay60_cpu_ * 1000 / f, replay60_wall_ * 1000 / f,
                             (unsigned long long)replay60_count_, (unsigned long long)extra_presents_, t - window_start_);
                if (replay_blend_) {
                    std::fprintf(stderr, "nfs: replay60: blending: %.0f%% of 3D draws paired, %.1f blocks blended/frame, %llu cuts, "
                                         "%llu draw-order mismatches, %llu overflows\n",
                                 rb_scene_ ? 100.0 * rb_matched_ / rb_scene_ : 0.0, rb_blended_ / f,
                                 (unsigned long long)rb_cut_, (unsigned long long)rb_mismatch_, (unsigned long long)rb_overflow_);
                    std::fprintf(stderr, "nfs: replay60: recorded per frame: %.0f 3D draws, %.0f block slots, %.0f register slots; "
                                         "%.1f/frame left unblended (no close pair)\n",
                                 rb_draws3d_ / f, rb_slots_ / f, rb_reg_slots_ / f, rb_far_ / f);
                    if (position_only_) {
                        std::fprintf(stderr, "nfs: replay60 POSONLY: %llu VS analysed total, %llu with mask, %llu unknown, "
                                             "%llu 3D replay draws blended / %llu held this window\n",
                                     (unsigned long long)position_analyzed_, (unsigned long long)position_known_,
                                     (unsigned long long)(position_analyzed_ - position_known_),
                                     (unsigned long long)position_moved_, (unsigned long long)(position_draws_ - position_moved_));
                        if (frame_number_ >= position_report_frame_) report_position_coverage();
                        position_draws_ = position_moved_ = 0;
                    }
                    if (position_only_ == 4) {
                        std::fprintf(stderr, "nfs: replay60 selective: %llu frames, %llu cuts/still-camera skips, %.0f camera draws/frame, "
                                             "%.1f objects blended/frame, %.1f held (not close), %.1f still but for shared rows, "
                                             "%.1f shared rows/frame, %.1f lighting draws/frame, %.1f static props/frame, %.1f wheel draws/frame (%.1f held), %.1f rows made to agree/frame\n",
                                     (unsigned long long)sel_frames_, (unsigned long long)sel_cut_, sel_cam_ / f, sel_obj_ / f,
                                     sel_obj_far_ / f, sel_shared_ / f, sel_shared_rows_ / f, sel_light_ / f, sel_prop_ / f, sel_wheel_ / f, sel_wheel_held_ / f, sel_row_shared_ / f);
                        sel_frames_ = sel_cut_ = sel_cam_ = sel_obj_ = sel_obj_far_ = sel_shared_ = sel_shared_rows_ = 0;
                        sel_light_ = sel_prop_ = sel_wheel_ = sel_wheel_held_ = sel_row_shared_ = 0;
                        if (player_shadow_) {
                            std::fprintf(stderr, "nfs: player shadow casters moved: %.1f/frame\n", player_shadow_draws_ / f);
                            player_shadow_draws_ = 0;
                        }
                        std::fprintf(stderr, "nfs: in-between skipped as cut: no camera/not consecutive %llu, big turn %llu, fov jump %llu; fov drift blended %llu\n",
                                     (unsigned long long)cut_why_[0], (unsigned long long)cut_why_[1], (unsigned long long)cut_why_[2], (unsigned long long)cut_why_[3]);
                        cut_why_[0] = cut_why_[1] = cut_why_[2] = cut_why_[3] = 0;
                        if (glow_cam_) { std::fprintf(stderr, "nfs: light glow draws on half camera: %.1f/frame\n", sel_glow_ / f); sel_glow_ = 0; }
                    }
                    rb_far_ = 0;
                    rb_scene_ = rb_matched_ = rb_blended_ = rb_mismatch_ = rb_cut_ = rb_overflow_ = 0;
                    rb_draws3d_ = rb_slots_ = rb_reg_slots_ = 0;
                }
                replay60_real_cpu_ = replay60_cpu_ = replay60_wall_ = 0;
                replay60_count_ = 0;
            }
            real_presents_ = extra_presents_ = 0;
            missing_camera_ = missing_depth_ = hud_frames_ = nohud_frames_ = 0;
            if ((copy_alias_ || shadow_atlas_on_) && std::getenv("NFS_METAL_PASS_STATS")) {
                std::fprintf(stderr, "ttt2: gpu: target aliases %.1f, preserving detaches %.1f, shadow band passes %.1f, band in/out %.1f/%.1f per frame\n",
                             shared_copies_ / n, preserved_copies_ / n, band_passes_ / n, bands_in_ / n, bands_out_ / n);
            }
            shared_copies_ = preserved_copies_ = band_passes_ = bands_in_ = bands_out_ = 0;
            std::fprintf(stderr,
                         "ttt2: gpu: %.1f frames/s, %.0f draws per frame (%.0f skipped), %.0f clears (+%.0f DMA), %.0f copies, "
                         "%.1f passes, %zu targets, %zu textures, %zu shaders, %zu pipelines; %.1f ms GPU busy per "
                         "frame (native Metal)\n",
                         frames_ / (t - window_start_), draws_ / n, skipped_ / n, clears_ / n, dma_clears_ / n, copies_ / n, passes_ / n,
                         targets_.size(), textures_.size(), shaders_by_glsl_.size(), pipelines_.size(),
                         gpu_busy_seconds_.exchange(0.0) * 1000.0 / n);
            {
                double win_run_ms = 0.0;
                {
                    std::lock_guard l(union_->m);
                    win_run_ms = union_->total * 1000.0 / n;
                    std::fprintf(stderr, "ttt2: gpu: %.1f ms GPU running per frame (overlap counted once)%c", win_run_ms, 10);
                    union_->total = 0;
                }
                if (shown_) {
                    const uint64_t cur_dropped = present_dropped_.load(std::memory_order_relaxed);
                    const uint64_t total_dropped = n60_present_ ? win_n60_dropped : (cur_dropped - prev_present_dropped_);
                    prev_present_dropped_ = cur_dropped;
                    std::fprintf(stderr,
                                 "nfs: honest_fps: made=%.1f/s (%llu) shown=%.1f/s (%llu) dropped=%llu "
                                 "| gpu_hw=%.2f run=%.2f pres_gpu=%.2f ms\n",
                                 frames_ / win_sec, static_cast<unsigned long long>(frames_),
                                 shown_real / win_sec, static_cast<unsigned long long>(shown_real),
                                 static_cast<unsigned long long>(total_dropped),
                                 win_gpu_hw_ms, win_run_ms, pres_gpu_ms);
                }
            }
            if (std::getenv("NFS_METAL_PASS_STATS")) {
                std::string line = "ttt2: gpu: passes end per frame:";
                for (auto& [why, count] : pass_ends_) {
                    char b[96];
                    std::snprintf(b, sizeof(b), " %s %.1f;", why.c_str(), count / n);
                    line += b;
                }
                std::fprintf(stderr, "%s%c", line.c_str(), 10);
            }
            pass_ends_.clear();
            if (std::getenv("NFS_METAL_PASS_STATS")) {
                std::string line = "ttt2: gpu: pass ends MB stored per frame (and >=1024 wide):";
                for (auto& [why, b] : pass_end_bytes_) {
                    char t[112];
                    std::snprintf(t, sizeof(t), " %s %.1f MB (%.1f);", why.c_str(), b / n / 1e6, big_pass_ends_[why] / n);
                    line += t;
                }
                std::fprintf(stderr, "%s%c", line.c_str(), 10);
            }
            pass_end_bytes_.clear();
            big_pass_ends_.clear();
            if (std::getenv("NFS_METAL_PASS_STATS"))
                std::fprintf(stderr, "ttt2: gpu: wide layout subset=%d predict=%d kept %.1f/frame, predicted openings %llu, candidates %llu, PSO fallbacks %llu (%llu frames)\n",
                             subset_on_, predict_on_, wide_kept_ / n, (unsigned long long)wide_predicted_,
                             (unsigned long long)prediction_candidates_, (unsigned long long)prediction_fallbacks_,
                             (unsigned long long)frames_);
            prediction_candidates_ = prediction_fallbacks_ = 0;
            wide_kept_ = wide_predicted_ = 0;
            if (!copytex_counts_.empty()) {
                std::string line = "ttt2: gpu: target copies per frame:";
                for (auto& [a, c] : copytex_counts_) {
                    char b[64];
                    std::snprintf(b, sizeof(b), " %08X %.1f;", a, c / n);
                    line += b;
                }
                std::fprintf(stderr, "%s%c", line.c_str(), 10);
                copytex_counts_.clear();
            }
            window_start_ = t;
            frames_ = draws_ = skipped_ = clears_ = copies_ = passes_ = dma_clears_ = 0;
        }
    }

    void invalidate(uint32_t address, uint32_t size, uint32_t coherency_flags) override {
        if (size == 0 || !(coherency_flags & (1u << 23)) || size >= 0x80000000u) return;
        mark_textures_dirty(address, uint64_t{address} + size);
    }
    void textures_dirty(uint32_t address, uint32_t size) override {
        if (size != 0) mark_textures_dirty(address, uint64_t{address} + size);
    }
    // NFS clears its G-buffer, light buffers and shadow maps with DMA fills, not GX2 clears: the targets a fill
    // covers take its value, in command order (gpu/vulkan/targets.cpp dma_fill).
    void dma_fill(uint32_t address, uint32_t value, uint32_t size) override {
        if (trace_replay_frame()) trace_op("dma-request", 0, address, size);
        if (!replaying_) note_cpu_write(address, size, false); // (a replay's fills change no guest memory)
        static const bool off = std::getenv("NFS_METAL_NO_DMA_CLEAR") != nullptr;
        if (off) return;
        const uint64_t end = uint64_t{address} + size;
        const uint32_t word = __builtin_bswap32(value);
        const auto half = [](uint32_t h) -> double {
            const uint32_t sgn = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
            const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24)
                             : e == 31 ? (m ? NAN : INFINITY)
                                       : std::ldexp(static_cast<double>(m | 0x400), static_cast<int>(e) - 25);
            return sgn ? -v : v;
        };
        const auto small = [](uint32_t bits, uint32_t mb) -> double {
            const uint32_t e = bits >> mb, m = bits & ((1u << mb) - 1);
            if (e == 0) return std::ldexp(static_cast<double>(m), -14 - static_cast<int>(mb));
            if (e == 31) return m ? double(NAN) : double(INFINITY);
            return std::ldexp(static_cast<double>(m | (1u << mb)), static_cast<int>(e) - 15 - static_cast<int>(mb));
        };
        const auto srgb = [](double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); };
        for (auto& tp : targets_) {
            Target* t = tp.get();
            if (t->address < address || t->end > end) continue;
            if (replaying_ && producer26(t)) continue;
            const MTLPixelFormat pf = t->texture.pixelFormat;
            bool ok = true;
            if (t->depth) {
                double depth = 1;
                uint32_t stencil = 0;
                if (pf == MTLPixelFormatDepth16Unorm) depth = (word & 0xFFFF) / 65535.0;
                else if (pf == MTLPixelFormatDepth32Float_Stencil8) {
                    depth = (word >> 8) / 16777215.0;
                    stencil = word & 0xFF;
                } else if (pf == MTLPixelFormatDepth32Float) depth = std::bit_cast<float>(word);
                else ok = false;
                if (!ok) continue;
                if (pass_uses(t)) end_pass("dma fill");
                t->pending_clear = true;
                t->clear_depth = true;
                t->clear_depth_value = std::clamp(depth, 0.0, 1.0);
                t->clear_stencil = has_stencil(pf);
                t->clear_stencil_value = stencil;
            } else {
                double c[4] = {0, 0, 0, 0};
                const auto byte = [&](int i) { return ((word >> (8 * i)) & 0xFF) / 255.0; };
                switch (pf) {
                case MTLPixelFormatRGBA8Unorm: for (int i = 0; i < 4; ++i) c[i] = byte(i); break;
                case MTLPixelFormatRGBA8Unorm_sRGB:
                    for (int i = 0; i < 3; ++i) c[i] = srgb(byte(i));
                    c[3] = byte(3);
                    break;
                case MTLPixelFormatRG11B10Float:
                    c[0] = small(word & 0x7FF, 6);
                    c[1] = small((word >> 11) & 0x7FF, 6);
                    c[2] = small(word >> 22, 5);
                    c[3] = 1;
                    break;
                case MTLPixelFormatRGBA16Float:
                    c[0] = c[2] = half(word & 0xFFFF);
                    c[1] = c[3] = half(word >> 16);
                    break;
                case MTLPixelFormatRG16Float:
                    c[0] = half(word & 0xFFFF);
                    c[1] = half(word >> 16);
                    break;
                case MTLPixelFormatR32Float: c[0] = std::bit_cast<float>(word); break;
                case MTLPixelFormatR32Uint: c[0] = word; break;
                default:
                    ok = word == 0 || word == 0xFFFFFFFFu;
                    if (word == 0xFFFFFFFFu) c[0] = c[1] = c[2] = c[3] = 1;
                    break;
                }
                if (!ok) {
                    report_once("DMA fill over a target of a format not converted, value", value);
                    continue;
                }
                if (pass_uses(t)) end_pass("dma fill");
                t->pending_clear = true;
                t->clear_color = MTLClearColorMake(c[0], c[1], c[2], c[3]);
            }
            t->written = ++events_;
            note_written(t);
            if (trace_replay_frame()) trace_op("dma-target-clear", 0, t->address, value);
            ++dma_clears_;
        }
    }

    void cpu_invalidated(uint32_t address, uint32_t size) override { note_cpu_write(address, size, true); }
    void cpu_wrote(uint32_t address, uint32_t size) override { note_cpu_write(address, size, false); }

    void sync() override { wait_for(flush()); }

    // Write-backs whose copies finished: into guest memory, tiled as the title laid the target out.
    void retired(uint64_t value) override {
        for (;;) {
            WriteBack w;
            {
                std::lock_guard lock(write_back_mutex_);
                if (write_backs_.empty() || write_backs_.front().value > value) return;
                w = write_backs_.front();
                write_backs_.pop_front();
            }
            if (guest_memory_committed(w.address, w.bytes)) {
                TiledLevel level{};
                level.data = guest_pointer(w.address);
                level.base256b = w.base_reg;
                level.tile_mode = w.tile_mode;
                level.bpp = w.bpp;
                level.pitch = w.pitch;
                level.height = w.height;
                level.slices = 1;
                level.samples = 1;
                tile(level, w.pitch, w.height, 0, 1, static_cast<const uint8_t*>(w.buffer.contents));
            }
            std::lock_guard lock(write_back_mutex_);
            write_back_free_.push_back(w.buffer);
        }
    }

    // Uploads to textures the current command buffer has not touched go into a command buffer committed just
    // before it: same result (nothing earlier in this one reads them), and they no longer end its render pass.
    id<MTLCommandBuffer> early_ = nil;
    id<MTLBlitCommandEncoder> early_blit_ = nil;
    uint64_t early_uploads_ = 0;
    id<MTLBlitCommandEncoder> early_blit() {
        if (early_blit_ == nil) {
            if (early_ == nil) early_ = [queue_ commandBuffer];
            early_blit_ = [early_ blitCommandEncoder];
        }
        return early_blit_;
    }
    void commit_early() {
        if (early_ == nil) return;
        [early_blit_ endEncoding];
        early_blit_ = nil;
        std::atomic<double>* busy = &gpu_busy_seconds_;
        UnionBusy* ub = union_.get();
        auto sample23 = gpu23_;
        const unsigned stage23 = stage23_;
        if (sample23) ++sample23->pending;
        [early_ addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const double s = done.GPUEndTime - done.GPUStartTime;
            if (sample23) sample23->finish(stage23, s, done.status == MTLCommandBufferStatusCompleted);
            if (s > 0 && s < 1) {
                double old = busy->load();
                while (!busy->compare_exchange_weak(old, old + s)) {}
            }
            { std::lock_guard l(ub->m); const double a = std::max(done.GPUStartTime, ub->last_end); if (done.GPUEndTime > a && done.GPUEndTime - a < 1) ub->total += done.GPUEndTime - a; ub->last_end = std::max(ub->last_end, done.GPUEndTime); }
        }];
        [early_ commit];
        early_ = nil;
    }

    uint64_t flush() override {
        if (static const char* tf = std::getenv("NFS_METAL_TRACE_FLUSH"); tf && frame_number_ == uint64_t(std::atoll(tf)) && cmd_ != nil) {
            void* bt[8];
            const int n = backtrace(bt, 8);
            char** names = backtrace_symbols(bt, n);
            std::fprintf(stderr, "flushtrace f%llu draws %llu pass %s:%c", (unsigned long long)frame_number_, (unsigned long long)draws_,
                         pass_ ? "open" : "none", 10);
            for (int i = 1; i < n && names; ++i) std::fprintf(stderr, "   %s%c", names[i], 10);
            std::free(names);
        }
        copy_write_backs();
        end_encoders();
        commit_early();
        if (cmd_ != nil) {
            const uint64_t value = ++submitted_;
            id<MTLCommandBuffer> c = cmd_;
            cmd_ = nil;
            std::atomic<double>* busy = &gpu_busy_seconds_;
            UnionBusy* ub = union_.get();
            std::atomic<uint64_t>* completed = &completed_;
            auto sample23 = gpu23_;
            const unsigned stage23 = stage23_;
            if (sample23) ++sample23->pending;
            [c addCompletedHandler:^(id<MTLCommandBuffer> done) {
                const double s = done.GPUEndTime - done.GPUStartTime;
                if (sample23) sample23->finish(stage23, s, done.status == MTLCommandBufferStatusCompleted);
                if (s > 0 && s < 1) {
                    double old = busy->load();
                    while (!busy->compare_exchange_weak(old, old + s)) {}
                }
                { std::lock_guard l(ub->m); const double a = std::max(done.GPUStartTime, ub->last_end); if (done.GPUEndTime > a && done.GPUEndTime - a < 1) ub->total += done.GPUEndTime - a; ub->last_end = std::max(ub->last_end, done.GPUEndTime); }
                uint64_t prev = completed->load();
                while (prev < value && !completed->compare_exchange_weak(prev, value)) {}
                if (done.status == MTLCommandBufferStatusError) {
                    static int said = 0;
                    if (said++ < 5) {
                        std::fprintf(stderr, "ttt2: gpu: Metal command buffer failed: %s\n",
                                     done.error.localizedDescription.UTF8String);
                    }
                }
            }];
            if (streamDirty24_ && streamEvent24_) {
                [c encodeSignalEvent:streamEvent24_ value:++streamVersion24_];
                streamDirty24_ = false;
            }
            [c commit];
            std::lock_guard lock(in_flight_mutex_);
            in_flight_.push_back({value, c});
            while (in_flight_.size() > 64) in_flight_.pop_front();
        }
        return submitted_;
    }

    void wait_for(uint64_t value) override {
        if (completed_.load() >= value) return;
        id<MTLCommandBuffer> c = nil;
        {
            std::lock_guard lock(in_flight_mutex_);
            for (auto it = in_flight_.rbegin(); it != in_flight_.rend(); ++it) {
                if (it->first <= value) {
                    c = it->second;
                    break;
                }
            }
        }
        if (c != nil) [c waitUntilCompleted];
    }

private:
    // --------------------------------------------------------------- commands
    id<MTLCommandBuffer> cmd() {
        if (cmd_ == nil) cmd_ = [queue_ commandBuffer];
        return cmd_;
    }
    id<MTLBlitCommandEncoder> blit_encoder(const char* why = "blit") {
        end_pass(why);
        if (blit_ == nil) {
            if (time_buffer_ != nil && total_frames_ == time_frame_req_ && timed_.size() < 1024) {
                MTLBlitPassDescriptor* bd = [MTLBlitPassDescriptor blitPassDescriptor];
                TimedPass tp;
                tp.sample = static_cast<uint32_t>(timed_.size() * 4);
                tp.label = std::string("BLIT ") + why;
                tp.blit = true;
                bd.sampleBufferAttachments[0].sampleBuffer = time_buffer_;
                bd.sampleBufferAttachments[0].startOfEncoderSampleIndex = tp.sample;
                bd.sampleBufferAttachments[0].endOfEncoderSampleIndex = tp.sample + 1;
                timed_.push_back(std::move(tp));
                blit_ = [cmd() blitCommandEncoderWithDescriptor:bd];
            } else if (n60_times_ && !replay60_ && n60_gpu_cur_ >= 0 &&
                       n60_gpu_ring_[n60_gpu_cur_].passes.size() < kN60GpuMaxPasses) {
                auto& slot = n60_gpu_ring_[n60_gpu_cur_];
                const uint32_t sample = static_cast<uint32_t>(slot.passes.size() * 4);
                MTLBlitPassDescriptor* bd = [MTLBlitPassDescriptor blitPassDescriptor];
                bd.sampleBufferAttachments[0].sampleBuffer = slot.buffer;
                bd.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample;
                bd.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample + 1;
                slot.passes.push_back({sample, true});
                blit_ = [cmd() blitCommandEncoderWithDescriptor:bd];
            } else {
                blit_ = [cmd() blitCommandEncoder];
            }
        }
        return blit_;
    }
    void end_blit() {
        if (blit_ != nil) {
            [blit_ endEncoding];
            blit_ = nil;
        }
    }
    std::unordered_map<std::string, uint64_t> pass_ends_;
    std::unordered_map<uint32_t, uint64_t> copytex_counts_;
    uint64_t total_frames_ = 0;
    bool timing_pass_ = false;
    // NFS_METAL_PASS_TIME=<frame>: GPU time of every render pass of that frame (stage-boundary timestamps).
    struct TimedPass {
        std::string label;
        uint32_t sample = 0;
        uint64_t draws_start = 0, draws = 0;
        bool blit = false;
    };
    uint64_t time_frame_req_ = UINT64_MAX;
    uint64_t pass_time_at_ = UINT64_MAX;
    id<MTLCounterSampleBuffer> time_buffer_ = nil;
    std::vector<TimedPass> timed_;
    uint64_t time_frame_ = 0;
    bool time_reported_ = false;
    void report_pass_times() {
        NSData* data = [time_buffer_ resolveCounterRange:NSMakeRange(0, timed_.size() * 4)];
        if (data == nil) {
            std::fprintf(stderr, "ttt2: gpu: pass times: resolve failed%c", 10);
            return;
        }
        const auto* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
        struct Row { double t, v, f0, f1; const TimedPass* p; };
        std::vector<Row> rows;
        double total = 0, vtotal = 0, first = 0, last = 0;
        for (const TimedPass& tp : timed_) {
            auto ok = [](uint64_t v) { return v != MTLCounterErrorValue && v != 0; };
            const uint64_t vs = ts[tp.sample].timestamp, ve = ts[tp.sample + 1].timestamp;
            const uint64_t fs = ts[tp.sample + 2].timestamp, fe = ts[tp.sample + 3].timestamp;
            // Fragment work only (vertex work of later passes runs early, overlapping); vertex if no fragments.
            const double t = tp.blit ? (ok(vs) && ok(ve) && ve > vs ? double(ve - vs) : 0) : ok(fs) && ok(fe) && fe > fs ? double(fe - fs) : ok(vs) && ok(ve) && ve > vs ? double(ve - vs) : 0;
            const double v = !tp.blit && ok(vs) && ok(ve) && ve > vs ? double(ve - vs) : 0;
            const double a = ok(vs) ? double(vs) : ok(fs) ? double(fs) : 0, b = ok(fe) ? double(fe) : ok(ve) ? double(ve) : 0;
            if (a > 0 && (first == 0 || a < first)) first = a;
            if (b > last) last = b;
            rows.push_back({t, v, a, b, &tp});
            total += t;
            vtotal += v;
        }
        std::fprintf(stderr, "ttt2: gpu: pass times, frame %llu: %zu passes, sum %.0f ticks, vertex sum %.3f ms, span first..last %.3f ms%c", (unsigned long long)time_frame_, rows.size(), total, vtotal / 1e6, (last - first) / 1e6, 10);
        for (size_t i = 0; i < rows.size(); ++i) {
            std::fprintf(stderr, "passtime %3zu %5.1f%% %7.3f ms %6llu draws %s | v %.3f at %.3f..%.3f%c", i, total > 0 ? 100 * rows[i].t / total : 0, rows[i].t / 1e6,
                         (unsigned long long)rows[i].p->draws, rows[i].p->label.c_str(), rows[i].v / 1e6,
                         first > 0 && rows[i].f0 > 0 ? (rows[i].f0 - first) / 1e6 : -1.0, first > 0 && rows[i].f1 > 0 ? (rows[i].f1 - first) / 1e6 : -1.0, 10);
        }
    }
    std::unordered_map<std::string, uint64_t> pass_end_bytes_, big_pass_ends_;
    void end_pass(const char* why = "other") {
        if (pass_ != nil) {
            ++pass_ends_[why];
            if (!timed_.empty() && timing_pass_ && !timed_.back().blit) {
                timed_.back().draws = draws_ - timed_.back().draws_start;
                timed_.back().label += std::string(" end:") + why;
                timing_pass_ = false;
            }
            {
                uint64_t bytes = 0; // what the tile memory stores back (and the next pass loads) for this pass
                for (const Target* a : pass_targets_.colors)
                    if (a) bytes += uint64_t{pass_width_} * pass_height_ * vk::color_format(a->format).bytes;
                if (pass_targets_.depth) bytes += uint64_t{pass_width_} * pass_height_ * 4;
                pass_end_bytes_[why] += bytes;
                if (pass_width_ >= 1024) ++big_pass_ends_[why];
            }
            [pass_ endEncoding];
            pass_ = nil;
            atlas_pass_ = false;
            pass_depth_written_ = false;
            pass_depth_sampled_ = false;
            pass_targets_ = {};
            last_logical_ = {};
            predicted_prefix_ = false;
            bound_pipeline_ = nil;
            bound_dss_ = nil;
            state_ = {};
            if (draw_cache_) reset_draw_cache_pass();
        }
    }
    // The encoder's dynamic state, so a draw sets only what changed.
    struct EncoderState {
        bool valid = false;
        MTLViewport viewport{};
        MTLScissorRect scissor{};
        int cull = -1, winding = -1, fill = -1, clip = -1;
        float bias[3] = {NAN, NAN, NAN};
        float blend[4] = {NAN, NAN, NAN, NAN};
        int64_t stencil_ref = -1;
    } state_;
    void end_encoders(const char* why = "flush") {
        end_pass(why);
        end_blit();
    }
    bool pass_uses(const Target* t) const {
        if (pass_ == nil) return false;
        return pass_targets_.depth == t || std::find(pass_targets_.colors.begin(), pass_targets_.colors.end(), t) != pass_targets_.colors.end();
    }

    // Upload memory: 16 MiB shared chunks, reused once the GPU finished the command buffers that used them.
    uint8_t* upload(size_t bytes, size_t align, __strong id<MTLBuffer>& buffer, size_t& offset) {
        if (current_chunk_ < 0 || chunks_[current_chunk_].used + bytes + align > chunks_[current_chunk_].size) {
            current_chunk_ = -1;
            const uint64_t done = completed_.load();
            for (size_t i = 0; i < chunks_.size(); ++i) {
                if (chunks_[i].last_use <= done && chunks_[i].size >= bytes + align &&
                    (!async24_ || chunks_[i].lease.use_count() <= 1)) {
                    current_chunk_ = static_cast<int>(i);
                    chunks_[i].used = 0;
                    break;
                }
            }
            if (current_chunk_ < 0) {
                const size_t size = std::max<size_t>(16u << 20, bytes + align);
                chunks_.push_back({[device_ newBufferWithLength:size options:MTLResourceStorageModeShared |
                                                                              MTLResourceCPUCacheModeWriteCombined],
                                   size, 0, 0});
                current_chunk_ = static_cast<int>(chunks_.size() - 1);
            }
        }
        Chunk& c = chunks_[current_chunk_];
        c.used = (c.used + align - 1) / align * align;
        offset = c.used;
        c.used += bytes;
        c.last_use = submitted_ + 1; // the command buffer being encoded
        buffer = c.buffer;
        return static_cast<uint8_t*>(c.buffer.contents) + offset;
    }
    // Dedicated real-frame DrawConstants ring for NFS_DRAW_CACHE=1, kept separate from
    // chunks_ / current_chunk_ so index uploads and Tape24::leases match NFS_DRAW_CACHE=0.
    struct DcChunk {
        id<MTLBuffer> buffer;
        size_t size, used;
        uint64_t last_use;
    };
    std::vector<DcChunk> dc_chunks_;
    int dc_current_chunk_ = -1;
    uint8_t* upload_dc(size_t bytes, size_t align, __strong id<MTLBuffer>& buffer, size_t& offset) {
        if (dc_current_chunk_ < 0 ||
            dc_chunks_[dc_current_chunk_].used + bytes + align > dc_chunks_[dc_current_chunk_].size) {
            dc_current_chunk_ = -1;
            const uint64_t done = completed_.load();
            for (size_t i = 0; i < dc_chunks_.size(); ++i) {
                if (dc_chunks_[i].last_use <= done && dc_chunks_[i].size >= bytes + align) {
                    dc_current_chunk_ = static_cast<int>(i);
                    dc_chunks_[i].used = 0;
                    break;
                }
            }
            if (dc_current_chunk_ < 0) {
                const size_t size = std::max<size_t>(8u << 20, bytes + align);
                id<MTLBuffer> b = [device_ newBufferWithLength:size
                                                       options:MTLResourceStorageModeShared |
                                                               MTLResourceCPUCacheModeWriteCombined];
                if (b == nil) {
                    buffer = nil;
                    offset = 0;
                    return nullptr;
                }
                dc_chunks_.push_back({b, size, 0, 0});
                dc_current_chunk_ = static_cast<int>(dc_chunks_.size() - 1);
            }
        }
        DcChunk& c = dc_chunks_[dc_current_chunk_];
        c.used = (c.used + align - 1) / align * align;
        offset = c.used;
        c.used += bytes;
        c.last_use = submitted_ + 1;
        buffer = c.buffer;
        return static_cast<uint8_t*>(c.buffer.contents) + offset;
    }
    struct Chunk {
        id<MTLBuffer> buffer;
        size_t size, used;
        uint64_t last_use;
        std::shared_ptr<int> lease{};
    };
    std::vector<Chunk> chunks_;
    int current_chunk_ = -1;

    // ----------------------------------------------------------- guest memory
    void init_guest_memory() {
        struct Range {
            uint32_t base, size;
        };
        const Range ranges[] = {{layout::kMem2Base, layout::kMem2End - layout::kMem2Base},
                                {layout::kMem1Base, layout::kMem1Size}};
        for (const Range& r : ranges) {
            uint32_t size = 0;
            while (size < r.size && guest_memory_committed(r.base + size, 0x10000)) size += 0x10000;
            if (size == 0) continue;
            id<MTLBuffer> b = [device_ newBufferWithBytesNoCopy:guest_pointer(r.base)
                                                         length:size
                                                        options:MTLResourceStorageModeShared |
                                                                MTLResourceHazardTrackingModeUntracked
                                                    deallocator:nil];
            if (b == nil) {
                std::fprintf(stderr, "ttt2: GPU: Metal could not map guest memory 0x%08X (+0x%X)\n", r.base, size);
                continue;
            }
            std::fprintf(stderr, "ttt2: GPU: guest memory 0x%08X-0x%08X mapped for Metal (GPU address 0x%llX)\n",
                         r.base, r.base + size - 1, static_cast<unsigned long long>(b.gpuAddress));
            guest_.push_back({r.base, size, b});
            keep_guest_memory_fast(r.base, size);
        }
    }
    abi::Buffer buffer_descriptor(uint32_t address, uint32_t size, uint32_t stride) const {
        if (address == 0 || size == 0) return {0, 0, 0, stride};
        for (const GuestRegion& g : guest_) {
            if (address >= g.base && address - g.base < g.size) {
                const uint64_t device = g.buffer.gpuAddress + (address - g.base);
                return {static_cast<uint32_t>(device), static_cast<uint32_t>(device >> 32),
                        std::min(size, g.size - (address - g.base)), stride};
            }
        }
        return {0, 0, 0, stride};
    }
    struct GuestRegion {
        uint32_t base, size;
        id<MTLBuffer> buffer;
    };
    std::vector<GuestRegion> guest_;

    // ---------------------------------------------------------------- targets
    bool upscaled_size_limit(uint32_t width, uint32_t height, uint32_t max_k) const {
        if (scale_x_ == scale_y_ && scale_ >= 1.0f) {
            if (scale_ <= 1 || width < 64) return false;
            for (uint32_t k = 0; k < max_k; ++k) {
                if (height == ((720u >> k) + 15) / 16 * 16 ||
                    ((hd60_metalfx_ || gpu1080_half_fx_) && height == ((704u >> k) + 15) / 16 * 16)) return true;
            }
            return false;
        }
        if ((scale_x_ == 1.0f && scale_y_ == 1.0f) || width < 64 || width <= height) return false;
        for (uint32_t k = 0; k < max_k; ++k) {
            if (height == ((720u >> k) + 15) / 16 * 16 || height == ((704u >> k) + 15) / 16 * 16) return true;
        }
        return false;
    }
    bool upscaled_size(uint32_t width, uint32_t height) const {
        return upscaled_size_limit(width, height, (gpu1080_half_fx_ && scale_ > 1.0f) ? 1u : 4u);
    }

    Target* find_or_make(uint32_t address, uint32_t format, uint32_t pitch, uint32_t height, uint32_t tile_mode,
                         uint32_t base_reg, bool depth) {
        if (const auto it = targets_by_addr_.find(address); it != targets_by_addr_.end()) {
            for (Target* t : it->second) {
                if (t->depth == depth && t->format == format && t->pitch == pitch && t->height == height) {
                    if (!depth) t->base_reg = base_reg;
                    return t;
                }
            }
        }
        const vk::FormatInfo f = depth ? vk::depth_format(format) : vk::color_format(format);
        const MTLPixelFormat pf = metal_format(f.format);
        if (pf == MTLPixelFormatInvalid || f.compressed) {
            report_once(depth ? "unsupported depth buffer format" : "unsupported color buffer format", format);
            return nullptr;
        }
        auto t = std::make_unique<Target>();
        t->address = address;
        t->format = format;
        t->pitch = pitch;
        t->height = height;
        t->tile_mode = tile_mode;
        t->base_reg = base_reg;
        t->depth = depth;
        const bool up = upscaled_size(pitch, height);
        if (gpu1080_half_fx_ && scale_ > 1.0f) {
            if (up) ++gpu1080_half_fx_scaled_;
            else if (upscaled_size_limit(pitch, height, 4u)) ++gpu1080_half_fx_kept_1x_;
        }
        t->scale_x = up ? scale_x_ : 1.0f;
        t->scale_y = up ? scale_y_ : 1.0f;
        const uint32_t bytes = depth ? (f.format == VK_FORMAT_D16_UNORM ? 2u : 4u) : std::max(1u, f.bytes);
        t->end = static_cast<uint32_t>(std::min<uint64_t>(uint64_t{address} + uint64_t{pitch} * height * bytes, 0xFFFFFFFFu));
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                     width:scaled(pitch, t->scale_x)
                                                                                    height:scaled(height, t->scale_y)
                                                                                 mipmapped:NO];
        // Render targets without PixelFormatView usage keep Apple GPUs' lossless compression (measured 2026-12-09:
        // ~0.35 ms/frame on the M1, pixels within noise, Metal validation clean). A target that ever needs a view in
        // another format is upgraded then (with_pfv) and created with the flag from then on. NFS_METAL_PFV=1: always.
        static const bool always_pfv = std::getenv("NFS_METAL_PFV") != nullptr;
        const bool pfv = always_pfv || pfv_addresses_.count(address);
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | (pfv ? MTLTextureUsagePixelFormatView : 0);
        d.storageMode = MTLStorageModePrivate;
        t->texture = [device_ newTextureWithDescriptor:d];
        if (t->texture == nil) return nullptr;
        {
            const auto same = [](VkComponentSwizzle c) { return c == VK_COMPONENT_SWIZZLE_IDENTITY; };
            const uint64_t wb_bytes = uint64_t{pitch} * height * f.bytes;
            const bool want_wb = !depth && !up && wb_bytes <= kWriteBackBytes && same(f.swizzle.r) && same(f.swizzle.g) &&
                                 same(f.swizzle.b) && same(f.swizzle.a) && std::getenv("NFS_METAL_NO_WRITE_BACK") == nullptr;
            if (bt_cp_opt_ && want_wb) {
                t->write_back = false;
                ++bt_wb_suppressed_;
            } else {
                t->write_back = want_wb;
            }
            if (!t->write_back && t->end > t->address && (t->end - t->address) >= 65536u) {
                gpu::register_gpu_only_target_range(t->address, t->end - t->address);
            }
        }
        t->written = ++events_;
        if (std::getenv("TTT2_TRACE_TARGETS")) {
            std::fprintf(stderr, "ttt2: gpu: new %s target 0x%08X fmt 0x%03X %ux%u tile %u scale %gx%g (Metal)\n",
                         depth ? "depth" : "color", address, format, pitch, height, tile_mode,
                         static_cast<double>(t->scale_x), static_cast<double>(t->scale_y));
        }
        targets_.push_back(std::move(t));
        targets_by_addr_[address].push_back(targets_.back().get());
        ++target_epoch_;
        return targets_.back().get();
    }

    Target* color_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg) {
        const uint32_t tile_mode = (info_reg >> 8) & 0xF;
        const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
        return find_or_make(strip_swizzle(base_reg << 8, tile_mode), vk::color_buffer_surface_format(info_reg), pitch,
                            (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch, tile_mode, base_reg, false);
    }
    Target* color_target(const gx2::ColorBuffer& b) {
        return color_target(vk::slice_base(view_address(b.surface, b.view_mip) >> 8, b.cb_color_size, b.cb_color_info,
                                           b.view_first_slice),
                            b.cb_color_size, b.cb_color_info);
    }
    Target* depth_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg) {
        const uint32_t tile_mode = (info_reg >> 15) & 0xF;
        const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
        return find_or_make(strip_swizzle(base_reg << 8, tile_mode), vk::depth_buffer_surface_format(info_reg), pitch,
                            (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch, tile_mode, base_reg, true);
    }
    Target* depth_target(const gx2::DepthBuffer& b) {
        return depth_target(view_address(b.surface, b.view_mip) >> 8, b.db_depth_size, b.db_depth_info);
    }
    Target* find_target(uint32_t address, uint32_t format, bool depth) {
        const auto it = targets_by_addr_.find(address);
        if (it == targets_by_addr_.end()) return nullptr;
        Target* best = nullptr;
        for (Target* t : it->second) {
            if (t->depth != depth) continue;
            if (format != 0 && (t->format & 0x3F) != (format & 0x3F)) continue;
            if (best == nullptr || t->written > best->written) best = t;
        }
        return best;
    }

    static constexpr uint64_t kWriteBackBytes = 64u << 10;
    struct WriteBack {
        uint64_t value;
        uint32_t address, base_reg, tile_mode, bpp, pitch, height, bytes;
        id<MTLBuffer> buffer;
    };
    std::mutex write_back_mutex_;
    std::deque<WriteBack> write_backs_;
    std::vector<id<MTLBuffer>> write_back_free_;
    std::vector<Target*> write_back_queue_;
    uint64_t write_back_count_ = 0;

    void note_written(Target* t) {
        if (replaying_) return; // (NFS_REPLAY60: the game sees the real frame's results only)
        if (t->write_back && !t->write_back_queued) {
            t->write_back_queued = true;
            write_back_queue_.push_back(t);
        }
    }
    void copy_write_backs() {
        if (write_back_queue_.empty()) return;
        for (Target* t : write_back_queue_) flush_clear(t);
        id<MTLBlitCommandEncoder> blit = blit_encoder("write-back");
        const uint64_t value = submitted_ + 1; // this command buffer's
        for (Target* t : write_back_queue_) {
            t->write_back_queued = false;
            const uint32_t bytes = std::max(1u, vk::color_format(t->format).bytes);
            const uint32_t size = t->pitch * t->height * bytes;
            id<MTLBuffer> buffer = nil;
            {
                std::lock_guard lock(write_back_mutex_);
                if (!write_back_free_.empty()) {
                    buffer = write_back_free_.back();
                    write_back_free_.pop_back();
                }
            }
            if (buffer == nil) buffer = [device_ newBufferWithLength:kWriteBackBytes options:MTLResourceStorageModeShared];
            [blit copyFromTexture:t->texture
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(t->pitch, t->height, 1)
                                toBuffer:buffer
                       destinationOffset:0
                  destinationBytesPerRow:t->pitch * bytes
                destinationBytesPerImage:size];
            const uint32_t tile_mode = t->tile_mode;
            std::lock_guard lock(write_back_mutex_);
            write_backs_.push_back({value, t->address, t->base_reg, tile_mode, bytes * 8, t->pitch, t->height, size, buffer});
            ++write_back_count_;
        }
        write_back_queue_.clear();
    }

    // Gives `t` PixelFormatView usage (see target creation) before a view in another format: a new texture with
    // the flag and the old content copied in (the blit ends the open pass, so no pass keeps the old one).
    std::unordered_set<uint32_t> pfv_addresses_;
    uint64_t pfv_upgrades_ = 0;
    void with_pfv(Target& t, MTLPixelFormat want) {
        if (t.texture == nil || want == t.texture.pixelFormat || (t.texture.usage & MTLTextureUsagePixelFormatView)) return;
        pfv_addresses_.insert(t.address);
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.texture.pixelFormat
                                                                                     width:t.texture.width
                                                                                    height:t.texture.height
                                                                                 mipmapped:NO];
        d.usage = t.texture.usage | MTLTextureUsagePixelFormatView;
        d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> fresh = [device_ newTextureWithDescriptor:d];
        if (fresh == nil) return;
        if (tape24_ && !producer26(&t)) tape24_->copy(Op24::All, t.texture, fresh);
        if (id<MTLBlitCommandEncoder> blit = blit_encoder("pfv upgrade")) [blit copyFromTexture:t.texture toTexture:fresh];
        if (bt_cp_opt_) pfv_retired_.push_back(t.texture);
        t.texture = fresh;
        t.views.clear();
        ++pfv_upgrades_;
        if (pfv_upgrades_ <= 8 && std::getenv("NFS_METAL_PASS_STATS"))
            std::fprintf(stderr, "ttt2: gpu: target %08X fmt %u gets PixelFormatView (view as %u)%c", t.address,
                         (unsigned)t.texture.pixelFormat, (unsigned)want, 10);
    }

    // `t`'s image as `format` (same size per pixel), or nil.
    id<MTLTexture> view_as(Target& t, MTLPixelFormat format) {
        if (t.texture.pixelFormat == format) return t.texture;
        if (t.depth || has_stencil(format)) return nil;
        with_pfv(t, format);
        auto& v = t.views[static_cast<uint32_t>(format)];
        if (v == nil) v = [t.texture newTextureViewWithPixelFormat:format];
        return v;
    }

    static bool option(const char* key) {
        const char* value = std::getenv(key);
        return value && std::strcmp(value, "1") == 0;
    }
    const bool copy_alias_ = option("NFS_METAL_TARGET_COW");
    const bool shadow_atlas_on_ = !option("NFS_METAL_NO_SHADOW_ATLAS"); // (Codex patch 3: -0.3 ms, pixel-clean)
    const bool depth_views_ = option("NFS_DEPTH_VIEWS");
    const bool draw_cache_ = option("NFS_DRAW_CACHE");
    const bool n60_times_ = gpu::n60_times_enabled();
    const bool n60_present_ = option("NFS_N60_PRESENT");
    const bool panel_requested_ = option("NFS_N60_PANEL");
    const bool panel_ab_ = option("NFS_N60_PANEL_AB");
    const bool panel_times_ = option("NFS_N60_PANEL_TIMES");
    const bool panel_direct_requested_ = option("NFS_N60_PANEL_DIRECT");
    const bool n60_fast_draw_ = option("NFS_N60_FAST_DRAW");
    const bool n60_half_world_ = option("NFS_N60_HALF_WORLD");
    const bool hd60_metalfx_ = option("NFS_HD60_METALFX");
    const bool hd60_copies_ = option("NFS_HD60_COPIES");
    const bool hd60_tiles_ = option("NFS_HD60_TILES");
    const bool hd60_cube_chain_ = option("NFS_HD60_CUBE_CHAIN");
    const bool gpu1080_half_fx_ = option("NFS_GPU1080_HALF_FX");
    const bool gpu1080_fast_cube_ = option("NFS_GPU1080_FAST_CUBE");
    const bool gpu1080_half_refl_ = option("NFS_GPU1080_HALF_REFL");
    const bool gpu1080_blit_present_ = option("NFS_GPU1080_BLIT_PRESENT");
    const bool pres_ded_queue_ = option("NFS_PRES_DEDICATED_QUEUE");
    const bool pres_pacing_ = option("NFS_PRES_PACING");
    const int pres_max_inflight_ = [] {
        const char* v = std::getenv("NFS_PRES_MAX_INFLIGHT");
        if (!v || !*v) return 1;
        return std::clamp(std::atoi(v), 0, 2);
    }();
    id<MTLCommandQueue> present_queue_ = nil;
    id<MTLEvent> present_event_ = nil;
    uint64_t present_event_val_ = 0;
    std::atomic<uint64_t> pres_ded_queue_submitted_{0};
    std::atomic<uint64_t> pres_gpu_ns_{0}, pres_gpu_samples_{0};
    std::atomic<uint64_t> pres_drawable_wait_ns_{0}, pres_drawable_calls_{0};
    uint64_t pres_pace_wait_ns_ = 0, pres_pace_waits_ = 0, pres_pace_timeouts_ = 0, pres_pace_reclaimed_ = 0;
    uint64_t n60_present_dropped_busy_ = 0, n60_present_dropped_evict_ = 0;
    uint64_t prev_present_dropped_ = 0;
    uint64_t gpu1080_half_fx_scaled_ = 0, gpu1080_half_fx_kept_1x_ = 0;
    uint64_t gpu1080_fc_slices_skipped_ = 0, gpu1080_fc_slices_copied_ = 0;
    uint64_t gpu1080_fc_mipgen_skipped_ = 0, gpu1080_fc_mipgen_done_ = 0;
    uint64_t gpu1080_refl_draws_[4]{}, gpu1080_refl_clears_ = 0, gpu1080_refl_copies_ = 0;
    std::atomic<uint64_t> gpu1080_blit_present_hits_{0}, gpu1080_blit_present_fallbacks_{0};
    const bool bt_cp_opt_ = cafe_bt_option("NFS_BT_CP_OPT");
    std::vector<id<MTLTexture>> pfv_retired_;
    std::vector<id> bt_arc_guard_;
    const Registers* cached_env_regs_ = nullptr;
    uint64_t cached_vs_env_gen_ = 0, cached_ps_env_gen_ = 0;
    uint64_t cached_vs_alu_gen_ = 0, cached_ps_alu_gen_ = 0;
    ShaderEnvironment cached_vs_env_{}, cached_ps_env_{};
    uint64_t cached_vs_env_key_ = 0, cached_ps_env_key_ = 0;
    uint64_t bt_env_hits_ = 0, bt_env_misses_ = 0, bt_alu_gen_hits_ = 0, bt_wb_suppressed_ = 0;
    uint64_t hd60_fx_frames_ = 0, hd60_fx_direct_ = 0;
    uint64_t hd60_cow_aliases_ = 0, hd60_clears_before_copy_ = 0, hd60_scan_elided_ = 0;
    std::atomic<uint64_t> hd60_present_dontcare_{0};
    uint64_t hd60_cube_draws_[4]{}, hd60_cube_clears_ = 0;
    Target* hd60_scan_target_ = nullptr;
    id<MTLTexture> hd60_scan_tex_ = nil;
    void materialize_hd60_scan(const Target* written = nullptr) {
        if (hd60_scan_target_ == nullptr) return;
        if (written != nullptr && written != hd60_scan_target_) return;
        id<MTLTexture> src = hd60_scan_tex_;
        hd60_scan_target_ = nullptr;
        hd60_scan_tex_ = nil;
        if (src == nil) return;
        const uint32_t width = static_cast<uint32_t>(src.width);
        const uint32_t height = static_cast<uint32_t>(src.height);
        __strong id<MTLTexture>& scan = scan_[0];
        if (scan == nil || scan.width != width || scan.height != height || scan.pixelFormat != src.pixelFormat) {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src.pixelFormat
                                                                                         width:width
                                                                                        height:height
                                                                                     mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModePrivate;
            if (display_format(d.pixelFormat) != d.pixelFormat) d.usage |= MTLTextureUsagePixelFormatView;
            scan = [device_ newTextureWithDescriptor:d];
        }
        if (scan == nil) return;
        id<MTLBlitCommandEncoder> blit = blit_encoder("scan materialize");
        if (blit == nil) return;
        [blit copyFromTexture:src
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(width, height, 1)
                    toTexture:scan
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    unsigned hd60_cube_chain_target(const Target* t) const {
        if (!hd60_cube_chain_ || replay60_ || !t || t->depth) return 0;
        if (t->pitch != t->height) return 0;
        const uint32_t a = t->address, w = t->pitch;
        const auto in_six = [&](uint32_t base, uint32_t step) {
            return a >= base && (a - base) < step * 6u && ((a - base) % step) == 0;
        };
        if (w == 128) {
            if (in_six(0xf5e40000u, 0x10000u)) return 1;
            if (in_six(0xf5c60000u, 0x10000u)) return 2;
        } else if (w == 64) {
            if (in_six(0xf5ec0000u, 0x4000u)) return 1;
        } else if (w == 32) {
            if (in_six(0xf5ee0000u, 0x1000u)) return 1;
            if (in_six(0x120d4000u, 0x1000u) || in_six(0x120dc000u, 0x1000u)) return 3;
        }
        return 0;
    }
    bool hd60_skip_cube_chain_target(const Target* t) const {
        if (!hd60_cube_chain_target(t)) return false;
        return (frame_number_ & 1) != 0 && t->ever_drawn && t->written > t->overwritten && !t->pending_clear;
    }
    // NFS_GPU1080_HALF_REFL=1: 30 Hz Wii-U-rate environment reflections (cubemap + 36-pass
    // derivative chain + 512x128 planar road reflection) while keeping ALL shadow cascades at 60 Hz.
    unsigned gpu1080_refl_target(const Target* t) const {
        if (!gpu1080_half_refl_ || replay60_ || !t) return 0;
        const uint32_t a = t->address, w = t->pitch, h = t->height;
        // Group 1: 256x256 reflection cubemap (6 faces + private cube depth F5F6C000; never TV depth F58E0000).
        if (w == 256 && h == 256) {
            if (t->depth) return a == 0xf5f6c000u ? 1u : 0u;
            if (a >= 0xf5cc0000u && a <= 0xf5e00000u && ((a - 0xf5cc0000u) % 0x40000u) == 0) return 1u;
        }
        // Group 2: 36-pass cube mips/filters/irradiance (never 32x32 lens-flare target F5F68000).
        if (!t->depth && w == h) {
            const auto in_six = [&](uint32_t base, uint32_t step) {
                return a >= base && (a - base) < step * 6u && ((a - base) % step) == 0;
            };
            if (w == 128 && (in_six(0xf5e40000u, 0x10000u) || in_six(0xf5c60000u, 0x10000u))) return 2u;
            if (w == 64 && in_six(0xf5ec0000u, 0x4000u)) return 2u;
            if (w == 32 && (in_six(0xf5ee0000u, 0x1000u) || in_six(0x120d4000u, 0x1000u) ||
                            in_six(0x120dc000u, 0x1000u))) return 2u;
        }
        // Group 3: 512x128 planar road reflection chain + its 5 mips (sole external consumer: 121E4000 at TV slot 12).
        if (w == 512 && h == 128) {
            if (t->depth) return (a == 0x12164000u || a == 0x121a4000u) ? 3u : 0u;
            if (a == 0xf5ee8000u || a == 0xf5f28000u || a == 0x120e4000u || a == 0x12124000u ||
                a == 0x121e4000u) return 3u;
        }
        if (!t->depth) {
            if ((a == 0x12224000u && w == 256 && h == 64) ||
                (a == 0x12234000u && w == 128 && h == 32) ||
                (a == 0x12238000u && w <= 64 && h <= 32) ||
                ((a == 0x12239000u || a == 0x12239400u) && w <= 64 && h <= 32)) return 3u;
        }
        return 0;
    }
    bool gpu1080_skip_refl_target(const Target* t) const {
        if (!gpu1080_refl_target(t)) return false;
        return (frame_number_ & 1) != 0 && t->ever_drawn && t->written > t->overwritten && !t->pending_clear;
    }
    bool gpu1080_skip_refl_copy(const Target* to) const {
        if (!gpu1080_refl_target(to)) return false;
        return (frame_number_ & 1) != 0 && frame_number_ > 2 && to->written > to->overwritten && !to->pending_clear;
    }
    unsigned gpu1080_skip_refl_pass(const std::array<Target*, 8>& colors, uint32_t color_count,
                                    const Target* depth) const {
        if (!gpu1080_half_refl_ || replay60_ || !(frame_number_ & 1)) return 0;
        if (color_count == 0) return gpu1080_skip_refl_target(depth) ? gpu1080_refl_target(depth) : 0;
        if (color_count == 1) {
            if (!colors[0]) return 0;
            const unsigned k = gpu1080_refl_target(colors[0]);
            if (!k || !gpu1080_skip_refl_target(colors[0])) return 0;
            if (k == 1) {
                if (depth && depth->address != 0xf58e0000u && depth->address != 0xf5f6c000u) return 0;
            } else if (k == 2) {
                if (depth != nullptr) return 0;
            } else if (k == 3) {
                if (depth && gpu1080_refl_target(depth) != 3u) return 0;
            }
            return k;
        }
        bool any = false;
        for (uint32_t i = 0; i < color_count; ++i) {
            if (!colors[i]) continue;
            if (gpu1080_refl_target(colors[i]) != 3u || !gpu1080_skip_refl_target(colors[i])) return 0;
            any = true;
        }
        if (!any) return 0;
        if (depth && (gpu1080_refl_target(depth) != 3u || !gpu1080_skip_refl_target(depth))) return 0;
        return 3u;
    }
    // 4-slot stage-boundary GPU hardware timestamp ring for NFS_N60_TIMES=1 (actual GPU ticks, not CB duration).
    static constexpr size_t kN60GpuMaxPasses = 512;
    struct N60GpuPass {
        uint32_t sample = 0;
        bool blit = false;
    };
    struct N60GpuSlot {
        id<MTLCounterSampleBuffer> buffer = nil;
        std::vector<N60GpuPass> passes;
        uint64_t fence = 0;
        bool submitted = false;
    };
    N60GpuSlot n60_gpu_ring_[4]{};
    bool n60_gpu_avail_ = false;
    int n60_gpu_cur_ = -1;
    uint64_t n60_gpu_render_ns_ = 0, n60_gpu_blit_ns_ = 0, n60_gpu_samples_ = 0;
    void init_n60_gpu_timer() {
        id<MTLCounterSet> set = nil;
        for (id<MTLCounterSet> c in device_.counterSets) {
            if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) set = c;
        }
        if (set == nil || ![device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
        for (auto& slot : n60_gpu_ring_) {
            MTLCounterSampleBufferDescriptor* cd = [MTLCounterSampleBufferDescriptor new];
            cd.counterSet = set;
            cd.storageMode = MTLStorageModeShared;
            cd.sampleCount = kN60GpuMaxPasses * 4;
            NSError* err = nil;
            slot.buffer = [device_ newCounterSampleBufferWithDescriptor:cd error:&err];
            if (slot.buffer == nil) return;
            slot.passes.reserve(192);
        }
        n60_gpu_avail_ = true;
    }
    void n60_gpu_begin_frame() {
        if (!n60_gpu_avail_ || replay60_) return;
        if (n60_gpu_cur_ >= 0) return;
        for (int i = 0; i < 4; ++i) {
            if (!n60_gpu_ring_[i].submitted) {
                n60_gpu_ring_[i].passes.clear();
                n60_gpu_cur_ = i;
                return;
            }
        }
    }
    void n60_gpu_end_frame() {
        if (!n60_gpu_avail_ || n60_gpu_cur_ < 0) return;
        auto& slot = n60_gpu_ring_[n60_gpu_cur_];
        if (slot.passes.empty()) return;
        slot.fence = cmd_ != nil ? submitted_ + 1 : submitted_;
        slot.submitted = true;
        n60_gpu_cur_ = -1;
    }
    void n60_gpu_resolve() {
        if (!n60_gpu_avail_) return;
        const uint64_t done = completed_.load();
        const auto ok = [](uint64_t v) { return v != MTLCounterErrorValue && v != 0; };
        for (auto& slot : n60_gpu_ring_) {
            if (!slot.submitted || done < slot.fence) continue;
            const size_t n = slot.passes.size();
            if (n > 0) {
                NSData* data = [slot.buffer resolveCounterRange:NSMakeRange(0, n * 4)];
                if (data != nil && data.length >= n * 4 * sizeof(MTLCounterResultTimestamp)) {
                    const auto* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
                    uint64_t render_ticks = 0, blit_ticks = 0;
                    for (const auto& p : slot.passes) {
                        const uint64_t vs = ts[p.sample].timestamp, ve = ts[p.sample + 1].timestamp;
                        if (p.blit) {
                            if (ok(vs) && ok(ve) && ve > vs) blit_ticks += (ve - vs);
                        } else {
                            const uint64_t fs = ts[p.sample + 2].timestamp, fe = ts[p.sample + 3].timestamp;
                            if (ok(fs) && ok(fe) && fe > fs) render_ticks += (fe - fs);
                            else if (ok(vs) && ok(ve) && ve > vs) render_ticks += (ve - vs);
                        }
                    }
                    n60_gpu_render_ns_ += render_ticks;
                    n60_gpu_blit_ns_ += blit_ticks;
                    ++n60_gpu_samples_;
                }
            }
            slot.passes.clear();
            slot.submitted = false;
        }
    }
    uint64_t target_epoch_ = 0;
    uint64_t n60_draw_ns_ = 0, n60_present_ns_ = 0;
    uint64_t n60_present_queued_ = 0, n60_present_dropped_ = 0;
    uint64_t n60_tex_hits_ = 0, n60_tex_misses_ = 0;
    uint64_t n60_samp_hits_ = 0, n60_samp_misses_ = 0;
    uint64_t n60_tgt_hits_ = 0, n60_tgt_misses_ = 0;
    uint64_t n60_dc_slots_skipped_ = 0, n60_fast_idx_ = 0;
    uint64_t n60_half_draws_[3]{}, n60_half_clears_ = 0;
    struct N60ColorTargetMru {
        uint64_t epoch = UINT64_MAX;
        uint32_t base = 0, size = 0, info = 0, slice = 0, base_reg = 0;
        Target* target = nullptr;
    } n60_ct_mru_[8]{};
    struct N60DepthTargetMru {
        uint64_t epoch = UINT64_MAX;
        uint32_t base = 0, size = 0, info = 0;
        Target* target = nullptr;
    } n60_dt_mru_{};
    struct N60TexSlotMru {
        uint64_t target_epoch = UINT64_MAX;
        uint32_t words[7]{};
        Texture* tex = nullptr;
    } n60_tex_mru_[2][abi::kTextureSlots]{};
    struct N60SampSlotMru {
        uint32_t words[3]{};
        bool compare = false;
        id<MTLSamplerState> state = nil;
    } n60_samp_mru_[2][abi::kTextureSlots]{};
    unsigned n60_half_target(const Target* t) const {
        if (!n60_half_world_ || replay60_ || !t) return 0;
        const uint32_t a = t->address;
        if (t->depth && t->pitch == 1024 && t->height == 1024 && (t->format & 63) == 5 &&
            (a == 0xf4720000 || a == 0xf4920000)) {
            return 1;
        }
        if (t->pitch == 256 && t->height == 256) {
            if (t->depth) return a == 0xf5f6c000 ? 2 : 0;
            if (a >= 0xf5cc0000 && a <= 0xf5e00000 && !(a & 0x3ffff)) return 2;
        }
        return 0;
    }
    bool n60_skip_target(const Target* t) const {
        if (!n60_half_target(t)) return false;
        return (frame_number_ & 1) != 0 && t->ever_drawn && t->written > t->overwritten && !t->pending_clear;
    }
    unsigned n60_skip_pass(const std::array<Target*, 8>& colors, uint32_t color_count, const Target* depth) const {
        if (!n60_half_world_ || replay60_ || !(frame_number_ & 1)) return 0;
        if (color_count > 1) return 0;
        if (color_count == 0) return n60_skip_target(depth) ? n60_half_target(depth) : 0;
        if (!colors[0]) return 0;
        if (depth && depth->address != 0xf58e0000 && depth->address != 0xf5f6c000) return 0;
        return n60_skip_target(colors[0]) ? n60_half_target(colors[0]) : 0;
    }
    // Per-pass real-frame draw cache (NFS_DRAW_CACHE=1): cleared on end_pass().
    std::array<id<MTLTexture>, abi::kTextureSlots> bound_vs_tex_{}, bound_ps_tex_{};
    std::array<id<MTLSamplerState>, abi::kTextureSlots> bound_vs_samp_{}, bound_ps_samp_{};
    id<MTLBuffer> bound_vs_buf0_ = nil, bound_ps_buf0_ = nil;
    id<MTLBuffer> cached_dc_buf_ = nil;
    size_t cached_dc_off_ = 0;
    abi::DrawConstants cached_dc_{};
    bool cached_dc_valid_ = false, cached_vs_dc_valid_ = false, cached_ps_dc_valid_ = false;
    uint8_t cached_vs_regs_[4096]{}, cached_ps_regs_[4096]{};
    uint32_t cached_vs_regs_len_ = 0, cached_ps_regs_len_ = 0;
    // Cross-pass MRU lookup caches (keyed by exact canonical inputs + shader_epoch_).
    uint64_t shader_epoch_ = 0;
    struct ShaderMru {
        uint64_t epoch = UINT64_MAX, env_key = 0;
        uint32_t addr = 0, size = 0, fetch_addr = 0, fetch_size = 0;
        Shader* shader = nullptr;
    } last_vs_, last_ps_;
    bool last_pipe_valid_ = false;
    PipelineKey last_pipe_key_{};
    id<MTLRenderPipelineState> last_pipe_ = nil;
    bool last_dss_valid_ = false;
    uint32_t last_dss_words_[5]{};
    id<MTLDepthStencilState> last_dss_ = nil;
    uint64_t dc_tex_skipped_ = 0, dc_tex_done_ = 0, dc_const_skipped_ = 0, dc_const_done_ = 0;
    uint64_t dc_shader_hits_ = 0, dc_shader_misses_ = 0;
    uint64_t dc_pipe_hits_ = 0, dc_pipe_misses_ = 0;
    uint64_t dc_dss_hits_ = 0, dc_dss_misses_ = 0;
    uint64_t dc_bytes_saved_ = 0;
    void reset_draw_cache_pass() {
        bound_vs_tex_.fill(nil);
        bound_vs_samp_.fill(nil);
        bound_ps_tex_.fill(nil);
        bound_ps_samp_.fill(nil);
        bound_vs_buf0_ = nil;
        bound_ps_buf0_ = nil;
        cached_dc_buf_ = nil;
        cached_dc_off_ = 0;
        cached_dc_valid_ = false;
        cached_vs_dc_valid_ = false;
        cached_ps_dc_valid_ = false;
        cached_vs_regs_len_ = 0;
        cached_ps_regs_len_ = 0;
        cached_vs_alu_gen_ = 0;
        cached_ps_alu_gen_ = 0;
    }
    id<MTLComputePipelineState> stencil_view_pso_ = nil;
    std::shared_ptr<std::atomic<uint64_t>> g_stencil_views_ = std::make_shared<std::atomic<uint64_t>>(0);
    uint64_t depth_views_used_ = 0, depth_views_ro_used_ = 0, depth_views_fallback_ = 0;
    uint64_t stencil_views_used_ = 0, stencil_views_fallback_ = 0;
    bool draw_depth_writes_ = false;
    bool pass_depth_written_ = false, pass_depth_sampled_ = false;
    static bool stencil_ops_modify(uint32_t depth_control, uint32_t shift_ops, uint32_t ref) {
        if (((ref >> 16) & 0xFF) == 0) return false;
        const uint32_t fail = (depth_control >> shift_ops) & 7;
        const uint32_t zpass = (depth_control >> (shift_ops + 3)) & 7;
        const uint32_t zfail = (depth_control >> (shift_ops + 6)) & 7;
        return fail != 0 || zpass != 0 || zfail != 0;
    }
    static bool draw_writes_depth_stencil(const Target* depth, uint32_t depth_control, uint32_t ref, uint32_t ref_bf) {
        if (!depth) return false;
        if ((depth_control >> 2) & 1) return true; // Z_WRITE_ENABLE
        if (has_stencil(depth->texture.pixelFormat) && (depth_control & 1)) {
            if (stencil_ops_modify(depth_control, 11, ref)) return true;
            if (((depth_control >> 7) & 1) && stencil_ops_modify(depth_control, 23, ref_bf)) return true;
        }
        return false;
    }
    void initDepthViews() {
        static const char* source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void unpack_stencil_view(texture2d<uint, access::read> src [[texture(0)]],
                                texture2d<float, access::write> dst [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    uint s = (gid.x < src.get_width() && gid.y < src.get_height()) ? src.read(gid).x : 0u;
    dst.write(float4(float(s) * (1.0f / 255.0f), 0.0f, 0.0f, 1.0f), gid);
}
)msl";
        NSError* err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"unpack_stencil_view"];
        if (fn) stencil_view_pso_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
        std::fprintf(stderr, "nfs: depth_views: NFS_DEPTH_VIEWS=1 active (stencil_pso %s)\n",
                     stencil_view_pso_ ? "ready" : "unavailable, using staging copy");
    }
    id<MTLTexture> shadow_atlas_ = nil;
    bool atlas_pass_ = false;
    uint64_t shared_copies_ = 0, preserved_copies_ = 0, band_passes_ = 0, bands_in_ = 0, bands_out_ = 0;

    void copy_rectangle(id<MTLTexture> src, NSUInteger sy, id<MTLTexture> dst, NSUInteger dy,
                        NSUInteger w, NSUInteger h, const char* why, bool record = true) {
        if (tape24_ && record) tape24_->copy(Op24::Rect, src, dst, w, h, sy, dy);
        [blit_encoder(why) copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, sy, 0)
                                sourceSize:MTLSizeMake(w, h, 1) toTexture:dst destinationSlice:0 destinationLevel:0
                         destinationOrigin:MTLOriginMake(0, dy, 0)];
    }

    void detach_copy(Target& t, bool preserve) {
        Target* peer = t.copy_peer;
        if (!peer) return;
        materialize_hd60_scan(&t);
        id<MTLTexture> spare = t.copy_spare ? t.copy_spare : peer->copy_spare;
        if (preserve) {
            copy_rectangle(t.texture, 0, spare, 0, spare.width, spare.height, "target COW detach", !producer26(&t));
            ++preserved_copies_;
        }
        t.texture = spare;
        t.views.clear();
        t.copy_peer = peer->copy_peer = nullptr;
        t.copy_spare = peer->copy_spare = nil;
    }

    static bool fully_cleared(const Target& t) {
        return t.pending_clear && (!t.depth || (t.clear_depth && (!has_stencil(t.texture.pixelFormat) || t.clear_stencil)));
    }

    // Each target keeps a band-sized allocation for ordinary reads, mixed framebuffer draws and hardware clears.
    // Exactly one backing is authoritative. Changing backing preserves the logical target and its guest address.
    void move_band(Target& t, bool to_atlas) {
        if (t.shadow_band < 0 || t.band_live == to_atlas) return;
        const NSUInteger y = t.shadow_band * t.texture.height;
        if (to_atlas) {
            copy_rectangle(t.texture, 0, shadow_atlas_, y, t.texture.width, t.texture.height, "shadow band in", !producer26(&t));
            ++bands_in_;
        } else {
            copy_rectangle(shadow_atlas_, y, t.texture, 0, t.texture.width, t.texture.height, "shadow band out", !producer26(&t));
            ++bands_out_;
        }
        t.band_live = to_atlas;
    }

    void copy_target_region(Target& src, Target& dst, uint32_t width, uint32_t height, const char* op) {
        if (skip_drc_) src.drc_observed = true;
        if (replaying_ && producer26(&dst)) return;
        if (&src == &dst) return;
        if (src.scale_x != dst.scale_x || src.scale_y != dst.scale_y) {
            report_once("copy between targets of other scales (not done yet), fmt", src.format);
            return;
        }
        id<MTLTexture> from = view_as(src, dst.texture.pixelFormat);
        if (from == nil) {
            report_once("copy between targets of other formats (not done yet), fmt", src.format);
            return;
        }
        materialize_hd60_scan(&dst);
        flush_clear(&src);
        const uint32_t w = std::min<uint32_t>({scaled(width, dst.scale_x), static_cast<uint32_t>(src.texture.width),
                                               static_cast<uint32_t>(dst.texture.width)});
        const uint32_t h = std::min<uint32_t>({scaled(height, dst.scale_y), static_cast<uint32_t>(src.texture.height),
                                               static_cast<uint32_t>(dst.texture.height)});
        const bool full = w == dst.texture.width && h == dst.texture.height;
        if (hd60_copies_ && full && dst.pending_clear) {
            dst.pending_clear = dst.clear_depth = dst.clear_stencil = false;
            ++hd60_clears_before_copy_;
        } else {
            flush_clear(&dst);
        }
        from = view_as(src, dst.texture.pixelFormat); // a pending clear may have detached the source
        if (from == nil) return;
        const bool share = (copy_alias_ || hd60_copies_) && full && w >= 1024 && w == src.texture.width && h == src.texture.height &&
                           src.depth == dst.depth && src.texture.pixelFormat == dst.texture.pixelFormat &&
                           src.shadow_band < 0 && dst.shadow_band < 0 &&
                           ((!src.copy_peer && !dst.copy_peer) || src.copy_peer == &dst);
        static const bool trace = option("NFS_METAL_TRACE_TARGET_COPY");
        if (trace && total_frames_ >= 3000 && total_frames_ < 3002) {
            std::fprintf(stderr, "targetcopy f%llu %s %08X/%03X pf%u %ux%u -> %08X/%03X pf%u %ux%u rect %ux%u full=%d share=%d\n",
                         (unsigned long long)total_frames_, op, src.address, src.format, (unsigned)src.texture.pixelFormat,
                         (unsigned)src.texture.width, (unsigned)src.texture.height, dst.address, dst.format,
                         (unsigned)dst.texture.pixelFormat, (unsigned)dst.texture.width, (unsigned)dst.texture.height,
                         w, h, full, share);
        }
        if (share) {
            ++shared_copies_;
            if (hd60_copies_) ++hd60_cow_aliases_;
            end_pass("target copy alias");
            if (!dst.copy_peer) {
                dst.copy_spare = dst.texture;
                dst.texture = src.texture;
                dst.views.clear();
                src.copy_peer = &dst;
                dst.copy_peer = &src;
            }
        } else {
            move_band(src, false);
            if (full) dst.band_live = false;
            else move_band(dst, false);
            detach_copy(dst, !full);
            copy_rectangle(from, 0, dst.texture, 0, w, h, "target copy", !producer26(&dst));
        }
        dst.written = ++events_;
        if (trace_replay_frame()) trace_op(op, src.address, dst.address, share);
        note_written(&dst);
    }

    // A clear not yet folded into a pass's load action: done now with an empty pass.
    void flush_clear(Target* t) {
        if (t == nullptr || !t->pending_clear) return;
        detach_copy(*t, !fully_cleared(*t));
        t->band_live = false; // atlas members are D16; this standalone load clear replaces every depth value
        end_encoders("pending clear");
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        apply_clear(rp, t);
        if (n60_times_ && !replay60_ && n60_gpu_cur_ >= 0 &&
            !(time_buffer_ != nil && total_frames_ == time_frame_req_) &&
            n60_gpu_ring_[n60_gpu_cur_].passes.size() < kN60GpuMaxPasses) {
            auto& slot = n60_gpu_ring_[n60_gpu_cur_];
            const uint32_t sample = static_cast<uint32_t>(slot.passes.size() * 4);
            auto* sa = rp.sampleBufferAttachments[0];
            sa.sampleBuffer = slot.buffer;
            sa.startOfVertexSampleIndex = sample;
            sa.endOfVertexSampleIndex = sample + 1;
            sa.startOfFragmentSampleIndex = sample + 2;
            sa.endOfFragmentSampleIndex = sample + 3;
            slot.passes.push_back({sample, false});
        }
        if (tape24_ && !producer26(t)) tape24_->pass(rp, t->address);
        [[cmd() renderCommandEncoderWithDescriptor:rp] endEncoding];
    }
    // Sets `t` (with its pending clear, if any) as an attachment of `rp`; color index `i`.
    void apply_clear(MTLRenderPassDescriptor* rp, Target* t, uint32_t i = 0) {
        if (!t->depth) {
            rp.colorAttachments[i].texture = t->texture;
            rp.colorAttachments[i].loadAction = t->pending_clear ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.colorAttachments[i].clearColor = t->clear_color;
            rp.colorAttachments[i].storeAction = MTLStoreActionStore;
        } else {
            rp.depthAttachment.texture = t->texture;
            rp.depthAttachment.loadAction = t->pending_clear && t->clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.depthAttachment.clearDepth = t->clear_depth_value;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            if (has_stencil(t->texture.pixelFormat)) {
                rp.stencilAttachment.texture = t->texture;
                rp.stencilAttachment.loadAction =
                    t->pending_clear && t->clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
                rp.stencilAttachment.clearStencil = t->clear_stencil_value;
                rp.stencilAttachment.storeAction = MTLStoreActionStore;
            }
        }
        t->pending_clear = t->clear_depth = t->clear_stencil = false;
    }

    void note_cpu_write(uint32_t address, uint32_t size, bool invalidate_only) {
        if (size == 0) return;
        const uint64_t end = uint64_t{address} + size;
        mark_textures_dirty(address, end);
        if (size < 0x10000000) {
            uint64_t now = 0;
            for (auto& t : targets_) {
                if (t->address < end && t->end > address) {
                    if (invalidate_only && t->written + 4096 > events_) continue; // (drawn lately: content kept)
                    t->ever_drawn = t->cube_face = t->cube_depth = false;
                    t->overwritten = now ? now : (now = ++events_);
                }
            }
        }
        if (end - address > (64u << 20)) {
            programs_.clear();
            ++shader_epoch_;
            return;
        }
        bool erased_prog = false;
        for (auto it = programs_.begin(); it != programs_.end();) {
            const uint32_t a = static_cast<uint32_t>(it->first >> 32), s = static_cast<uint32_t>(it->first);
            if (a < end && uint64_t{a} + s > address) {
                it = programs_.erase(it);
                erased_prog = true;
            } else ++it;
        }
        if (erased_prog) ++shader_epoch_;
    }

    // --------------------------------------------------------------- textures
    void mark_textures_dirty(uint32_t address, uint64_t end) {
        for_pages(address, end, [&](uint32_t page) {
            const auto it = texture_pages_.find(page);
            if (it == texture_pages_.end()) return;
            for (Texture* t : it->second) {
                for (const auto& range : t->memory) {
                    if (range[0] < end && range[1] > address) t->dirty = true;
                }
            }
        });
    }
    template <typename F>
    void for_pages(uint32_t address, uint64_t end, F f) {
        if (end - address > (256u << 20)) { // huge: everything
            for (auto& [page, list] : texture_pages_) f(page);
            return;
        }
        for (uint64_t page = address >> 16; page <= (end - 1) >> 16; ++page) f(static_cast<uint32_t>(page));
    }

    void create_texture_image(Texture& t, float scale_x, float scale_y) {
        const Resource r = decode_resource(t.words.data());
        const vk::FormatInfo f = vk::color_format(r.format);
        const MTLPixelFormat pf = metal_format(f.format);
        t.scale_x = scale_x;
        t.scale_y = scale_y;
        const MTLTextureType type = texture_type(r.dim);
        MTLTextureDescriptor* d = [MTLTextureDescriptor new];
        d.textureType = type;
        d.pixelFormat = pf;
        d.width = scaled(r.width, scale_x);
        d.height = type == MTLTextureType1D || type == MTLTextureType1DArray ? 1 : scaled(r.height, scale_y);
        d.depth = type == MTLTextureType3D ? r.depth : 1;
        d.arrayLength = type == MTLTextureType2DArray || type == MTLTextureType1DArray ? r.depth : 1;
        d.mipmapLevelCount = type == MTLTextureType1D || type == MTLTextureType1DArray ? 1 : r.last_level + 1;
        if (type == MTLTextureTypeCube) {
            d.arrayLength = 1;
            d.height = d.width = std::max(d.width, d.height);
        }
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        d.storageMode = MTLStorageModePrivate;
        t.texture = [device_ newTextureWithDescriptor:d];
        if (t.texture == nil) {
            t.view = nil;
            return;
        }
        const uint32_t levels = static_cast<uint32_t>(t.texture.mipmapLevelCount);
        const uint32_t base_level = std::min(std::min(r.base_level, r.last_level), levels - 1);
        const uint32_t layers = type == MTLTextureTypeCube ? 6 : static_cast<uint32_t>(t.texture.arrayLength);
        uint32_t first = std::min(r.first_slice, layers - 1);
        uint32_t count = std::min(r.last_slice, layers - 1) - first + 1;
        if (type == MTLTextureTypeCube) {
            first = 0;
            count = 6;
        } else if (type != MTLTextureType2DArray && type != MTLTextureType1DArray) {
            first = 0;
            count = 1;
        }
        t.view = [t.texture newTextureViewWithPixelFormat:pf
                                              textureType:type
                                                   levels:NSMakeRange(base_level, levels - base_level)
                                                   slices:NSMakeRange(first, count)
                                                  swizzle:MTLTextureSwizzleChannelsMake(
                                                              swizzle_of(f, r.sel[0]), swizzle_of(f, r.sel[1]),
                                                              swizzle_of(f, r.sel[2]), swizzle_of(f, r.sel[3]))];
        if (t.view == nil) t.view = t.texture;
    }

    Texture* texture(const uint32_t words[7]) {
        uint64_t key = fnv(words, 28);
        auto& entry = textures_[key];
        if (!entry) {
            const Resource r = decode_resource(words);
            const vk::FormatInfo f = vk::color_format(r.format);
            if (metal_format(f.format) == MTLPixelFormatInvalid) {
                report_once("unsupported texture format", r.format);
                textures_.erase(key);
                return nullptr;
            }
            auto t = std::make_unique<Texture>();
            std::copy(words, words + 7, t->words.begin());
            create_texture_image(*t, 1, 1);
            if (t->texture == nil) {
                report_once("texture could not be created, format", r.format);
                textures_.erase(key);
                return nullptr;
            }
            const gx2::Surface s = surface_of(r);
            t->memory[0][0] = s.image;
            t->memory[0][1] = s.image + s.image_size;
            t->memory[1][0] = s.mipmaps;
            t->memory[1][1] = s.mip_levels > 1 ? uint32_t{s.mipmaps} + s.mipmap_size : uint32_t{s.mipmaps};
            for (uint32_t level = 0; level < std::min(r.last_level + 1, 14u); ++level) {
                uint32_t address = level == 0 ? uint32_t{s.image}
                                              : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
                if (gx2::is_macro_tiled(r.tile_mode)) address &= ~0x700u;
                t->level_address[level] = address;
            }
            for (const auto& range : t->memory) {
                if (range[1] > range[0]) {
                    for (uint64_t page = range[0] >> 16; page <= (uint64_t{range[1]} - 1) >> 16; ++page) {
                        texture_pages_[static_cast<uint32_t>(page)].push_back(t.get());
                    }
                }
            }
            entry = std::move(t);
        }
        load_texture(*entry);
        entry->used_cb = submitted_ + 1; // (bound, or copied into, by the command buffer being encoded)
        return entry.get();
    }

    // Render targets at the texture's address written after the CPU last wrote it hold its contents (level 0;
    // same pixel format only for now).
    bool load_texture_from_targets(Texture& t) {
        const Resource r = decode_resource(t.words.data());
        const vk::FormatInfo f = vk::color_format(r.format);
        const MTLPixelFormat want = metal_format(f.format);
        // Level 0's target: the newest at the address; one of the texture's own format drawn later wins.
        Target* src = find_target(t.level_address[0], 0, false);
        if (src == nullptr || src->written <= src->overwritten) return false;
        if (src->texture.pixelFormat != want) {
            if (Target* same = find_target(t.level_address[0], r.format, false);
                same != nullptr && same->written > same->overwritten && same->texture.pixelFormat == want) {
                src = same;
            } else if (vk::color_format(src->format).bytes != f.bytes || f.compressed) {
                report_once("texture over a render target of another size per pixel, fmt", r.format);
                return false;
            }
        }
        if (skip_drc_) src->drc_observed = true;
        const float sx = src->scale_x, sy = src->scale_y;
        // Sampled in place when the target is the texture's exact size (one 2D level): in command order a draw then
        // sees what a copy made now would hold, without the copy and without ending the pass.
        static const bool no_alias = std::getenv("NFS_METAL_NO_ALIAS") != nullptr; // (A/B: within run-to-run noise)
        const bool drawn_now = std::find(draw_colors_.begin(), draw_colors_.end(), src) != draw_colors_.end() ||
                               draw_depth_ == src; // (the draw renders into it: a copy, as the title's snapshot)
        if (!no_alias && !drawn_now && (r.dim == gx2::kDim2D || r.dim == gx2::kDim2DMsaa) && r.last_level == 0 && r.base_level == 0 &&
            src->texture.width == scaled(r.width, sx) && src->texture.height == scaled(r.height, sy)) {
            const MTLTextureSwizzleChannels sw = MTLTextureSwizzleChannelsMake(
                swizzle_of(f, r.sel[0]), swizzle_of(f, r.sel[1]), swizzle_of(f, r.sel[2]), swizzle_of(f, r.sel[3]));
            const uint32_t key = 0x80000000u | static_cast<uint32_t>(want) << 12 | sw.red << 9 | sw.green << 6 | sw.blue << 3 | sw.alpha;
            if (want != src->texture.pixelFormat && !(src->texture.usage & MTLTextureUsagePixelFormatView)) {
                flush_clear(src);
                with_pfv(*src, want);
            }
            auto& v = src->views[key];
            if (v == nil) {
                v = [src->texture newTextureViewWithPixelFormat:want
                                                    textureType:MTLTextureType2D
                                                         levels:NSMakeRange(0, 1)
                                                         slices:NSMakeRange(0, 1)
                                                        swizzle:sw];
            }
            if (v != nil) {
                flush_clear(src);
                t.direct = v;
                t.direct_root = src->texture;
                t.alias = true;
                t.source = src;
                t.scale_x = sx;
                t.scale_y = sy;
                t.loaded = ++events_;
                t.dirty = false;
                return true;
            }
        }
        if (static const bool trace = std::getenv("NFS_METAL_TRACE_COPYTEX") != nullptr; trace) {
            static std::vector<uint64_t> seen;
            const uint64_t k = uint64_t{r.width} << 48 | uint64_t{r.height} << 32 | src->pitch << 16 | src->height ^ (r.dim << 4) ^ r.last_level ^ (drawn_now ? 0x8000 : 0);
            if (std::find(seen.begin(), seen.end(), k) == seen.end() && seen.size() < 60) {
                seen.push_back(k);
                std::fprintf(stderr, "copytex %08X tex %ux%u dim %u levels %u base %u fmt %03X | target %ux%u (img %ux%u) fmt %03X scale %g %s%c",
                             t.level_address[0], r.width, r.height, r.dim, r.last_level + 1, r.base_level, r.format, src->pitch,
                             src->height, (unsigned)src->texture.width, (unsigned)src->texture.height, src->format, (double)sx,
                             drawn_now ? "DRAWN-NOW" : "", 10);
            }
        }
        if (t.alias) {
            t.alias = false;
            t.direct = nil;
            t.direct_root = nil;
            t.loaded = 0;
        }
        if (t.scale_x != sx || t.scale_y != sy || t.texture == nil) create_texture_image(t, sx, sy);
        if (t.texture == nil) return false;
        // Every (level, slice) of a cube or array texture from the target the title rendered it to: slice k of
        // level m lies k slice sizes past the level's address (gpu/vulkan/textures.cpp).
        const MTLTextureType type = t.texture.textureType;
        const bool layered = type == MTLTextureTypeCube || type == MTLTextureType2DArray;
        const uint32_t layers = type == MTLTextureTypeCube ? 6u : layered ? static_cast<uint32_t>(t.texture.arrayLength) : 1u;
        const uint32_t levels = std::min<uint32_t>(std::min(r.last_level + 1, 14u), static_cast<uint32_t>(t.texture.mipmapLevelCount));
        struct Copy {
            Target* from;
            uint32_t level, layer;
        };
        std::vector<Copy> copies;
        uint64_t newest = 0;
        for (uint32_t level = 0; level < levels; ++level) {
            Target* base = level == 0 ? src : find_target(t.level_address[level], 0, false);
            if (base != nullptr && (base->written <= base->overwritten || vk::color_format(base->format).bytes != f.bytes ||
                                    base->scale_x != sx || base->scale_y != sy)) {
                base = nullptr;
            }
            if (base == nullptr) {
                if (level == 0) return false;
                continue;
            }
            const uint64_t slice_bytes = uint64_t{base->pitch} * base->height * vk::color_format(base->format).bytes;
            for (uint32_t layer = 0; layer < layers; ++layer) {
                Target* from = base;
                if (layer > 0) {
                    from = find_target(static_cast<uint32_t>(t.level_address[level] + layer * slice_bytes), 0, false);
                    if (from && (from->written <= from->overwritten || vk::color_format(from->format).bytes != f.bytes ||
                                 from->scale_x != sx || from->scale_y != sy)) {
                        from = nullptr;
                    }
                }
                if (from == nullptr) continue;
                if (skip_drc_) from->drc_observed = true;
                if (cube_interval_ >= 2 && type == MTLTextureTypeCube && !from->cube_face) {
                    from->cube_face = true;
                    cube_discovery_frame_ = frame_number_;
                }
                copies.push_back({from, level, layer});
                newest = std::max(newest, from->written);
            }
        }
        if (t.source == src && t.loaded >= newest) return true;
        static const bool all_slices = std::getenv("NFS_METAL_COPY_CHANGED_SLICES") == nullptr; // opt-in: no measured win
        if (t.slice_image != t.texture || t.slice_from.size() != size_t{levels} * layers) {
            t.slice_from.assign(size_t{levels} * layers, {nullptr, 0});
            t.slice_image = t.texture;
        }
        if (gpu1080_fast_cube_ && !tape24_ && (layered || levels > 1)) {
            bool any_missing_level = false;
            if (layered && levels > 1) {
                for (uint32_t level = 1; level < levels && !any_missing_level; ++level) {
                    any_missing_level = std::none_of(copies.begin(), copies.end(),
                                                     [&](const Copy& c) { return c.level == level; });
                }
            }
            std::vector<Copy> changed_base, changed_mips, all_mips;
            changed_base.reserve(copies.size());
            changed_mips.reserve(copies.size());
            all_mips.reserve(copies.size());
            for (const Copy& c : copies) {
                if (c.level > 0) all_mips.push_back(c);
                const auto& e = t.slice_from[size_t{c.level} * layers + c.layer];
                const bool unchanged = (e.first == c.from && e.second == c.from->written && !c.from->pending_clear);
                if (unchanged) {
                    ++gpu1080_fc_slices_skipped_;
                    continue;
                }
                if (c.level == 0) changed_base.push_back(c);
                else changed_mips.push_back(c);
            }
            const bool need_mipgen = layered && levels > 1 && any_missing_level && !changed_base.empty();
            if (layered && levels > 1 && any_missing_level && changed_base.empty() && !changed_mips.empty()) {
                ++gpu1080_fc_mipgen_skipped_;
            }
            id<MTLBlitCommandEncoder> blit = nil;
            bool counted = false;
            const auto emit_slice = [&](const Copy& c) {
                id<MTLTexture> from = view_as(*c.from, want);
                if (from == nil) return;
                const uint32_t width = std::min<uint32_t>({scaled(std::max(1u, r.width >> c.level), sx),
                                                           std::max<uint32_t>(1, static_cast<uint32_t>(t.texture.width) >> c.level),
                                                           static_cast<uint32_t>(from.width)});
                const uint32_t height = std::min<uint32_t>({scaled(std::max(1u, r.height >> c.level), sy),
                                                            std::max<uint32_t>(1, static_cast<uint32_t>(t.texture.height) >> c.level),
                                                            static_cast<uint32_t>(from.height)});
                t.slice_from[size_t{c.level} * layers + c.layer] = {c.from, c.from->written};
                blit = blit_encoder("texture from target");
                if (!counted) {
                    ++copytex_counts_[t.level_address[0]];
                    counted = true;
                }
                [blit copyFromTexture:from
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(width, height, 1)
                            toTexture:t.texture
                     destinationSlice:c.layer
                     destinationLevel:c.level
                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                ++gpu1080_fc_slices_copied_;
            };
            for (const Copy& c : changed_base) flush_clear(c.from);
            if (need_mipgen) {
                for (const Copy& c : all_mips) flush_clear(c.from);
            } else {
                for (const Copy& c : changed_mips) flush_clear(c.from);
            }
            for (const Copy& c : changed_base) emit_slice(c);
            if (need_mipgen && blit != nil) {
                [blit generateMipmapsForTexture:t.texture];
                ++gpu1080_fc_mipgen_done_;
                for (const Copy& c : all_mips) emit_slice(c);
            } else {
                for (const Copy& c : changed_mips) emit_slice(c);
            }
            t.source = src;
            t.loaded = ++events_;
            t.dirty = false;
            return true;
        }
        // The destination is a private sampled cube. Never assume that its
        // contents survived G. Prime every level on the first refresh per tape.
        // A partial chain may generate mips, invalidating all non-base stamps.
        const bool cube30 = slices30_ && all_slices && tape24_ && type == MTLTextureTypeCube &&
            t.level_address[0] == 0xf5cc0000 && r.width == 256 && r.height == 256 &&
            copies.size() >= 6 && copies[5].level == 0;
        const bool intact30 = cube30 && copies.size() == size_t{levels} * layers;
        bool complete30 = cube30;
        if (cube30) {
            slicesSeen30_ += copies.size();
            if (t.cubeEpoch30 == epoch30_ && t.cubeLoad30 == t.loaded && t.source == src && !t.dirty) {
                std::erase_if(copies, [&](const Copy& c) {
                    // For partial chains retain all higher levels and at least
                    // one base blit, so the original mip generation still fires.
                    if (c.level && (!intact30 || !t.cubeWhole30)) return false;
                    if (!intact30 && !c.level && c.layer == 0) return false;
                    const auto& e = t.slice_from[size_t{c.level} * layers + c.layer];
                    if (e.first != c.from || e.second != c.from->written || c.from->pending_clear) return false;
                    ++slicesCut30_;
                    slicePixels30_ += uint64_t{std::max(1u, 256u >> c.level)} * std::max(1u, 256u >> c.level);
                    return true;
                });
            }
        }
        if (slices30_) t.cubeEpoch30 = 0;
        if (!all_slices) {
            std::erase_if(copies, [&](const Copy& c) {
                const auto& e = t.slice_from[size_t{c.level} * layers + c.layer];
                return e.first == c.from && e.second == c.from->written && !c.from->pending_clear;
            });
        }
        id<MTLBlitCommandEncoder> blit = nil;
        for (const Copy& c : copies) {
            flush_clear(c.from);
        }
        for (const Copy& c : copies) {
            id<MTLTexture> from = view_as(*c.from, want);
            if (from == nil) { complete30 = false; continue; }
            const uint32_t width = std::min<uint32_t>({scaled(std::max(1u, r.width >> c.level), sx),
                                                       std::max<uint32_t>(1, static_cast<uint32_t>(t.texture.width) >> c.level),
                                                       static_cast<uint32_t>(from.width)});
            const uint32_t height = std::min<uint32_t>({scaled(std::max(1u, r.height >> c.level), sy),
                                                        std::max<uint32_t>(1, static_cast<uint32_t>(t.texture.height) >> c.level),
                                                        static_cast<uint32_t>(from.height)});
            t.slice_from[size_t{c.level} * layers + c.layer] = {c.from, c.from->written};
            if (blit == nil) {
                blit = blit_encoder("texture from target");
                ++copytex_counts_[t.level_address[0]];
            }
        if (tape24_) {
                const bool stable = pruneCopies_ && probes26_ && type == MTLTextureTypeCube &&
                    !c.level && c.layer < 6 && width == 256 && height == 256 &&
                    t.level_address[0] == 0xf5cc0000 && producer26(c.from) == 2 &&
                    c.from->address == 0xf5cc0000u + c.layer * 0x40000u;
                if (stable && tape24_->repeatedFace(from, t.texture, c.layer, width, height)) {
                    ++savedCopies_;
                } else {
                    if (!stable && !c.level && type == MTLTextureTypeCube) tape24_->baseCopy = {};
                    tape24_->copy(Op24::Rect, from, t.texture, width, height, 0, 0, c.layer, c.level);
                }
            }
            [blit copyFromTexture:from
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(width, height, 1)
                        toTexture:t.texture
                 destinationSlice:c.layer
                 destinationLevel:c.level
                destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        // Levels no target holds: filtered down from level 0 (the Vulkan renderer filters from the level above).
        if (layered && levels > 1 && blit != nil && !intact30) {
            bool missing = false;
            for (uint32_t level = 1; level < levels && !missing; ++level) {
                missing = std::none_of(copies.begin(), copies.end(), [&](const Copy& c) { return c.level == level; });
            }
            if (missing && tape24_) tape24_->copy(Op24::Mips, t.texture, nil);
            if (missing) [blit generateMipmapsForTexture:t.texture];
        }
        if (static const bool trace = std::getenv("NFS_METAL_TRACE_CUBE") != nullptr; trace && layered) {
            static std::vector<uint32_t> seen;
            if (std::find(seen.begin(), seen.end(), t.level_address[0]) == seen.end()) {
                seen.push_back(t.level_address[0]);
                std::fprintf(stderr, "ttt2: gpu: layered texture %08X %ux%u x%u, %u levels: %zu (level, slice) copies (Metal)%c",
                             t.level_address[0], r.width, r.height, layers, levels, copies.size(), 10);
            }
        }
        if (complete30 && blit) {
            t.cubeEpoch30 = epoch30_;
            t.cubeLoad30 = events_ + 1;
            t.cubeWhole30 = intact30;
        }
        t.source = src;
        t.loaded = ++events_;
        t.dirty = false;
        return true;
    }

    bool bind_shadow_atlas(Texture& t, const Resource& r, Target* const* bands, uint32_t count) {
        if (count != 3 || r.dim != gx2::kDim2D || r.width != 1024 || r.height != 3072 ||
            r.base_level != 0 || r.last_level != 0 || vk::color_format(r.format).format != VK_FORMAT_R16_UNORM) return false;
        for (uint32_t i = 0; i < count; ++i) {
            const Target* b = bands[i];
            if (b == draw_depth_ || b->copy_peer || b->written <= b->overwritten ||
                b->texture.pixelFormat != MTLPixelFormatDepth16Unorm || b->scale_x != 1 || b->scale_y != 1 ||
                b->pitch != 1024 || b->height != 1024 || (shadow_atlas_ && b->shadow_band != int(i))) return false;
        }
        if (shadow_atlas_ == nil) {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth16Unorm
                                                                                         width:1024 height:3072 mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
            d.storageMode = MTLStorageModePrivate;
            shadow_atlas_ = [device_ newTextureWithDescriptor:d];
            if (shadow_atlas_ == nil) return false;
            for (uint32_t i = 0; i < count; ++i) bands[i]->shadow_band = int(i);
        }
        const auto f = vk::color_format(r.format);
        const auto sw = MTLTextureSwizzleChannelsMake(swizzle_of(f, r.sel[0]), swizzle_of(f, r.sel[1]),
                                                       swizzle_of(f, r.sel[2]), swizzle_of(f, r.sel[3]));
        const uint32_t key = 0x20000000u | sw.red << 9 | sw.green << 6 | sw.blue << 3 | sw.alpha;
        auto& v = bands[0]->views[key];
        if (v == nil) v = [shadow_atlas_ newTextureViewWithPixelFormat:MTLPixelFormatDepth16Unorm textureType:MTLTextureType2D
                                                               levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:sw];
        if (v == nil) return false;
        if (atlas_pass_) end_pass("shadow atlas read");
        uint64_t newest = 0;
        for (uint32_t i = 0; i < count; ++i) {
            move_band(*bands[i], true);
            newest = std::max(newest, bands[i]->written);
        }
        // Rebinding an unchanged stack is a cache hit in the staging path. The guest invalidation
        // heuristic uses events_ as a clock, so a read-only hit must not advance it.
        if (t.alias && t.direct == v && t.source == bands[0] && t.loaded >= newest) return true;
        t.direct = v;
        t.direct_root = shadow_atlas_;
        t.alias = true;
        t.source = bands[0];
        t.scale_x = t.scale_y = 1;
        t.loaded = ++events_;
        t.dirty = false;
        return true;
    }

    void load_texture(Texture& t) {
        const Resource r = decode_resource(t.words.data());
        const uint32_t hw = r.format & 0x3F;
        if (hw == fmt::k8_24 || hw == fmt::k8_24Float || hw == fmt::k32Float || hw == fmt::k16 ||
            hw == fmt::kX24_8_32Float) {
            const uint32_t depth_address = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
            if (Target* src = find_target(depth_address, 0, true); src && src->written > src->overwritten) {
                flush_clear(src);
                // NFS: a texture taller than the depth buffer at its address spans the buffers after it
                // (cascaded shadow maps: three 1024x1024 D16 buffers read as one 1024x3072 texture).
                Target* stacked[8] = {src};
                uint32_t count = 1;
                uint64_t newest = src->written;
                if (r.height > src->height) {
                    const uint32_t bytes = (hw == fmt::k16 ? 2u : 4u) * src->pitch * src->height;
                    for (uint32_t k = 1; k < 8 && k * src->height < r.height; ++k) {
                        Target* next = find_target(depth_address + k * bytes, 0, true);
                        if (!next || next->pitch != src->pitch || next->height != src->height ||
                            next->texture.pixelFormat != src->texture.pixelFormat || next->scale_y != src->scale_y) {
                            break;
                        }
                        flush_clear(next);
                        stacked[count++] = next;
                        newest = std::max(newest, next->written);
                    }
                }
                if (static const bool trace = std::getenv("NFS_METAL_TRACE_DEPTHTEX") != nullptr; trace) {
                    static std::vector<uint64_t> seen;
                    const uint64_t k = uint64_t{depth_address} << 24 | uint64_t{r.format} << 12 | r.height;
                    if (std::find(seen.begin(), seen.end(), k) == seen.end()) {
                        seen.push_back(k);
                        std::fprintf(stderr, "depthtex f%llu %08X fmt %03X dim %u %ux%u tile %u sel %u%u%u%u -> target %ux%u pf %u scale %g, %u stacked%c",
                                     (unsigned long long)frame_number_, depth_address, r.format, r.dim, r.width, r.height, r.tile_mode,
                                     r.sel[0], r.sel[1], r.sel[2], r.sel[3], src->pitch, src->height, (unsigned)src->texture.pixelFormat,
                                     (double)src->scale_x, count, 10);
                    }
                }
                // One depth buffer the texture's exact size: sampled in place (Metal samples depth formats as float,
                // as the copy below holds), unless the draw renders into it.
                static const bool depth_alias = std::getenv("NFS_METAL_NO_DEPTH_ALIAS") == nullptr;
                if (shadow_atlas_on_ && depth_alias && bind_shadow_atlas(t, r, stacked, count)) {
                    if (depth_views_) ++depth_views_used_;
                    return;
                }
                for (uint32_t k = 0; k < count; ++k) move_band(*stacked[k], false);
                const bool can_alias_depth =
                    (src != draw_depth_ || (depth_views_ && !draw_depth_writes_)) &&
                    r.base_level == 0 && (r.last_level == 0 || (depth_views_ && src->texture.mipmapLevelCount == 1));
                if (depth_alias && count == 1 && can_alias_depth &&
                    (r.dim == gx2::kDim2D || r.dim == gx2::kDim2DMsaa) &&
                    scaled(r.width, src->scale_x) == src->texture.width && scaled(r.height, src->scale_y) == src->texture.height) {
                    const vk::FormatInfo cf = vk::color_format(r.format);
                    const MTLTextureSwizzleChannels sw = MTLTextureSwizzleChannelsMake(
                        swizzle_of(cf, r.sel[0]), swizzle_of(cf, r.sel[1]), swizzle_of(cf, r.sel[2]), swizzle_of(cf, r.sel[3]));
                    const uint32_t key = 0x40000000u | sw.red << 9 | sw.green << 6 | sw.blue << 3 | sw.alpha;
                    auto& v = src->views[key];
                    if (v == nil) {
                        v = [src->texture newTextureViewWithPixelFormat:src->texture.pixelFormat
                                                            textureType:MTLTextureType2D
                                                                 levels:NSMakeRange(0, 1)
                                                                 slices:NSMakeRange(0, 1)
                                                                swizzle:sw];
                    }
                    if (v != nil) {
                        if (depth_views_) {
                            ++depth_views_used_;
                            if (src == draw_depth_) ++depth_views_ro_used_;
                        }
                        if (t.alias && t.direct == v && t.source == src && t.loaded >= newest) return;
                        t.direct = v;
                        t.direct_root = src->texture;
                        t.alias = true;
                        t.source = src;
                        t.scale_x = src->scale_x;
                        t.scale_y = src->scale_y;
                        t.loaded = ++events_;
                        t.dirty = false;
                        return;
                    }
                }
                if (t.alias) {
                    t.alias = false;
                    t.direct = nil;
                    t.direct_root = nil;
                    t.loaded = 0;
                }
                if (t.source == src && t.loaded >= newest && t.direct == nil) return;
                if (depth_views_) ++depth_views_fallback_;
                if (t.direct != nil || t.scale_x != src->scale_x || t.scale_y != src->scale_y || t.texture == nil) {
                    t.direct = nil;
                    t.direct_root = nil;
                    create_texture_image(t, src->scale_x, src->scale_y);
                }
                t.source = src;
                t.scale_x = src->scale_x;
                t.scale_y = src->scale_y;
                if (t.texture == nil) return;
                const uint32_t bpp = src->texture.pixelFormat == MTLPixelFormatDepth16Unorm ? 2u : 4u;
                const uint32_t want = vk::color_format(r.format).bytes;
                if (want != bpp) {
                    report_once("depth buffer read as a texture of another size per pixel, fmt", r.format);
                    return;
                }
                const uint32_t w = std::min<uint32_t>(static_cast<uint32_t>(src->texture.width), static_cast<uint32_t>(t.texture.width));
                const uint32_t slice_h = static_cast<uint32_t>(src->texture.height);
                const size_t slice_bytes = size_t{w} * slice_h * bpp;
                if (depth_staging_ == nil || depth_staging_.length < slice_bytes * count) {
                    depth_staging_ = [device_ newBufferWithLength:slice_bytes * count options:MTLResourceStorageModePrivate];
                }
                id<MTLBlitCommandEncoder> blit = blit_encoder("depth texture");
                for (uint32_t k = 0; k < count; ++k) {
                    const uint32_t y = k * slice_h;
                    if (y >= t.texture.height) break;
                    const uint32_t h = std::min<uint32_t>(slice_h, static_cast<uint32_t>(t.texture.height) - y);
                    if (tape24_) tape24_->copy(Op24::Depth, stacked[k]->texture, t.texture, w, h, 0, y, 0, 0, w*bpp);
                    [blit copyFromTexture:stacked[k]->texture
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:MTLSizeMake(w, h, 1)
                                        toBuffer:depth_staging_
                               destinationOffset:k * slice_bytes
                          destinationBytesPerRow:w * bpp
                        destinationBytesPerImage:size_t{w} * h * bpp
                                         options:MTLBlitOptionDepthFromDepthStencil];
                    [blit copyFromBuffer:depth_staging_
                               sourceOffset:k * slice_bytes
                          sourceBytesPerRow:w * bpp
                        sourceBytesPerImage:size_t{w} * h * bpp
                                 sourceSize:MTLSizeMake(w, h, 1)
                                  toTexture:t.texture
                           destinationSlice:0
                           destinationLevel:0
                          destinationOrigin:MTLOriginMake(0, y, 0)];
                }
                t.loaded = ++events_;
                t.dirty = false;
                return;
            }
        }
        // NFS: 8_8_8_8 selecting only W over a D24S8 depth buffer reads its stencil (gpu/vulkan/textures.cpp).
        static const bool stencil_tex = std::getenv("NFS_METAL_NO_STENCIL_TEX") == nullptr; // (as the Vulkan renderer)
        if (stencil_tex && hw == fmt::k8_8_8_8 && r.sel[0] == 3 && r.sel[1] == 3 && r.sel[2] == 3 && r.sel[3] == 3) {
            const uint32_t depth_address = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
            if (Target* src = find_target(depth_address, 0, true);
                src && src->written > src->overwritten && has_stencil(src->texture.pixelFormat)) {
                if (t.source == src && t.loaded >= src->written && t.direct != nil) return;
                flush_clear(src);
                const uint32_t tw = scaled(r.width, src->scale_x), th = scaled(r.height, src->scale_y);
                const uint32_t w = std::min<uint32_t>(tw, static_cast<uint32_t>(src->texture.width));
                const uint32_t h = std::min<uint32_t>(th, static_cast<uint32_t>(src->texture.height));
                if (static bool said_size = false; !said_size) {
                    said_size = true;
                    std::fprintf(stderr, "ttt2: gpu: stencil texture %ux%u over depth buffer %ux%u (Metal)%c", r.width, r.height,
                                 src->pitch, src->height, 10);
                }
                if (t.stack == nil || t.stack.pixelFormat != MTLPixelFormatR8Unorm || t.stack.width != tw || t.stack.height != th) {
                    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                                 width:tw
                                                                                                height:th
                                                                                             mipmapped:NO];
                    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView |
                              (depth_views_ ? MTLTextureUsageShaderWrite : 0);
                    d.storageMode = MTLStorageModePrivate;
                    id<MTLTexture> image = [device_ newTextureWithDescriptor:d];
                    t.stack = [image newTextureViewWithPixelFormat:MTLPixelFormatR8Unorm
                                                       textureType:MTLTextureType2D
                                                            levels:NSMakeRange(0, 1)
                                                            slices:NSMakeRange(0, 1)
                                                           swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed,
                                                                                                 MTLTextureSwizzleRed,
                                                                                                 MTLTextureSwizzleRed,
                                                                                                 MTLTextureSwizzleRed)];
                }
                bool used_stencil_view = false;
                if (depth_views_ && stencil_view_pso_ != nil && t.stack != nil &&
                    (t.stack.parentTexture.usage & MTLTextureUsageShaderWrite) &&
                    src->texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 &&
                    (src != draw_depth_ || !draw_depth_writes_)) {
                    with_pfv(*src, MTLPixelFormatX32_Stencil8);
                    id<MTLTexture> sview = nil;
                    if (src->texture.usage & MTLTextureUsagePixelFormatView) {
                        auto& sv = src->views[0x30000000u];
                        if (sv == nil) {
                            sv = [src->texture newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8
                                                                 textureType:MTLTextureType2D
                                                                      levels:NSMakeRange(0, 1)
                                                                      slices:NSMakeRange(0, 1)];
                        }
                        sview = sv;
                    }
                    if (sview != nil) {
                        end_encoders("stencil view");
                        id<MTLComputeCommandEncoder> ce = [cmd() computeCommandEncoder];
                        if (ce != nil) {
        if (tape24_) {
                                tape24_->stencilView = stencil_view_pso_;
                                tape24_->gStencilViews = g_stencil_views_;
                                tape24_->copy(Op24::StencilView, sview, t.stack.parentTexture, tw, th);
                            }
                            [ce setComputePipelineState:stencil_view_pso_];
                            [ce setTexture:sview atIndex:0];
                            [ce setTexture:t.stack.parentTexture atIndex:1];
                            [ce dispatchThreads:MTLSizeMake(tw, th, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [ce endEncoding];
                            ++stencil_views_used_;
                            used_stencil_view = true;
                        }
                    }
                }
                if (!used_stencil_view) {
                    if (depth_views_) ++stencil_views_fallback_;
                    const size_t bytes = size_t{w} * h;
                    if (stencil_staging_ == nil || stencil_staging_.length < bytes) {
                        stencil_staging_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                    }
                    id<MTLBlitCommandEncoder> blit = blit_encoder("stencil texture");
                    if (tape24_) tape24_->copy(Op24::Stencil, src->texture, t.stack.parentTexture, w, h, 0, 0, 0, 0, w);
                    [blit copyFromTexture:src->texture
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:MTLSizeMake(w, h, 1)
                                        toBuffer:stencil_staging_
                               destinationOffset:0
                          destinationBytesPerRow:w
                        destinationBytesPerImage:bytes
                                         options:MTLBlitOptionStencilFromDepthStencil];
                    [blit copyFromBuffer:stencil_staging_
                               sourceOffset:0
                          sourceBytesPerRow:w
                        sourceBytesPerImage:bytes
                                 sourceSize:MTLSizeMake(w, h, 1)
                                  toTexture:t.stack.parentTexture
                           destinationSlice:0
                           destinationLevel:0
                          destinationOrigin:MTLOriginMake(0, 0, 0)];
                }
                t.direct = t.stack;
                t.direct_root = nil;
                t.source = src;
                t.scale_x = src->scale_x;
                t.scale_y = src->scale_y;
                t.loaded = ++events_;
                t.dirty = false;
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "ttt2: gpu: stencil of depth buffer 0x%08X read as a texture (Metal)%c", src->address, 10);
                }
                return;
            }
        }
        if ((t.direct != nil && !t.alias) || (t.source != nullptr && t.source->depth)) { // (a depth buffer before)
            t.direct = nil;
            t.direct_root = nil;
            t.source = nullptr;
            t.dirty = true;
            t.scale_x = t.scale_y = 1;
            create_texture_image(t, 1, 1);
        }
        if (load_texture_from_targets(t)) return;
        if (t.alias) { // (a target before: the texture's own image again, from memory)
            t.alias = false;
            t.direct = nil;
            t.direct_root = nil;
            t.source = nullptr;
            t.dirty = true;
            t.hash = 0;
        }
        if (!t.dirty && t.source == nullptr) return;
        const vk::FormatInfo f = vk::color_format(r.format);
        const gx2::Surface s = surface_of(r);
        if (!guest_memory_committed(s.image, s.image_size) ||
            (s.mip_levels > 1 && !guest_memory_committed(s.mipmaps, s.mipmap_size))) {
            t.dirty = false;
            return;
        }
        uint64_t h = fnv(guest_pointer(s.image), s.image_size);
        if (s.mip_levels > 1) h ^= fnv(guest_pointer(s.mipmaps), s.mipmap_size) * 31;
        t.dirty = false;
        if (h == t.hash && t.source == nullptr && t.loaded != 0 && t.scale_x == 1.0f && t.scale_y == 1.0f) return;
        if (t.scale_x != 1.0f || t.scale_y != 1.0f) create_texture_image(t, 1, 1);
        if (t.texture == nil) return;
        t.hash = h;
        t.source = nullptr;
        t.loaded = ++events_;
        const uint32_t first_non_macro = (s.swizzle >> 16) & 0xFF;
        const uint32_t block = f.compressed ? 4 : 1;
        const uint32_t levels = std::min<uint32_t>(s.mip_levels, static_cast<uint32_t>(t.texture.mipmapLevelCount));
        const MTLTextureType type = t.texture.textureType;
        for (uint32_t level = 0; level < levels; ++level) {
            const gx2::SurfaceInfo li = gx2::surface_info(s, level);
            const uint32_t level_address =
                level == 0 ? uint32_t{s.image} : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
            const uint32_t swizzle = gx2::is_macro_tiled(li.tile_mode) && level < first_non_macro ? (s.swizzle & 0x700) : 0;
            TiledLevel tl{};
            tl.data = guest_pointer(level_address);
            tl.base256b = (level_address | swizzle) >> 8;
            tl.tile_mode = li.tile_mode;
            tl.bpp = li.bpp;
            tl.pitch = (level == 0 && r.tile_mode <= 1 && r.pitch > li.pitch) ? r.pitch : li.pitch;
            tl.height = li.height;
            tl.slices = std::max(li.depth, 1u);
            tl.samples = 1;
            tl.depth = r.depth_tiles;
            const uint32_t width = std::max(1u, r.width >> level), height = std::max(1u, r.height >> level);
            const uint32_t ew = (width + block - 1) / block, eh = (height + block - 1) / block;
            const uint32_t slices = r.dim == gx2::kDim3D ? std::max(1u, r.depth >> level) : r.depth;
            const size_t row = size_t{ew} * f.bytes, image = row * eh;
            id<MTLBuffer> buffer = nil;
            size_t offset = 0;
            uint8_t* staging = upload(image * slices, 256, buffer, offset);
            detile(tl, ew, eh, 0, slices, staging);
            if (hw == fmt::k8_24) {
                auto* v = reinterpret_cast<uint32_t*>(staging);
                for (size_t i = 0; i < image * slices / 4; ++i) {
                    const float d = static_cast<float>(v[i] & 0xFFFFFF) / 16777215.0f;
                    std::memcpy(&v[i], &d, 4);
                }
            }
            const uint32_t tex_w = std::max<uint32_t>(1, static_cast<uint32_t>(t.texture.width) >> level);
            const uint32_t tex_h = std::max<uint32_t>(1, static_cast<uint32_t>(t.texture.height) >> level);
            const MTLSize size = MTLSizeMake(std::min(width, tex_w), std::min(height, tex_h),
                                             type == MTLTextureType3D ? slices : 1);
            static const bool no_early = std::getenv("NFS_METAL_NO_EARLY_UPLOAD") != nullptr;
            const bool early = !no_early && t.used_cb != submitted_ + 1;
            id<MTLBlitCommandEncoder> blit = early ? early_blit() : blit_encoder("texture upload");
            if (early) ++early_uploads_;
            else t.used_cb = submitted_ + 1;
            const uint32_t copies = type == MTLTextureType3D ? 1 : std::min<uint32_t>(slices, type == MTLTextureTypeCube ? 6 : static_cast<uint32_t>(t.texture.arrayLength));
            for (uint32_t slice = 0; slice < copies; ++slice) {
                [blit copyFromBuffer:buffer
                           sourceOffset:offset + slice * image
                      sourceBytesPerRow:row
                    sourceBytesPerImage:type == MTLTextureType3D ? image : 0
                             sourceSize:size
                              toTexture:t.texture
                       destinationSlice:slice
                       destinationLevel:level
                      destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
        }
    }

    id<MTLTexture> null_texture() {
        if (null_texture_ == nil) {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:1
                                                                                        height:1
                                                                                     mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
            null_texture_ = [device_ newTextureWithDescriptor:d];
            const uint32_t zero = 0;
            [null_texture_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&zero bytesPerRow:4];
        }
        return null_texture_;
    }

    id<MTLSamplerState> sampler(const uint32_t words[3], const float border[4], bool compare) {
        uint32_t key_words[4] = {words[0], words[1], words[2], compare};
        const uint64_t key = fnv(key_words, sizeof(key_words));
        if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
        const auto address_mode = [](uint32_t clamp) {
            switch (clamp) {
            case 0: return MTLSamplerAddressModeRepeat;
            case 1: return MTLSamplerAddressModeMirrorRepeat;
            case 2: return MTLSamplerAddressModeClampToEdge;
            case 3: case 5: case 7: return MTLSamplerAddressModeMirrorClampToEdge;
            default: return MTLSamplerAddressModeClampToBorderColor;
            }
        };
        const uint32_t w0 = words[0], w1 = words[1];
        MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
        d.sAddressMode = address_mode(w0 & 7);
        d.tAddressMode = address_mode((w0 >> 3) & 7);
        d.rAddressMode = address_mode((w0 >> 6) & 7);
        const uint32_t mag = (w0 >> 9) & 7, min = (w0 >> 12) & 7, mip = (w0 >> 17) & 3;
        d.magFilter = (mag & 1) ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.minFilter = (min & 1) ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.mipFilter = mip == 0 ? MTLSamplerMipFilterNotMipmapped
                      : mip == 2 ? MTLSamplerMipFilterLinear
                                 : MTLSamplerMipFilterNearest;
        d.lodMinClamp = (w1 & 0x3FF) / 64.0f;
        d.lodMaxClamp = std::max(d.lodMinClamp, ((w1 >> 10) & 0x3FF) / 64.0f);
        // NFS_TEX_LOD=N (graphics setting "texture detail"): skip the N largest mip levels of mipmapped textures,
        // so the GPU reads 1/4 (N=1) or 1/16 (N=2) of the texels. Never touches non-mipmapped or depth-compare samplers.
        static const float tex_lod = [] {
            const char* v = std::getenv("NFS_TEX_LOD");
            const int n = v ? std::atoi(v) : 0;
            return n >= 1 && n <= 2 ? float(n) : 0.f;
        }();
        if (tex_lod > 0 && mip != 0 && !compare) {
            d.lodMinClamp = std::max(d.lodMinClamp, tex_lod);
            d.lodMaxClamp = std::max(d.lodMaxClamp, d.lodMinClamp);
        }
        static const int forced = [] {
            const char* v = std::getenv("NFS_ANISO");
            return v ? std::atoi(v) : (std::getenv("CAFE_RPX") ? 4 : 0);
        }();
        uint32_t aniso = (w0 >> 19) & 7;
        const bool force = forced > 0 && (min & 1) && mip == 2 && !compare;
        if (force) aniso = std::max<uint32_t>(aniso, static_cast<uint32_t>(forced));
        if (((mag >= 2 || min >= 2) && aniso > 0) || force) d.maxAnisotropy = 1u << std::min(aniso, 4u);
        if (compare) d.compareFunction = static_cast<MTLCompareFunction>((w0 >> 26) & 7);
        switch ((w0 >> 22) & 3) {
        case 1: d.borderColor = MTLSamplerBorderColorOpaqueBlack; break;
        case 2: d.borderColor = MTLSamplerBorderColorOpaqueWhite; break;
        default: d.borderColor = MTLSamplerBorderColorTransparentBlack; break;
        }
        (void)border;
        id<MTLSamplerState> s = [device_ newSamplerStateWithDescriptor:d];
        samplers_[key] = s;
        return s;
    }

    // ---------------------------------------------------------------- shaders
    const Program* program(uint32_t address, uint32_t size, uint64_t& hash) {
        const uint64_t key = (uint64_t{address} << 32) | size;
        auto it = programs_.find(key);
        if (it == programs_.end()) {
            ProgramEntry e{0, {}, false};
            if (size != 0 && guest_memory_committed(address, size)) {
                std::vector<uint32_t> words(size / 4);
                std::memcpy(words.data(), guest_pointer(address), words.size() * 4);
                e.hash = fnv(words.data(), words.size() * 4);
                std::string error;
                e.ok = decode(words, e.program, error);
                if (!e.ok) std::fprintf(stderr, "ttt2: gpu: shader at 0x%08X: %s\n", address, error.c_str());
            }
            it = programs_.emplace(key, std::move(e)).first;
        }
        hash = it->second.hash;
        return it->second.ok ? &it->second.program : nullptr;
    }

    Shader* shader(Stage stage, uint32_t address, uint32_t size, uint32_t fetch_address, uint32_t fetch_size,
                   const ShaderEnvironment& env) {
        uint64_t program_hash = 0, fetch_hash = 0;
        const Program* p = program(address, size, program_hash);
        if (p == nullptr) return nullptr;
        const Program* fetch = nullptr;
        if (stage == Stage::kVertex && fetch_address != 0) fetch = program(fetch_address, fetch_size, fetch_hash);
        const uint64_t keys[3] = {program_hash, fetch_hash, environment_key(env)};
        const uint64_t key = fnv(keys, sizeof(keys));
        if (auto it = shaders_.find(key); it != shaders_.end()) return it->second;
        Shader*& entry = shaders_[key];
        TranslatedShader info;
        std::string error;
        if (!translate(*p, fetch, env, info, error)) {
            std::fprintf(stderr, "ttt2: gpu: cannot translate %s %016llx: %s\n", stage == Stage::kVertex ? "vs" : "ps",
                         static_cast<unsigned long long>(program_hash), error.c_str());
            return nullptr;
        }
        ReplayPolicy policy;
        if (position_only_ && stage == Stage::kVertex) {
            ++position_analyzed_;
            if (env.uniform_registers && info.uses_registers)
                policy = ReplayPolicy::classify(*p, fetch, env, std::min(position_only_, 2u), info.register_count);
            info.position_regs = policy.rows;
            ++original_counts_[static_cast<unsigned>(policy.original)];
            ++selected_counts_[static_cast<unsigned>(policy.selected)];
            if (info.position_regs.any()) ++position_known_;
        }
        const uint64_t glsl_hash = fnv(info.glsl.data(), info.glsl.size());
        // (Shared by environments that translate alike, as gpu/vulkan/draw.cpp's modules.)
        uint64_t code = glsl_hash;
        for (auto it = shaders_by_glsl_.find(code); it != shaders_by_glsl_.end(); it = shaders_by_glsl_.find(++code)) {
            const TranslatedShader& o = it->second->info;
            if (o.glsl == info.glsl && o.texture_mask == info.texture_mask && o.uses_registers == info.uses_registers &&
                o.register_count == info.register_count && o.position_regs == info.position_regs &&
                it->second->original_reason == policy.original && it->second->selected_reason == policy.selected &&
                it->second->replay_live == policy.live) {
                return entry = it->second.get();
            }
        }
        auto s = std::make_unique<Shader>();
        s->glsl_hash = glsl_hash;
        s->replay_live = policy.live;
        s->original_reason = policy.original;
        s->selected_reason = policy.selected;
        const uint64_t cache_key = spirv_optimized() ? glsl_hash ^ 0x9E3779B97F4A7C15ull : glsl_hash;
        s->spirv = load_cached_spirv(cache_key);
        if (s->spirv.empty()) {
            s->spirv = compile_spirv(compiler_, stage == Stage::kVertex, info.glsl, program_hash);
            if (s->spirv.empty()) return nullptr;
            store_cached_spirv(cache_key, s->spirv);
        }
        s->reads_frag_coord = info.glsl.find("gl_FragCoord") != std::string::npos;
        s->info = std::move(info);
        entry = s.get();
        shaders_by_glsl_.emplace(code, std::move(s));
        return entry;
    }

    struct WarmShaders {
        std::mutex mutex;
        std::unordered_map<std::string, id<MTLFunction>> functions;
        std::vector<std::filesystem::path> files;
    };
    std::shared_ptr<WarmShaders> warm_shaders_;
    uint64_t warm_hits_ = 0;

    void warm_shader_cache() {
        if (!present_option("NFS_PRECOMPILE")) return;
        auto warm = std::make_shared<WarmShaders>();
        std::error_code ec;
        const auto cache = cache_directory();
        if (cache.empty()) return;
        for (std::filesystem::directory_iterator it(cache / "msl", ec), end; !ec && it != end; it.increment(ec)) {
            const auto& path = it->path();
            const std::string name = path.filename().string();
            if (name.size() < 22 || name.find_first_not_of("0123456789abcdef") != 16 || !it->is_regular_file(ec)) continue;
            const auto suffix = name.substr(16);
            if (spirv_optimized() ? suffix != "_o.metal" && suffix != "_p_o.metal"
                                  : suffix != ".metal" && suffix != "_p.metal") continue;
            warm->files.push_back(path);
            warm->functions.emplace(name, nil);
        }
        if (warm->files.empty()) return;
        warm_shaders_ = warm;
        const char* count = std::getenv("TTT2_SHADER_THREADS");
        const size_t workers = std::min<size_t>(warm->files.size(), count ? std::clamp(std::atoi(count), 1, 16) : 3);
        const bool async = host::display::active().async_shaders;
        std::fprintf(stderr, "ttt2: gpu: warming %zu native Metal shaders with %zu workers (%s)\n",
                     warm->files.size(), workers, async ? "background" : "startup");
        // Workers own the device and cache state. They never access the renderer or guest memory.
        const auto work = [warm, device = device_](size_t worker_idx) {
            char wname[24];
            std::snprintf(wname, sizeof(wname), "shader warm %zu", worker_idx);
            cafe_set_thread_name(wname);
            cafe_set_thread_qos(wname, CafeThreadQos::kUtility);
            for (;;) {
                std::filesystem::path path;
                {
                    std::lock_guard lock(warm->mutex);
                    if (warm->files.empty()) return;
                    path = std::move(warm->files.back());
                    warm->files.pop_back();
                    if (!warm->functions.count(path.filename().string())) continue;
                }
                @autoreleasepool {
                    std::ifstream in(path);
                    if (!in) continue;
                    std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
                    MTLCompileOptions* opts = [MTLCompileOptions new];
                    opts.languageVersion = MTLLanguageVersion3_1;
                    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                                              options:opts error:nullptr];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
                    std::lock_guard lock(warm->mutex);
                    auto it = warm->functions.find(path.filename().string());
                    if (it != warm->functions.end()) it->second = fn;
                }
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (size_t i = 0; i < workers; ++i) {
            try {
                std::thread thread(work, i);
                if (async) thread.detach();
                else threads.push_back(std::move(thread));
            } catch (const std::system_error&) {
                break; // normal first-use compilation handles any entries left cold
            }
        }
        for (auto& thread : threads) thread.join();
    }

    // The stage's Metal function, with first-use compilation for every cold or failed warm entry.
    id<MTLFunction> function(Shader* s, bool vertex, bool points) {
        const int k = points ? 1 : 0;
        if (s->function[k] != nil || s->failed[k]) return s->function[k];
        char name[48];
        std::snprintf(name, sizeof(name), "%016llx%s%s.metal", static_cast<unsigned long long>(s->glsl_hash),
                      points ? "_p" : "", spirv_optimized() ? "_o" : "");
        const std::filesystem::path path = cache_directory() / "msl" / name;
        if (warm_shaders_) {
            std::lock_guard lock(warm_shaders_->mutex);
            auto entry = warm_shaders_->functions.find(name);
            if (entry != warm_shaders_->functions.end()) {
                s->function[k] = entry->second;
                warm_shaders_->functions.erase(entry);
                if (s->function[k]) {
                    ++warm_hits_;
                    return s->function[k];
                }
            }
        }
        std::string msl, entry = "main0";
        if (std::ifstream in(path); in) {
            msl.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        if (msl.empty()) {
            msl = spirv_to_msl(s->spirv, vertex, points, entry);
            if (!msl.empty()) {
                if (cafe_thread_qos_enabled()) shader_disk_writer().enqueue(path, msl);
                else std::ofstream(path) << msl;
            }
        }
        if (msl.empty()) {
            s->failed[k] = true;
            return nil;
        }
        NSError* error = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        const double t0 = now_seconds();
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()]
                                                   options:options
                                                     error:&error];
        compile_seconds_ += now_seconds() - t0;
        if (lib == nil) {
            std::fprintf(stderr, "ttt2: gpu: Metal shader %016llx: %s\n", static_cast<unsigned long long>(s->glsl_hash),
                         error.localizedDescription.UTF8String);
            s->failed[k] = true;
            return nil;
        }
        s->function[k] = [lib newFunctionWithName:[NSString stringWithUTF8String:entry.c_str()]];
        if (s->function[k] == nil) s->failed[k] = true;
        return s->function[k];
    }

    static uint32_t pipelineBlend(uint32_t raw) {
        // RGB bits 0..12, independent-alpha flag 29 and (only then) alpha bits 16..28.
        return 0x80000000u | (raw & 0x1fffu) | ((raw & (1u << 29)) ? raw & 0x3fff0000u : 0u);
    }
    id<MTLRenderPipelineState> pipeline(const Registers& regs, Shader* vs, Shader* ps, const MTLPixelFormat* colors,
                                        uint32_t color_count, MTLPixelFormat depth, uint32_t topology_class,
                                        bool discard, uint32_t active_channels) {
        PipelineKey k;
        std::memset(&k, 0, sizeof(k));
        k.vs = vs;
        k.ps = ps;
        k.color_count = color_count;
        k.depth = static_cast<uint32_t>(depth);
        const uint32_t color_control = regs[reg::CB_COLOR_CONTROL];
        const uint32_t blend_enable = (color_control >> 8) & 0xFF;
        const bool per_mrt = (color_control >> 7) & 1;
        k.write_mask = regs[reg::CB_TARGET_MASK] & regs[reg::CB_SHADER_MASK] & active_channels;
        if (ps->info.color_written_mask != 0) k.write_mask &= ps->info.color_written_mask;
        for (uint32_t i = 0; i < color_count; ++i) {
            k.colors[i] = static_cast<uint32_t>(colors[i]);
            if (colors[i] == MTLPixelFormatInvalid) continue;
            if ((blend_enable >> i) & 1 && !is_integer(colors[i])) {
                const auto raw = regs[reg::CB_BLEND0_CONTROL + (per_mrt ? i * 4 : 0)];
                k.blend[i] = compactKeys_ ? pipelineBlend(raw) : (raw | 0x80000000u);
            }
        }
        // Omit register fields ignored by the resulting pipeline descriptor.
        if (compactKeys_ && discard) {
            k.ps = nullptr;
            k.depth = k.color_count = k.write_mask = 0;
            std::memset(k.colors, 0, sizeof k.colors);
            std::memset(k.blend, 0, sizeof k.blend);
        } else if (compactKeys_) {
            uint32_t active = 0;
            for (uint32_t i = 0; i < color_count; ++i)
                if (colors[i] != MTLPixelFormatInvalid) active |= 0xfu << (4 * i);
            k.write_mask &= active;
        }
        k.topology_class = topology_class;
        k.discard = discard;
        if (draw_cache_) {
            if (last_pipe_valid_ && last_pipe_ != nil && std::memcmp(&k, &last_pipe_key_, sizeof(k)) == 0) {
                ++dc_pipe_hits_;
                return last_pipe_;
            }
            ++dc_pipe_misses_;
        }
        const uint64_t key = fnv(&k, sizeof(k));
        if (auto it = pipelines_.find(key); it != pipelines_.end()) {
            if (draw_cache_ && it->second != nil) {
                last_pipe_key_ = k;
                last_pipe_ = it->second;
                last_pipe_valid_ = true;
            }
            return it->second;
        }
        __strong id<MTLRenderPipelineState>& entry = pipelines_[key];
        id<MTLFunction> vf = function(vs, true, topology_class == 0);
        id<MTLFunction> ff = discard ? nil : function(ps, false, false);
        if (vf == nil || (!discard && ff == nil)) return nil;
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = vf;
        d.fragmentFunction = ff;
        d.rasterizationEnabled = !discard;
        d.inputPrimitiveTopology = topology_class == 0   ? MTLPrimitiveTopologyClassPoint
                                   : topology_class == 1 ? MTLPrimitiveTopologyClassLine
                                                         : MTLPrimitiveTopologyClassTriangle;
        for (uint32_t i = 0; i < color_count && !discard; ++i) {
            MTLRenderPipelineColorAttachmentDescriptor* a = d.colorAttachments[i];
            a.pixelFormat = colors[i];
            if (colors[i] == MTLPixelFormatInvalid) continue;
            const uint32_t m = (k.write_mask >> (4 * i)) & 0xF;
            a.writeMask = ((m & 1) ? MTLColorWriteMaskRed : 0) | ((m & 2) ? MTLColorWriteMaskGreen : 0) |
                          ((m & 4) ? MTLColorWriteMaskBlue : 0) | ((m & 8) ? MTLColorWriteMaskAlpha : 0);
            if (const uint32_t b = k.blend[i]) {
                a.blendingEnabled = YES;
                a.sourceRGBBlendFactor = blend_factor(b & 0x1F);
                a.rgbBlendOperation = blend_op((b >> 5) & 7);
                a.destinationRGBBlendFactor = blend_factor((b >> 8) & 0x1F);
                if ((b >> 29) & 1) {
                    a.sourceAlphaBlendFactor = blend_factor((b >> 16) & 0x1F);
                    a.alphaBlendOperation = blend_op((b >> 21) & 7);
                    a.destinationAlphaBlendFactor = blend_factor((b >> 24) & 0x1F);
                } else {
                    a.sourceAlphaBlendFactor = a.sourceRGBBlendFactor;
                    a.alphaBlendOperation = a.rgbBlendOperation;
                    a.destinationAlphaBlendFactor = a.destinationRGBBlendFactor;
                }
            }
        }
        if (!discard) {
            d.depthAttachmentPixelFormat = depth;
            if (has_stencil(depth)) d.stencilAttachmentPixelFormat = depth;
        }
        NSError* error = nil;
        const double t0 = now_seconds();
        entry = [device_ newRenderPipelineStateWithDescriptor:d error:&error];
        const double elapsed = now_seconds() - t0;
        compile_seconds_ += elapsed;
        max_pipeline_ = std::max(max_pipeline_, elapsed);
        if (entry == nil) {
            static int said = 0;
            if (said++ < 20) std::fprintf(stderr, "ttt2: gpu: Metal pipeline: %s\n", error.localizedDescription.UTF8String);
        } else if (draw_cache_) {
            last_pipe_key_ = k;
            last_pipe_ = entry;
            last_pipe_valid_ = true;
        }
        return entry;
    }

    id<MTLDepthStencilState> depth_stencil(uint32_t depth_control, bool has_depth, bool stencil_aspect, uint32_t ref,
                                           uint32_t ref_bf) {
        const uint32_t key_words[5] = {has_depth ? depth_control : 0, has_depth, stencil_aspect, (ref >> 8) & 0xFFFF,
                                       (ref_bf >> 8) & 0xFFFF};
        if (draw_cache_) {
            if (last_dss_valid_ && last_dss_ != nil && std::memcmp(key_words, last_dss_words_, sizeof(key_words)) == 0) {
                ++dc_dss_hits_;
                return last_dss_;
            }
            ++dc_dss_misses_;
        }
        const uint64_t key = fnv(key_words, sizeof(key_words));
        if (auto it = dss_.find(key); it != dss_.end()) {
            if (draw_cache_ && it->second != nil) {
                std::memcpy(last_dss_words_, key_words, sizeof(key_words));
                last_dss_ = it->second;
                last_dss_valid_ = true;
            }
            return it->second;
        }
        MTLDepthStencilDescriptor* d = [MTLDepthStencilDescriptor new];
        if (has_depth && ((depth_control >> 1) & 1)) d.depthCompareFunction = static_cast<MTLCompareFunction>((depth_control >> 4) & 7);
        else d.depthCompareFunction = MTLCompareFunctionAlways;
        d.depthWriteEnabled = has_depth && ((depth_control >> 2) & 1);
        if (stencil_aspect && (depth_control & 1)) {
            const bool backface = (depth_control >> 7) & 1;
            const auto make = [&](uint32_t shift_func, uint32_t shift_ops, uint32_t r) {
                MTLStencilDescriptor* s = [MTLStencilDescriptor new];
                s.stencilCompareFunction = static_cast<MTLCompareFunction>((depth_control >> shift_func) & 7);
                s.stencilFailureOperation = static_cast<MTLStencilOperation>((depth_control >> shift_ops) & 7);
                s.depthStencilPassOperation = static_cast<MTLStencilOperation>((depth_control >> (shift_ops + 3)) & 7);
                s.depthFailureOperation = static_cast<MTLStencilOperation>((depth_control >> (shift_ops + 6)) & 7);
                s.readMask = (r >> 8) & 0xFF;
                s.writeMask = (r >> 16) & 0xFF;
                return s;
            };
            // Latte: STENCILFAIL at 11/23, STENCILZPASS at 14/26, STENCILZFAIL at 17/29 (gpu/vulkan/draw.cpp order).
            MTLStencilDescriptor* front = [MTLStencilDescriptor new];
            front.stencilCompareFunction = static_cast<MTLCompareFunction>((depth_control >> 8) & 7);
            front.stencilFailureOperation = static_cast<MTLStencilOperation>((depth_control >> 11) & 7);
            front.depthStencilPassOperation = static_cast<MTLStencilOperation>((depth_control >> 14) & 7);
            front.depthFailureOperation = static_cast<MTLStencilOperation>((depth_control >> 17) & 7);
            front.readMask = (ref >> 8) & 0xFF;
            front.writeMask = (ref >> 16) & 0xFF;
            MTLStencilDescriptor* back = front;
            if (backface) {
                back = [MTLStencilDescriptor new];
                back.stencilCompareFunction = static_cast<MTLCompareFunction>((depth_control >> 20) & 7);
                back.stencilFailureOperation = static_cast<MTLStencilOperation>((depth_control >> 23) & 7);
                back.depthStencilPassOperation = static_cast<MTLStencilOperation>((depth_control >> 26) & 7);
                back.depthFailureOperation = static_cast<MTLStencilOperation>((depth_control >> 29) & 7);
                back.readMask = (ref_bf >> 8) & 0xFF;
                back.writeMask = (ref_bf >> 16) & 0xFF;
            }
            (void)make;
            d.frontFaceStencil = front;
            d.backFaceStencil = back;
        }
        id<MTLDepthStencilState> s = [device_ newDepthStencilStateWithDescriptor:d];
        dss_[key] = s;
        if (draw_cache_ && s != nil) {
            std::memcpy(last_dss_words_, key_words, sizeof(key_words));
            last_dss_ = s;
            last_dss_valid_ = true;
        }
        return s;
    }

    // ----------------------------------------------------------- presentation
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
    bool build_interpolator(uint32_t w, uint32_t h, MTLPixelFormat fmt) API_AVAILABLE(macos(26.0)) {
        if (![MTLFXFrameInterpolatorDescriptor supportsDevice:device_]) return false;
        // Optional lower internal interpolation resolution (NFS_INTERP_SCALE=0.5|0.75, default 1.0):
        // keeps real frames at full render scale while running MTLFXFrameInterpolator at fewer pixels.
        static const float interp_scale = [] {
            const char* e = std::getenv("NFS_INTERP_SCALE");
            if (e == nullptr || e[0] == '\0') return 1.0f;
            const float v = static_cast<float>(std::atof(e));
            if (!std::isfinite(v) || v <= 0.0f || v >= 0.99f) return 1.0f;
            return std::clamp(v, 0.5f, 0.95f);
        }();
        uint32_t iw = w;
        uint32_t ih = h;
        if (interp_scale < 0.99f) {
            iw = std::max(320u, static_cast<uint32_t>(std::lround(static_cast<double>(w) * interp_scale)) & ~1u);
            ih = std::max(180u, static_cast<uint32_t>(std::lround(static_cast<double>(h) * interp_scale)) & ~1u);
            if (iw >= w || ih >= h) {
                iw = w;
                ih = h;
            }
        }
        const bool scaled = (iw != w || ih != h);

        MTLFXFrameInterpolatorDescriptor* desc = [MTLFXFrameInterpolatorDescriptor new];
        desc.colorTextureFormat = fmt;
        desc.outputTextureFormat = fmt;
        desc.depthTextureFormat = MTLPixelFormatDepth32Float;
        desc.motionTextureFormat = MTLPixelFormatRG16Float;
        if (pre_hud_wanted()) desc.uiTextureFormat = fmt;

        desc.inputWidth = iw;
        desc.inputHeight = ih;
        desc.outputWidth = iw;
        desc.outputHeight = ih;

        id<MTLFXFrameInterpolator> fx = [desc newFrameInterpolatorWithDevice:device_];
        if (fx == nil) {
            std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: newFrameInterpolatorWithDevice failed (%ux%u)\n",
                         iw, ih);
            return false;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:kInterpShadersMsl]
                                                      options:nil
                                                        error:&err];
        if (lib == nil) {
            std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: MSL compile failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        id<MTLFunction> vs_fn = [lib newFunctionWithName:@"nfs_depth_vs"];
        id<MTLFunction> fs_fn = [lib newFunctionWithName:@"nfs_depth_fs"];
        id<MTLFunction> cs_fn = [lib newFunctionWithName:@"nfs_mv_cs"];
        if (vs_fn == nil || fs_fn == nil || cs_fn == nil) {
            std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: shader entry points missing\n");
            return false;
        }

        MTLRenderPipelineDescriptor* rpd = [MTLRenderPipelineDescriptor new];
        rpd.vertexFunction = vs_fn;
        rpd.fragmentFunction = fs_fn;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> depth_pso = [device_ newRenderPipelineStateWithDescriptor:rpd error:&err];
        id<MTLComputePipelineState> mv_pso = [device_ newComputePipelineStateWithFunction:cs_fn error:&err];
        MTLDepthStencilDescriptor* dsd = [MTLDepthStencilDescriptor new];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depth_dss = [device_ newDepthStencilStateWithDescriptor:dsd];
        if (depth_pso == nil || mv_pso == nil || depth_dss == nil) {
            std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: pipeline creation failed\n");
            return false;
        }
        id<MTLRenderPipelineState> resample_pso = nil;
        if (scaled) {
            id<MTLFunction> rs_fn = [lib newFunctionWithName:@"nfs_resample_fs"];
            if (rs_fn == nil) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: resample shader missing\n");
                return false;
            }
            MTLRenderPipelineDescriptor* crpd = [MTLRenderPipelineDescriptor new];
            crpd.vertexFunction = vs_fn;
            crpd.fragmentFunction = rs_fn;
            crpd.colorAttachments[0].pixelFormat = fmt;
            resample_pso = [device_ newRenderPipelineStateWithDescriptor:crpd error:&err];
            if (resample_pso == nil) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: resample PSO failed\n");
                return false;
            }
        }

        MTLTextureUsage color_usage = fx.colorTextureUsage | MTLTextureUsageShaderRead;
        if (scaled) color_usage |= MTLTextureUsageRenderTarget;
        const MTLTextureUsage out_usage = fx.outputTextureUsage | MTLTextureUsageShaderRead;
        const MTLTextureUsage depth_usage = fx.depthTextureUsage | MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        const MTLTextureUsage motion_usage = fx.motionTextureUsage | MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;

        id<MTLTexture> cur_tex = make_private_tex(device_, fmt, iw, ih, color_usage);
        id<MTLTexture> prev_tex = make_private_tex(device_, fmt, iw, ih, color_usage);
        id<MTLTexture> out_tex = make_private_tex(device_, fmt, iw, ih, out_usage);
        id<MTLTexture> depth_tex = make_private_tex(device_, MTLPixelFormatDepth32Float, iw, ih, depth_usage);
        id<MTLTexture> motion_tex = make_private_tex(device_, MTLPixelFormatRG16Float, iw, ih, motion_usage);
        id<MTLTexture> ui_tex = pre_hud_wanted() ? make_private_tex(device_, fmt, iw, ih, fx.uiTextureUsage | MTLTextureUsageShaderRead | (scaled ? MTLTextureUsageRenderTarget : 0)) : nil;
        if (!cur_tex || !prev_tex || !out_tex || !depth_tex || !motion_tex || (pre_hud_wanted() && !ui_tex)) {
            std::fprintf(stderr, "ttt2: GPU: MetalFX frame interpolation disabled: texture allocation failed\n");
            return false;
        }
        id<MTLTexture> display_extra = scaled ? make_private_tex(device_, fmt, w, h, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget) : out_tex;
        if (!display_extra) return false;
        interp_.fx = fx;
        interp_.depth_pso = depth_pso;
        interp_.depth_dss = depth_dss;
        interp_.mv_pso = mv_pso;
        interp_.resample_pso = resample_pso;
        interp_.current = cur_tex;
        interp_.previous = prev_tex;
        interp_.extra = out_tex;
        interp_.depth = depth_tex;
        interp_.motion = motion_tex;
        interp_.ui = ui_tex;
        interp_.display_extra = display_extra;
        std::fprintf(stderr, "ttt2: GPU: native MetalFX interpolator active (%ux%u, working %ux%u)\n", w, h, iw, ih);
        return true;
    }

    struct InterpState {
        id fx = nil; // typed inside the macOS 26 encode path
        id<MTLRenderPipelineState> depth_pso = nil, resample_pso = nil;
        id<MTLDepthStencilState> depth_dss = nil;
        id<MTLComputePipelineState> mv_pso = nil;
        id<MTLTexture> current = nil, previous = nil, extra = nil, display_extra = nil, depth = nil, motion = nil, ui = nil;
        uint32_t w = 0, h = 0;
        MTLPixelFormat fmt = MTLPixelFormatInvalid;
        uint64_t seq = 0;
        float view[16]{}, vp[16]{};
        bool seeded = false, reset = true, motion_ready = false;
    } interp_;

    template<class Camera>
    id<MTLTexture> interpolate(id<MTLTexture> scan, uint64_t after_event, double dt) API_AVAILABLE(macos(26.0)) {
        if constexpr (requires { sizeof(Camera); }) {
            const Camera cam = static_cast<Camera (*)()>(&::nfs_camera_latest)();
            return interpolate_camera(scan, after_event, dt, cam);
        } else {
            static bool reported = false;
            if (!reported) std::fprintf(stderr, "ttt2: GPU: interpolation unavailable: missing NFS scene camera publisher\n");
            reported = true;
            return nil;
        }
    }

    template<class Camera>
    id<MTLTexture> interpolate_camera(id<MTLTexture> scan, uint64_t after_event, double dt, const Camera& cam)
        API_AVAILABLE(macos(26.0)) {
        if (scan.width != interp_.w || scan.height != interp_.h || scan.pixelFormat != interp_.fmt) {
            interp_ = {};
            interp_.w = static_cast<uint32_t>(scan.width);
            interp_.h = static_cast<uint32_t>(scan.height);
            interp_.fmt = scan.pixelFormat;
            if (!build_interpolator(interp_.w, interp_.h, interp_.fmt)) {
                interp_.fx = nil;
                std::fprintf(stderr, "ttt2: GPU: native MetalFX interpolator unavailable for this device/scan format\n");
            }
        }
        if (!interp_.fx) return nil;
        Target* scene = nullptr;
        for (const auto& p : targets_) {
            const MTLPixelFormat f = p->texture.pixelFormat;
            if (!p->depth || p->written <= after_event || p->written <= p->overwritten || p->pending_clear ||
                p->texture.width != scan.width || std::abs(int(p->texture.height) - int(scan.height)) > 64 ||
                (f != MTLPixelFormatDepth32Float && f != MTLPixelFormatDepth32Float_Stencil8)) continue;
            if (!scene || p->written > scene->written) scene = p.get();
        }
        // nfs_camera_latest() is already filtered by the shared game camera hook (sky and mirrors excluded).
        float dist2 = 0, dot = 0;
        for (int i = 0; i < 3; ++i) {
            const auto pos = [i](const float* v) {
                return -(v[4*i] * v[12] + v[4*i+1] * v[13] + v[4*i+2] * v[14]);
            };
            const float d = pos(cam.view) - pos(interp_.view);
            dist2 += d * d;
            dot += cam.view[4*i+2] * interp_.view[4*i+2];
        }
        static const char* z = std::getenv("NFS_METALFX_INTERP_Z");
        static const float near_damp = [] {
            const char* v = std::getenv("NFS_METALFX_INTERP_NEAR");
            const float distance = v ? float(std::atof(v)) : 0.0f;
            return std::isfinite(distance) ? std::max(0.0f, distance) : 0.0f;
        }();
        MvUniforms u{};
        u.width = static_cast<uint32_t>(interp_.current.width);
        u.height = static_cast<uint32_t>(interp_.current.height);
        u.src_height = interp_.h;
        u.clip_space_dx = z && std::strcmp(z, "dx") == 0;
        u.depth_reversed = z && std::strcmp(z, "rev") == 0;
        u.near_plane = std::max(cam.near_plane, 0.001f);
        u.far_plane = std::max(cam.far_plane, u.near_plane + 1.0f);
        u.near_damp = near_damp;
        const bool fresh = cam.seq && cam.seq != interp_.seq;
        if (static const bool ct = std::getenv("NFS_INTERP_CAM_TRACE") != nullptr; ct) {
            static uint64_t n = 0;
            if (++n % 15 == 0 || n < 40) {
                const auto pos = [](const float* v, int i) { return -(v[4*i] * v[12] + v[4*i+1] * v[13] + v[4*i+2] * v[14]); };
                std::fprintf(stderr, "camtrace %llu seq %llu (+%llu) pos %.2f %.2f %.2f fwd %.3f %.3f %.3f dist2 %.4f dot %.5f fov %.2f asp %.3f near %.3f far %.1f%c",
                             (unsigned long long)n, (unsigned long long)cam.seq, (unsigned long long)(cam.seq - interp_.seq),
                             pos(cam.view, 0), pos(cam.view, 1), pos(cam.view, 2), cam.view[2], cam.view[6], cam.view[10],
                             dist2, dot, cam.fov_y_deg, cam.aspect, cam.near_plane, cam.far_plane, 10);
            }
        }
        if (!scene || !fresh) {
            if (!fresh) ++missing_camera_;
            if (!scene) ++missing_depth_;
            interp_.seq = cam.seq;
            interp_.seeded = false;
            interp_.reset = true;
            return nil;
        }
        static const bool guard = present_option("NFS_INTERP_GUARD");
        static const auto limit = [](const char* name, double fallback, double lo, double hi) {
            const char* v = std::getenv(name);
            return v ? std::clamp(std::atof(v), lo, hi) : fallback;
        };
        static const double max_dt = 0.001 * limit("NFS_INTERP_MAX_DT_MS", 38, 20, 200);
        static const double max_dist = limit("NFS_INTERP_MAX_SPEED", 4.5, 0.5, 50);
        static const double min_dot = std::cos(limit("NFS_INTERP_MAX_ROT_DEG", 12, 2, 90) * 0.0174532925199433);
        const bool skip = guard && (dt > max_dt || dist2 > max_dist * max_dist || dot < min_dot ||
                                    completed_.load() < last_present_submit_);
        const bool make = !skip && scene && fresh && interp_.seeded && dt > 0 && dt < 0.25 && dist2 <= 400 && dot >= 0.7f &&
                          build_reproj_matrix(cam.vp, interp_.vp, u);
        id<MTLCommandBuffer> cb = cmd();
        // With a HUD layer: interpolate the pre-HUD image, hand MetalFX the finished frame as uiTexture
        // (uiTextureComposited=YES): it takes the HUD out and puts it back sharp and unmoved.
        id<MTLTexture> pre = pre_hud_scan_valid_ ? display_values(pre_hud_scan_, pre_hud_values_) : nil;
        const bool hud = interp_.ui != nil && pre && pre.width == scan.width && pre.height == scan.height &&
                         pre.pixelFormat == scan.pixelFormat;
        copy_or_resample_2d(cb, interp_.resample_pso, hud ? pre : scan, interp_.current);
        // (uiTexture must not be nil once uiTextureFormat is set: without a snapshot, ui == color, no HUD diff.)
        if (interp_.ui) copy_or_resample_2d(cb, interp_.resample_pso, scan, interp_.ui);
        if (hud) ++hud_frames_; else ++nohud_frames_;
        if (make) {
            id<MTLTexture> scene_depth = scene->texture;
            id<MTLFXFrameInterpolator> fx = interp_.fx;
            // 2. Normalize scene depth (handles 704-vs-720 crop and D32S8 -> D32Float).
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.depthAttachment.texture = interp_.depth;
            rpd.depthAttachment.loadAction = MTLLoadActionDontCare;
            rpd.depthAttachment.storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> ren = [cb renderCommandEncoderWithDescriptor:rpd];
            [ren setRenderPipelineState:interp_.depth_pso];
            [ren setDepthStencilState:interp_.depth_dss];
            [ren setFragmentTexture:scene_depth atIndex:0];
            [ren setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [ren drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [ren endEncoding];

            // 3. Compute per-pixel camera motion vectors (RG16Float, backward pixel offsets). With camera vectors
            // off (default, motionVectorScale 0) only once, so the texture holds finite values (0 * NaN = NaN).
            static const bool camera_mv = [] { const char* c = std::getenv("NFS_METALFX_INTERP_CAMERA_MV"); return c && c[0] == '1'; }();
            if (camera_mv || !interp_.motion_ready) {
            interp_.motion_ready = true;
            id<MTLComputeCommandEncoder> cmp = [cb computeCommandEncoder];
            [cmp setComputePipelineState:interp_.mv_pso];
            [cmp setTexture:interp_.depth atIndex:0];
            [cmp setTexture:interp_.motion atIndex:1];
            [cmp setBytes:&u length:sizeof(u) atIndex:0];
            const MTLSize tg = MTLSizeMake(8, 8, 1);
            const MTLSize grid = MTLSizeMake((u.width + 7u) / 8u, (u.height + 7u) / 8u, 1);
            [cmp dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [cmp endEncoding];
            }

            // 4. Encode Apple MetalFX frame interpolation (prev_color -> cur_color).
            fx.colorTexture = interp_.current;
            fx.prevColorTexture = interp_.previous;
            fx.depthTexture = interp_.depth;
            fx.motionTexture = interp_.motion;
            fx.outputTexture = interp_.extra;
            fx.uiTexture = interp_.ui;
            fx.uiTextureComposited = interp_.ui ? YES : NO;
            static const float mv_scale = [] {
                // Camera motion vectors are opt-in (NFS_METALFX_INTERP_CAMERA_MV=1): measured 2026-12-09 on the M1,
                // they never beat MetalFX's own optical flow and made zoomed/inner-rectangle frames in a burnout
                // (gen vs real neighbour 7.0 vs 0.5 with optical flow only). The chase-cam car moves with the camera,
                // so camera-only vectors are wrong on it anyway.
                if (const char* c = std::getenv("NFS_METALFX_INTERP_CAMERA_MV"); c == nullptr || c[0] != '1') {
                    std::fprintf(stderr, "nfs: interp: optical flow only (NFS_METALFX_INTERP_CAMERA_MV=1 for camera vectors)\n");
                    return 0.0f;
                }
                if (const char* z = std::getenv("NFS_METALFX_INTERP_MV_ZERO"); z != nullptr && z[0] == '1') {
                    std::fprintf(stderr, "nfs: interp: NFS_METALFX_INTERP_MV_ZERO=1 (motionVectorScale=0, optical flow only)\n");
                    return 0.0f;
                }
                if (const char* s = std::getenv("NFS_METALFX_INTERP_MV_SIGN"); s != nullptr && std::atoi(s) < 0) {
                    std::fprintf(stderr, "nfs: interp: NFS_METALFX_INTERP_MV_SIGN=-1 (inverted motionVectorScale)\n");
                    return -1.0f;
                }
                return 1.0f;
            }();
            fx.motionVectorScaleX = mv_scale;
            fx.motionVectorScaleY = mv_scale;
            fx.jitterOffsetX = cam.jitter_x;
            fx.jitterOffsetY = cam.jitter_y;
            fx.nearPlane = u.near_plane;
            fx.farPlane = u.far_plane;
            fx.fieldOfView = std::clamp(cam.fov_y_deg, 1.0f, 175.0f);
            fx.aspectRatio = std::clamp((cam.aspect > 0.1f ? cam.aspect : float(scan.width) / scan.height), 0.25f, 6.0f);
            fx.deltaTime = std::clamp(float(dt), 1e-4f, 0.25f);
            fx.depthReversed = u.depth_reversed ? YES : NO;
            fx.shouldResetHistory = interp_.reset ? YES : NO;
            [fx encodeToCommandBuffer:cb];

            if (interp_.display_extra != interp_.extra)
                copy_or_resample_2d(cb, interp_.resample_pso, interp_.extra, interp_.display_extra);
        }
        std::swap(interp_.previous, interp_.current);
        interp_.reset = !make;
        interp_.seeded = true;
        interp_.seq = cam.seq;
        std::memcpy(interp_.view, cam.view, sizeof(interp_.view));
        std::memcpy(interp_.vp, cam.vp, sizeof(interp_.vp));
        return make ? interp_.display_extra : nil;
    }
#endif
    static bool present_option(const char* name) {
        const char* value = std::getenv(name);
        return value && value[0] == '1';
    }
    const bool spatial_requested_ = [] {
        const char* v = std::getenv("NFS_METALFX");
        if (v && *v) return *v == '1';
        const char* hd = std::getenv("NFS_HD60_METALFX");
        if (hd && hd[0] == '1') return true;
        return nfs_metalfx_preset() != NfsMetalFxPreset::kOff;
    }();
    const bool interp_requested_ = present_option("NFS_METALFX_INTERP");
    const int fill_mode_ = [] {
        const char* s = std::getenv("NFS_FILL");
        const int n = s ? std::atoi(s) : 0;
        return n == 1 || n == 2 ? n : 0;
    }();
    const bool stretch_ = fill_mode_ == 1;
    const bool skip_drc_ = present_option("NFS_SKIP_DRC_RENDER");
    const uint32_t cube_interval_ = [] {
        const char* s = std::getenv("NFS_CUBE_THROTTLE");
        return s ? static_cast<uint32_t>(std::max(0, std::atoi(s))) : 0u;
    }();
    Target* drc_target_ = nullptr;
    uint64_t cube_discovery_frame_ = 0, cube_skips_ = 0, drc_skips_ = 0;

    bool hidden_drc(const Target* t) const {
        return skip_drc_ && t && t == drc_target_ && !t->drc_observed && !t->write_back && !tv_targets_.count(t);
    }
    bool reuse_cube(const Target* t) const {
        return cube_interval_ >= 2 && frame_number_ > cube_discovery_frame_ + 1 &&
               frame_number_ % cube_interval_ && t && t->ever_drawn && t->written > t->overwritten && !t->pending_clear;
    }
    const uint32_t output_cap_ = [] {
        const char* v = std::getenv("NFS_METALFX_OUT");
        const int cap = v && *v >= '0' && *v <= '9' ? std::atoi(v) : 0;
        return cap >= 360 && cap <= 8640 ? uint32_t(cap) : 0u;
    }();
    double present_wait_[5] = {};
    uint64_t last_swap_event_ = 0, real_presents_ = 0, extra_presents_ = 0, last_present_submit_ = 0;
    uint64_t missing_camera_ = 0, missing_depth_ = 0, hud_frames_ = 0, nohud_frames_ = 0;
    struct Shown {
        std::atomic<uint64_t> real{0}, generated{0};
        // On-screen pacing (presentedTime deltas): <12 ms, 12-21 (one refresh), 21-29, 29-38 (two), >38; max.
        std::mutex m;
        double last = 0, max_gap = 0;
        uint64_t bins[5] = {};
        void presented(double t) {
            std::lock_guard lock(m);
            if (last > 0 && t > last) {
                const double ms = (t - last) * 1000.0;
                bins[ms < 12 ? 0 : ms < 21 ? 1 : ms < 29 ? 2 : ms < 38 ? 3 : 4]++;
                max_gap = std::max(max_gap, ms);
            }
            last = std::max(last, t);
        }
    };
    std::shared_ptr<Shown> shown_;
    bool new_tv_scan_ = false;
    double last_swap_time_ = 0, measured_period_ = 1001.0 / 30000.0;
#if __has_include(<MetalFX/MetalFX.h>)
    // One instance per encoding thread. Only the CP chooses output geometry.
    struct Spatial28 {
        id<MTLFXSpatialScaler> scaler = nil;
        id<MTLTexture> stage = nil;
        std::array<NSUInteger, 6> key{};
        bool prepare(id<MTLDevice> device, id<MTLTexture> src, uint32_t ow, uint32_t oh,
                     MTLPixelFormat output = MTLPixelFormatInvalid) {
            if (output == MTLPixelFormatInvalid) output = src.pixelFormat;
            const std::array<NSUInteger, 6> next{src.width, src.height, ow, oh, src.pixelFormat, output};
            if (key == next) return false;
            key = next;
            scaler = nil;
            stage = nil;
            if (@available(macOS 13.0, *)) {
                if ([MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerDescriptor* d = [MTLFXSpatialScalerDescriptor new];
                    d.inputWidth = src.width;
                    d.inputHeight = src.height;
                    d.outputWidth = ow;
                    d.outputHeight = oh;
                    d.colorTextureFormat = src.pixelFormat;
                    d.outputTextureFormat = output;
                    d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
                    scaler = [d newSpatialScalerWithDevice:device];
                }
            }
            return true;
        }
        bool encode(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst) {
            if (@available(macOS 13.0, *)) {
                if (!scaler || !dst || (dst.usage & scaler.outputTextureUsage) != scaler.outputTextureUsage) return false;
                const uint32_t sw = uint32_t(src.width), sh = uint32_t(src.height);
                if ((src.usage & scaler.colorTextureUsage) != scaler.colorTextureUsage) {
                    if (!stage) stage = make_private_tex(src.device, src.pixelFormat, sw, sh,
                                                        scaler.colorTextureUsage | MTLTextureUsageShaderRead);
                    if (!stage || !blit_copy_2d(cb, src, stage, sw, sh)) return false;
                    src = stage;
                }
                scaler.colorTexture = src;
                scaler.outputTexture = dst;
                scaler.inputContentWidth = sw;
                scaler.inputContentHeight = sh;
                [scaler encodeToCommandBuffer:cb];
                return true;
            }
            return false;
        }
    } spatial_;
    id<MTLTexture> scaled_scan_ = nil;
#endif

    id<MTLTexture> upscale(id<MTLTexture> src, uint32_t w, uint32_t h,
                           __strong id<MTLTexture>* slot = nullptr) {
        if (!spatial_requested_ || !src || w < 2 || h < 2) return src;
#if __has_include(<MetalFX/MetalFX.h>)
        if (@available(macOS 13.0, *)) {
            const uint32_t sw = static_cast<uint32_t>(src.width), sh = static_cast<uint32_t>(src.height);
            uint32_t ow = w, oh = h;
            if (output_cap_) {
                oh = std::min(h, output_cap_);
                ow = std::max(2u, uint32_t(uint64_t(oh) * (stretch_ ? w : sw) / (stretch_ ? h : sh)) & ~1u);
                if (ow > w) {
                    ow = w & ~1u;
                    if (!stretch_) oh = std::max(2u, uint32_t(uint64_t(ow) * sh / sw) & ~1u);
                }
            } else if (!stretch_) {
                if (uint64_t(w) * sh > uint64_t(h) * sw) ow = std::max(2u, uint32_t(uint64_t(h) * sw / sh) & ~1u);
                else oh = std::max(2u, uint32_t(uint64_t(w) * sh / sw) & ~1u);
            }
            if (ow <= sw || oh <= sh) return src;
            const bool changed = spatial_.prepare(device_, src, ow, oh);
            if (changed) scaled_scan_ = nil;
            if (!spatial_.scaler) {
                if (changed) std::fprintf(stderr, "ttt2: GPU: native MetalFX spatial unavailable; using sampler (%ux%u -> %ux%u)\n",
                                          sw, sh, ow, oh);
                return src;
            }
            // Only the CP touches this acquired slot. Never lend the shared scratch
            // image to a presenter that can outlive this tick.
            auto& dst = slot ? *slot : scaled_scan_;
            const auto usage = spatial_.scaler.outputTextureUsage | MTLTextureUsageShaderRead;
            if (!dst || dst.width != ow || dst.height != oh || dst.pixelFormat != src.pixelFormat ||
                (dst.usage & usage) != usage)
                dst = make_private_tex(device_, src.pixelFormat, ow, oh, usage);
            end_encoders(); // MetalFX and the optional input blit own their encoders.
            const bool measurePanel = panel_times_ && n60_present_ && !replay60_ && !interp_requested_;
            const bool measure30 = (measurePanel || (output30_ && slot)) && dst && total_frames_ % 90 == 31;
            if (measure30) flush(); // isolate direct real spatial + any input stage
            if (!dst || !spatial_.encode(cmd(), src, dst)) {
                spatial_.scaler = nil;
                std::fprintf(stderr, "ttt2: GPU: spatial encode failed; using sampler\n");
                return src;
            }
            if (measure30) {
                timeOutput30(cmd(), measurePanel ? "panel-CP-FX" : "B-FX");
                if (measurePanel) flush(); // omit subsequent slot copies from the probe
            }
            if (changed) std::fprintf(stderr, "ttt2: GPU: native MetalFX spatial active (%ux%u -> %ux%u)\n",
                                      sw, sh, ow, oh);
            return dst;
        }
#endif
        static bool reported = false;
        if (!reported) std::fprintf(stderr, "ttt2: GPU: spatial MetalFX unavailable; using sampler\n");
        reported = true;
        return src;
    }

    static MTLPixelFormat display_format(MTLPixelFormat f) {
        if (f == MTLPixelFormatRGBA8Unorm_sRGB) return MTLPixelFormatRGBA8Unorm;
        if (f == MTLPixelFormatBGRA8Unorm_sRGB) return MTLPixelFormatBGRA8Unorm;
        return f;
    }
    id<MTLTexture> tv_values_ = nil, pre_hud_values_ = nil;

    // ---- NFS_REPLAY60=1 (measuring, off by default): every title frame is rendered a second time from the
    // command processor's frame log (command_processor.cpp replay_frame), the replay's image shown first and
    // the real one 1/60 s later. Stage A of "title at 30, render at 60": the replay uses this frame's constants
    // as they are (no blending yet), so it measures whether a second render fits on the CPU and GPU. Nothing
    // the title can see changes: no write-backs, no guest-memory bookkeeping, no stream-out, no DRC image.
    const int replay60_mode_ = [this] {
        const char* e = std::getenv("NFS_REPLAY60");
        const int mode = e && (e[0] == '1' || e[0] == '2') ? e[0] - '0' : 0;
        if (mode && interp_requested_) {
            std::fprintf(stderr, "nfs: replay60: off (NFS_METALFX_INTERP is on; use one of them)\n");
            return 0;
        }
        if (mode == 1) std::fprintf(stderr, "nfs: replay60: every title frame rendered twice (measuring, no blending)\n");
        if (mode == 2) std::fprintf(stderr, "nfs: replay60: every title frame rendered twice, 3D constants blended halfway\n");
        return mode;
    }();
    const bool replay60_ = replay60_mode_ > 0;
    const bool replay_blend_ = replay60_mode_ == 2;
    const unsigned position_only_ = [this] {
        const char* s = std::getenv("NFS_REPLAY60_POSONLY");
        if (!replay_blend_ || !s) return 0u;
        if (!std::strcmp(s, "1")) return 1u;
        if (!std::strcmp(s, "3")) { // 2 + every other draw (lighting, full-screen passes) and the PS bank, row-guarded
            std::fprintf(stderr, "nfs: replay60: POSONLY=3: lighting and full-screen passes follow the in-between camera\n");
            return 3u;
        }
        if (!std::strcmp(s, "4")) { // selective: the shared TV camera (+ NFS_REPLAY60_OBJ=1 paired objects) only
            std::fprintf(stderr, "nfs: replay60: POSONLY=4: selective, the TV camera blended halfway%s\n",
                         std::getenv("NFS_REPLAY60_OBJ") ? " + paired objects" : "");
            return 4u;
        }
        return !std::strcmp(s, "2") ? 2u : 0u;
    }();
    const uint64_t position_report_frame_ = [] {
        const char* s = std::getenv("NFS_REPLAY60_REPORT_FRAME");
        return s ? std::strtoull(s, nullptr, 10) : 1800ull;
    }();
    bool position_report_done_ = false;
    std::array<uint64_t,std::size(proof_names)> original_counts_{}, selected_counts_{};
    void report_position_coverage() {
        if (!position_only_ || position_report_done_ || !position_analyzed_) return;
        position_report_done_ = true;
        std::fprintf(stderr, "r60coverage mode=%u frame=%llu VS-variants=%llu\n", position_only_,
                     (unsigned long long)frame_number_, (unsigned long long)position_analyzed_);
        for (unsigned i = 0; i < original_counts_.size(); ++i) {
            std::fprintf(stderr, "r60reason %s task15=%llu active=%llu\n", proof_names[i],
                         (unsigned long long)original_counts_[i], (unsigned long long)selected_counts_[i]);
        }
        struct Rank { uint64_t count = 0; const Shader* busiest = nullptr; };
        std::unordered_map<uint64_t,Rank> by_hash;
        for (const auto& entry : shaders_by_glsl_) {
            const Shader* s = entry.second.get();
            if (!s->replay_draw_count) continue;
            Rank& r = by_hash[s->glsl_hash];
            r.count += s->replay_draw_count;
            if (!r.busiest || r.busiest->replay_draw_count < s->replay_draw_count) r.busiest = s;
        }
        std::vector<Rank> ranked;
        for (const auto& entry : by_hash) ranked.push_back(entry.second);
        std::sort(ranked.begin(), ranked.end(), [](const Rank& a, const Rank& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.busiest->glsl_hash < b.busiest->glsl_hash;
        });
        for (size_t i = 0; i < std::min<size_t>(10, ranked.size()); ++i) {
            const Rank& r = ranked[i];
            const Shader& s = *r.busiest;
            std::fprintf(stderr, "r60top %zu vs=%016llx draws=%llu busiest_variant=%llu task15=%s active=%s rows=%zu\n",
                         i+1, (unsigned long long)s.glsl_hash, (unsigned long long)r.count,
                         (unsigned long long)s.replay_draw_count, proof_names[static_cast<unsigned>(s.original_reason)],
                         proof_names[static_cast<unsigned>(s.selected_reason)], s.info.position_regs.count());
        }
    }
    uint64_t position_analyzed_ = 0, position_known_ = 0;
    uint64_t position_draws_ = 0, position_moved_ = 0;

    // ---- NFS_REPLAY60=2 (stage B): the replay's 3D (depth-tested) draws read their constant blocks (uniform
    // blocks and buffer resources) blended halfway between the previous frame's copy and this frame's
    // (gpu/replay_blend.h, the Vulkan renderer's rules). A real frame records its draws (a key: shaders, count,
    // targets, primitive) and copies of their blocks on the CPU; the replay pairs each 3D draw with the previous
    // frame's draw of the same key, in order, blends the blocks that changed into a GPU ring and points the draw
    // at them. Real frames read guest memory as before. Fewer than half the 3D draws paired (a cut): no blending.
    // Moving props are independent of object-row sharing. Pool 8-row depth and
    // 9-row colour draws by mesh and exact transform xyz. Keep each draw's own w.
    struct Props29 {
        using Mesh = std::array<uint64_t,3>; // VB0, index address, count
        using P = std::array<float,3>;
        using Pose = std::array<P,4>;
        struct Bank { Mesh mesh; Pose pose; unsigned draw,rows; };
        struct Body {
            Mesh mesh; Pose pose; unsigned first,end,passes;
            bool used=false;
        };
        struct Track { Mesh mesh; Pose pose; P velocity; };
        struct Frame {
            std::vector<Bank> banks;
            std::vector<Body> bodies;
            void clear(){ banks.clear(); bodies.clear(); }
            void add(Mesh mesh,unsigned draw,const uint8_t* data,unsigned n){
                if(!mesh[0] || !mesh[1] || !mesh[2] || !data || (n!=128 && n!=144))return;
                Pose pose;
                for(int i=0;i<4;++i){
                    float row[4];
                    std::memcpy(row,data+n-64+16*i,16);
                    if(row[3]!=1.f)return;
                    for(int k=0;k<3;++k){
                        if(!std::isfinite(row[k]))return;
                        pose[i][k]=row[k];
                    }
                }
                for(int i=0;i<3;++i)for(int j=0;j<=i;++j)
                    if(!(std::abs(dot(pose[i],pose[j])-(i==j?1.f:0.f))<.002f))return;
                banks.push_back({mesh,pose,draw,n/16});
            }
            void group(){
                std::sort(banks.begin(),banks.end(),[](const Bank& a,const Bank& b){
                    return a.mesh!=b.mesh ? a.mesh<b.mesh : a.pose<b.pose;
                });
                for(unsigned i=0;i<banks.size();){
                    const auto& a=banks[i];
                    unsigned j=i,passes=0;
                    do { passes|=banks[j++].rows==8?1u:2u; }
                    while(j<banks.size() && a.mesh==banks[j].mesh && a.pose==banks[j].pose);
                    bodies.push_back({a.mesh,a.pose,i,j,passes});
                    i=j;
                }
            }
        } oldFrame,newFrame;
        std::vector<Track> tracks;
        uint64_t last=~uint64_t{0};
        std::unordered_map<unsigned,Pose> output;
        static P sub(P a,P b){for(int k=0;k<3;++k)a[k]-=b[k];return a;}
        static float dot(P a,P b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
        static float dist(P a,P b){P d=sub(a,b);return std::sqrt(dot(d,d));}
        static P cross(P a,P b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
        static float trace(const Pose& a,const Pose& b){return dot(a[0],b[0])+dot(a[1],b[1])+dot(a[2],b[2]);}
        static float hand(const Pose& t){return dot(cross(t[0],t[1]),t[2]);}
        // TEST 9. For theta < 60 degrees, sum cross(Ai,Bi) = 2 sin(theta) axis.
        // Rotate each axis by theta/2, including for reflected orthonormal frames.
        static Pose rigidHalf(const Pose& a,const Pose& b){
            const float c=std::sqrt(std::min(1.f,.25f*(1.f+trace(a,b))));
            P v{};
            for(int i=0;i<3;++i){
                P term=cross(a[i],b[i]);
                for(int k=0;k<3;++k)v[k]+=term[k]/(4.f*c);
            }
            Pose g=a;
            for(int i=0;i<3;++i){
                P u=cross(v,a[i]), w=cross(v,u);
                for(int k=0;k<3;++k)g[i][k]+=u[k]+w[k]/(1.f+c);
                g[3][i]=(a[3][i]+b[3][i])*.5f;
            }
            return g;
        }
        const bool falling=Sprites4::enabled("NFS_REPLAY60_T10_PROPS");
        unsigned moving33=0,single33=0,changed33=0,refused33=0,absent33=0,over33=0;
        std::vector<std::pair<Pose,Pose>> links33;
        void fall33(uint64_t tick){
            links33.clear();
            const auto& a=oldFrame.bodies;
            const auto& b=newFrame.bodies;
            struct Choice {
                int id=-1;
                float best=1e6f,second=1e6f;
                void add(int i,float v){
                    if(v<best){second=best;best=v;id=i;}
                    else second=std::min(second,v);
                }
                bool clear()const{return id>=0 && second>best*1.35f+.12f;}
            };
            // Stationary instances were removed on both sides. A full mesh ID
            // may survive a lost depth pass or a different material count.
            std::vector<Track> next;
            if(a.size()<=128 && b.size()<=128){
                Choice left[128],right[128];
                for(unsigned i=0;i<a.size();++i){
                    const auto& x=a[i];
                    P estimate=x.pose[3];
                    bool prediction=false;
                    if(last+1==tick)for(const auto& t:tracks)
                        if(t.mesh==x.mesh && t.pose==x.pose){
                            for(int k=0;k<3;++k)estimate[k]+=t.velocity[k];
                            prediction=true;break;
                        }
                    for(unsigned j=0;j<b.size();++j){
                        const auto& y=b[j];
                        if(x.mesh!=y.mesh || !(x.passes&y.passes))continue;
                        const float gap=dist(x.pose[3],y.pose[3]), tr=trace(x.pose,y.pose);
                        if(hand(x.pose)*hand(y.pose)<=0 || !(gap<3.f) || !(tr>0.f)){
                            ++fast;continue; // reject at 120 degrees, before the half-turn singularity
                        }
                        const float err=dist(estimate,y.pose[3]);
                        // Require separation even when extrapolating a recent track.
                        if(!prediction && gap>1.5f && tr>2.998f)continue;
                        float score=gap+.18f*std::sqrt(std::max(0.f,3.f-tr));
                        if(prediction && err<.55f)score=.35f*score+.65f*err;
                        left[i].add(j,score);right[j].add(i,score);
                    }
                }
                for(unsigned j=0;j<b.size();++j){
                    const auto& y=b[j];
                    int source=-1;
                    bool conflict=false;
                    // One decision per exact current pose, including submeshes
                    // with no surviving draw on A. Reject joins and splits.
                    for(unsigned k=0;k<b.size();++k)if(b[k].pose==y.pose){
                        const auto& q=right[k];
                        if(q.id<0)continue;
                        if(!q.clear() || !left[q.id].clear() || left[q.id].id!=int(k) ||
                           (source>=0 && a[source].pose!=a[q.id].pose)){conflict=true;break;}
                        source=q.id;
                    }
                    if(source<0){++absent33;continue;}
                    const auto& x=a[source];
                    for(unsigned i=0;i<a.size();++i)if(a[i].pose==x.pose && left[i].id>=0 &&
                        b[left[i].id].pose!=y.pose)conflict=true;
                    if(conflict){++refused33;continue;}
                    const Pose g=rigidHalf(x.pose,y.pose);
                    if(y.passes!=3 || x.passes!=3)++single33;
                    if(x.end-x.first!=y.end-y.first || x.passes!=y.passes)++changed33;
                    ++moving33;
                    links33.emplace_back(x.pose,y.pose);
                    next.push_back({y.mesh,y.pose,sub(y.pose[3],x.pose[3])});
                    for(unsigned k=y.first;k<y.end;++k)output.emplace(newFrame.banks[k].draw,g);
                }
            }else ++over33;
            // Refusals must bypass unrelated generic row sharing as well.
            for(const auto& y:b)for(unsigned k=y.first;k<y.end;++k)
                output.try_emplace(newFrame.banks[k].draw,y.pose);
            tracks.swap(next);last=tick;
            if(++samples%300==0){
                std::fprintf(stderr,"nfs: t33 props/300 rigid=%u single=%u changedPass=%u ambiguous=%u noPair=%u limitTests=%u overflow=%u\n",
                    moving33,single33,changed33,refused33,absent33,fast,over33);
                moving33=single33=changed33=refused33=absent33=fast=over33=0;
            }
        }
        const bool strict=Sprites4::enabled("NFS_REPLAY60_T9_PROPS");
        unsigned samples=0, paired=0, fast=0, held=0, split=0;
        void strictBuild(const P* vehicle){
            const auto& a=oldFrame.bodies;
            const auto& b=newFrame.bodies;
            // Repeated signs can cross. Require a unique endpoint in both
            // directions even if last tick's velocity favours another piece.
            int match[64];
            for(unsigned j=0;j<b.size();++j){
                match[j]=-1;
                const auto& y=b[j];
                if(y.passes!=3)continue;
                for(unsigned i=0;i<a.size();++i){
                    const auto& x=a[i];
                    if(x.mesh!=y.mesh || x.passes!=3 || x.end-x.first!=y.end-y.first)continue;
                    float gap=dist(x.pose[3],y.pose[3]), tr=trace(x.pose,y.pose);
                    if(!(gap<1.5f) || hand(x.pose)*hand(y.pose)<=0)continue;
                    if(tr<=2.f){++fast;continue;}
                    if(gap<.005f && tr>2.999f)continue;
                    if(!(vehicle && dist(*vehicle,y.pose[3])<12.f) &&
                        !(tr<2.998f && dist(x.pose[1],y.pose[1])>.035f))continue;
                    float margin=std::max(2.5f*gap,gap+.75f);
                    auto near=[&](const auto& list,const Body& self,const Pose& other){
                        for(const auto& e:list)if(&e!=&self && e.mesh==self.mesh &&
                            dist(e.pose[3],other[3])<=margin)return true;
                        return false;
                    };
                    if(near(a,x,y.pose)||near(b,y,x.pose))continue;
                    int balance=0;
                    for(unsigned n=0;n<x.end-x.first;++n)
                        balance+=int(oldFrame.banks[x.first+n].rows)-int(newFrame.banks[y.first+n].rows);
                    if(!balance){match[j]=int(i);break;}
                }
            }
            for(unsigned j=0;j<b.size();++j){
                const auto& y=b[j];
                bool agree=match[j]>=0;
                if(agree){
                    const auto& x=a[match[j]];
                    unsigned oldCount=0,newCount=0;
                    for(const auto& q:oldFrame.banks)if(q.pose==x.pose)++oldCount;
                    for(const auto& q:newFrame.banks)if(q.pose==y.pose)++newCount;
                    unsigned grouped=0;
                    for(unsigned k=0;k<b.size();++k)if(b[k].pose==y.pose &&
                        match[k]>=0 && a[match[k]].pose==x.pose)grouped+=b[k].end-b[k].first;
                    agree=grouped==oldCount && grouped==newCount;
                    if(!agree)++split;
                }
                // Explicit B also bypasses generic row sharing on refused pairs.
                if(agree)++paired;else ++held;
                const Pose g=agree?rigidHalf(a[match[j]].pose,y.pose):y.pose;
                for(unsigned n=y.first;n<y.end;++n)output.emplace(newFrame.banks[n].draw,g);
            }
            if(++samples%300==0){
                std::fprintf(stderr,"nfs: t32 props/300 rigid=%u held=%u fastCandidates=%u split=%u\n",
                             paired,held,fast,split);
                paired=held=fast=split=0;
            }
        }
        static Pose half(const Pose& a,const Pose& b){
            Pose g=b;
            for(int k=0;k<3;++k)g[3][k]=(a[3][k]+b[3][k])*.5f;
            if(trace(a,b)<=1.f)return g; // trace = 1 + 2 cos(angle), hold rotation from 90 degrees
            for(int i=0;i<2;++i){
                for(int k=0;k<3;++k)g[i][k]+=a[i][k];
                if(i){
                    float q=dot(g[0],g[1]);
                    for(int k=0;k<3;++k)g[1][k]-=q*g[0][k];
                }
                float norm=std::sqrt(dot(g[i],g[i]));
                for(float& x:g[i])x/=norm;
            }
            g[2]=cross(g[0],g[1]);
            if(hand(b)<0)for(float& x:g[2])x=-x;
            return g;
        }
        void build(uint64_t tick,const P* vehicle){
            output.clear();
            oldFrame.group(); newFrame.group();
            auto& a=oldFrame.bodies; auto& b=newFrame.bodies;
            // Cancel both sides, including partial passes. Never let a stationary
            // instance become a candidate just because the material or eye changed.
            size_t j=0;
            for(auto& x:a){
                while(j<b.size() && b[j].mesh<x.mesh)++j;
                for(size_t k=j;k<b.size() && b[k].mesh==x.mesh;++k){
                    auto& y=b[k];
                    if(x.pose==y.pose || (dist(x.pose[3],y.pose[3])<.005f && trace(x.pose,y.pose)>2.999f))
                        x.used=y.used=true;
                }
            }
            auto prune=[](auto& list){
                list.erase(std::remove_if(list.begin(),list.end(),[](const Body& x){return x.used;}),list.end());
            };
            prune(a);prune(b);
            if(falling){fall33(tick);return;}
            if(a.size()>64 || b.size()>64){tracks.clear();return;}
            if(strict){strictBuild(vehicle);return;}
            std::vector<Track> next;
            // Freeze distances for each pass so accepting one candidate cannot
            // make its ambiguous neighbour look unique later in the same pass.
            struct Best {
                float first=1.e9f,second=1.e9f; int id=-1;
                void test(int i,float x){
                    if(x<first){second=first;first=x;id=i;}
                    else if(x<second)second=x;
                }
            };
            for(bool predict:{true,false}){
                if(predict && (last+1!=tick || tracks.empty()))continue;
                Best fwd[64],back[64];
                for(int i=0;i<int(a.size());++i){
                    if(a[i].used)continue;
                    P p=a[i].pose[3];
                    if(predict){
                        auto it=std::find_if(tracks.begin(),tracks.end(),[&](const Track& t){
                            return t.mesh==a[i].mesh && t.pose==a[i].pose;
                        });
                        if(it==tracks.end())continue;
                        for(int k=0;k<3;++k)p[k]+=it->velocity[k];
                    }
                    for(int k=0;k<int(b.size());++k)if(!b[k].used && a[i].mesh==b[k].mesh){
                        float d=dist(p,b[k].pose[3]);
                        fwd[i].test(k,d); back[k].test(i,d);
                    }
                }
                for(int i=0;i<int(a.size());++i){
                    int k=fwd[i].id;
                    if(k<0 || back[k].id!=i || a[i].passes!=3 || b[k].passes!=3)continue;
                    const Pose& x=a[i].pose; const Pose& y=b[k].pose;
                    float gap=dist(x[3],y[3]), err=fwd[i].first;
                    if(!(gap>.02f && gap<3.f) || hand(x)*hand(y)<=0)continue;
                    float margin=predict?std::max(.05f,2*err):std::max(2.5f*gap,gap+1.5f);
                    if(std::min(fwd[i].second,back[k].second)<=margin)continue;
                    if(predict){
                        if(err>=.60f)continue;
                    }else{
                        // Yaw alone is weak evidence on a street full of repeated signs.
                        bool close=vehicle && dist(*vehicle,y[3])<12.f;
                        if(!close && !(trace(x,y)<2.998f && dist(x[1],y[1])>.035f))continue;
                    }
                    const Pose g=half(x,y);
                    for(unsigned r=b[k].first;r<b[k].end;++r)output.emplace(newFrame.banks[r].draw,g);
                    next.push_back({b[k].mesh,y,sub(y[3],x[3])});
                    a[i].used=b[k].used=true;
                }
            }
            tracks.swap(next);last=tick;
        }
        bool apply(unsigned draw,std::vector<uint8_t>& out)const{
            if(output.empty() || (out.size()!=128 && out.size()!=144))return false;
            auto it=output.find(draw);
            if(it==output.end())return false;
            for(unsigned i=0;i<4;++i)std::memcpy(out.data()+out.size()-64+16*i,it->second[i].data(),12);
            return true;
        }
    };
    Props29 props29_;
    struct RecSlot {
        uint8_t index; // dc_slot()
        bool swapped;
        uint32_t offset, size, misalign;
    };
    struct RecDraw {
        uint64_t key;
        uint32_t first_slot, slot_count;
        bool blend;
    };
    struct RecSnapshot {
        uint32_t offset;
        bool swapped;
    };
    struct FrameRec {
        std::vector<RecDraw> draws;
        std::vector<Props29::Mesh> mesh29;
        std::vector<RecSlot> slots;
        std::vector<uint8_t> data;
        std::unordered_map<uint64_t, RecSnapshot> snapshots; // fnv(device address, size) -> copy in data
        // POSONLY=4: VS c0-c3 of the 3D draws, counted: the most common is the frame's TV camera (Task 20: every
        // world draw and every car part shares those 64 bytes; c0-c2 = view-projection rows, c3 = depth terms).
        std::unordered_map<uint64_t, std::pair<uint32_t, std::array<uint8_t, 64>>> cams;
        std::vector<std::pair<uint32_t, uint32_t>> wheels; // (draw, VS row of the wheel center): Task 21 follow-up
        uint64_t frame = 0;
        bool overflow = false;
        void clear() {
            cams.clear();
            wheels.clear();
            mesh29.clear();
            draws.clear();
            slots.clear();
            data.clear();
            snapshots.clear();
            overflow = false;
        }
    };
    static constexpr uint32_t kRecordSlotMax = 256u << 10;
    static constexpr size_t kRecordBytesMax = 48u << 20;
    static constexpr size_t kBlendRingBytes = 16u << 20;
    // M1 at 1x: 25.7 / 31.9 ms GPU, 12.5 / 14.7+ real CPU. No long average.
    struct Admission23 {
        static constexpr double cpuLimit = 36, gpuLimit = 42;
        bool overAfterSelection(double cpu, double gpu) {
            const bool c = cpu >= cpuLimit, g = gpu >= gpuLimit;
            why[1] += c;
            why[2] += g;
            return c || g;
        }
        bool running = false;
        unsigned cool = 0;
        double cpuRatio = 9.3 / 12.5, gpuRatio = 0.6; // (M1 1x: in-between GPU ~10 ms vs real ~16; measured once replays run)
        double predictedCpu = 0, predictedGpu = 0;
        unsigned why[6] = {};
        double emaInterval = 0;
        double sumCpu = 0, sumGpu = 0, sumInt = 0; unsigned n = 0;
        void stop() { running = false; cool = 0; }
        bool allow(double real, double priorCpu, double realGpu, double extraGpu,
                   double copyGpu, bool hadExtra, double interval, bool pressure, bool async = false) {
            if (pressure || !(real > 0 && realGpu > 0) || (hadExtra && !(extraGpu > 0))) {
                stop();
                return false;
            }
            if (hadExtra) gpuRatio = std::clamp(extraGpu / realGpu, 0.5, 1.5);
            predictedCpu = std::max(priorCpu, real * (1 + (async ? 0.25 : cpuRatio)));
            predictedGpu = realGpu + copyGpu + (hadExtra ? extraGpu : realGpu * gpuRatio);
            sumCpu += predictedCpu; sumGpu += predictedGpu; sumInt += interval; ++n;
            // (2026-12-13 M1: the GPU timers include queue waits, so real+extra summed past 31 ms while the same
            // route ran 30 real + 30 in-between unbudgeted. Guard the outcome instead: the real tick interval.
            // Estimates stay only as extreme-case limits.)
            if (interval > 0) emaInterval = emaInterval > 0 ? emaInterval * 0.75 + interval * 0.25 : interval;
            const bool r0 = !async && real >= 22, r1 = predictedCpu >= cpuLimit, r2 = predictedGpu >= gpuLimit,
                       r3 = interval > 40 || emaInterval > 34.5;
            why[0] += r0; why[1] += r1; why[2] += r2; why[3] += r3;
            if (r0 || r1 || r2 || r3) {
                stop();
                return false;
            }
            if (!running) {
                if ((!async && real > 20) || emaInterval > 33.9) { cool = 0; ++why[4]; }
                else if (++cool >= 3) running = true;
                else ++why[5];
            }
            return running;
        }
    } gate23_;
    static int option23(const char* key) {
        const char* s = std::getenv(key);
        return s ? std::atoi(s) : 0;
    }
    const bool asyncSpatial28_ = !std::getenv("NFS_REPLAY60_ASYNC_SPATIAL") || option23("NFS_REPLAY60_ASYNC_SPATIAL") == 1;
    const bool directReal28_ = option23("NFS_REPLAY60_DIRECT_REAL") == 1;
    const bool timeSpatial28_ = option23("NFS_REPLAY60_ASYNC_SPATIAL_TIME") == 1;
    const bool async24_ = position_only_ == 4 && (!spatial_requested_ || asyncSpatial28_) &&
                          option23("NFS_REPLAY60_ASYNC") == 1;
    const bool keepSerialLog_ = option23("NFS_REPLAY60_KEEP_PM4") == 1;
    const bool cacheState_ = option23("NFS_REPLAY60_ALWAYS_BIND") != 1;
    const bool pruneCopies_ = option23("NFS_REPLAY60_PRUNE_COPIES") == 1;
    const bool tileStores_ = option23("NFS_REPLAY60_TILE_STORES") == 1;
    // Task 30. CPU-side planning and counting only. The presenter owns its own counter.
    const bool slices30_ = async24_ && option23("NFS_GPU_CUBE_SLICES") == 1;
    const bool stores30_ = async24_ && option23("NFS_GPU_G_STORES") == 1;
    const bool transient30_ = async24_ && option23("NFS_GPU_G_MEMORYLESS") == 1;
    const bool blits30_ = async24_ && option23("NFS_GPU_G_BLITS") == 1;
    const bool present30_ = async24_ && option23("NFS_GPU_PRESENT_LOAD") == 1;
    const bool times30_ = async24_ && option23("NFS_GPU_G_TIMES") == 1;
    const bool output30_ = async24_ && option23("NFS_GPU_OUTPUT_TIMES") == 1;
    uint64_t shows30_[2]{};
    const bool mips30_ = async24_ && option23("NFS_GPU_G_MIPS") == 1;
    const bool filters30_ = async24_ && option23("NFS_GPU_G_FILTERS") == 1;
    const bool mask30_ = async24_ && option23("NFS_GPU_G_MASK") == 1;
    uint64_t epoch30_ = 0, slicesSeen30_ = 0, slicesCut30_ = 0, slicePixels30_ = 0;
    std::atomic<uint64_t> covers30_{0};
    struct Counts30 {
        uint64_t stores = 0, transient = 0, repeated = 0, dead = 0;
        uint64_t mips = 0, filters = 0, mask = 0;
        void add(const Counts30& x) {
            stores += x.stores; transient += x.transient;
            repeated += x.repeated; dead += x.dead;
            mips += x.mips; filters += x.filters; mask += x.mask;
        }
    } submitted30_;
    // Replay only. Restrict to the measured NFS 1x guest layout. Keys use
    // deswizzled guest addresses, independent of host texture allocation.
    const bool contact33_=Sprites4::enabled("NFS_REPLAY60_T10_SHADOWS");
    unsigned extra33_=0;
    const bool caster32_ = replay60_ && position_only_==4 && vehicles_on27() &&
                           (contact33_ || Sprites4::enabled("NFS_REPLAY60_T9_SHADOWS"));
    const int requested26_ = replay60_ && position_only_ == 4 ? option23("NFS_REPLAY60_REUSE_SHADOWS") : 0;
    // Retain the near map for vehicle casters. Middle is a separate GPU cost.
    const bool midMap32_ = caster32_ && Sprites4::enabled("NFS_REPLAY60_T9_MID_SHADOWS");
    const int shadows26_ = caster32_ && requested26_==1 ? 2 : requested26_;
    const bool probes26_ = replay60_ && position_only_ == 4 && option23("NFS_REPLAY60_REUSE_REFLECTIONS") == 1;
    const bool reuse26_ = shadows26_ == 1 || shadows26_ == 2 || probes26_;
    unsigned omit26_ = 0;
    uint64_t omitted26_[3]{};

    unsigned producer26(const Target* t) const {
        if (!reuse26_ || !t) return 0;
        const uint32_t a = t->address;
        if (t->depth && t->pitch == 1024 && t->height == 1024 && (t->format & 63) == 5) {
            if (a == 0xf4520000) return shadows26_ == 1;
            if (midMap32_ && a == 0xf4720000) return 0;
            if (a == 0xf4720000 || a == 0xf4920000) return shadows26_ == 1 || shadows26_ == 2;
        }
        if (!probes26_ || t->pitch != 256 || t->height != 256) return 0;
        // Dedicated probe depth is read by the six faces. Never suppress
        // clears of their shared raster depth, also used by the TV scene.
        if (t->depth) return a == 0xf5f6c000 ? 2 : 0;
        return a >= 0xf5cc0000 && a <= 0xf5e00000 && !(a & 0x3ffff) ? 2 : 0;
    }
    unsigned pass26(const Attachments& a) const {
        if (!reuse26_) return 0;
        for (unsigned i = 1; i < a.colors.size(); ++i) if (a.colors[i]) return 0;
        if (!a.colors[0]) return producer26(a.depth);
        if (a.depth && a.depth->address != 0xf58e0000) return 0;
        return producer26(a.colors[0]);
    }
    void log26() {
        std::fprintf(stderr, "nfs: t26 shadows=%d reflections=%d async=%d skipped draws (capture or serial) "
                     "shadow=%llu probe=%llu\n", shadows26_, int(probes26_), int(async24_),
                     (unsigned long long)omitted26_[1], (unsigned long long)omitted26_[2]);
        omitted26_[1] = omitted26_[2] = 0;
    }
    const int budget23_ = async24_ && !std::getenv("NFS_REPLAY60_BUDGET") ? 1 :
        (replay60_ ? option23("NFS_REPLAY60_BUDGET") : 0);
    const bool stats23_ = replay60_ && option23("NFS_REPLAY60_STATS");
    const bool flare34_ = position_only_ == 4 && Sprites4::enabled("NFS_REPLAY60_T11_FLARE");
    const bool noStall34_ = position_only_ == 4 && Sprites4::enabled("NFS_FLARE_NOSTALL");
    const bool times34_ = position_only_ == 4 && Sprites4::enabled("NFS_FLARE_TIMES");
    const bool measure23_ = stats23_ || budget23_ || async24_ || times34_;
    const bool fast23_ = position_only_ == 4 && option23("NFS_REPLAY60_FAST");
    const bool thread23_ = position_only_ == 4 && option23("NFS_REPLAY60_THREAD");
    struct Sample23 {
        // CP only. Read these alongside this same tick's completed GPU timestamps.
        int sun34 = -1;
        bool fan34 = false, lit34 = false;
        double cpu34 = 0, period34 = 0, compile34 = 0;
        std::atomic<unsigned> pending{0};
        std::atomic<uint64_t> ns[4]{};
        std::atomic<bool> bad{false};
        bool replay = false;
        uint64_t frame = 0;
        void finish(unsigned stage, double seconds, bool ok) {
            if (!ok || !(seconds > 0 && seconds < 1)) bad.store(true);
            else ns[stage].fetch_add(uint64_t(seconds * 1e9));
            --pending;
        }
        double ms(unsigned stage) const { return ns[stage].load() * 1e-6; }
    };
    // Capture a separate lifetime token per tick. No waiting for timestamp queries.
    std::shared_ptr<Sample23> gpu23_ = measure23_ ? std::make_shared<Sample23>() : nullptr;
    std::deque<std::shared_ptr<Sample23>> history23_;
    unsigned stage23_ = 0;
    struct Report23 {
        unsigned ticks = 0, replays = 0, skipped = 0, pressure = 0, samples = 0, pairs = 0, missing = 0;
        unsigned attempts = 0, veto = 0, indexed = 0;
        double real = 0, select = 0, translate = 0, record = 0, present = 0, apply = 0;
        double shared = 0, previous = 0, wheels = 0, cache = 0, pair = 0, worker = 0;
        double gpu = 0, extra = 0, copy = 0, snapshot = 0;
    } report23_;
    double start23_ = 0, real23_ = 0, selection23_ = 0, lastCpu23_ = 0;
    double encodeRatio23_ = 9.3 / 12.5, priorPresent23_ = 0, planned23_ = 0;
    bool prepared23_ = false;
    double swap23_ = 0, period23_ = 0;
    std::atomic<unsigned> late23_{0};
    uint64_t lastDropped23_ = 0;
    void log23(double elapsed) {
        auto& s = report23_;
        const double t = std::max(1u, s.ticks), r = std::max(1u, s.replays);
        const double g = std::max(1u, s.samples), a = std::max(1u, s.attempts);
        const uint64_t drops = present_dropped_.load();
        std::fprintf(stderr, "nfs: t23 real %.2f/s replay %.2f/s skip %u pressure %u drop %llu late-extra %u "
            "attempts %u veto %u indexed %u CPU-ms/tick real %.2f (record %.2f) present %.2f "
            "CPU-ms/attempt select %.2f CPU-ms/replay encode %.2f (apply %.2f) "
            "select-ms pair %.2f shared %.2f previous %.2f wheels %.2f rows %.2f worker-ms/tick %.2f "
            "GPU-ms real %.2f replay %.2f copy %.2f samples %u paired %u missing %u budget %d fast %d thread %d\n",
            s.ticks / elapsed, s.replays / elapsed, s.skipped, s.pressure, (unsigned long long)(drops-lastDropped23_),
            late23_.exchange(0), s.attempts, s.veto, s.indexed,
            s.real/t, s.record/t, s.present/t, s.select/a, s.translate/r, s.apply/r,
            s.pair/a, s.shared/a, s.previous/a, s.wheels/a, s.cache/a, s.worker/t,
            s.gpu/g, s.extra/std::max(1u,s.pairs), s.copy/g, s.samples, s.pairs, s.missing,
            budget23_, int(fast23_), int(thread23_));
        lastDropped23_ = drops;
        std::fprintf(stderr, "nfs: t23 pressure why: no-sample %u old-sample %u (avg age %.1f) no-scan %u slots-busy %u ready-queued %u\n",
            why23_[0], why23_[1], why23_[1] ? double(whyAge23_) / why23_[1] : 0., why23_[2], why23_[3], why23_[4]);
        for (auto& w : why23_) w = 0;
        { auto& g = gate23_; const double k = 1.0 / std::max(1u, g.n);
          std::fprintf(stderr, "nfs: t23 gate why: real-cpu %u pred-cpu %u pred-gpu %u interval %u warm-reset %u warming %u | avg pred cpu %.1f gpu %.1f interval %.1f\n",
            g.why[0], g.why[1], g.why[2], g.why[3], g.why[4], g.why[5], g.sumCpu*k, g.sumGpu*k, g.sumInt*k);
          for (auto& w : g.why) w = 0; g.sumCpu = g.sumGpu = g.sumInt = 0; g.n = 0; }
        whyAge23_ = 0;
        s = {};
    }
    unsigned why23_[5] = {};
    uint64_t whyAge23_ = 0;
    struct SunTimes34 {
        unsigned n=0, pairs=0, slow=0, fan=0, lit=0;
        double cp=0, real=0, extra=0, peak=0, compile=0;
    } sunTimes34_[2]{};
    unsigned timed34_=0;
    double compileBase34_=0;
    void retire34(const Sample23& p) {
        if (p.sun34<0 || !(p.period34>0 && p.period34<1000)) return;
        auto& g=sunTimes34_[p.sun34];
        ++g.n;
        g.fan+=p.fan34;
        g.lit+=p.lit34;
        g.cp+=p.cpu34;
        g.real+=p.ms(0);
        g.compile+=p.compile34;
        if (p.replay && p.ms(1)>0) { ++g.pairs; g.extra+=p.ms(1); }
        g.slow+=p.period34>40;
        g.peak=std::max(g.peak,p.period34);
        if (++timed34_!=300) return;
        for (unsigned i=0;i<2;++i) {
            auto& x=sunTimes34_[i];
            if (x.n) std::fprintf(stderr,"nfs: t34 times/300 sun=%s n=%u fan=%u lit=%u CP=%.2f B=%.2f G=%.2f pairs=%u gap40=%u maxGap=%.2f compileTotal=%.2f ms\n",
                i?"in":"out",x.n,x.fan,x.lit,x.cp/x.n,x.real/x.n,x.pairs?x.extra/x.pairs:0.,
                x.pairs,x.slow,x.peak,x.compile);
            x={};
        }
        timed34_=0;
    }
    bool admit23() {
        // A replay may have no TV output or the PM4 log may be incomplete.
        // Retire only completed samples, and refuse stale predictions.
        std::shared_ptr<Sample23> prev;
        while (!history23_.empty()) {
            auto p = history23_.front();
            if (p->pending.load() && history23_.size() < 8) break;
            history23_.pop_front();
            if (p->pending.load() || p->bad.load() || p->ms(0) <= 0) {
                ++report23_.missing;
                continue;
            }
            if (times34_) retire34(*p);
            prev = p;
            ++report23_.samples;
            report23_.gpu += p->ms(0);
            report23_.copy += p->ms(2);
            if (p->replay) {
                ++report23_.pairs;
                report23_.extra += p->ms(1);
                if (async24_) {
                    snapshot24_ = p->ms(3);
                    report23_.snapshot += snapshot24_;
                }
            }
        }
        if (!budget23_) return true;
        bool pressure = !prev || prev->frame + 1 != frame_number_ || !new_tv_scan_;
        why23_[0] += !prev;
        why23_[1] += prev && prev->frame + 1 != frame_number_;
        if (prev && prev->frame + 1 != frame_number_) whyAge23_ += frame_number_ - prev->frame;
        why23_[2] += !new_tv_scan_;
        {
            std::lock_guard lock(present_mutex_);
            unsigned busy = 0;
            for (auto& slot : slots_) busy += slot.busy;
            // (3 slots: one on screen + one queued is the normal steady state on the M1; only all 3 = backlog)
            why23_[3] += busy >= 3;
            why23_[4] += !ready_slots_.empty();
            pressure |= busy >= 3 || !ready_slots_.empty();
        }
        if (pressure) ++report23_.pressure;
        if (budget23_ != 1 || position_only_ != 4 || pressure || recs_[rec_cur_].overflow ||
            recs_[rec_cur_ ^ 1].overflow) {
            gate23_.stop();
            return false;
        }
        return gate23_.allow(real23_, lastCpu23_, prev->ms(0), prev->ms(1),
                             prev->ms(2) + (async24_ ? snapshot24_ : 0.),
                             prev->replay, period23_, false, async24_);
    }
    void finish23() {
        auto& s = report23_;
        ++s.ticks;
        const double present = (thread_cpu_seconds() - start23_) * 1000;
        s.present += present;
        s.real += real23_;
        priorPresent23_ = present;
        lastCpu23_ = real23_ + present + planned23_;
        gpu23_->frame = frame_number_;
        if (gpu23_->replay) {
            ++s.replays;
            lastCpu23_ += selection23_ + encode23_;
            encodeRatio23_ = std::clamp(encode23_ / std::max(1., real23_), .5, 1.5);
            gate23_.cpuRatio = std::clamp((selection23_ + encode23_ + present) / std::max(1., real23_), .6, 1.5);
        } else ++s.skipped;
        if (history23_.size() >= 8) { history23_.pop_front(); ++s.missing; }
        if (times34_) {
            gpu23_->cpu34=lastCpu23_;
            gpu23_->period34=period23_;
            gpu23_->compile34=1000.*(compile_seconds_-compileBase34_);
            compileBase34_=compile_seconds_;
        }
        history23_.push_back(std::move(gpu23_));
        gpu23_ = std::make_shared<Sample23>();
        stage23_ = 0;
    }
    double encode23_ = 0;
    // The only payload shared with the worker is a sealed CPU record. Never
    // capture Renderer, guest memory, PM4 log, Metal objects or the presenter.
    struct Records23 {
        std::shared_ptr<FrameRec> data[2]{std::make_shared<FrameRec>(), std::make_shared<FrameRec>()};
        FrameRec& operator[](int i) { return *data[i]; }
        const FrameRec& operator[](int i) const { return *data[i]; }
    } recs_;
    using Groups23 = std::unordered_map<uint64_t, std::vector<uint32_t>>;
    struct Index23 {
        std::atomic<bool> ready{false};
        uint64_t frame = 0;
        Groups23 groups;
        std::array<uint8_t,64> camera{};
        std::unordered_set<uint64_t> tails;
        bool hasCamera = false;
        double cpu = 0;
    };
    std::shared_ptr<Index23> index23_;
    static void indexFrame23(const FrameRec& f, Index23& dst) {
        const double start = thread_cpu_seconds();
        dst.hasCamera = best_camera(f, dst.camera);
        for (uint32_t i = 0; i < f.draws.size(); ++i) {
            const auto& d = f.draws[i];
            if (d.blend) dst.groups[d.key].push_back(i);
            if (!dst.hasCamera) continue;
            uint32_t n = 0;
            const auto* p = vs_bank(f, d, n);
            if (p && n > 64 && !std::memcmp(p, dst.camera.data(), 64))
                dst.tails.insert(fnv(p + 64, n - 64) ^ n);
        }
        dst.cpu = (thread_cpu_seconds() - start) * 1000;
        dst.ready.store(true);
    }
    bool indexed23(const FrameRec& prev) const {
        return index23_ && index23_->frame == prev.frame && index23_->ready.load();
    }
    void queueIndex23() {
        if (!thread23_ || budget23_ >= 2) return;
        // One job at most. No join on the CP. If late, use the serial path.
        if (index23_) {
            if (!index23_->ready.load()) return;
            report23_.worker += index23_->cpu;
            index23_.reset();
        }
        const std::shared_ptr<const FrameRec> f = recs_.data[rec_cur_];
        if (f->draws.empty() || f->overflow) return;
        auto job = std::make_shared<Index23>();
        job->frame = f->frame;
        index23_ = job;
        static const bool utility = option23("NFS_REPLAY60_INDEX_UTILITY") == 1 || cafe_thread_qos_enabled();
        if (utility) {
            // Optional precomputation only. If the result is late, the CP builds locally.
            auto work = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS,
                QOS_CLASS_UTILITY, 0, ^{
                    static std::once_flag qos_logged;
                    std::call_once(qos_logged, [] { cafe_set_thread_qos("t23 index", CafeThreadQos::kUtility); });
                    indexFrame23(*f, *job);
                });
            if (work) {
                dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), work);
                return;
            }
        }
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
            indexFrame23(*f, *job);
        });
    }
    int rec_cur_ = 0;
    uint64_t rec_frame_ = 0;
    id<MTLBuffer> blend_ring_[3] = {nil, nil, nil};
    uint64_t blend_ring_value_[3] = {0, 0, 0};
    int blend_ring_k_ = 0;
    size_t blend_used_ = 0;
    std::unordered_map<uint64_t, uint32_t> blended_; // (previous offset << 32 | current offset) -> ring offset
    std::vector<int32_t> match_;                     // this frame's draw -> the previous frame's, -1 none
    bool blend_frame_ = false;
    uint32_t replay_draw_ = 0;
    uint64_t rb_scene_ = 0, rb_matched_ = 0, rb_blended_ = 0, rb_mismatch_ = 0, rb_cut_ = 0, rb_overflow_ = 0;

    static abi::Buffer* dc_slot(abi::DrawConstants& dc, uint32_t s) { // 64 slots, bank by bank
        switch (s >> 4) {
        case 0: return &dc.vs_cb[s & 15];
        case 1: return &dc.ps_cb[s & 15];
        case 2: return &dc.vs_buf[s & 15];
        default: return &dc.ps_buf[s & 15];
        }
    }
    const uint8_t* host_of(uint64_t device, uint32_t size) const {
        for (const GuestRegion& g : guest_) {
            const uint64_t base = g.buffer.gpuAddress;
            if (device >= base && device + size <= base + g.size)
                return static_cast<const uint8_t*>(g.buffer.contents) + (device - base);
        }
        return nullptr;
    }
    // Register constants (SQ_ALU_CONSTANT, uniform-register mode) recorded as slots 64 (VS) and 65 (PS);
    // the replay binds a blended copy (replay_vs_regs_/replay_ps_regs_) in place of the register file.
    const bool propsOn29_ = position_only_==4 && option23("NFS_REPLAY60_PROPS")==1;
    // Capture on the CP, before Metal tessellates guest quads. These are
    // vertex programs, independent of the PS, fetch and target specialization.
    enum Solar34 : uint8_t { Other34, Dome34, Disc34, Fan34, Dirt34 };
    struct RegConstants {
        Solar34 solar34=Other34;
        Props29::Mesh mesh29{};
        const uint8_t* data[2] = {nullptr, nullptr};
        uint32_t bytes[2] = {0, 0};
        uint64_t shader[2] = {};
        const std::bitset<256>* position_regs = nullptr;
        const ReplayRows* live = nullptr;
        uint32_t color = 0, depth = 0;
    };
    std::vector<uint8_t> replay_reg_scratch_[2];
    const uint8_t* replay_vs_regs_ = nullptr;
    const uint8_t* replay_ps_regs_ = nullptr;
    uint64_t rb_slots_ = 0, rb_reg_slots_ = 0, rb_draws3d_ = 0;
    void record_regs(FrameRec& f, RecDraw& rd, const RegConstants& rc) {
        static const bool blend_ps = [] { // NFS_REPLAY60_PS=0: blend vertex-shader registers only (diagnosis)
            const char* e = std::getenv("NFS_REPLAY60_PS");
            return !(e && e[0] == '0');
        }();
        for (int k = 0; k < 2 && !f.overflow; ++k) {
            if (rc.data[k] == nullptr || rc.bytes[k] == 0) continue;
            if (k == 1 && !blend_ps) continue;
            if (f.data.size() + rc.bytes[k] > kRecordBytesMax) {
                f.overflow = true;
                ++rb_overflow_;
                return;
            }
            const uint32_t offset = static_cast<uint32_t>(f.data.size());
            f.data.insert(f.data.end(), rc.data[k], rc.data[k] + rc.bytes[k]);
            f.slots.push_back({static_cast<uint8_t>(64 + k), false, offset, rc.bytes[k], 0}); // (host order)
            ++rd.slot_count;
            ++rb_reg_slots_;
        }
    }
    void record_constants(abi::DrawConstants& dc, uint64_t key, bool blend, const RegConstants& rc) {
        FrameRec& f = recs_[rec_cur_];
        if(propsOn29_)f.mesh29.push_back(rc.mesh29);
        RecDraw rd{key, static_cast<uint32_t>(f.slots.size()), 0, blend};
        if (blend) ++rb_draws3d_;
        for (uint32_t s = 0; blend && !f.overflow && s < 64; ++s) {
            const abi::Buffer& b = *dc_slot(dc, s);
            if (b.size == 0 || b.size > kRecordSlotMax) continue;
            const uint64_t device = uint64_t{b.address_lo} | uint64_t{b.address_hi} << 32;
            const uint64_t ids[2] = {device, b.size};
            const uint64_t sk = fnv(ids, sizeof(ids));
            RecSnapshot snap;
            if (auto it = f.snapshots.find(sk); it != f.snapshots.end()) {
                snap = it->second;
            } else {
                const uint8_t* src = host_of(device, b.size);
                if (src == nullptr) continue;
                if (f.data.size() + b.size > kRecordBytesMax) {
                    f.overflow = true;
                    ++rb_overflow_;
                    break;
                }
                snap.offset = static_cast<uint32_t>(f.data.size());
                f.data.insert(f.data.end(), src, src + b.size);
                snap.swapped = replay::big_endian(f.data.data() + snap.offset, b.size);
                f.snapshots.emplace(sk, snap);
            }
            f.slots.push_back({static_cast<uint8_t>(s), snap.swapped, snap.offset, b.size, static_cast<uint32_t>(device & 15)});
            ++rd.slot_count;
            ++rb_slots_;
        }
        if (blend) record_regs(f, rd, rc);
        if (blend && position_only_ == 4 && rc.data[0] && rc.bytes[0] >= 64) {
            auto& c = f.cams[fnv(rc.data[0], 64)];
            if (c.first++ == 0) std::memcpy(c.second.data(), rc.data[0], 64);
            uint32_t slot = 0; // (the car wheel shaders, PC-identified by GPT; Metal GLSL hashes are the same)
            switch (rc.shader[0]) {
            case 0x835582669fb0fee0ull: case 0x880f1b5c0e6d8d2aull:
            case 0x8ba4d639311a6c48ull: case 0x0425d538d0cfa21cull: slot = 7; break;
            case 0x625dc3202a94dd0eull: case 0xeb310362a62c53b4ull: slot = 14; break;
            default: break;
            }
            if (slot) f.wheels.push_back({static_cast<uint32_t>(f.draws.size()), slot});
        }
        f.draws.push_back(rd);
    }
    const replay::RegisterFilter register_filter_{replay_blend_ ? std::getenv("NFS_REPLAY60_REGS") : nullptr};
    const uint64_t replay_trace_frame_ = [] {
        const char* s = std::getenv("NFS_REPLAY60_TRACE_FRAME");
        return s ? std::strtoull(s, nullptr, 10) : 0ull;
    }();
    bool trace_replay_frame() const {
        // present() dumps after swap() has advanced the counter. begin_replay() rewinds it for draws.
        return replay60_ && replay_trace_frame_ == frame_number_ + 1;
    }
    void trace_op(const char* op, uint32_t src, uint32_t dst, uint32_t detail = 0) const {
        std::fprintf(stderr, "r60op f=%llu %s %s src=%08x dst=%08x detail=%u\n",
                     (unsigned long long)replay_trace_frame_, replaying_ ? "replay" : "real", op, src, dst, detail);
    }
    // One line per contiguous run of changed vec4s with the same outcome. Sample a changed lane.
    static void trace_registers(uint32_t draw, uint32_t previous, const RegConstants& rc, unsigned stage,
                                const uint8_t* a, const uint8_t* b, const uint8_t* out, uint32_t bytes) {
        for (uint32_t i = 0; i < bytes / 16;) {
            const uint32_t start = i++;
            if (!std::memcmp(a + start * 16, b + start * 16, 16)) continue;
            const bool moved = std::memcmp(b + start * 16, out + start * 16, 16) != 0;
            while (i < bytes / 16 && std::memcmp(a + i * 16, b + i * 16, 16) &&
                   (std::memcmp(b + i * 16, out + i * 16, 16) != 0) == moved) ++i;
            const uint8_t* different = moved ? out : a;
            uint32_t offset = start * 16;
            while (!std::memcmp(different + offset, b + offset, 4)) offset += 4;
            uint32_t x, y, v;
            std::memcpy(&x, a + offset, 4);
            std::memcpy(&y, b + offset, 4);
            std::memcpy(&v, out + offset, 4);
            std::fprintf(stderr, "r60reg draw=%u prev=%u rt=%08x z=%08x %s=%016llx regs=%u-%u %s lane=%u prev/cur/out=%08x/%08x/%08x\n",
                         draw, previous, rc.color, rc.depth, stage ? "ps" : "vs",
                         (unsigned long long)rc.shader[stage], start, i - 1, moved ? "moved" : "current",
                         (offset / 4) % 4, x, y, v);
        }
    }
    void blend_constants(abi::DrawConstants& dc, uint64_t key, const RegConstants& rc) {
        const FrameRec& cur = recs_[rec_cur_];
        const FrameRec& prev = recs_[rec_cur_ ^ 1];
        uint32_t j = replay_draw_;
        if (j >= cur.draws.size() || cur.draws[j].key != key) { // (a draw the real frame left out, or the other way)
            ++rb_mismatch_;
            uint32_t found = UINT32_MAX;
            for (uint32_t k = j; k < cur.draws.size() && k < j + 16; ++k) {
                if (cur.draws[k].key == key) {
                    found = k;
                    break;
                }
            }
            if (found == UINT32_MAX) return;
            j = found;
        }
        replay_draw_ = j + 1;
        if (!blend_frame_ || !cur.draws[j].blend || match_[j] < 0 || blend_ring_[blend_ring_k_] == nil) return;
        const bool proven = rc.position_regs && rc.position_regs->any();
        if (position_only_ && position_only_ != 3 && !proven) return;
        const RecDraw& a = prev.draws[static_cast<uint32_t>(match_[j])];
        const RecDraw& b = cur.draws[j];
        if (position_only_ == 3 && !rc.position_regs) {
            // A pass with no proven transform (lights, full-screen quads): blend only if every changed register
            // row is close, i.e. the same light a frame later; else the real frame's values (2026-12-11).
            for (uint32_t i = 0; i < b.slot_count; ++i) {
                const RecSlot& sa = prev.slots[a.first_slot + i];
                const RecSlot& sb = cur.slots[b.first_slot + i];
                if (sb.index < 64 || sa.index != sb.index || sa.size != sb.size) continue;
                if (!replay::rows_close(prev.data.data() + sa.offset, cur.data.data() + sb.offset, sb.size)) {
                    ++rb_far_;
                    return;
                }
            }
        }
        for (uint32_t i = 0; i < b.slot_count; ++i) {
            const RecSlot& sa = prev.slots[a.first_slot + i];
            const RecSlot& sb = cur.slots[b.first_slot + i];
            if (sa.index != sb.index || sa.size != sb.size) continue;
            if (position_only_ && sb.index != 64 && !(position_only_ == 3 && sb.index == 65)) continue; // live PS, CB, buffers
            const uint8_t* pa = prev.data.data() + sa.offset;
            const uint8_t* pb = cur.data.data() + sb.offset;
            if (std::memcmp(pa, pb, sb.size) == 0) continue;
            if (sb.index >= 64) { // register constants: a CPU copy, bound with setVertexBytes/setFragmentBytes
                std::vector<uint8_t>& out = replay_reg_scratch_[sb.index - 64];
                out.resize(sb.size);
                const unsigned stage = sb.index - 64;
                // (mode 3: depth-tested geometry keeps its PS bank current, as mode 2: blending it dimmed the
                // wet-road reflections on the in-between frames; only lighting/full-screen passes follow the camera)
                if (position_only_ == 3 && stage == 1 && rc.position_regs) continue;
                if (position_only_ == 3 && (stage == 1 || !proven)) {
                    if (rc.bytes[stage] != sb.size || std::memcmp(rc.data[stage], pb, sb.size) != 0) continue;
                    if (!replay::blend_rows_guarded(out.data(), pa, pb, sb.size)) continue;
                } else if (position_only_) {
                    if (rc.bytes[0] != sb.size || std::memcmp(rc.data[0], pb, sb.size) != 0) return;
                    const bool moved = position_only_ >= 2
                        ? replay::blend_export_rows(out.data(), pa, pb, sb.size, *rc.position_regs, *rc.live)
                        : replay::blend_position(out.data(), pa, pb, sb.size, *rc.position_regs);
                    if (!moved) return;
                    ++position_moved_;
                } else {
                    register_filter_.apply(out.data(), pa, pb, sb.size, stage == 1, rc.shader[stage]);
                }
                if (trace_replay_frame()) trace_registers(j, static_cast<uint32_t>(match_[j]), rc, stage,
                                                         pa, pb, out.data(), sb.size);
                (sb.index == 64 ? replay_vs_regs_ : replay_ps_regs_) = out.data();
                ++rb_blended_;
                continue;
            }
            const uint64_t bk = uint64_t{sa.offset} << 32 | sb.offset;
            uint32_t at;
            if (auto it = blended_.find(bk); it != blended_.end()) {
                at = it->second;
            } else {
                const size_t need = (size_t{sb.size} + 16 + 15) & ~size_t{15};
                if (blend_used_ + need > kBlendRingBytes) {
                    ++rb_overflow_;
                    return;
                }
                at = static_cast<uint32_t>(blend_used_) + sb.misalign; // (the same misalignment as the guest's copy)
                blend_used_ += need;
                replay::blend(static_cast<uint8_t*>(blend_ring_[blend_ring_k_].contents) + at, pa, pb, sb.size, 0.5f, sb.swapped);
                blended_.emplace(bk, at);
            }
            const uint64_t device = blend_ring_[blend_ring_k_].gpuAddress + at;
            abi::Buffer* d = dc_slot(dc, sb.index);
            d->address_lo = static_cast<uint32_t>(device);
            d->address_hi = static_cast<uint32_t>(device >> 32);
            ++rb_blended_;
        }
    }
    // ---- POSONLY=4 (selective replay, 2026-12-12): the replay keeps every constant as the real frame drew it,
    // except the shared TV camera (VS c0-c2) of draws that use it, set halfway between the previous frame's camera
    // and this frame's. NFS_REPLAY60_OBJ=1 also blends the object rows (c4 on: model transforms, car bone palettes)
    // of such a draw paired with the previous frame's draw of the same mesh, when the pair was under the TV camera
    // both frames and every changed row is close (the same object a frame later).
    std::array<uint8_t, 64> cam_prev_{}, cam_cur_{};
    int cam_state_ = 0; // 0 none or a cut (everything replays as drawn), 1 still camera (objects only), 2 moving
    uint64_t sel_frames_ = 0, sel_cut_ = 0, sel_cam_ = 0, sel_obj_ = 0, sel_obj_far_ = 0, sel_shared_ = 0, sel_shared_rows_ = 0;
    // Rows (offset + 16 bytes) of VS c4+ that most TV-camera draws share this frame: scene settings (shadow cascade /
    // light matrices, eye position, fog), not object transforms. They stay this frame's: a halfway shadow matrix
    // samples this frame's shadow map in the wrong place (tester 2026-12-12: sunlit/shaded walls flicker at 30 Hz).
    std::unordered_set<uint64_t> shared_rows_;
    // Task 21 (GPT, PC-measured 2026-12-12): NFS lights the scene in deferred passes that rebuild each pixel's
    // world position from depth with their OWN copies of the camera (the inverse of c0-c2's 3x3 part and the eye).
    // Left at tick N under a halfway camera, lamps flare and lit walls (the garage doors) flip every frame.
    // NFS_REPLAY60_RESOLVE=0 turns this off.
    struct ResolveCamera {
        float axis[3][3]; // columns of the inverse, by screen axis
        float eye[3];
    };
    static bool decode_camera(const uint8_t* bytes, ResolveCamera& out) {
        float m[3][4];
        std::memcpy(m, bytes, sizeof(m));
        double inv[3][3];
        for (int i = 0; i < 3; ++i) {
            const float* b = m[(i + 1) % 3];
            const float* c = m[(i + 2) % 3];
            for (int j = 0; j < 3; ++j) {
                const int u = (j + 1) % 3, v = (j + 2) % 3;
                inv[i][j] = double(b[u]) * c[v] - double(b[v]) * c[u];
            }
        }
        double det = 0;
        for (int j = 0; j < 3; ++j) det += m[0][j] * inv[0][j];
        if (!std::isfinite(det) || std::fabs(det) < 1e-6) return false;
        for (int j = 0; j < 3; ++j) {
            double pos = 0;
            for (int i = 0; i < 3; ++i) {
                const double k = inv[i][j] / det;
                if (!std::isfinite(k)) return false;
                out.axis[i][j] = float(k);
                pos -= k * m[i][3];
            }
            if (!std::isfinite(pos)) return false;
            out.eye[j] = float(pos);
        }
        return true;
    }
    static bool same_xyz(const uint8_t* data, const float* ref, float tolerance) {
        float xyz[3];
        std::memcpy(xyz, data, sizeof(xyz));
        for (int j = 0; j < 3; ++j)
            if (!(std::fabs(xyz[j] - ref[j]) <= tolerance)) return false;
        return true;
    }
    // The headlight cone uses a world-space inverse volume (VS) and a
    // camera-relative projector (PS). Move both by the same rigid transform.
    static bool throw29(const uint8_t* av, const uint8_t* ap, const uint8_t* bv, const uint8_t* bp,
                        std::vector<uint8_t>& vsOut, std::vector<uint8_t>& psOut) {
        if (!av || !ap || !bv || !bp || vsOut.size()!=128) return false;
        ResolveCamera a{},b{},g{};
        if (!decode_camera(av,a) || !decode_camera(bv,b) || !decode_camera(vsOut.data(),g)) return false;
        for(int i : {0,1,3}) {
            const int k=i==3?2:i;
            if(!same_xyz(ap+i*16,a.axis[k],.0002f) || !same_xyz(bp+i*16,b.axis[k],.0002f)) return false;
        }
        float p[11][4],q[11][4],v[8][4];
        std::memcpy(p,ap,sizeof p); std::memcpy(q,bp,sizeof q); std::memcpy(v,bv,sizeof v);
        using Vec=std::array<double,3>;
        auto dot=[](Vec x,Vec y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];};
        auto cross=[](Vec x,Vec y)->Vec{return {x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]};};
        Vec A{},B{},G{},step{},axis{};
        for(int k=0;k<3;++k){
            A[k]=double(a.eye[k])+p[4][k]; B[k]=double(b.eye[k])+q[4][k];
            step[k]=A[k]-B[k]; G[k]=B[k]+.5*step[k];
        }
        if(!(dot(step,step)<16)) return false;
        // Sum cross products of corresponding unit columns = 2 sin(angle) * axis.
        double trace=0;
        for(int i : {0,1,3}){
            Vec x{},y{};
            for(int k=0;k<3;++k){x[k]=p[7+k][i]; y[k]=q[7+k][i];}
            double xx=dot(x,x), yy=dot(y,y);
            if(!(xx>.01 && yy>.01 && std::abs(xx/yy-1)<.02)) return false;
            double inv=1/std::sqrt(xx*yy);
            trace+=dot(y,x)*inv;
            auto z=cross(y,x);
            for(int k=0;k<3;++k)axis[k]+=z[k]*inv;
        }
        if(!(trace>2.7 && trace<3.001))return false;
        double c=.5*std::sqrt(1+trace);
        for(double& h:axis)h/=4*c;
        auto turn=[&](Vec x){
            Vec y=cross(axis,x),z=cross(axis,y);
            for(int k=0;k<3;++k)x[k]+=y[k]+z[k]/(1+c);
            return x;
        };
        for(int i=4;i<8;++i){
            Vec x{};
            for(int k=0;k<3;++k)x[k]=v[i][k]-B[k]*v[i][3];
            x=turn(x);
            for(int k=0;k<3;++k)v[i][k]=float(x[k]+G[k]*v[i][3]);
        }
        for(int i=0;i<4;++i){
            Vec col{q[7][i],q[8][i],q[9][i]}, turned=turn(col);
            double t=q[10][i];
            for(int k=0;k<3;++k){
                t+=col[k]*q[4][k]-turned[k]*(G[k]-g.eye[k]);
                q[7+k][i]=float(turned[k]);
            }
            q[10][i]=float(t);
        }
        // Preserve packed c4.w (often a NaN), colour, falloff and clip terms.
        for(int k=0;k<3;++k)q[4][k]=float(G[k]-g.eye[k]);
        for(int i=0;i<3;++i)std::memcpy(q[i==2?3:i],g.axis[i],12);
        std::memcpy(vsOut.data()+64,v+4,64);
        psOut.resize(sizeof q);
        std::memcpy(psOut.data(),q,sizeof q);
        return true;
    }

    // Projector geometry is streamed. Its VB and IB change on alternate ticks.
    static const uint8_t* projector29(const auto& f, const auto& camera) {
        const uint8_t* result=nullptr;
        for(const auto& d:f.draws){
            if(!d.blend)continue;
            uint32_t n=0;
            const auto* vs=vs_bank(f,d,n);
            if(!vs || n!=128 || std::memcmp(vs,camera.data(),64))continue;
            for(uint32_t i=0;i<d.slot_count;++i){
                const auto& r=f.slots[d.first_slot+i];
                if(r.index!=65 || r.size!=176)continue;
                if(result)return nullptr;
                result=f.data.data()+r.offset;
            }
        }
        return result;
    }
    uint64_t sel_light_ = 0, sel_prop_ = 0;
    // The three lighting layouts (exact register layouts, never by shader hash: the mirror shares the main VS).
    // vs = this tick's VS bank, out = its copy with the halfway camera already in c0-c2. True when one matched.
    bool fix_lighting(const RegConstants& rc, std::vector<uint8_t>& out) {
        const uint8_t* vs = rc.data[0];
        const uint32_t vs_bytes = rc.bytes[0];
        ResolveCamera real{}, half{};
        if (vs_bytes < 8 * 16 || !decode_camera(vs, real) || !decode_camera(out.data(), half)) return false;
        const uint8_t* ps = (rc.data[1] && rc.bytes[1] >= 4 * 16 && rc.bytes[1] <= 4096) ? rc.data[1] : nullptr;
        if (!ps && vs_bytes == 10 * 16 && same_xyz(vs + 6 * 16, real.axis[0], 1e-4f) && same_xyz(vs + 7 * 16, real.axis[1], 1e-4f) &&
            same_xyz(vs + 9 * 16, real.axis[2], 1e-4f)) { // inside a point light: a fullscreen quad, no PS bank
            float rel[3];
            std::memcpy(rel, vs + 4 * 16, 12);
            for (int j = 0; j < 3; ++j) rel[j] += real.eye[j] - half.eye[j];
            std::memcpy(out.data() + 4 * 16, rel, 12);
            std::memcpy(out.data() + 6 * 16, half.axis[0], 12);
            std::memcpy(out.data() + 7 * 16, half.axis[1], 12);
            std::memcpy(out.data() + 9 * 16, half.axis[2], 12);
            return true;
        }
        if (!ps) return false;
        std::vector<uint8_t>& pout = replay_reg_scratch_[1];
        static const bool headThrow = option23("NFS_REPLAY60_HEAD_THROW")==1;
        if (headThrow && vs_bytes==128 && rc.bytes[1]==176 &&
            rc.shader[0]==0x83527bd3de4e471full && rc.shader[1]==0x57d3c9ca4a832634ull &&
            projector29(recs_[rec_cur_],cam_cur_) &&
            throw29(cam_prev_.data(),projector29(recs_[rec_cur_^1],cam_prev_),vs,ps,out,pout)) {
            replay_ps_regs_ = pout.data();
            return true;
        }
        if ((vs_bytes == 10 * 16 || vs_bytes == 11 * 16) && same_xyz(ps, real.axis[0], 1e-4f) &&
            same_xyz(ps + 16, real.axis[1], 1e-4f) && same_xyz(ps + 3 * 16, real.axis[2], 1e-4f)) { // local light volumes
            float world[3], rel[3];
            std::memcpy(world, vs + vs_bytes - 16, 12);
            for (int i = 0; i < 3; ++i) rel[i] = world[i] - real.eye[i];
            if (!same_xyz(vs + 4 * 16, rel, 0.01f)) return false;
            Sprites4::V lamp{};
            if(lights33_ && (rc.shader[0]==0xd1a3d10916eb2b4full || rc.shader[0]==0xfcef80eafd706bb8ull) &&
               vehicleLight33({world[0],world[1],world[2]},lamp)){
                std::memcpy(world,&lamp,12);
                std::memcpy(out.data()+vs_bytes-16,world,12);
                ++lightVolume33_;
            }else if (task22_on() && move_light22(vs, vs_bytes, world))
                std::memcpy(out.data() + vs_bytes - 16, world, 12);
            for (int i = 0; i < 3; ++i) rel[i] = world[i] - half.eye[i];
            std::memcpy(out.data() + 4 * 16, rel, 12);
            pout.assign(ps, ps + rc.bytes[1]);
            std::memcpy(pout.data(), half.axis[0], 12);
            std::memcpy(pout.data() + 16, half.axis[1], 12);
            std::memcpy(pout.data() + 3 * 16, half.axis[2], 12);
            replay_ps_regs_ = pout.data();
            return true;
        }
        if (vs_bytes == 8 * 16 && rc.bytes[1] >= 20 * 16 && same_xyz(vs + 4 * 16, real.axis[0], 1e-4f) &&
            same_xyz(vs + 5 * 16, real.axis[1], 1e-4f) && same_xyz(vs + 7 * 16, real.axis[2], 1e-4f) &&
            same_xyz(ps + 16 * 16, real.eye, 0.01f)) { // the main deferred resolve (shadow atlas stays tick N's, paired)
            std::memcpy(out.data() + 4 * 16, half.axis[0], 12);
            std::memcpy(out.data() + 5 * 16, half.axis[1], 12);
            std::memcpy(out.data() + 7 * 16, half.axis[2], 12);
            pout.assign(ps, ps + rc.bytes[1]);
            std::memcpy(pout.data() + 16 * 16, half.eye, 12);
            if(contact33_)contactPoint33(rc,pout.data());
            if (same_xyz(ps + 19 * 16, real.axis[2], 1e-4f)) std::memcpy(pout.data() + 19 * 16, half.axis[2], 12);
            replay_ps_regs_ = pout.data();
            return true;
        }
        return false;
    }
    // Static props can swap draw order while the camera moves and pair with a neighbour: a draw whose exact
    // transform (last 4 rows of an 8/9-row bank, w=1) a TV draw had last tick stays still (Task 21: signs merged).
    std::vector<std::array<uint8_t, 64>> previous_props_;
    static bool prop_transform(const uint8_t* data, uint32_t bytes, std::array<uint8_t, 64>& t) {
        if (bytes != 8 * 16 && bytes != 9 * 16) return false;
        float w;
        std::memcpy(&w, data + bytes - 4, 4);
        if (w != 1.f) return false;
        std::memcpy(t.data(), data + bytes - 64, 64);
        return true;
    }
    std::unordered_set<uint64_t> previous_objects_; // (bank size, rows c4+) of last tick's TV draws, any layout
    void find_previous_props(const FrameRec& prev) {
        previous_props_.clear();
        if (indexed23(prev) && index23_->hasCamera && index23_->camera == cam_prev_) {
            previous_objects_.swap(index23_->tails);
            return;
        }
        previous_objects_.clear();
        for (const RecDraw& d : prev.draws) {
            for (uint32_t i = 0; i < d.slot_count; ++i) {
                const RecSlot& sl = prev.slots[d.first_slot + i];
                if (sl.index != 64) continue;
                const uint8_t* p = prev.data.data() + sl.offset;
                std::array<uint8_t, 64> t;
                if (sl.size >= 64 && !std::memcmp(p, cam_prev_.data(), 64)) {
                    if (!fast23_ && prop_transform(p, sl.size, t)) previous_props_.push_back(t);
                    if (sl.size > 64 && (!fast23_ || !task22_on() || sl.size >= 384)) previous_objects_.insert(fnv(p + 64, sl.size - 64) ^ sl.size);
                }
                break;
            }
        }
        std::sort(previous_props_.begin(), previous_props_.end());
    }
    // Wheels (GPT, Task 21 follow-up, PC: 44 of 56 wheel corners split across their ~7 draws by up to 1.6 units,
    // tester video: rear wheels leave the car every in-between frame). Each wheel's draws (materials, passes) share
    // one center: find the player car's 4 centers per tick, match them across ticks by shape after removing the
    // car's translation (never by spin or by the packed w), and give every draw of a corner one halfway center,
    // keeping this tick's rotation/spin/w. Ambiguous: the whole wheel stays at this tick, never half of it.
    // NFS_REPLAY60_WHEELS=0 turns it off.
    using Center = std::array<float, 3>;
    // Task 22. Opt-in until tested on device with the same capture.
    static bool task22_on() {
        static const char* flag = std::getenv("NFS_REPLAY60_TASK22");
        return flag && flag[0] == '1';
    }
    bool vehicle_step_valid_ = false;
    Center vehicle_now_{}, vehicle_step_{};
    // Astra (council, 2026-12-14): in the in-between frame the near shadow band redraws the player's casters at
    // tick N while the visible car sits halfway back, so its shadow leads the car. Move only the known player
    // body/wheel caster rows by the matched car's half step; keep their own offset, w, spin and the light matrix.
    const bool fov_blend_ = [] { const char* v = std::getenv("NFS_REPLAY60_FOV"); return !v || std::atoi(v) != 0; }(); // (default on; =0: old cut rule)
    uint64_t cut_why_[4] = {};
    const bool car_label_ = replay60_ && position_only_ == 4 && option23("NFS_REPLAY60_CAR_LABEL") == 1;
    const bool glow_cam_ = replay60_ && position_only_ == 4 && option23("NFS_REPLAY60_GLOW_CAM") == 1;
    uint64_t sel_glow_ = 0;
    const bool player_shadow_ = replay60_ && position_only_ == 4 && option23("NFS_REPLAY60_PLAYER_SHADOW") == 1;
    std::vector<uint8_t> player_shadow_regs_;
    unsigned player_shadow_draws_ = 0;
    unsigned casterBody32_=0, casterWheel32_=0, casterMiss32_=0, casterFrames32_=0;
    unsigned casterMid32_=0, casterMidSeen32_=0;
    bool casterMap32(uint32_t addr) const {
        return addr==0xf4520000 || (midMap32_ && addr==0xf4720000);
    }
    bool player_shadow(uint64_t shader, const uint32_t* live, uint32_t bytes, bool middle=false) {
        if (!caster32_ && !vehicle_step_valid_) return false;
        uint32_t row;
        switch (shader) {
        case 0xc81187bb7c0296c5ull: row = 151; break;
        case 0x43a774748dcc31abull: case 0xb5e323f4bb754af2ull:
        case 0x5b3b6908fe72a1e9ull: case 0xbb4b394f79d7a722ull: row = 7; break;
        default: return false;
        }
        if (bytes < 16 * row + 12 || bytes > 4096) return false;
        if (middle) ++casterMidSeen32_;
        Center p;
        std::memcpy(p.data(), live + 4 * row, 12);
        bool moved=false;
        if (caster32_) {
            // The shadow camera has its own basis. Transfer only the displacement
            // of a unique current TV anchor, retaining the caster's own offset.
            const Vehicles27::Anchor* hit=nullptr;
            for (const auto& q:vehicles27_.anchors) {
                if (q.wheel!=(row==7) || !(dist2(p,q.from)<.0625f)) continue;
                if (hit) { ++casterMiss32_; return false; }
                hit=&q;
            }
            if (hit) {
                for (int k=0;k<3;++k) p[k]+=hit->to[k]-hit->from[k];
                moved=true;
                if (row==7) ++casterWheel32_; else ++casterBody32_;
                if (middle) ++casterMid32_;
            } else ++casterMiss32_;
        }
        if (!moved) {
            if (middle || !player_shadow_ || !vehicle_step_valid_) return false;
            if (row == 151 && !(dist2(p, vehicle_now_) < 1.f)) return false;
            for (int k = 0; k < 3; ++k) p[k] += 0.5f * vehicle_step_[k];
            if (row == 7 && std::none_of(wheel_out_.begin(), wheel_out_.end(), [&](const auto& e) {
                    return e.second.trusted && dist2(e.second.xyz, p) < .0625f; }))
                return false;
        }
        player_shadow_regs_.resize(4096);
        std::memcpy(player_shadow_regs_.data(), live, bytes);
        std::memcpy(player_shadow_regs_.data() + 16 * row, p.data(), 12);
        ++player_shadow_draws_;
        return true;
    }
    bool move_light22(const uint8_t* vs, uint32_t size, float* world) {
        if (!vehicle_step_valid_ || !objects_on()) return false;
        Center p{world[0],world[1],world[2]}, predicted = p, found{};
        if (!(dist2(p, vehicle_now_) < 16.f)) return false;
        for (int i = 0; i < 3; ++i) predicted[i] += vehicle_step_[i];
        const float len2 = dist2(predicted, p);
        if (!(len2 > .0025f)) return false;
        int hits = 0;
        const FrameRec& prev = recs_[rec_cur_ ^ 1];
        for (const auto& d : prev.draws) {
            uint32_t n = 0;
            const auto* a = vs_bank(prev, d, n);
            if (!a || n != size || std::memcmp(a, cam_prev_.data(), 64) || std::memcmp(a + 80, vs + 80, 16)) continue;
            Center loc;
            std::memcpy(loc.data(), a + n - 16, 12);
            if (dist2(loc, p) < 1e-6f) return false;
            if (!(dist2(loc, predicted) < std::min(.0625f, len2 * .25f))) continue;
            found = loc;
            ++hits;
        }
        if (hits != 1) return false;
        for (int i = 0; i < 3; ++i) world[i] = found[i] + .5f * (p[i] - found[i]);
        return true;
    }
    struct WheelSet {
        std::array<Center, 4> points{};
        size_t count = 0;
        Center mean{};
    };
    struct WheelOut { uint32_t slot; Center xyz; bool trusted; };
    std::unordered_map<uint32_t, WheelOut> wheel_out_;
    uint64_t sel_wheel_ = 0, sel_wheel_held_ = 0;
    static float dist2(const Center& a, const Center& b) {
        float s = 0;
        for (int k = 0; k < 3; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
        return s;
    }
    static const uint8_t* vs_bank(const FrameRec& f, const RecDraw& d, uint32_t& bytes) {
        for (uint32_t i = 0; i < d.slot_count; ++i) {
            const RecSlot& sl = f.slots[d.first_slot + i];
            if (sl.index != 64) continue;
            bytes = sl.size;
            return f.data.data() + sl.offset;
        }
        return nullptr;
    }
    // Task 27. The packed fourth word can separate materials within one tick,
    // but changes with motion and can be shared by two identical cars.
    struct Vehicles27 {
        using P = std::array<float,3>;
        struct Bank {
            uint32_t draw, rows, slot;
            uint64_t key;
            const uint8_t* data;
            P pos(uint32_t j) const {
                P p;
                std::memcpy(p.data(), data + 16*j, 12);
                return p;
            }
            uint32_t tag(uint32_t j) const {
                uint32_t w;
                std::memcpy(&w, data + 16*j + 12, 4);
                return w;
            }
        };
        struct Corner { P p; uint32_t tag; std::vector<Bank> parts; };
        struct Car {
            P p;
            uint32_t tag;
            std::vector<Bank> parts;
            std::vector<Corner> wheels;
        };
        struct Change { uint32_t slot; P from, to; };
        struct Anchor { P from,to; bool wheel; std::array<P,3> axes{}; };
        std::vector<Anchor> anchors;
        const bool trucks=Sprites4::enabled("NFS_REPLAY60_T10_TRUCKS");
        const bool caster=Sprites4::enabled("NFS_REPLAY60_T9_SHADOWS") ||
            Sprites4::enabled("NFS_REPLAY60_T10_SHADOWS") || Sprites4::enabled("NFS_REPLAY60_T10_SKIDS") ||
            Sprites4::enabled("NFS_REPLAY60_T10_LIGHTS");
        unsigned long33=0,six33=0,turn33=0,failed33=0,frames33=0;
        std::unordered_map<uint32_t,std::vector<Change>> output;

        static float dot(const P& a, const P& b) {
            return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
        }
        static P sub(const P& a, const P& b) {
            return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
        }
        static float sq(const P& p) { return dot(p,p); }
        static float dist(const P& a, const P& b) { return sq(sub(a,b)); }
        static bool rigid(const Bank& b, uint32_t j) {
            P x=b.pos(j-3), y=b.pos(j-2), z=b.pos(j-1);
            return std::abs(sq(x)-1)<.025f && std::abs(sq(y)-1)<.025f && std::abs(sq(z)-1)<.025f &&
                std::abs(dot(x,y))<.025f && std::abs(dot(x,z))<.025f && std::abs(dot(y,z))<.025f;
        }
        std::vector<Car> collect(const std::vector<Bank>& banks) const {
            std::vector<Corner> points;
            for (const Bank& b : banks) if (b.slot) {
                P p=b.pos(b.slot);
                if (!(sq(p)<1e10f)) continue;
                uint32_t w=b.tag(b.slot);
                auto it=std::find_if(points.begin(),points.end(),[&](const Corner& c){return c.p==p && c.tag==w;});
                if (it==points.end()) points.push_back({p,w,{b}});
                else it->parts.push_back(b);
            }
            if (points.empty()) return {};
            std::vector<Car> cars;
            // A rigid body transform occurs in several different banks. Reject
            // stale palette tails without support from wheels in this TV pass.
            for (auto b : banks) {
                if (b.slot) continue;
                for (uint32_t j=7;j<b.rows && j<180;++j) {
                    uint32_t w=b.tag(j);
                    if (!w) continue;
                    P p=b.pos(j);
                    if (std::none_of(points.begin(),points.end(),[&](const Corner& c){
                            return c.tag==w && dist(c.p,p)<(trucks ? 20.25f : 9.f);
                        }) || !rigid(b,j)) continue;
                    auto it=std::find_if(cars.begin(),cars.end(),[&](const Car& car){return car.tag==w && car.p==p;});
                    b.slot=j;
                    if (it==cars.end()) cars.push_back({p,w,{b},{}});
                    else it->parts.push_back(b);
                }
            }
            cars.erase(std::remove_if(cars.begin(),cars.end(),[](const Car& c){
                return std::none_of(c.parts.begin(),c.parts.end(),[&](const Bank& b){return b.key!=c.parts.front().key;});
            }),cars.end());
            // The skinned bank stores the same xyz in c180 with a zero w.
            for (auto b : banks) if (!b.slot && b.rows==256 && b.tag(180)==0) {
                for (auto& car : cars) if (b.tag(188)==car.tag && dist(b.pos(180),car.p)<4e-6f) {
                    b.slot=180;
                    car.parts.push_back(b);
                    break;
                }
            }
            // Some additional rim materials use c14. Require an exact known
            // wheel center, including w, before admitting another short bank.
            for (auto b : banks) if (!b.slot && (b.rows==16 || b.rows==17)) {
                for (auto& c : points) if (c.tag==b.tag(14) && c.p==b.pos(14) && rigid(b,14)) {
                    b.slot=14;
                    c.parts.push_back(b);
                    break;
                }
            }
            for (auto& c : points) {
                Best best;
                for (size_t i=0;i<cars.size();++i) {
                    if (cars[i].tag!=c.tag) continue;
                    const float d=dist(cars[i].p,c.p);
                    if (d>.36f && d<(trucks ? 20.25f : 9.f)) best.add(int(i),d);
                }
                if (best.clear()) cars[best.index].wheels.push_back(std::move(c));
            }
            cars.erase(std::remove_if(cars.begin(),cars.end(),[this](const Car& c){
                const auto n=c.wheels.size();
                if(n==4)return false;
                if(!trucks || (n!=6 && n!=8))return true;
                // Reject partial neighbours of the same tag. Each axle must
                // have a wheel across the vehicle at a similar local depth.
                const auto& part=c.parts.front();
                for(const auto& q:c.wheels){
                    auto v=sub(q.p,c.p);
                    float lateral=dot(v,part.pos(part.slot-3));
                    if(!(std::abs(lateral)>.45f && std::abs(lateral)<1.65f &&
                         std::abs(dot(v,part.pos(part.slot-2)))<1.6f))return true;
                    if(std::none_of(c.wheels.begin(),c.wheels.end(),[&](const Corner& other){
                        return std::abs(dot(sub(other.p,c.p),part.pos(part.slot-3))+lateral)<.32f &&
                            std::abs(dot(sub(other.p,q.p),part.pos(part.slot-1)))<.32f;
                    }))return true;
                }
                return false;
            }),cars.end());
            return cars;
        }
        const bool slow=Sprites4::enabled("NFS_REPLAY60_T9_WHEELS");
        unsigned samples=0, turn=0, reject=0;
        bool spin(const Corner& x,const Corner& y,float step){
            if(x.parts.size()!=y.parts.size() || y.parts.empty() || y.parts.size()>32)return false;
            using Pose=Props29::Pose;
            auto pose=[](const Bank& q){
                return Pose{q.pos(q.slot-3),q.pos(q.slot-2),q.pos(q.slot-1),q.pos(q.slot)};
            };
            std::array<Pose,32> out;
            unsigned used=0;
            bool rotated=false;
            for(unsigned i=0;i<y.parts.size();++i){
                const auto& b=y.parts[i];
                if(b.slot<7 || !rigid(b,b.slot))return false;
                int id=-1;
                for(unsigned j=0;j<x.parts.size();++j){
                    const auto& a=x.parts[j];
                    if(a.key!=b.key || a.slot!=b.slot || a.rows!=b.rows)continue;
                    if(id>=0 && pose(a)!=pose(x.parts[id]))return false;
                    if(!(used&(1u<<j)))id=int(j);
                }
                if(id<0)return false;
                used|=1u<<id;
                const auto& a=x.parts[id];
                if(!rigid(a,a.slot))return false;
                Pose l=pose(a),r=pose(b);
                float tr=Props29::trace(l,r);
                // Reject mirrored swaps, high spin, and large angular motion
                // with little travel. Leave stationary brake components on B.
                if(Props29::hand(l)*Props29::hand(r)<=0 || tr<2.415f ||
                   3.f-tr>(5.f*step+.12f)*(5.f*step+.12f))return false;
                out[i]=r;
                if(tr<2.9999f){
                    out[i]=Props29::rigidHalf(l,r);
                    rotated=true;
                }
            }
            if(!rotated)return false;
            for(unsigned i=0;i<y.parts.size();++i){
                const auto& b=y.parts[i];
                for(unsigned k=0;k<3;++k){
                    unsigned row=b.slot-3+k;
                    output[b.draw].push_back({row,b.pos(row),out[i][k]});
                }
            }
            return true;
        }
        void put(const Bank& b, P p) {
            output[b.draw].push_back({b.slot,b.pos(b.slot),p});
        }
        void apply(uint32_t i, const uint8_t* raw, std::vector<uint8_t>& out) const {
            auto it=output.find(i);
            if (it==output.end()) return;
            for (const auto& change : it->second) {
                size_t off=16*change.slot;
                if (off+16<=out.size() && !std::memcmp(raw+off,change.from.data(),12))
                    std::memcpy(out.data()+off,change.to.data(),12);
            }
        }
        static P mix(P a, P b, float t) {
            for (int k=0;k<3;++k) a[k]+=(b[k]-a[k])*t;
            return a;
        }
        struct Best {
            int index=-1;
            float best=1e9f, second=1e9f;
            void add(int i, float score) {
                if (score<best) { second=best; best=score; index=i; }
                else if (score<second) second=score;
            }
            bool clear() const { return index>=0 && second-best>.25f; }
        };
        struct Track { P at, velocity; uint32_t tag; uint64_t tick; };
        std::vector<Track> history;
        template<class Order>
        void build(const std::vector<Bank>& a, const std::vector<Bank>& b,
                   const Order& order, float t, uint64_t tick) {
            auto prev=collect(a), cur=collect(b);
            std::vector<Best> left(prev.size()),right(cur.size());
            std::vector<Track> next;
            for (size_t j=0;j<cur.size();++j) for (size_t i=0;i<prev.size();++i) {
                const Car& x=prev[i];
                const Car& y=cur[j];
                if (x.wheels.size()!=y.wheels.size() || !(dist(x.p,y.p)<16.f)) continue;
                bool mesh=false, ordinal=false;
                for (const auto& q : y.parts) {
                    for (const auto& p : x.parts) if (p.key==q.key && p.slot==q.slot && p.rows==q.rows) {
                        mesh=true;
                        if (q.draw<order.size() && int64_t(order[q.draw])==int64_t(p.draw)) ordinal=true;
                    }
                    if (ordinal) break;
                }
                float score=dist(x.p,y.p);
                bool bridge=false;
                for (const auto& track : history) {
                    if (track.tick+1!=tick || track.at!=x.p || track.tag!=x.tag) continue;
                    // History is valid only at the exact previous endpoint.
                    // Keep a fresh nearest match possible after collisions.
                    float error=sq(sub(sub(y.p,x.p),track.velocity));
                    // A mesh switch can replace every VB at once. Require the
                    // same tag, a prediction within 8 cm and all four offsets.
                    if (!mesh && x.tag==y.tag && error<.0064f) {
                        bridge=std::all_of(y.wheels.begin(),y.wheels.end(),[&](const Corner& q){
                            return std::any_of(x.wheels.begin(),x.wheels.end(),[&](const Corner& p){
                                return dist(sub(q.p,y.p),sub(p.p,x.p))<.01f;
                            });
                        });
                    }
                    float radius=1.f+.4f*std::sqrt(sq(track.velocity));
                    if (error<radius*radius) score=.15f*score+.85f*error-.35f;
                    break;
                }
                if (!mesh && !bridge) continue;
                if (ordinal) score-=.01f; // cannot by itself resolve a tie
                left[i].add(int(j),score);
                right[j].add(int(i),score);
            }
            for (size_t j=0;j<cur.size();++j) {
                const Car& y=cur[j];
                const Best& m=right[j];
                bool ok=m.clear() && left[m.index].clear() && left[m.index].index==int(j);
                const Car& x=ok ? prev[m.index] : y;
                // Match corners in the vehicle's coordinate frame. A wheel's spin
                // and the order of its material draws are independent of its center.
                auto local=[](const Car& car, const Corner& c) {
                    const auto& b=car.parts.front();
                    const P v=sub(c.p,car.p);
                    return P{dot(v,b.pos(b.slot-3)),dot(v,b.pos(b.slot-2)),dot(v,b.pos(b.slot-1))};
                };
                std::array<int,8> source{};
                const int corners=int(y.wheels.size());
                unsigned used=0;
                for (int k=0;k<corners && ok;++k) {
                    Best best;
                    for (int l=0;l<corners;++l)
                        best.add(l,dist(local(x,x.wheels[l]),local(y,y.wheels[k])));
                    ok=best.clear() && best.best<.2025f && !(used & (1u<<best.index));
                    if (ok) used|=1u<<(source[k]=best.index);
                }
                if (ok) next.push_back({y.p,sub(y.p,x.p),y.tag,tick});
                P middle=mix(x.p,y.p,t);
                if (caster && ok){
                    const auto& part=y.parts.front();
                    anchors.push_back({y.p,middle,false,{part.pos(part.slot-3),part.pos(part.slot-2),part.pos(part.slot-1)}});
                }
                for (const auto& q : y.parts) put(q,ok ? middle : q.pos(q.slot));
                bool large=corners>4;
                if(trucks)for(const auto& c:y.wheels)if(dist(y.p,c.p)>4.f)large=true;
                if(trucks && large){
                    if(!ok)++failed33;
                    else if(corners>4)++six33;
                    else ++long33;
                }
                for (int k=0;k<corners;++k) {
                    const auto& c=y.wheels[k];
                    const P p=ok ? mix(x.wheels[source[k]].p,c.p,t) : c.p;
                    if (caster && ok) anchors.push_back({c.p,p,true});
                    for (const auto& part : c.parts) put(part,p);
                    if ((slow || (trucks && large)) && ok) {
                        float step=std::sqrt(dist(x.p,y.p));
                        if(trucks && large && step>.01f && step<.65f){
                            if(spin(x.wheels[source[k]],c,step))++turn33;
                        }else if (slow && step>.01f && step<.20f) {
                            if(spin(x.wheels[source[k]],c,step)) ++turn;
                            else ++reject;
                        }
                    }
                }
            }
            if(trucks && ++frames33%300==0){
                std::fprintf(stderr,"nfs: t33 trucks/300 long=%u multiAxle=%u spinCorners=%u rejected=%u\n",
                    long33,six33,turn33,failed33);
                long33=six33=turn33=failed33=0;
            }
            if(slow && ++samples%300==0){
                std::fprintf(stderr,"nfs: t32 wheels/300 lowSpinCorners=%u rejected=%u\n",turn,reject);
                turn=reject=0;
            }
            history.swap(next);
        }
    };
    Vehicles27 vehicles27_;
    static bool vehicles_on27() {
        static const bool on=[] {
            const char* v=std::getenv("NFS_REPLAY60_VEHICLES");
            return v && v[0]=='1' && !v[1];
        }();
        return on;
    }

    WheelSet collect_wheels(const FrameRec& f, const std::array<uint8_t, 64>& camera, bool current) {
        ResolveCamera view{};
        if (!decode_camera(camera.data(), view)) return {};
        const Center eye{view.eye[0], view.eye[1], view.eye[2]};
        std::unordered_map<uint32_t, WheelSet> groups;
        for (const auto& [draw, slot] : f.wheels) {
            if (draw >= f.draws.size()) continue;
            uint32_t bytes = 0;
            const uint8_t* vs = vs_bank(f, f.draws[draw], bytes);
            if (!vs || bytes < (slot + 1) * 16 || std::memcmp(vs, camera.data(), 64)) continue;
            Center p;
            std::memcpy(p.data(), vs + slot * 16, 12);
            if (!(dist2(p, eye) < 100.f)) continue;
            if (current) wheel_out_.emplace(draw, WheelOut{slot, p, false});
            uint32_t bits; // (the player and nearby traffic differ in the packed w: partitions one tick only)
            std::memcpy(&bits, vs + slot * 16 + 12, 4);
            WheelSet& w = groups[bits];
            if (w.count > 4 || std::find(w.points.begin(), w.points.begin() + w.count, p) != w.points.begin() + w.count) continue;
            if (w.count == 4) {
                ++w.count;
                continue;
            }
            w.points[w.count++] = p;
            for (int k = 0; k < 3; ++k) w.mean[k] += p[k] * 0.25f;
        }
        WheelSet chosen{};
        unsigned eligible = 0;
        float nearest = 36.f, runner = 36.f;
        for (const auto& [bits, c] : groups) {
            if (c.count != 4) continue;
            Center focus;
            for (int k = 0; k < 3; ++k) focus[k] = eye[k] + 6.f * view.axis[2][k];
            const float d = dist2(c.mean, focus);
            if (!(d < 36.f)) continue;
            ++eligible;
            if (d < nearest) { runner = nearest; nearest = d; chosen = c; }
            else runner = std::min(runner, d);
        }
        // In a collision two cars can be near the camera. Confirm the
        // wheel group with two skinned body draws sharing its same-tick tag.
        if (eligible > 1) {
            if (!task22_on()) return {};
            const auto focused = chosen;
            chosen = {};
            for (const auto& [bits, c] : groups) {
                if (c.count != 4) continue;
                Center focus;
                for (int k = 0; k < 3; ++k) focus[k] = eye[k] + 6.f * view.axis[2][k];
                if (!(dist2(c.mean, focus) < 36.f)) continue;
                int seen = 0;
                for (const auto& d : f.draws) {
                    uint32_t n = 0;
                    const auto* vs = vs_bank(f, d, n);
                    if (!vs || n < 384 || n > 4096 || std::memcmp(vs, camera.data(), 64)) continue;
                    for (uint32_t off = 64; off + 16 <= n; off += 16) {
                        if (std::memcmp(vs + off + 12, &bits, 4)) continue;
                        Center p;
                        std::memcpy(p.data(), vs + off, 12);
                        if (dist2(c.mean, p) < 9.f) { ++seen; break; }
                    }
                    if (seen >= 2) break;
                }
                if (seen < 2) continue;
                if (eligible == 2 && nearest < 9.f && runner >= 25.f && c.points == focused.points) return c;
                if (chosen.count) return {};
                chosen = c;
            }
        }
        return chosen;
    }
    void pair_wheels(const WheelSet& a, const WheelSet& b) {
        if (a.count != 4 || b.count != 4 || !(dist2(a.mean, b.mean) < 16.f)) return;
        std::array<int, 4> order{0, 1, 2, 3}, best{};
        float lowest = 1e30f, second = lowest;
        do {
            float worst = 0;
            for (int j = 0; j < 4; ++j) {
                Center t;
                for (int k = 0; k < 3; ++k) t[k] = (a.points[order[j]][k] - a.mean[k]) + b.mean[k];
                worst = std::max(worst, dist2(t, b.points[j]));
            }
            if (worst < lowest) {
                second = lowest;
                lowest = worst;
                best = order;
            } else second = std::min(second, worst);
        } while (std::next_permutation(order.begin(), order.end()));
        if (lowest > 0.25f * 0.25f || second < 1.f) return;
        vehicle_now_ = b.mean;
        for (int i = 0; i < 3; ++i) vehicle_step_[i] = a.mean[i] - b.mean[i];
        vehicle_step_valid_ = true;
        for (auto& [draw, out] : wheel_out_) {
            for (int j = 0; j < 4; ++j) {
                if (out.xyz != b.points[j]) continue;
                for (int k = 0; k < 3; ++k) out.xyz[k] = a.points[best[j]][k] + (b.points[j][k] - a.points[best[j]][k]) * 0.5f;
                out.trusted = true;
                break;
            }
        }
    }
    static bool objects_on() {
        static const bool on = std::getenv("NFS_REPLAY60_OBJ") != nullptr;
        return on;
    }
    static bool wheels_on() {
        static const bool on = [] { const char* e = std::getenv("NFS_REPLAY60_WHEELS"); return !e || e[0] != '0'; }();
        return on;
    }
    static bool resolve_on() {
        static const bool on = [] { const char* e = std::getenv("NFS_REPLAY60_RESOLVE"); return !e || e[0] != '0'; }();
        return on;
    }
    static uint64_t row_key(uint32_t off, const uint8_t* row) {
        uint64_t h = 1469598103934665603ull ^ off;
        for (int i = 0; i < 16; ++i) h = (h ^ row[i]) * 1099511628211ull;
        return h;
    }
    static bool best_camera(const FrameRec& f, std::array<uint8_t, 64>& out) {
        uint32_t best = 0;
        for (const auto& [k, c] : f.cams) {
            if (c.first > best) {
                best = c.first;
                out = c.second;
            }
        }
        return best >= 20; // (a menu or loading frame has no real 3D camera)
    }
    void find_shared_rows(const FrameRec& cur) {
        shared_rows_.clear();
        std::unordered_map<uint64_t, uint32_t> count;
        uint32_t draws = 0;
        for (const RecDraw& d : cur.draws) {
            for (uint32_t i = 0; i < d.slot_count; ++i) {
                const RecSlot& sl = cur.slots[d.first_slot + i];
                if (sl.index != 64 || sl.size <= 64 || sl.size > 4096) continue;
                const uint8_t* p = cur.data.data() + sl.offset;
                if (std::memcmp(p, cam_cur_.data(), 64) != 0) break;
                ++draws;
                for (uint32_t off = 64; off + 16 <= sl.size; off += 16) ++count[row_key(off, p + off)];
                break;
            }
        }
        // A car's parts share its bone rows (~10-20 draws); scene settings are in nearly every draw.
        const uint32_t min = std::max<uint32_t>(50, draws / 4);
        for (const auto& [k, n] : count)
            if (n >= min) shared_rows_.insert(k);
        if (trace_replay_frame()) { // (what the shared rows hold)
            for (const RecDraw& d : cur.draws) {
                for (uint32_t i = 0; i < d.slot_count; ++i) {
                    const RecSlot& sl = cur.slots[d.first_slot + i];
                    if (sl.index != 64 || sl.size <= 64 || sl.size > 4096) continue;
                    const uint8_t* p = cur.data.data() + sl.offset;
                    if (std::memcmp(p, cam_cur_.data(), 64) != 0) break;
                    for (uint32_t off = 64; off + 16 <= sl.size; off += 16) {
                        if (!shared_rows_.count(row_key(off, p + off))) continue;
                        float v[4];
                        std::memcpy(v, p + off, 16);
                        std::fprintf(stderr, "r60sel shared row c%u = %g %g %g %g (%u draws)\n", off / 16, v[0], v[1], v[2], v[3],
                                     count[row_key(off, p + off)]);
                    }
                    return;
                }
            }
        }
        sel_shared_rows_ += shared_rows_.size();
    }
    // One decision per object across ALL its passes (tester 4K video 2026-12-13: the road black for a frame).
    // NFS draws an object in a depth pre-pass and again in a depth-EQUAL colour pass; deciding per draw put one
    // halfway and the other at this tick, the colour pass then drew nothing. The first draw to output a row
    // value fixes it: every later draw holding the same current row gets the same output row.
    struct RowHash {
        size_t operator()(const std::array<uint8_t, 16>& r) const { return fnv(r.data(), 16); }
    };
    std::unordered_map<std::array<uint8_t, 16>, std::array<uint8_t, 16>, RowHash> row_out_;
    uint64_t sel_row_shared_ = 0;
    // (2026-12-13 tester: "first draw decides" froze whole cars at tick B — a car's first pass is often one that
    // cannot pair. Now the frame's blended rows are worked out BEFORE the replay (build_row_cache) and any pass
    // that left such a row at this tick takes the blended value: blended wins.)
    void share_rows(const uint8_t* cur, uint32_t size, std::vector<uint8_t>& out) {
        if (row_out_.empty()) return;
        if (task22_on() && (size < 384 || (cam_state_ == 2 && previous_objects_.count(fnv(cur + 64, size - 64) ^ size)))) return;
        for (uint32_t off = 64; off + 16 <= size; off += 16) {
            if (task22_on()) {
                if (shared_rows_.count(row_key(off, cur + off))) continue;
                float r[4];
                std::memcpy(r, cur + off, 16);
                if (!std::isfinite(r[3]) || !(std::fabs(r[3]) > 4.f) ||
                    !(std::max(std::fabs(r[0]), std::fabs(r[2])) > 10.f)) continue;
            } else if (std::memcmp(out.data() + off, cur + off, 16) != 0) continue;
            std::array<uint8_t, 16> k;
            std::memcpy(k.data(), cur + off, 16);
            if (auto it = row_out_.find(k); it != row_out_.end()) {
                std::memcpy(out.data() + off, it->second.data(), 16);
                ++sel_row_shared_;
            }
        }
    }
    // One object decision (shared by select_constants and build_row_cache): which rows of pb blend toward pa.
    // Returns false when the object stays as this tick has it.
    bool object_rows(const uint8_t* pa, const uint8_t* pb, uint32_t size, uint8_t* out, bool count) {
        if (std::memcmp(pa, cam_prev_.data(), 64) != 0) return false; // (not under the TV camera last tick)
        if (std::memcmp(pa + 64, pb + 64, size - 64) == 0) return false; // (a still object)
        // Rigid props (8/9-row banks: trees, lamps, signs) never blend: they do not move, and when detail levels
        // swap at speed the draw order shifts and they pair with a NEIGHBOUR (tester: trees jump out of place).
        if (size <= 9 * 16) {
            if (count) ++sel_prop_;
            return false;
        }
        if (cam_state_ == 2 && previous_objects_.count(fnv(pb + 64, size - 64) ^ size)) {
            if (count) ++sel_prop_;
            return false;
        }
        uint32_t changed = 0, near = 0;
        // Large banks have no aggregate near-ratio test. Count changes
        // during the actual blend, preserving the original diagnostics.
        const bool once = fast23_ && size >= 384;
        if (!once) for (uint32_t off = 64; off < size; off += 16) {
            if (!std::memcmp(pa + off, pb + off, 16) || shared_rows_.count(row_key(off, pb + off))) continue;
            ++changed;
            near += replay::row_close(pa + off, pb + off);
        }
        if (!once && !changed) {
            if (count) ++sel_shared_;
            return false;
        }
        if (size < 24 * 16 && near * 4 < changed * 3) { // (skinned banks, 24+ rows, blend row by row)
            if (count) ++sel_obj_far_;
            return false;
        }
        bool moved = false;
        for (uint32_t off = 64; off < size; off += 16) {
            if (!std::memcmp(pa + off, pb + off, 16) || shared_rows_.count(row_key(off, pb + off))) continue;
            if (once) ++changed;
            if (!replay::row_close(pa + off, pb + off) || !replay::row_blendable(pa + off, pb + off, replay::row_cos_max())) continue;
            for (int w = 0; w < 4; ++w) {
                float x, y;
                std::memcpy(&x, pa + off + w * 4, 4);
                std::memcpy(&y, pb + off + w * 4, 4);
                const float v = x + (y - x) * 0.5f;
                std::memcpy(out + off + w * 4, &v, 4);
            }
            moved = true;
        }
        if (once && !changed && count) ++sel_shared_;
        if (moved && count) ++sel_obj_;
        return moved;
    }
    void build_row_cache(const FrameRec& prev, const FrameRec& cur) {
        row_out_.clear();
        if (!objects_on() || !cam_state_ || !blend_frame_) return;
        std::vector<uint8_t> tmp;
        for (uint32_t j = 0; j < cur.draws.size(); ++j) {
            if (match_[j] < 0 || wheel_out_.count(j)) continue;
            uint32_t sb = 0, sa = 0;
            const uint8_t* pb = vs_bank(cur, cur.draws[j], sb);
            const uint8_t* pa = vs_bank(prev, prev.draws[static_cast<uint32_t>(match_[j])], sa);
            if (!pb || !pa || sa != sb || sb <= 64 || sb > 4096 || std::memcmp(pb, cam_cur_.data(), 64)) continue;
            if (task22_on() && sb < 384) continue;
            tmp.assign(pb, pb + sb);
            if (!object_rows(pa, pb, sb, tmp.data(), false)) continue;
            for (uint32_t off = 64; off < sb; off += 16) {
                if (!std::memcmp(tmp.data() + off, pb + off, 16)) continue;
                std::array<uint8_t, 16> k, v;
                std::memcpy(k.data(), pb + off, 16);
                std::memcpy(v.data(), tmp.data() + off, 16);
                row_out_.try_emplace(k, v);
            }
        }
    }
    void pick_cameras(const FrameRec& prev, const FrameRec& cur) {
        cam_state_ = 0;
        wheel_out_.clear();
        vehicle_step_valid_ = false;
        row_out_.clear();
        ++sel_frames_;
        if (prev.frame + 1 != cur.frame || !best_camera(prev, cam_prev_) || !best_camera(cur, cam_cur_)) {
            ++sel_cut_;
            ++cut_why_[0];
            return;
        }
        const double sharedStart = stats23_ ? thread_cpu_seconds() : 0;
        find_shared_rows(cur);
        if (stats23_) report23_.shared += (thread_cpu_seconds() - sharedStart) * 1000;
        if (cam_prev_ == cam_cur_) { // (still camera: only moving objects blend)
            cam_state_ = 1;
            return;
        }
        for (int row = 0; row < 3; ++row) {
            if (!replay::row_blendable(cam_prev_.data() + row * 16, cam_cur_.data() + row * 16, replay::row_cos_max())) {
                ++sel_cut_; // (a camera cut or a jump: the replay shows this frame's camera)
                ++cut_why_[1];
                return;
            }
        }
        if (std::memcmp(cam_prev_.data() + 48, cam_cur_.data() + 48, 16) != 0) { // (depth terms: fov/near/far)
            // NFS widens the field of view with speed and nitro, so these terms drift a little every tick while
            // accelerating. Treating that as a cut showed a copy (= a 30 fps moment). Small drift: blend it too.
            bool small = fov_blend_;
            for (int w = 12; small && w < 16; ++w) {
                float x, y;
                std::memcpy(&x, cam_prev_.data() + w * 4, 4);
                std::memcpy(&y, cam_cur_.data() + w * 4, 4);
                if (!std::isfinite(x) || !std::isfinite(y) || std::abs(y - x) > 0.05f * std::max(1e-3f, std::abs(x) + std::abs(y)))
                    small = false;
            }
            if (!small) {
                ++sel_cut_;
                ++cut_why_[2];
                return;
            }
            ++cut_why_[3];
        }
        cam_state_ = 2;
        const double previousStart = stats23_ ? thread_cpu_seconds() : 0;
        if (resolve_on()) find_previous_props(prev);
        if (stats23_) report23_.previous += (thread_cpu_seconds() - previousStart) * 1000;
        const double wheelsStart = stats23_ ? thread_cpu_seconds() : 0;
        if (wheels_on()) pair_wheels(collect_wheels(prev, cam_prev_, false), collect_wheels(cur, cam_cur_, true));
        if (stats23_) report23_.wheels += (thread_cpu_seconds() - wheelsStart) * 1000;
    }
    // A material may carry the TV eye in other rows, with packed flags in w.
    // Run after object sharing, including for an unpaired pass.
    void material_eye22(const RegConstants& rc, std::vector<uint8_t>& out) {
        static const bool enabled = [] {
            const char* e = std::getenv("NFS_REPLAY60_GLASS");
            return !e || e[0] != '0';
        }();
        if (!enabled || cam_state_ != 2 || !resolve_on() || rc.bytes[0] < 384 ||
            !rc.data[1] || rc.bytes[1] < 64 || rc.bytes[1] > 4096) return;
        ResolveCamera real{}, half{};
        if (!decode_camera(rc.data[0], real) || !decode_camera(out.data(), half)) return;
        for (uint32_t off = 64; off + 16 <= rc.bytes[0]; off += 16)
            if (same_xyz(rc.data[0] + off, real.eye, .01f))
                std::memcpy(out.data() + off, half.eye, 12);
        auto& pixels = replay_reg_scratch_[1];
        bool copied = false;
        for (uint32_t off = 0; off + 16 <= rc.bytes[1]; off += 16) {
            if (!same_xyz(rc.data[1] + off, real.eye, .01f)) continue;
            if (!copied) {
                pixels.assign(rc.data[1], rc.data[1] + rc.bytes[1]);
                replay_ps_regs_ = pixels.data();
                copied = true;
            }
            std::memcpy(pixels.data() + off, half.eye, 12);
        }
    }
    const bool wires33_=Sprites4::enabled("NFS_REPLAY60_T10_CABLES");
    const bool sun33_=Sprites4::enabled("NFS_REPLAY60_T10_FLARE");
    const bool jump33_=Sprites4::enabled("NFS_REPLAY60_T10_JUMP");
    unsigned views33_=0,wire33_[3]{},sunDisk33_=0,sky33_=0,hud33_=0,newHud33_=0;
    unsigned rays33_=0;
    struct FlareStats34 {
        unsigned seen[5]{}, half[5]{}, variant=0, attempts=0, active=0;
    } stats34_;
    unsigned bypass34_=0, kept34_=0, ticks34_=0;
    static bool zeroSun34(const uint32_t* v) {
        return !(v[8] | v[9] | v[10]); // c2.rgb, positive zeroes only
    }
    static int onScreen34(const uint32_t* v) {
        float m[16], dir[3];
        std::memcpy(m,v,sizeof m);
        std::memcpy(dir,v+36,sizeof dir);
        auto axis=[&](int i){return m[i]*dir[0]+m[i+4]*dir[1]+m[i+8]*dir[2];};
        const float w=axis(3), x=std::abs(axis(0)), y=std::abs(axis(1));
        if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(w))) return -1;
        if (w>0 && x<w && y<w) return 1;
        return (w<=0 || x>1.25f*w || y>1.25f*w) ? 0 : -1;
    }
    void logFlare34() {
        if (flare34_ && ++stats34_.attempts==300) {
            auto& f=stats34_;
            std::fprintf(stderr,"nfs: t34 flare/300 half/seen sky=%u/%u disk=%u/%u fan=%u/%u dirt=%u/%u variants=%u nonzero=%u\n",
                f.half[Dome34],f.seen[Dome34],f.half[Disc34],f.seen[Disc34],
                f.half[Fan34],f.seen[Fan34],f.half[Dirt34],f.seen[Dirt34],f.variant,f.active);
            f={};
        }
        if (noStall34_ && ++ticks34_==300) {
            std::fprintf(stderr,"nfs: t34 nostall/300 visibilityBypass=%u kept=%u\n",bypass34_,kept34_);
            bypass34_=kept34_=ticks34_=0;
        }
    }
    bool rays33(const RegConstants& rc){
        // T11 dispatch has already qualified the guest program and TV pass.
        if (rc.bytes[0]<48 || rc.bytes[0]>4096) return false;
        // c1 is the unit solar vector in view space, without projection
        // scale. The associated screen dirt and fullscreen fan stay fixed.
        using V=Sprites4::V;
        V ray;
        std::memcpy(&ray,rc.data[0]+16,12);
        if(!(std::abs(ray.len2()-1.f)<.002f))return false;
        Sprites4::Camera a,b;
        if(!a.load(cam_prev_.data()) || !b.load(cam_cur_.data()))return false;
        V world=b.inv[0]*(ray.x*std::sqrt(b.row[0].len2()))+
                b.inv[1]*(ray.y*std::sqrt(b.row[1].len2()))+
                b.inv[2]*(ray.z*std::sqrt(b.row[2].len2()));
        auto project=[&](int k){return world.dot(a.row[k])/std::sqrt(a.row[k].len2());};
        V mid=ray+V{project(0),project(1),project(2)};
        if(!(mid.len2()>3.8f && mid.len2()<4.02f))return false;
        mid=mid*(1.f/std::sqrt(mid.len2()));
        auto& out=replay_reg_scratch_[0];
        out.assign(rc.data[0],rc.data[0]+rc.bytes[0]);
        std::memcpy(out.data()+16,&mid,12);
        replay_vs_regs_=out.data();return true;
    }
    bool offsetView33(const RegConstants& rc){
        unsigned bank=3,off=0,eye=0;
        const auto vs=rc.shader[0], ps=rc.shader[1];
        const bool solar=flare34_ && (rc.solar34==Dome34 || rc.solar34==Disc34);
        if(!solar && rc.depth!=0xf58e0000)return false;
        if(!solar && wires33_){
            if(vs==0x2926821f598343b8ull && ps==0xc813cdaedcbe4f3dull){bank=0;off=2;eye=6;}
            if(vs==0x2d45a6b23155e4f4ull && ps==0x38195767804d9a48ull){bank=1;off=1;eye=5;}
            if(vs==0x84816f0724a084baull && ps==0x58c358115fe70956ull){bank=2;off=2;eye=14;}
        }
        const bool disk=solar ? (rc.solar34==Disc34 && rc.bytes[0]>=112) :
            sun33_ && vs==0x6cb74c7611a12b54ull && ps==0xe93db4c02238efeaull && rc.bytes[0]==112;
        const bool sky=solar ? (rc.solar34==Dome34 && rc.bytes[0]>=240) :
            sun33_ && vs==0x47e1b162d848483full && ps==0x56d13f4e46f77152ull && rc.bytes[0]==240;
        if(bank==3 && !sky && !disk)return false;
        if(disk)off=3;
        const auto* src=rc.data[0];
        float g[16],a[16],b[16],m[16];
        std::memcpy(a,cam_prev_.data(),64);std::memcpy(b,cam_cur_.data(),64);
        for(int i=0;i<16;++i)g[i]=a[i]+.5f*(b[i]-a[i]);
        ResolveCamera real{},half{};
        if(!decode_camera(cam_cur_.data(),real) || !decode_camera(reinterpret_cast<const uint8_t*>(g),half))return false;
        if(bank<3){
            if(rc.bytes[0]<(eye+1)*16 || std::memcmp(src+off*16,b,64) ||
               !same_xyz(src+eye*16,real.eye,.01f))return false;
            std::memcpy(m,g,64);
        }else{
            // Sky dome and solar disc store the full transposed projection.
            std::memcpy(m,src+off*16,64);
            for(int i=0;i<4;++i){
                if(m[i*4]!=b[i] || m[i*4+1]!=b[i+4] || m[i*4+3]!=b[i+8] ||
                   !(std::abs(m[i*4+2]-(b[i+8]*b[12]+(i==3?b[13]:0.f)))<.003f))return false;
                m[i*4]=g[i];m[i*4+1]=g[i+4];m[i*4+3]=g[i+8];
                m[i*4+2]=g[i+8]*g[12]+(i==3?g[13]:0.f);
            }
        }
        auto& out=replay_reg_scratch_[0];
        out.assign(src,src+rc.bytes[0]);
        std::memcpy(out.data()+off*16,m,64);
        if(bank<3){
            std::memcpy(out.data()+eye*16,half.eye,12);++wire33_[bank];
        }else if(sky){
            for(int i:{0,2}){
                float v;std::memcpy(&v,src+112+4*i,4);
                if(std::abs(v-real.eye[i])<.01f)std::memcpy(out.data()+112+4*i,&half.eye[i],4);
            }
            if (sun33_) ++sky33_;
        }else if (sun33_) ++sunDisk33_;
        replay_vs_regs_=out.data();return true;
    }
    const bool strips33_=Sprites4::enabled("NFS_REPLAY60_T10_SKIDS");
    struct Strip33 { unsigned draw,base; std::vector<uint8_t> bytes; };
    std::vector<Strip33> strips33data_;
    uint64_t stripTick33_=~uint64_t{0};
    unsigned stripFrames33_=0,stripDepth33_=0,stripPairs33_=0,stripTips33_=0;
    static bool depthStrip33(uint64_t vs,uint64_t ps){
        return vs==0x9c4d8d2d4ecbf31full && ps==0xfdc18be554b6db3full;
    }
    static bool colorStrip33(uint64_t vs,uint64_t ps){
        return vs==0xb63542613109dac1ull && ps==0x13a60e7461b881dcull;
    }
    const bool ribbons32_=Sprites4::enabled("NFS_REPLAY60_T9_SKIDS");
    unsigned ribbonFrames32_=0,ribbonSeen32_=0,ribbonFixed32_=0;
    bool skid32(const RegConstants& rc) {
        const bool depth=strips33_ && depthStrip33(rc.shader[0],rc.shader[1]);
        if ((!depth && !colorStrip33(rc.shader[0],rc.shader[1])) ||
            rc.depth!=0xf58e0000 || rc.bytes[0]!=7*16) return false;
        if(!depth)++ribbonSeen32_;
        // The streamed strip uses c0.xyz eye and c1..4 transposed VP.
        // Validate against this TV view, including the expanded depth column.
        float a[16], b[16], m[16], g[16];
        std::memcpy(a,cam_prev_.data(),64);
        std::memcpy(b,cam_cur_.data(),64);
        std::memcpy(m,rc.data[0]+16,64);
        for(int k=0;k<16;++k) g[k]=a[k]+(b[k]-a[k])*.5f;
        for(int i=0;i<4;++i) {
            const float z=b[8+i]*b[12]+(i==3?b[13]:0.f);
            if(m[4*i]!=b[i] || m[4*i+1]!=b[4+i] || m[4*i+3]!=b[8+i] ||
               !(std::abs(m[4*i+2]-z)<.002f))return false;
            m[4*i]=g[i]; m[4*i+1]=g[4+i]; m[4*i+3]=g[8+i];
            m[4*i+2]=g[8+i]*g[12]+(i==3?g[13]:0.f);
        }
        ResolveCamera real{},mid{};
        if(!decode_camera(cam_cur_.data(),real) || !same_xyz(rc.data[0],real.eye,.01f) ||
           !decode_camera(reinterpret_cast<const uint8_t*>(g),mid))return false;
        auto& out=replay_reg_scratch_[0];
        out.assign(rc.data[0],rc.data[0]+rc.bytes[0]);
        std::memcpy(out.data(),mid.eye,12);
        std::memcpy(out.data()+16,m,64);
        replay_vs_regs_=out.data();
        if(depth)++stripDepth33_;else ++ribbonFixed32_;
        return true;
    }
    void select_constants(uint64_t key, const RegConstants& rc) {
        const FrameRec& cur = recs_[rec_cur_];
        const FrameRec& prev = recs_[rec_cur_ ^ 1];
        uint32_t j = replay_draw_;
        bool found = j < cur.draws.size() && cur.draws[j].key == key;
        for (uint32_t k = j; !found && k < cur.draws.size() && k < j + 16; ++k) {
            if (cur.draws[k].key == key) {
                j = k;
                found = true;
            }
        }
        if (found) replay_draw_ = j + 1;
        else ++rb_mismatch_;
        // The fullscreen fan and dirt quads have THREE rows. Dispatch
        // before the generic four-row camera guard, after advancing the cursor.
        if (flare34_ && rc.solar34!=Other34) {
            const auto kind=rc.solar34;
            ++stats34_.seen[kind];
            if (!rc.data[0] || rc.bytes[0]>4096) return;
            const bool ray=kind==Fan34 || kind==Dirt34;
            if (ray && rc.bytes[0]>=48) {
                uint32_t gain[3]; std::memcpy(gain,rc.data[0]+32,12);
                stats34_.active+=bool(gain[0]|gain[1]|gain[2]);
            }
            if (cam_state_==2 && (ray ? rays33(rc) : offsetView33(rc))) {
                ++stats34_.half[kind];
                if (ray && sun33_) ++rays33_;
                return;
            }
            // A failed shape candidate must not suppress normal selection.
        }
        if (!cam_state_ || !rc.data[0] || rc.bytes[0] < 64 || rc.bytes[0] > 4096) return;
        if ((!flare34_ || rc.solar34==Other34) && (wires33_ || sun33_) &&
            cam_state_==2 && offsetView33(rc))return;
        if ((ribbons32_ || strips33_) && (cam_state_==2 || strips33_) && skid32(rc)) return;
        if (glow_cam_ && cam_state_ == 2) { // Neon (2026-12-14): light glow/flare + visibility probe keep the TV camera 1-2 rows lower
            const uint32_t at = rc.shader[0] == 0xadc16858b6e7e352ull ? 32u : rc.shader[0] == 0x84d3e5289b35d073ull ? 16u : 0u;
            if (at && rc.bytes[0] >= at + 64 && std::memcmp(rc.data[0] + at, cam_cur_.data(), 64) == 0) {
                std::vector<uint8_t>& o = replay_reg_scratch_[0];
                o.assign(rc.data[0], rc.data[0] + rc.bytes[0]);
                for (int w = 0; w < 16; ++w) {
                    float x, y;
                    std::memcpy(&x, cam_prev_.data() + w * 4, 4);
                    std::memcpy(&y, cam_cur_.data() + w * 4, 4);
                    const float v = x + (y - x) * 0.5f;
                    std::memcpy(o.data() + at + w * 4, &v, 4);
                }
                replay_vs_regs_ = o.data();
                ++sel_glow_;
                return;
            }
        }
        if (std::memcmp(rc.data[0], cam_cur_.data(), 64) != 0) return; // (not drawn with the TV camera)
        std::vector<uint8_t>& out = replay_reg_scratch_[0];
        out.assign(rc.data[0], rc.data[0] + rc.bytes[0]);
        const char* outcome = "camera";
        struct Trace { // NFS_REPLAY60_TRACE_FRAME: one line per TV-camera draw (car parts must all blend or all hold)
            const Renderer* r; uint32_t j; uint64_t vs; const char*& what;
            ~Trace() { if (r->trace_replay_frame()) std::fprintf(stderr, "r60sel draw=%u vs=%016llx %s\n", j, (unsigned long long)vs, what); }
        } trace{this, j, rc.shader[0], outcome};
        for (int w = 0; cam_state_ == 2 && w < 16; ++w) { // (plain halfway: replay::blend's grid rule would hold whole-number terms)
            float x, y;
            std::memcpy(&x, cam_prev_.data() + w * 4, 4);
            std::memcpy(&y, cam_cur_.data() + w * 4, 4);
            const float v = x + (y - x) * 0.5f;
            std::memcpy(out.data() + w * 4, &v, 4);
        }
        replay_vs_regs_ = out.data();
        if (cam_state_ == 2) ++sel_cam_;
        if (propsOn29_ && found && props29_.apply(j,out)) {
            if(props29_.falling && out.size()==144 && cam_state_==2){
                ResolveCamera real{},half{};
                if(decode_camera(rc.data[0],real) && same_xyz(rc.data[0]+64,real.eye,.01f) &&
                   decode_camera(out.data(),half))std::memcpy(out.data()+64,half.eye,12);
            }
            outcome = "camera + moving prop";
            return;
        }
        // Traffic's short translucent pass is below the Vehicles27 bank
        // cutoff. Require its actual c7 to equal a uniquely selected body.
        if(contact33_ && rc.shader[0]==0x567b712503205689ull && rc.shader[1]==0xc831e0eb3726e312ull && rc.bytes[0]==160){
            Center p;
            std::memcpy(p.data(),rc.data[0]+112,12);
            const Vehicles27::Anchor* one=nullptr;
            for(const auto& q:vehicles27_.anchors)if(!q.wheel && p==q.from){
                if(one){one=nullptr;break;}
                one=&q;
            }
            if(one){
                std::memcpy(out.data()+112,one->to.data(),12);
                ++extra33_;
                return;
            }
        }
        struct Share { // (every return below: this draw's object rows agree with the object's other passes)
            Renderer* r; const RegConstants& rc; std::vector<uint8_t>& out; uint32_t index; bool on = true;
            ~Share() {
                if (!on || !objects_on()) return;
                r->share_rows(rc.data[0], rc.bytes[0], out);
                if (!r->vehicles27_.output.empty()) r->vehicles27_.apply(index,rc.data[0],out);
                if (task22_on()) r->material_eye22(rc, out);
            }
        } share{this, rc, out, found ? j : ~0u};
        // The HUD text is already rendered at B. Keep its near car-attached
        // frame and leader at B too, including variants of the label material.
        if(jump33_ && !rc.depth && cam_state_==2 &&
           ((rc.bytes[0]==160 && (rc.shader[0]==0xead686d342ec04baull || rc.shader[0]==0x272b958fbc72ad80ull)) ||
            (rc.bytes[0]==400 && (rc.shader[0]==0xff0313ae979acac8ull || rc.shader[0]==0xc408c93299dc7dd7ull)))){
            float m[10][4];std::memcpy(m,rc.data[0],sizeof m);
            Center p{m[7][0],m[7][1],m[7][2]};
            float z=m[2][3];
            for(int k=0;k<3;++k)z+=m[2][k]*p[k];
            if(m[7][3]==1.f && z>.25f && z<17.f && vehicle_step_valid_ && dist2(p,vehicle_now_)<25.f){
                share.on=false;
                std::memcpy(out.data(),rc.data[0],out.size());
                ++hud33_;
                const float scale2=m[6][0]*m[6][0]+m[6][1]*m[6][1]+m[6][2]*m[6][2];
                if(rc.bytes[0]!=160 || z>=10.f ||
                   (rc.shader[0]==0xead686d342ec04baull && (!car_label_ ||
                    rc.shader[1]!=0x543ae8869197cadbull || std::abs(scale2-.0001f)>=.000005f)))++newHud33_;
                outcome="attached HUD";
                return;
            }
        }
        // Astra (2026-12-14): the floating car name + underline use another billboard pair, drawn without depth;
        // the same pair also draws distant signs, which keep the half camera (scale check below).
        const bool name_tag = car_label_ && rc.depth == 0 && rc.shader[0] == 0xead686d342ec04baull &&
                              rc.shader[1] == 0x543ae8869197cadbull;
        if (task22_on() && objects_on() && cam_state_ == 2 &&
            (rc.shader[0] == 0x272b958fbc72ad80ull || name_tag) && rc.bytes[0] == 160) {
            float basis[10][4];
            std::memcpy(basis, rc.data[0], sizeof(basis));
            float z = basis[2][3];
            for (int i = 0; i < 3; ++i) z += basis[2][i] * basis[7][i];
            float scale2 = 0;
            if (name_tag) for (int i = 0; i < 3; ++i) scale2 += basis[6][i] * basis[6][i];
            if (z > 0 && z < 10 && basis[7][3] == 1.f && (!name_tag || std::abs(scale2 - 0.0001f) < 0.000005f)) {
                share.on = false;
                std::memcpy(out.data(), rc.data[0], out.size());
                outcome = "near HUD label";
                return;
            }
        }
        if (cam_state_ == 2 && resolve_on() && fix_lighting(rc, out)) {
            share.on = false;
            ++sel_light_;
            outcome = "camera + lighting";
            return; // (no generic object blend over it)
        }
        if (cam_state_ == 2 && found) {
            if (auto it = wheel_out_.find(j); it != wheel_out_.end()) {
                if (rc.bytes[0] >= (it->second.slot + 1) * 16) {
                    if (task22_on()) share.on = false;
                    if (it->second.trusted) {
                        std::memcpy(out.data() + it->second.slot * 16, it->second.xyz.data(), 12);
                        ++sel_wheel_;
                        outcome = "camera + wheel";
                    } else {
                        ++sel_wheel_held_;
                        outcome = "camera, wheel held";
                    }
                    if (!vehicles27_.output.empty()) vehicles27_.apply(j,rc.data[0],out);
                    return; // (one center for every draw of the corner, this tick's spin)
                }
            }
        }
        const bool objects = objects_on();
        if (task22_on() && rc.bytes[0] < 384) return;
        if (!objects || !found || !blend_frame_ || match_[j] < 0 || rc.bytes[0] <= 64) return;
        const RecDraw& a = prev.draws[static_cast<uint32_t>(match_[j])];
        const RecDraw& b = cur.draws[j];
        const uint8_t *pa = nullptr, *pb = nullptr;
        uint32_t size = 0;
        for (uint32_t i = 0; i < b.slot_count && i < a.slot_count; ++i) {
            const RecSlot& sa = prev.slots[a.first_slot + i];
            const RecSlot& sb = cur.slots[b.first_slot + i];
            if (sb.index != 64 || sa.index != 64 || sa.size != sb.size) continue;
            pa = prev.data.data() + sa.offset;
            pb = cur.data.data() + sb.offset;
            size = sb.size;
        }
        if (!pa || size != rc.bytes[0] || std::memcmp(pb, rc.data[0], size) != 0) return;
        if (object_rows(pa, pb, size, out.data(), true)) outcome = "camera + object";
    }
    void replay_constants(abi::DrawConstants& dc, uint64_t key, bool blend, const RegConstants& rc) {
        if (replaying_ && position_only_ == 4) {
            const double applyStart = stats23_ ? thread_cpu_seconds() : 0;
            select_constants(key, rc);
            if (stats23_) report23_.apply += (thread_cpu_seconds() - applyStart) * 1000;
            return;
        }
        if (replaying_) {
            if (position_only_ && blend) ++position_draws_;
            blend_constants(dc, key, rc);
        } else if (budget23_ < 2) {
            const double t = stats23_ ? thread_cpu_seconds() : 0;
            record_constants(dc, key, blend, rc);
            if (stats23_) report23_.record += (thread_cpu_seconds() - t) * 1000;
        }
    }
    // How far apart two draws' constants are: the floats' total change relative to their size (over the first
    // 1 KB of each slot), plus 1 per changed word that is not a float. The same object a frame later: small.
    static constexpr float kPairDistanceMax = 0.35f;
    uint64_t rb_far_ = 0;
    static float constants_distance(const FrameRec& pf, const RecDraw& a, const FrameRec& cf, const RecDraw& b) {
        double change = 0, size = 1e-6;
        uint32_t odd = 0;
        for (uint32_t k = 0; k < b.slot_count; ++k) {
            const RecSlot& sa = pf.slots[a.first_slot + k];
            const RecSlot& sb = cf.slots[b.first_slot + k];
            if (sa.index != sb.index || sa.size != sb.size) return 1e30f;
            const uint8_t* pa = pf.data.data() + sa.offset;
            const uint8_t* pb = cf.data.data() + sb.offset;
            const uint32_t n = std::min<uint32_t>(sb.size, 1024);
            for (uint32_t w = 0; w + 4 <= n; w += 4) {
                uint32_t x, y;
                std::memcpy(&x, pa + w, 4);
                std::memcpy(&y, pb + w, 4);
                if (sb.swapped) {
                    x = __builtin_bswap32(x);
                    y = __builtin_bswap32(y);
                }
                if (x == y) {
                    if (replay::ordinary(y)) size += std::fabs(std::bit_cast<float>(y));
                    continue;
                }
                if (!replay::ordinary(x) || !replay::ordinary(y)) {
                    ++odd;
                    continue;
                }
                const float fx = std::bit_cast<float>(x), fy = std::bit_cast<float>(y);
                change += std::fabs(fy - fx);
                size += std::fabs(fy);
            }
        }
        return static_cast<float>(change / size) + static_cast<float>(odd);
    }
    // At the replay's start: the ring it blends into, and this frame's 3D draws paired with the previous frame's.
    // Capture after guest translation. Never put a Target*, Shader*, register
    // pointer, CP encoder or an unrelocated guest address in the sealed tape.
    struct Use24 {
        abi::Buffer b;
        unsigned slot;
    };
    struct Texture24 {
        id<MTLTexture> texture;
        id<MTLSamplerState> sampler;
        unsigned binding;
    };
    Sprites4 sprites4_;
    struct Draw24 {
        id<MTLRenderPipelineState> pipe;
        id<MTLDepthStencilState> depth;
        id<MTLBuffer> indices;
        NSUInteger offset;
        MTLPrimitiveType topology;
        EncoderState state;
        uint32_t instances, count, record;
        bool discard, shadowCaster = false, strip33=false;
        Solar34 solar34=Other34;
        unsigned spriteOffset4=~0u, spriteSize4=0;
        unsigned effect30 = 0;
        uint32_t depthAddr = 0;
        unsigned first, last, tex, endTex, off[2]{}, len[2]{};
        uint64_t shader[2]{};
        uint8_t tail[sizeof(abi::DrawConstants) - offsetof(abi::DrawConstants, base_vertex)];
    };
    struct Span24 {
        uint64_t lo, hi, at;
        unsigned region;
    };
    enum class Op24 { Pass, Draw, Rect, All, Depth, Stencil, StencilView, Mips, Scan };
    struct Copy24 {
        id<MTLTexture> from, to;
        NSUInteger w, h, sy, dy, slice, level, pitch;
    };
    struct Storage24 {
        std::vector<std::pair<Op24, unsigned>> ops;
        std::vector<MTLRenderPassDescriptor*> passes;
        std::vector<Copy24> copies;
        std::vector<Draw24> draws;
        std::vector<Use24> uses;
        std::vector<Texture24> textures;
        std::vector<uint8_t> regs;
        std::vector<std::shared_ptr<int>> leases;
        size_t reservedBytes() const {
            const auto bytes = [](const auto& v) { return v.capacity() * sizeof(v[0]); };
            return bytes(ops) + bytes(passes) + bytes(copies) + bytes(draws) +
                   bytes(uses) + bytes(textures) + bytes(regs) + bytes(leases);
        }
        void releaseContents() {
            ops.clear();
            passes.clear();
            copies.clear();
            draws.clear();
            uses.clear();
            textures.clear();
            regs.clear();
            leases.clear();
        }
    };
    // A free entry contains vector capacity only. No index leases or
    // retained Metal objects can survive into the next tick through it.
    struct Pool24 {
        std::mutex m;
        Storage24 idle[2];
        unsigned n = 0;
        bool take(Storage24& s) {
            std::lock_guard lock(m);
            if (!n) return false;
            s = std::move(idle[--n]);
            return true;
        }
        void put(Storage24& s) {
            if (s.reservedBytes() > (8u << 20)) return;
            s.releaseContents();
            std::lock_guard lock(m);
            if (n < 2) idle[n++] = std::move(s);
        }
    };
    // Disjoint from 30a's real-frame buffer. A probe belongs to one G
    // command buffer. Only the worker fills rows, before commit.
    struct Probe30 {
        id<MTLCounterSampleBuffer> buffer = nil;
        uint64_t frame = 0;
        std::vector<TimedPass> rows;
        void render(MTLRenderPassDescriptor* rp, uint32_t tag) {
            if (rows.size() >= 1024) return;
            char label[80];
            std::snprintf(label, sizeof label, "%ux%u target:%08X", unsigned(rp.renderTargetWidth),
                          unsigned(rp.renderTargetHeight), tag);
            auto& row = rows.emplace_back();
            row.label = label;
            row.sample = unsigned(rows.size()-1)*4;
            auto* a = rp.sampleBufferAttachments[0];
            a.sampleBuffer = buffer;
            a.startOfVertexSampleIndex = row.sample;
            a.endOfVertexSampleIndex = row.sample+1;
            a.startOfFragmentSampleIndex = row.sample+2;
            a.endOfFragmentSampleIndex = row.sample+3;
        }
        id<MTLBlitCommandEncoder> blit(id<MTLCommandBuffer> cb, const char* first) {
            if (rows.size() >= 1024) return [cb blitCommandEncoder];
            auto& row = rows.emplace_back();
            row.label = std::string("BLIT first:") + first;
            row.blit = true;
            row.sample = unsigned(rows.size()-1)*4;
            auto* bd = [MTLBlitPassDescriptor blitPassDescriptor];
            auto* a = bd.sampleBufferAttachments[0];
            a.sampleBuffer = buffer;
            a.startOfEncoderSampleIndex = row.sample;
            a.endOfEncoderSampleIndex = row.sample+1;
            return [cb blitCommandEncoderWithDescriptor:bd];
        }
        void report() const {
            if (rows.empty()) return;
            NSData* raw = [buffer resolveCounterRange:NSMakeRange(0, rows.size()*4)];
            if (!raw || raw.length < rows.size()*4*sizeof(MTLCounterResultTimestamp)) {
                std::fprintf(stderr, "nfs: t30 Gtimes resolve failed\n");
                return;
            }
            const auto* ts = static_cast<const MTLCounterResultTimestamp*>(raw.bytes);
            auto ms = [&](unsigned i) {
                auto a = ts[i].timestamp, b = ts[i+1].timestamp;
                return a && b > a && a != MTLCounterErrorValue && b != MTLCounterErrorValue ?
                    double(b-a)*1e-6 : -1.;
            };
            for (const auto& row : rows)
                std::fprintf(stderr, "Gpasstime %llu %u %.5f ms vertex %.5f draws %llu %s\n",
                    (unsigned long long)frame, row.sample/4, ms(row.sample+(row.blit ? 0 : 2)),
                    row.blit ? -1. : ms(row.sample), (unsigned long long)row.draws, row.label.c_str());
        }
    };
    std::shared_ptr<Probe30> probe30() {
        id<MTLCounterSet> set = nil;
        for (id<MTLCounterSet> c in device_.counterSets)
            if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) set = c;
        if (set && [device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            auto* cd = [MTLCounterSampleBufferDescriptor new];
            cd.counterSet = set;
            cd.storageMode = MTLStorageModeShared;
            cd.sampleCount = 4096;
            NSError* err = nil;
            auto probe = std::make_shared<Probe30>();
            probe->buffer = [device_ newCounterSampleBufferWithDescriptor:cd error:&err];
            probe->frame = total_frames_;
            if (probe->buffer) return probe;
        }
        std::fprintf(stderr, "nfs: t30 Gtimes unavailable\n");
        return {};
    }
    static void timeOutput30(id<MTLCommandBuffer> cb, const char* stage) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            double dt = done.GPUEndTime - done.GPUStartTime;
            if (done.status == MTLCommandBufferStatusCompleted && dt > 0 && dt < 1)
                std::fprintf(stderr, "nfs: t30 output %s %.5f ms\n", stage, 1000*dt);
        }];
    }
    struct Tape24 : Storage24 {
        // The last shared owner may be a GPU completion block, the worker,
        // or the CP dropping a skipped tape. Do not capture Renderer here.
        std::shared_ptr<Pool24> pool;
        ~Tape24() { if (pool) pool->put(*this); }
        id<MTLBuffer> heap = nil, scratch = nil;
        id<MTLTexture> scan = nil;
        id<MTLComputePipelineState> aa = nil;
        id<MTLSamplerState> aaSampler = nil;
        id<MTLComputePipelineState> stencilView = nil;
        std::shared_ptr<std::atomic<uint64_t>> gStencilViews;
        unsigned scans = 0;
        bool cacheState = true;
        bool failed = false;
        uint8_t failReason = 0; // 1=timing, 2=omit26, 3=idxChunk, 4=capLimit
        void fail(uint8_t reason) {
            if (!failed) failReason = reason;
            failed = true;
        }
        NSUInteger staging = 0;
        Counts30 changes30;
        std::shared_ptr<Probe30> probe30;
        std::vector<uint32_t> tags30;
        id<MTLBuffer> sprites4 = nil;
        // Only for the six immutable base faces retained from this real tick.
        // Keep the first blit into each cube and all non-base levels. The
        // destination is a sampled cube, never a render attachment. Mip
        // generation only changes higher levels. Reset on unrelated writes.
        std::array<unsigned, 6> baseCopy{};
        bool repeatedFace(id<MTLTexture> src, id<MTLTexture> dst, unsigned face,
                          NSUInteger w, NSUInteger h) {
            if (face >= baseCopy.size()) return false;
            auto& marker = baseCopy[face];
            if (marker) {
                const auto& c = copies[marker-1];
                if (c.from == src && c.to == dst && c.w == w && c.h == h) return true;
            }
            marker = unsigned(copies.size()) + 1; // the caller always appends the miss
            return false;
        }
        // An immediate full depth clear kills the previous depth store.
        // Change only the private descriptor. Keep stencil and color intact.
        size_t copiesAtPass = 0;
        bool discardDepthBefore(MTLRenderPassDescriptor* rp) {
            if (passes.empty() || copies.size() != copiesAtPass) return false;
            auto next = rp.depthAttachment;
            auto tex = next.texture;
            if (!tex || next.loadAction != MTLLoadActionClear || next.level || next.slice ||
                rp.renderTargetWidth != tex.width || rp.renderTargetHeight != tex.height) return false;
            auto prior = passes.back().depthAttachment;
            if (prior.texture != tex || prior.level || prior.slice || prior.storeAction != MTLStoreActionStore)
                return false;
            prior.storeAction = MTLStoreActionDontCare;
            return true;
        }
        void pass(MTLRenderPassDescriptor* rp, uint32_t tag) {
            if (probe30) tags30.push_back(tag);
            copiesAtPass = copies.size();
            ops.emplace_back(Op24::Pass, unsigned(passes.size()));
            // Descriptor created for this pass only. Copy also freezes its attachments.
            passes.push_back([rp copy]);
        }
        void copy(Op24 op, id<MTLTexture> src, id<MTLTexture> dst, NSUInteger w = 0, NSUInteger h = 0,
                  NSUInteger sy = 0, NSUInteger dy = 0, NSUInteger slice = 0, NSUInteger level = 0,
                  NSUInteger pitch = 0) {
            ops.emplace_back(op, unsigned(copies.size()));
            copies.push_back({src, dst, w, h, sy, dy, slice, level, pitch});
            staging = std::max(staging, pitch * h);
            if (op == Op24::Scan) ++scans;
        }
    };
    std::shared_ptr<Pool24> pool24_ = async24_ && option23("NFS_REPLAY60_RECYCLE") == 1
        ? std::make_shared<Pool24>() : nullptr;
    uint64_t poolHits24_ = 0, poolRequests24_ = 0;
    struct Wait24 {
        std::atomic<uint64_t> total{0}, samples{0}, peak{0}, missing{0};
        void add(double t) {
            const auto ns = uint64_t(std::max(0.0, t) * 1e9);
            total.fetch_add(ns, std::memory_order_relaxed);
            samples.fetch_add(1, std::memory_order_relaxed);
            auto old = peak.load(std::memory_order_relaxed);
            while (old < ns && !peak.compare_exchange_weak(old, ns, std::memory_order_relaxed)) {}
        }
        void report(const char* what) {
            const auto n = samples.exchange(0);
            std::fprintf(stderr, "nfs: present wait %s n=%llu avg-ms=%.3f max-ms=%.3f missing=%llu\n",
                         what, (unsigned long long)n, total.exchange(0)*1e-6/std::max<uint64_t>(1,n),
                         peak.exchange(0)*1e-6, (unsigned long long)missing.exchange(0));
        }
    } encodeWait24_, drawableWait24_;
    std::shared_ptr<Tape24> tape24_;
    std::vector<Span24> spans24_; // CP only, contains guest offsets
    NSUInteger bytes24_ = 0;
    bool send24_ = false;
    void reset24() {
        send24_ = false;
        tape24_.reset();
        if (!async24_ || budget23_ == 2) return;
        tape24_ = std::make_shared<Tape24>();
        ++epoch30_;
        if (pool24_) {
            ++poolRequests24_;
            tape24_->pool = pool24_;
            poolHits24_ += pool24_->take(*tape24_);
        }
        tape24_->cacheState = cacheState_;
        if (times30_ && total_frames_ % 180 == 97) tape24_->probe30 = probe30();
        auto& p = *tape24_;
        p.draws.reserve(5500);
        p.uses.reserve(12000);
        p.textures.reserve(24000);
        p.regs.reserve(2u << 20);
        p.ops.reserve(6200);
    }
    static abi::Buffer& at24(abi::DrawConstants& dc, unsigned slot) {
        return slot < 64 ? *dc_slot(dc, slot) : dc.vb[slot - 64];
    }
    // Merge only within one contiguous committed Metal mapping. Preserve the
    // two low address bits used by the translated shaders for unaligned loads.
    // Keep the B retirement boundary, private heap, and stream-out event.
    // Replace hundreds of small range blits with one gather. No cross-tick
    // payload cache or guest pointers survive into the worker.
    const bool gather30_ = async24_ && option23("NFS_GPU_SNAPSHOT") == 1;
    id<MTLComputePipelineState> gatherPipe30_ = nil;
    uint64_t gathers30_ = 0, fallbacks30_ = 0, ranges30_ = 0, bytes30_ = 0;
    void initGather30() {
        static const char* source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void gather30(device const uint* g0 [[buffer(0)]], device const uint* g1 [[buffer(1)]],
                     device uint* dst [[buffer(2)]], device const uint4* jobs [[buffer(3)]],
                     uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    uint4 r = jobs[group.x];
    for (uint k = lane; k < r.z; k += 128u)
        dst[r.y + k] = r.w ? g1[r.x + k] : g0[r.x + k];
}
)msl";
        NSError* err = nil;
        auto lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&err];
        auto fn = [lib newFunctionWithName:@"gather30"];
        if (fn) gatherPipe30_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!gatherPipe30_ || gatherPipe30_.maxTotalThreadsPerThreadgroup < 128) gatherPipe30_ = nil;
        std::fprintf(stderr, "nfs: t30 snapshot gather %s\n", gatherPipe30_ ? "ready" : "unavailable, using blits");
    }
    struct Tile30 { uint32_t src, dst, count, region; };
    static_assert(sizeof(Tile30) == 16);
    std::vector<Tile30> tiles30_;
    bool gather30(id<MTLBuffer> heap) {
        if (!gatherPipe30_ || guest_.empty() || guest_.size() > 2) return false;
        tiles30_.clear();
        for (const auto& s : spans24_) {
            const auto& g = guest_[s.region];
            uint64_t at = s.lo - g.buffer.gpuAddress;
            const uint64_t size = s.hi - s.lo;
            if (((at | size | s.at) & 3) || at > g.size || size > g.size - at || s.at + size > heap.length)
                return false;
            for (uint64_t k = 0; k < size; k += 4096) {
                tiles30_.push_back({uint32_t((at+k)/4), uint32_t((s.at+k)/4),
                                    uint32_t(std::min<uint64_t>(size-k,4096)/4), s.region});
            }
        }
        if (tiles30_.empty()) return false;
        auto jobs = [device_ newBufferWithBytes:tiles30_.data() length:tiles30_.size()*sizeof(Tile30)
                                        options:MTLResourceStorageModeShared];
        if (!jobs) return false;
        auto e = [cmd() computeCommandEncoder];
        if (!e) return false;
        [e setComputePipelineState:gatherPipe30_];
        [e setBuffer:guest_.front().buffer offset:0 atIndex:0];
        [e setBuffer:guest_.back().buffer offset:0 atIndex:1];
        [e setBuffer:heap offset:0 atIndex:2];
        [e setBuffer:jobs offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(tiles30_.size(),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding];
        ++gathers30_;
        ranges30_ += spans24_.size();
        bytes30_ += bytes24_;
        return true;
    }
    bool layout24(Tape24& p) {
        spans24_.clear();
        for (auto& u : p.uses) {
            const uint64_t a = uint64_t{u.b.address_hi} << 32 | u.b.address_lo;
            const auto hi = (a + u.b.size + 3) & ~uint64_t{3};
            unsigned g = 0;
            for (; g < guest_.size(); ++g) {
                const uint64_t base = guest_[g].buffer.gpuAddress;
                if (a >= base && hi <= base + guest_[g].size) break;
            }
            if (g == guest_.size() || hi <= a) return false;
            spans24_.push_back({a & ~uint64_t{3}, hi, 0, g});
        }
        std::sort(spans24_.begin(), spans24_.end(), [](auto a, auto b) { return a.lo < b.lo; });
        size_t n = 0;
        for (auto s : spans24_) {
            if (n && s.region == spans24_[n-1].region && s.lo <= spans24_[n-1].hi + (gatherPipe30_ ? 0 : 256))
                spans24_[n-1].hi = std::max(spans24_[n-1].hi, s.hi);
            else spans24_[n++] = s;
        }
        spans24_.resize(n);
        bytes24_ = 0;
        for (auto& s : spans24_) {
            s.at = bytes24_;
            bytes24_ += s.hi - s.lo;
            if (bytes24_ > (32u << 20)) return false;
        }
        for (auto& u : p.uses) {
            const uint64_t a = uint64_t{u.b.address_hi} << 32 | u.b.address_lo;
            auto it = std::upper_bound(spans24_.begin(), spans24_.end(), a,
                [](uint64_t key, const Span24& s) { return key < s.lo; });
            if (it == spans24_.begin() || a + u.b.size > (--it)->hi) return false;
            u.b.address_lo = uint32_t(it->at + (a - it->lo));
            u.b.address_hi = 0;
        }
        return true;
    }
    unsigned propFrames33_=0,resolveHits33_=0,resolveMoves33_=0,propDepth33_=0,propExtra33_=0;
    // PS c21 is measured from reconstructed world position by the deferred
    // resolve. It follows body position + local up. c2..5 are atlas space.
    void contactPoint33(const RegConstants& rc,uint8_t* ps){
        if(!contact33_ || rc.shader[0]!=0x0edf9f9078b9692bull || rc.shader[1]!=0xe41088823c3e3e7dull ||
           rc.bytes[1]!=352 || rc.bytes[0]!=128 || std::memcmp(rc.data[0],cam_cur_.data(),64))return;
        Center point;
        std::memcpy(point.data(),ps+21*16,12);
        const Vehicles27::Anchor* hit=nullptr;
        for(const auto& q:vehicles27_.anchors){
            if(q.wheel || !(dist2(Vehicles27::sub(point,q.from),q.axes[1])<.0001f))continue;
            if(hit)return;
            hit=&q;
        }
        if(!hit)return;
        ++resolveHits33_;
        if(dist2(hit->from,hit->to)>.000001f){
            for(int k=0;k<3;++k)point[k]+=hit->to[k]-hit->from[k];
            std::memcpy(ps+21*16,point.data(),12);
            ++resolveMoves33_;
        }
    }
    void propPass33(const RegConstants& rc,uint8_t* dst){
        if(!props29_.falling || props29_.links33.empty() || !blend_frame_ ||
           props29_.last!=recs_[rec_cur_].frame)return;
        const bool depth=rc.depth==0xf4520000 && rc.bytes[0]==128 &&
            (rc.shader[0]==0xbbe901548260988bull || rc.shader[0]==0xf10a3fc4ab00da2dull ||
             rc.shader[0]==0x255a81f9d7f60ad3ull);
        const bool material=rc.depth==0xf58e0000 && rc.bytes[0]==176 &&
            rc.shader[0]==0x2926821f598343b8ull;
        if(!depth && !material)return;
        auto* rows=dst+rc.bytes[0]-64;
        Props29::Pose pose;
        for(int k=0;k<4;++k)std::memcpy(pose[k].data(),rows+16*k,12);
        for(const auto& link:props29_.links33)if(link.second==pose){
            auto mid=Props29::rigidHalf(link.first,link.second);
            for(int k=0;k<4;++k)std::memcpy(rows+16*k,mid[k].data(),12);
            if(depth)++propDepth33_;else ++propExtra33_;
            return;
        }
    }
    bool select24(Tape24& p) {
        auto& cur = recs_[rec_cur_];
        for (auto& d : p.draws) {
            if (d.record >= cur.draws.size()) return false;
            RegConstants rc;
            for (int i = 0; i < 2; ++i) {
                if (d.len[i]) rc.data[i] = p.regs.data() + d.off[i];
                rc.bytes[i] = d.len[i];
                rc.shader[i] = d.shader[i];
            }
            rc.depth = d.depthAddr;
            rc.solar34 = d.solar34;
            // A scissor/cull return may have recorded a bank without drawing.
            replay_draw_ = d.record;
            replay_vs_regs_ = replay_ps_regs_ = nullptr;
            select_constants(cur.draws[d.record].key, rc);
            if(strips33_ && replay_vs_regs_ && d.depthAddr==0xf58e0000 && d.len[0]==112 &&
               (depthStrip33(d.shader[0],d.shader[1]) || colorStrip33(d.shader[0],d.shader[1])))
                d.strip33=true;
            if (((player_shadow_ && cam_state_==2) || (caster32_ && cam_state_)) && !replay_vs_regs_ && d.shadowCaster && d.len[0] &&
                player_shadow(d.shader[0], reinterpret_cast<const uint32_t*>(p.regs.data() + d.off[0]), d.len[0],
                              d.depthAddr==0xf4720000))
                replay_vs_regs_ = player_shadow_regs_.data();
            const bool propMaterial=props29_.falling && d.len[0]==176 &&
                d.shader[0]==0x2926821f598343b8ull && !std::memcmp(rc.data[0]+32,cam_cur_.data(),64);
            if (replay_vs_regs_ && d.len[0]) std::memcpy(p.regs.data()+d.off[0], replay_vs_regs_, d.len[0]);
            if (replay_ps_regs_ && d.len[1]) std::memcpy(p.regs.data()+d.off[1], replay_ps_regs_, d.len[1]);
            if(props29_.falling && cam_state_ && (d.len[0]==128 || propMaterial))
                propPass33(rc,p.regs.data()+d.off[0]);
        }
        replay_vs_regs_ = replay_ps_regs_ = nullptr;
        return true;
    }
    // No Renderer instance on the encoder thread. Commands here are fully
    // resolved and resources stay retained through the completion handler.
    struct Result24 {
        std::atomic<bool> scaled{false};
        std::atomic<int> encoded{0}; // 0 queued, 1 committed, -1 unusable
    };
    struct Totals24 {
        std::atomic<uint64_t> scaled{0}, rejected{0};
        uint64_t timed = 0; // protected with union_->m
        double seconds = 0;
        std::atomic<uint64_t> cpu{0}, wall{0}, gpu{0}, completed{0}, errors{0};
        std::atomic<bool> busy{false}, disabled{false};
    };
    struct Report24 {
        uint64_t realFX = 0, realSlots = 0, requestedFX = 0, directReal = 0;
        uint64_t sent = 0, invalid = 0, pressure = 0, late = 0, bytes = 0, spans = 0;
        // Per-site invalid breakdown for the 6 ++report24_.invalid sites in prepare24().
        uint64_t invState = 0, invNullPass = 0, invNullCopy = 0, invOutOfPass = 0, invLayout = 0, invSelect = 0;
        uint64_t invNoTape = 0, invStream = 0, invFailed = 0, invScans = 0, invEmpty = 0, invNoScan = 0, invOverflow = 0;
        uint64_t invFailTiming = 0, invFailOmit = 0, invFailChunk = 0, invFailCap = 0;
        double capture = 0, layout = 0, copy = 0;
    } report24_;
    std::shared_ptr<Totals24> totals24_ = async24_ ? std::make_shared<Totals24>() : nullptr;
    // Pointers refer to the sealed tape. No extra ARC ownership or cross-pass state.
    struct Bindings {
        const EncoderState* state = nullptr;
        const Texture24* tex[64]{};
        static unsigned changes(const EncoderState* old, const EncoderState& s) {
            if (!old) return 0x1ff;
            unsigned mask = 0;
            if (std::memcmp(&s.viewport, &old->viewport, sizeof s.viewport)) mask |= 1;
            if (std::memcmp(&s.scissor, &old->scissor, sizeof s.scissor)) mask |= 2;
            if (s.cull != old->cull) mask |= 4;
            if (s.winding != old->winding) mask |= 8;
            if (s.fill != old->fill) mask |= 16;
            if (s.clip != old->clip) mask |= 32;
            if (std::memcmp(s.bias, old->bias, sizeof s.bias)) mask |= 64;
            if (std::memcmp(s.blend, old->blend, sizeof s.blend)) mask |= 128;
            if (s.stencil_ref != old->stencil_ref) mask |= 256;
            return mask;
        }
        unsigned update(const Texture24& t, bool cache) {
            auto& last = tex[t.binding];
            const unsigned mask = !cache || !last ? 3u :
                unsigned(t.texture != last->texture) | (unsigned(t.sampler != last->sampler) << 1);
            last = &t;
            return mask;
        }
    };
    static bool emit24(const Tape24& p, id<MTLCommandBuffer> cb) {
        id<MTLRenderCommandEncoder> e = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderPipelineState> lastPipe = nil;
        id<MTLDepthStencilState> lastDepth = nil;
        Bindings bound;
        const uint64_t base = p.heap.gpuAddress;
        for (const auto& [op, i] : p.ops) {
            if (op != Op24::Draw && e) {
                [e endEncoding];
                e = nil;
            }
            if ((op == Op24::Pass || op == Op24::Scan || op == Op24::StencilView) && blit) {
                [blit endEncoding];
                blit = nil;
            }
            if (op == Op24::Pass) {
                auto* rp = p.passes[i];
                if (p.probe30) {
                    rp = [rp copy];
                    p.probe30->render(rp, p.tags30[i]);
                }
                e = [cb renderCommandEncoderWithDescriptor:rp];
                if (!e) return false;
                lastPipe = nil;
                lastDepth = nil;
                bound = {};
                if (p.sprites4) [e useResource:p.sprites4 usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                if (p.heap) [e useResource:p.heap usage:MTLResourceUsageRead
                                      stages:MTLRenderStageVertex | MTLRenderStageFragment];
                continue;
            }
            if (op == Op24::Draw) {
                if (!e) return false;
                if (p.probe30 && !p.probe30->rows.empty()) ++p.probe30->rows.back().draws;
                const auto& d = p.draws[i];
                if (lastPipe != d.pipe) {
                    [e setRenderPipelineState:d.pipe];
                    lastPipe = d.pipe;
                }
                if (lastDepth != d.depth) {
                    [e setDepthStencilState:d.depth];
                    lastDepth = d.depth;
                }
                abi::DrawConstants dc{};
                std::memcpy(&dc.base_vertex, d.tail, sizeof d.tail);
                for (unsigned j = d.first; j < d.last; ++j) {
                    auto b = p.uses[j].b;
                    const uint64_t a = base + b.address_lo;
                    b.address_lo = uint32_t(a);
                    b.address_hi = uint32_t(a >> 32);
                    at24(dc,p.uses[j].slot) = b;
                }
                if (d.spriteOffset4!=~0u && p.sprites4) {
                    const uint64_t addr4=p.sprites4.gpuAddress+d.spriteOffset4;
                    dc.vb[0].address_lo=uint32_t(addr4);
                    dc.vb[0].address_hi=uint32_t(addr4>>32);
                    dc.vb[0].size=d.spriteSize4;
                    dc.base_vertex=0;
                }
                [e setVertexBytes:&dc length:sizeof dc atIndex:0];
                if (!d.discard) [e setFragmentBytes:&dc length:sizeof dc atIndex:0];
                if (d.len[0]) [e setVertexBytes:p.regs.data()+d.off[0] length:d.len[0] atIndex:1];
                if (d.len[1]) [e setFragmentBytes:p.regs.data()+d.off[1] length:d.len[1] atIndex:1];
                for (unsigned j = d.tex; j < d.endTex; ++j) {
                    const auto& t = p.textures[j];
                    const unsigned bind = bound.update(t, p.cacheState);
                    if (t.binding < 32) {
                        if (bind & 1) [e setVertexTexture:t.texture atIndex:t.binding];
                        if (bind & 2) [e setVertexSamplerState:t.sampler atIndex:t.binding];
                    } else {
                        if (bind & 1) [e setFragmentTexture:t.texture atIndex:t.binding-32];
                        if (bind & 2) [e setFragmentSamplerState:t.sampler atIndex:t.binding-32];
                    }
                }
                const auto& s = d.state;
                const unsigned changed = Bindings::changes(bound.state, s);
                if (p.cacheState) bound.state = &s;
                if (changed & 1) [e setViewport:s.viewport];
                if (changed & 2) [e setScissorRect:s.scissor];
                if (changed & 4) [e setCullMode:static_cast<MTLCullMode>(s.cull)];
                if (changed & 8) [e setFrontFacingWinding:static_cast<MTLWinding>(s.winding)];
                if (changed & 16) [e setTriangleFillMode:static_cast<MTLTriangleFillMode>(s.fill)];
                if (changed & 32) [e setDepthClipMode:static_cast<MTLDepthClipMode>(s.clip)];
                if (changed & 64) [e setDepthBias:s.bias[0] slopeScale:s.bias[1] clamp:s.bias[2]];
                if (changed & 128) [e setBlendColorRed:s.blend[0] green:s.blend[1] blue:s.blend[2] alpha:s.blend[3]];
                if ((changed & 256) && s.stencil_ref >= 0)
                    [e setStencilFrontReferenceValue:uint32_t(s.stencil_ref >> 8)
                                  backReferenceValue:uint32_t(s.stencil_ref & 255)];
                if (d.indices) {
                    [e drawIndexedPrimitives:d.topology indexCount:d.count indexType:MTLIndexTypeUInt32
                                 indexBuffer:d.indices indexBufferOffset:d.offset instanceCount:d.instances];
                } else {
                    [e drawPrimitives:d.topology vertexStart:0 vertexCount:d.count instanceCount:d.instances];
                }
                continue;
            }
            const auto& c = p.copies[i];
            if (op == Op24::StencilView) {
                if (!p.stencilView || !c.from || !c.to) return false;
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                if (!ce) return false;
                [ce setComputePipelineState:p.stencilView];
                [ce setTexture:c.from atIndex:0];
                [ce setTexture:c.to atIndex:1];
                [ce dispatchThreads:MTLSizeMake(c.w, c.h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [ce endEncoding];
                if (p.gStencilViews) p.gStencilViews->fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (op == Op24::Scan && p.aa) {
                id<MTLComputeCommandEncoder> aa = [cb computeCommandEncoder];
                if (!aa) return false;
                [aa setComputePipelineState:p.aa];
                [aa setTexture:c.from atIndex:0];
                [aa setTexture:p.scan atIndex:1];
                [aa setSamplerState:p.aaSampler atIndex:0];
                uint32_t sz[4] = {uint32_t(c.w),uint32_t(c.h),uint32_t(c.from.width),uint32_t(c.from.height)};
                [aa setBytes:sz length:sizeof sz atIndex:0];
                [aa dispatchThreads:MTLSizeMake(c.w,c.h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
                [aa endEncoding];
                continue;
            }
            if (!blit) {
                const char* first = op == Op24::Depth ? "depth" : op == Op24::Stencil ? "stencil" :
                    op == Op24::Scan ? "scan" : op == Op24::Mips ? "mips" : op == Op24::All ? "all" :
                    c.to.textureType == MTLTextureTypeCube ? "cube" : "rect";
                blit = p.probe30 ? p.probe30->blit(cb, first) : [cb blitCommandEncoder];
            }
            if (!blit) return false;
            if (op == Op24::All) {
                [blit copyFromTexture:c.from toTexture:c.to];
            } else if (op == Op24::Mips) {
                [blit generateMipmapsForTexture:c.from];
            } else if (op == Op24::Depth || op == Op24::Stencil) {
                const MTLBlitOption opt = op == Op24::Depth ? MTLBlitOptionDepthFromDepthStencil :
                                                              MTLBlitOptionStencilFromDepthStencil;
                [blit copyFromTexture:c.from sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                           sourceSize:MTLSizeMake(c.w,c.h,1) toBuffer:p.scratch destinationOffset:0
               destinationBytesPerRow:c.pitch destinationBytesPerImage:c.pitch*c.h options:opt];
                [blit copyFromBuffer:p.scratch sourceOffset:0 sourceBytesPerRow:c.pitch
                 sourceBytesPerImage:c.pitch*c.h sourceSize:MTLSizeMake(c.w,c.h,1)
                           toTexture:c.to destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,c.dy,0)];
            } else {
                id<MTLTexture> dst = op == Op24::Scan ? p.scan : c.to;
                [blit copyFromTexture:c.from sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,c.sy,0)
                           sourceSize:MTLSizeMake(c.w,c.h,1) toTexture:dst destinationSlice:c.slice
                     destinationLevel:c.level destinationOrigin:MTLOriginMake(0,c.dy,0)];
            }
        }
        if (e) [e endEncoding];
        if (blit) [blit endEncoding];
        if (auto sample = p.probe30) {
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                @autoreleasepool {
                    if (done.status == MTLCommandBufferStatusCompleted) sample->report();
                }
            }];
        }
        return true;
    }

    struct Job24 {
        std::shared_ptr<const Tape24> tape;
        std::shared_ptr<Result24> result;
        std::shared_ptr<Totals24> totals;
        id<MTLCommandBuffer> cb = nil, probe = nil;
        id<MTLTexture> input = nil, output = nil; // strong references, never borrow the slot
    };
    struct Worker24 {
        std::mutex mutex;
        std::condition_variable cv;
        std::thread thread;
        Job24 next;
        bool stopping = false;
        void run() {
            CpuScope cpuScope("nfs replay");
            cafe_set_thread_qos("nfs replay", CafeThreadQos::kUserInteractive);
#if __has_include(<MetalFX/MetalFX.h>)
            Spatial28 spatial;
#endif
            for (;;) {
                @autoreleasepool {
                    Job24 j;
                    {
                        std::unique_lock lock(mutex);
                        cv.wait(lock, [&]{ return stopping || next.tape; });
                        if (!next.tape) {
#if __has_include(<MetalFX/MetalFX.h>)
                            spatial = {}; // release worker resources inside the pool
#endif
                            return;
                        }
                        j = std::move(next);
                    }
                    const double wall = now_seconds(), cpu = thread_cpu_seconds();
                    const bool ok = emit24(*j.tape, j.cb);
                    bool ready = ok;
                    if (ok && j.output) {
#if __has_include(<MetalFX/MetalFX.h>)
                        const bool rebuilt = spatial.prepare(j.input.device, j.input, uint32_t(j.output.width), uint32_t(j.output.height));
                        ready = spatial.encode(j.probe ? j.probe : j.cb, j.input, j.output);
                        if (rebuilt) std::fprintf(stderr,
                            "nfs: t28 worker %s %ux%u -> %ux%u format %u slot-bytes %llu stage-bytes %llu\n",
                            ready ? "active" : "rejected", unsigned(j.input.width), unsigned(j.input.height),
                            unsigned(j.output.width), unsigned(j.output.height), unsigned(j.output.pixelFormat),
                            (unsigned long long)j.output.allocatedSize, (unsigned long long)spatial.stage.allocatedSize);
#else
                        ready = false;
#endif
                        j.result->scaled.store(ready);
                        if (!ready) ++j.totals->rejected;
                    }
                    // An enqueued command buffer must always be committed,
                    // even when the image has been superseded or rejected.
                    [j.cb commit];
                    if (j.probe) [j.probe commit];
                    j.totals->cpu += uint64_t((thread_cpu_seconds()-cpu)*1e9);
                    j.totals->wall += uint64_t((now_seconds()-wall)*1e9);
                    if (!ok) {
                        ++j.totals->errors;
                        j.totals->disabled.store(true);
                    }
                    j.result->encoded.store(ready ? 1 : -1);
                    j.result->encoded.notify_all();
                }
            }
        }
        void start() {
            if (!thread.joinable()) thread = std::thread([this]{ run(); });
        }
        void submit(Job24 j) {
            {
                std::lock_guard lock(mutex);
                next = std::move(j);
            }
            cv.notify_one();
        }
        void stop() {
            if (!thread.joinable()) return;
            {
                std::lock_guard lock(mutex);
                stopping = true;
            }
            cv.notify_one();
            thread.join();
        }
        ~Worker24() { stop(); }
    } worker24_;
    void start_blend_replay() {
        replay_draw_ = 0;
        blended_.clear();
        blend_used_ = 0;
        const bool needRing = !(async24_ || fast23_ || (budget23_ && position_only_ == 4));
        if (needRing && blend_ring_[0] == nil) {
            for (auto& ring : blend_ring_) {
                ring = [device_ newBufferWithLength:kBlendRingBytes
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            }
        }
        if (needRing) wait_for(blend_ring_value_[blend_ring_k_]); // (the GPU done with what it held three frames ago)
        const FrameRec& cur = recs_[rec_cur_];
        const FrameRec& prev = recs_[rec_cur_ ^ 1];
        match_.assign(cur.draws.size(), -1);
        blend_frame_ = false;
        vehicles27_.output.clear();
        vehicles27_.anchors.clear();
        if(lights33_ && ++lightFrames33_%300==0){
            std::fprintf(stderr,"nfs: t33 lights/300 vehicle=%u layer=%u volume=%u fixed=%u falling=%u standalone=%u\n",
                lightCars33_,lightLayers33_,lightVolume33_,lightStatic33_,lightProps33_,orphan33_);
            lightCars33_=lightLayers33_=lightVolume33_=lightStatic33_=lightProps33_=orphan33_=0;
        }
        if((wires33_ || sun33_ || jump33_) && ++views33_%300==0){
            if(wires33_)std::fprintf(stderr,"nfs: t33 cables/300 2926=%u 2d45=%u 8481=%u\n",wire33_[0],wire33_[1],wire33_[2]);
            if(sun33_)std::fprintf(stderr,"nfs: t33 flare/300 sky=%u disk=%u ray=%u\n",sky33_,sunDisk33_,rays33_);
            if(jump33_)std::fprintf(stderr,"nfs: t33 jump/300 attached=%u additional=%u\n",hud33_,newHud33_);
            wire33_[0]=wire33_[1]=wire33_[2]=sky33_=sunDisk33_=rays33_=hud33_=newHud33_=0;
        }
        if(strips33_ && ++stripFrames33_%300==0){
            std::fprintf(stderr,"nfs: t33 skids/300 depthVP=%u paired=%u zeroAgeVertices=%u\n",stripDepth33_,stripPairs33_,stripTips33_);
            stripDepth33_=stripPairs33_=stripTips33_=0;
        }
        if (ribbons32_ && ++ribbonFrames32_%300==0) {
            std::fprintf(stderr,"nfs: t32 skids/300 b635=%u halfVP=%u\n",ribbonSeen32_,ribbonFixed32_);
            ribbonSeen32_=ribbonFixed32_=0;
        }
        if (caster32_ && ++casterFrames32_%300==0) {
            std::fprintf(stderr,"nfs: t32 shadows/300 reuse=%d body=%u wheels=%u unmatched=%u midMap=%d middle=%u/%u\n",
                         shadows26_,casterBody32_,casterWheel32_,casterMiss32_,int(midMap32_),casterMid32_,casterMidSeen32_);
            if(contact33_){
                std::fprintf(stderr,"nfs: t33 shadows/300 resolvePoint=%u moved=%u extraTV=%u\n",
                    resolveHits33_,resolveMoves33_,extra33_);
                resolveHits33_=resolveMoves33_=extra33_=0;
            }
            casterMid32_=casterMidSeen32_=0;
            casterBody32_=casterWheel32_=casterMiss32_=0;
        }
        props29_.output.clear();
        props29_.links33.clear();
        if(props29_.falling && ++propFrames33_%300==0){
            std::fprintf(stderr,"nfs: t33 propPass/300 nearDepth=%u material=%u\n",propDepth33_,propExtra33_);
            propDepth33_=propExtra33_=0;
        }
        if (position_only_ == 4) pick_cameras(prev, cur);
        if (prev.draws.empty() || prev.frame + 1 != cur.frame) return;
        const double pairStart = stats23_ ? thread_cpu_seconds() : 0;
        Groups23 local;
        const bool ready = indexed23(prev);
        if (ready) ++report23_.indexed;
        if (!ready) {
            for (uint32_t i = 0; i < prev.draws.size(); ++i)
                if (prev.draws[i].blend) local[prev.draws[i].key].push_back(i);
        }
        const auto& by_key = ready ? index23_->groups : local;
        // Each 3D draw pairs with the NEAREST unused previous draw of its key (around its place in order), and
        // only when its constants are close: objects the game adds or drops between frames shift the order, and
        // pairing two different objects puts one halfway to the other (a stray block on the road, 2026-12-10).
        std::unordered_map<uint64_t, uint32_t> next; // per key: where in order the next pairing is expected
        std::vector<uint8_t> taken(prev.draws.size(), 0);
        uint32_t scene = 0, matched = 0;
        for (uint32_t i = 0; i < cur.draws.size(); ++i) {
            if (!cur.draws[i].blend) continue;
            ++scene;
            const auto it = by_key.find(cur.draws[i].key);
            if (it == by_key.end()) continue;
            const std::vector<uint32_t>& list = it->second;
            uint32_t& u = next[cur.draws[i].key];
            const uint32_t lo = u > 8 ? u - 8 : 0, hi = std::min<uint32_t>(static_cast<uint32_t>(list.size()), u + 9);
            float best = 1e30f;
            uint32_t best_pos = UINT32_MAX;
            for (uint32_t pos = lo; pos < hi; ++pos) {
                const uint32_t m = list[pos];
                if (taken[m] || prev.draws[m].slot_count != cur.draws[i].slot_count) continue;
                const float d = constants_distance(prev, prev.draws[m], cur, cur.draws[i]);
                if (d < best) {
                    best = d;
                    best_pos = pos;
                }
            }
            if (best_pos == UINT32_MAX) continue;
            u = best_pos + 1;
            if (best > kPairDistanceMax) {
                ++rb_far_;
                continue;
            }
            const uint32_t m = list[best_pos];
            taken[m] = 1;
            match_[i] = static_cast<int32_t>(m);
            ++matched;
        }
        rb_scene_ += scene;
        rb_matched_ += matched;
        blend_frame_ = scene > 0 && matched * 2 >= scene;
        if (!blend_frame_) ++rb_cut_;
        if (stats23_) report23_.pair += (thread_cpu_seconds() - pairStart) * 1000;
        if (position_only_ == 4) {
            const double t = stats23_ ? thread_cpu_seconds() : 0;
            build_row_cache(prev, cur);
            if(propsOn29_ && blend_frame_ && cam_state_ && objects_on() && task22_on() && !prev.overflow && !cur.overflow){
                auto collect29=[&](Props29::Frame& dst,const auto& f,const auto& camera,const auto& keys){
                    dst.clear();
                    for(unsigned i=0;i<f.draws.size() && i<keys.size();++i){
                        if(!f.draws[i].blend || !keys[i][0])continue;
                        uint32_t n=0;
                        auto p=vs_bank(f,f.draws[i],n);
                        if(p && (n==128 || n==144) && !std::memcmp(p,camera.data(),64))dst.add(keys[i],i,p,n);
                    }
                };
                collect29(props29_.oldFrame,prev,cam_prev_,prev.mesh29);
                collect29(props29_.newFrame,cur,cam_cur_,cur.mesh29);
                const auto& delta=vehicle_step_;
                const bool moving=vehicle_step_valid_ && Props29::dot(delta,delta)>.0004f;
                props29_.build(cur.frame,moving?&vehicle_now_:nullptr);
            }
            if (vehicles_on27() && blend_frame_ && task22_on() && wheels_on() && objects_on() && cam_state_) {
                auto banks27=[&](const auto& f, const auto& camera, const auto& tags) {
                    std::vector<Vehicles27::Bank> banks;
                    std::vector<uint32_t> slots(f.draws.size());
                    for (const auto& [draw,slot] : tags) if (draw<slots.size()) slots[draw]=slot;
                    for (uint32_t i=0;i<f.draws.size();++i) {
                        const auto& d=f.draws[i];
                        if (!d.blend) continue;
                        uint32_t n=0;
                        const auto* p=vs_bank(f,d,n);
                        if (!p || n<128 || n>4096 || n%16 || n/16<=slots[i] ||
                            std::memcmp(p,camera.data(),64)) continue;
                        if (slots[i] || n==160 || n==256 || n==272 || n>=384)
                            banks.push_back({i,n/16,slots[i],d.key,p});
                    }
                    return banks;
                };
                vehicles27_.build(banks27(prev,cam_prev_,prev.wheels),
                                  banks27(cur,cam_cur_,cur.wheels),
                                  match_,0.5f,cur.frame);
            }
            if (stats23_) report23_.cache += (thread_cpu_seconds() - t) * 1000;
        }
    }
    bool replaying_ = false;
    bool present_pending_ = false;
    id<MTLTexture> replay_scan_ = nil, replay_values_ = nil;
    bool replay_scan_valid_ = false;
    double replay60_frame_start_ = 0, replay60_real_cpu_ = 0, replay60_cpu_ = 0, replay60_wall_ = 0;
    double replay60_t0_ = 0, replay60_w0_ = 0;
    uint64_t replay60_count_ = 0;
    static double thread_cpu_seconds() {
        timespec ts{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }

public:
    uint32_t frames_per_frame() const override { return replay60_ ? 2 : 1; }
    bool needs_frame_log_data() const override {
        return !async24_ || keepSerialLog_;
    }
    bool want_replays() override {
        if (!measure23_) return replay60_;
        flush(); // split real and optional GPU timestamps and submit the real work first
        real23_ = (thread_cpu_seconds() - replay60_frame_start_) * 1000;
        bool go = admit23();
        if (async24_) {
            prepare24(go);
            return false; // frame_shown still presents B and rotates both records
        }
        // Last safe veto point. Once replay_frame starts, the CP will
        // execute the complete log, including clears, copies and writes.
        if (go && budget23_ == 1) {
            const double w = now_seconds(), cpu = thread_cpu_seconds();
            start_blend_replay();
            prepared23_ = true;
            planned23_ = (thread_cpu_seconds() - cpu) * 1000;
            ++report23_.attempts;
            report23_.select += planned23_;
            const double spent = std::max(planned23_, (now_seconds() - w) * 1000);
            if (gate23_.overAfterSelection(real23_ + spent + real23_ * encodeRatio23_ + priorPresent23_, gate23_.predictedGpu)) {
                go = false;
                gate23_.stop();
                ++report23_.veto;
            }
        }
        stage23_ = go ? 1 : 2;
        return go;
    }
    void begin_replay(uint32_t n) override {
        if (!replay60_ || n == 0) return;
        if (measure23_) {
            start23_ = thread_cpu_seconds();
            gpu23_->replay = true;
        }
        copy_write_backs(); // (the real frame's results reach guest memory before the replay draws over them)
        end_encoders();
        if (replay_blend_ && !prepared23_) start_blend_replay();
        // swap() already counted the frame: the replay draws as the frame it repeats (cube throttle, traces).
        --frame_number_;
        --total_frames_;
        replaying_ = true;
        replay_scan_valid_ = false;
        replay60_t0_ = thread_cpu_seconds();
        if (measure23_) {
            if (!prepared23_) ++report23_.attempts;
            selection23_ = (replay60_t0_ - start23_) * 1000;
            report23_.select += selection23_;
        }
        replay60_w0_ = now_seconds();
    }
    void end_replay() override {
        if (!replaying_) return;
        if (measure23_) {
            flush();
            encode23_ = (thread_cpu_seconds() - replay60_t0_) * 1000;
            report23_.translate += encode23_;
            stage23_ = 2;
        }
        replaying_ = false;
        ++frame_number_;
        ++total_frames_;
        // What the replay's draws set up belongs to no frame: the next real frame starts as after swap().
        if (!pfv_retired_.empty()) pfv_retired_.clear();
        tv_scene_written_ = false;
        tv_active_ = nullptr;
        pre_hud_valid_ = false;
        frame_growth_.clear();
        last_logical_ = {};
        replay60_cpu_ += thread_cpu_seconds() - replay60_t0_;
        replay60_wall_ += now_seconds() - replay60_w0_;
        ++replay60_count_;
    }
    void frame_shown() override {
        if (measure23_) {
            if (!stage23_) flush(); // incomplete PM4 log
            stage23_ = 2;
            start23_ = thread_cpu_seconds();
        }
        if (present_pending_) {
            present_pending_ = false;
            present();
        }
        if (replay_blend_) {
            flush();
            blend_ring_value_[blend_ring_k_] = submitted_; // (everything that reads it is submitted by now)
            blend_ring_k_ = (blend_ring_k_ + 1) % 3;
            queueIndex23();
            rec_cur_ ^= 1;
            // A late reader may pin the old allocation. Rotate in a fresh
            // record only then. No guest data or GPU resource is recycled.
            if (recs_.data[rec_cur_].use_count() != 1)
                recs_.data[rec_cur_] = std::make_shared<FrameRec>();
            recs_[rec_cur_].clear();
            recs_[rec_cur_].frame = ++rec_frame_;
        }
        if (async24_) {
            if (send24_ && !gpu23_->replay) ++report24_.late;
            reset24();
        }
        if (measure23_) { flush(); finish23(); }
        replay60_frame_start_ = thread_cpu_seconds();
    }
private:
    static id<MTLTexture> display_values(id<MTLTexture> src, __strong id<MTLTexture>& view) {
        if (!src || display_format(src.pixelFormat) == src.pixelFormat) {
            view = nil;
            return src;
        }
        if (view.parentTexture != src) view = [src newTextureViewWithPixelFormat:display_format(src.pixelFormat)];
        return view ? view : src;
    }

    bool panel_enabled() const {
        return panel_requested_ && n60_present_ && !replay60_ && !interp_requested_ && !async24_ && !budget23_;
    }
    bool panel_direct() const {
#if __has_include(<MetalFX/MetalFX.h>)
        if (@available(macOS 13.0, *)) {
            return panel_enabled() && panel_direct_requested_ && spatial_requested_ &&
                   sharpness_ == 0 && fill_mode_ != 2 && !std::getenv("NFS_METAL_DUMP");
        }
#endif
        return false;
    }

    // Use the same dimensions for both resize checks. Keep the window and
    // its logical bounds unchanged. Only the drawable has fewer pixels.
    static void fit_panel(uint32_t& w, uint32_t& h) {
        if (w < 2 || h < 2 || (w <= 1920 && h <= 1200)) return;
        if (uint64_t(w) * 1200 >= uint64_t(h) * 1920) {
            h = std::max(2u, uint32_t(uint64_t(h) * 1920 / w) & ~1u);
            w = 1920;
        } else {
            w = std::max(2u, uint32_t(uint64_t(w) * 1200 / h) & ~1u);
            h = 1200;
        }
    }
    // CP only. Optional contiguous A/B/B/A blocks, 5400 title frames each.
    // Keep drawable usage and the CP/guest build identical across arms.
    bool panel_active() const {
        if (!panel_enabled()) return false;
        const uint64_t arm = (total_frames_ / 5400) % 4;
        return !panel_ab_ || arm == 1 || arm == 2;
    }
    void presentation_size(uint32_t& w, uint32_t& h) {
        host::drawable_size(w, h);
        if (!panel_enabled()) return;
        const uint32_t ww = w, wh = h;
        const bool active = panel_active();
        if (active) fit_panel(w, h);
        if (ww != panel_window_w_ || wh != panel_window_h_ || active != panel_last_) {
            panel_last_ = active;
            panel_window_w_ = ww;
            panel_window_h_ = wh;
            std::fprintf(stderr, "nfs: n60_panel: frame=%llu active=%d window=%ux%u drawable=%ux%u\n",
                         (unsigned long long)total_frames_, int(active), ww, wh, w, h);
        }
    }
    bool panel_last_ = false;
    uint32_t panel_window_w_ = 0, panel_window_h_ = 0; // CP only

    void init_presentation() {
        layer_ = (__bridge CAMetalLayer*)host::create_metal_layer();
        layer_.device = device_;
        layer_.pixelFormat = MTLPixelFormatBGRA8Unorm;
        // Only the direct MetalFX / blit-present paths need non-framebufferOnly drawables.
        layer_.framebufferOnly = !(panel_direct() || gpu1080_blit_present_);
        if (panel_direct() || gpu1080_blit_present_) layer_.opaque = YES; // present_fs would have forced alpha to one
        if (panel_enabled())
            std::fprintf(stderr, "nfs: n60_panel: box=1920x1200 directRequested=%d armed=%d sharpen=%.2f\n",
                         int(panel_direct_requested_), int(panel_direct()), double(sharpness_));
        layer_.maximumDrawableCount = 3;
        // The frame-generation presenter uses successive display refreshes for the pair.
        const char* vsync = std::getenv("NFS_VSYNC");
        const bool sync = interp_requested_ || !vsync || *vsync != '0';
        layer_.displaySyncEnabled = sync && !std::getenv("NFS_METAL_NO_VSYNC");
        std::fprintf(stderr, "ttt2: gpu: Metal display sync %s\n", layer_.displaySyncEnabled ? "on" : "off");
        if (async24_ || stats23_ || n60_present_ || (interp_requested_ && present_option("NFS_METALFX_INTERP_TRACE"))) shown_ = std::make_shared<Shown>();
        NSError* error = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:kPresentSource]
                                                   options:nil
                                                     error:&error];
        if (lib == nil) fatal("Metal: present shader: %s", error.localizedDescription.UTF8String);
        MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"present_vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"present_fs"];
        pd.colorAttachments[0].pixelFormat = layer_.pixelFormat;
        present_pipeline_ = [device_ newRenderPipelineStateWithDescriptor:pd error:&error];
        if (present_pipeline_ == nil) fatal("Metal: present pipeline: %s", error.localizedDescription.UTF8String);
        MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
        present_sampler_ = [device_ newSamplerStateWithDescriptor:sd];
        const uint32_t fps = host::display::active().fps;
        frame_seconds_ = 1.0 / (fps >= 15 && fps <= 60 ? fps : 30);
        if (const char* v = std::getenv("NFS_METAL_FRAME_MS")) frame_seconds_ = std::atof(v) / 1000.0;
    }

    MTLViewport picture_viewport(uint32_t w, uint32_t h, id<MTLTexture> image) const {
        const int32_t iw = static_cast<int32_t>(image.width), ih = static_cast<int32_t>(image.height);
        bool one_to_one = false;
        host::touch::Rect rect = host::touch::letterbox(w, h, iw, ih, &one_to_one);
        if (stretch_ || (fill_mode_ == 2 && !one_to_one)) {
            static const int lines = [] {
                const char* s = std::getenv("NFS_FILL_CROP");
                return s ? std::clamp(std::atoi(s), 0, 180) : 8;
            }();
            const int crop = static_cast<int>(int64_t{ih} * lines / 720);
            const int active = ih - (4 * crop < ih ? 2 * crop : 0);
            const double scale = std::max(double(w) / iw, double(h) / active);
            rect.w = stretch_ ? int(w) : int(std::lround(iw * scale));
            rect.h = stretch_ ? int(int64_t{h} * ih / active) : int(std::lround(ih * scale));
            rect.x = (int(w) - rect.w) / 2;
            rect.y = (int(h) - rect.h) / 2;
        }
        host::note_picture(rect, w, h);
        return {double(rect.x), double(rect.y), double(rect.w), double(rect.h), 0, 1};
    }

    void draw_drawable(id<CAMetalDrawable> drawable, id<MTLTexture> scan) {
        const uint32_t w = static_cast<uint32_t>(drawable.texture.width), h = static_cast<uint32_t>(drawable.texture.height);
        id<MTLTexture> raw_scan = scan;
        scan = upscale(scan, w, h);
        if (hd60_metalfx_ && scan != raw_scan) ++hd60_fx_frames_;
        const MTLViewport vp = scan ? picture_viewport(w, h, scan) : MTLViewport{};
        const bool cover = hd60_tiles_ && scan && w && h && vp.originX <= 0 && vp.originY <= 0 &&
                           vp.originX + vp.width >= w && vp.originY + vp.height >= h;
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = drawable.texture;
        rp.colorAttachments[0].loadAction = cover ? MTLLoadActionDontCare : MTLLoadActionClear;
        if (cover) hd60_present_dontcare_.fetch_add(1, std::memory_order_relaxed);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        id<MTLRenderCommandEncoder> e = [cmd() renderCommandEncoderWithDescriptor:rp];
        if (scan) {
            [e setViewport:vp];
            [e setRenderPipelineState:present_pipeline_];
            [e setFragmentTexture:scan atIndex:0];
            [e setFragmentSamplerState:present_sampler_ atIndex:0];
            [e setFragmentBytes:&sharpness_ length:sizeof(sharpness_) atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [e endEncoding];
    }

    void queue_drawable(id<CAMetalDrawable> drawable, double interval, double hz, bool generated) {
        if (shown_) {
            auto counts = shown_;
            [drawable addPresentedHandler:^(id<MTLDrawable> d) {
                if (d.presentedTime > 0) {
                    (generated ? counts->generated : counts->real).fetch_add(1);
                    counts->presented(d.presentedTime);
                }
            }];
        }
        static const bool no_pace = std::getenv("NFS_INTERP_NOPACE") != nullptr; // (diagnosis: plain presents)
        if (no_pace) {
            [cmd() presentDrawable:drawable];
            return;
        }
        const double minimum = hz > 20 ? interval - 0.5 / hz : interval * 0.75;
        [cmd() presentDrawable:drawable afterMinimumDuration:std::max(0.0, minimum)];
    }

    // NFS_METAL_PRESENT_THREAD=1 (with interpolation): the title thread prepares each frame's images (real and
    // generated, already upscaled) in a ring and returns; this thread shows them one display refresh apart, so
    // waiting for drawables no longer holds up the title.
    struct PresentSlot {
        id<MTLTexture> real = nil, extra = nil;
        bool busy = false, hasExtra = false;
        bool cb_committed = false;
        uint32_t panel_w = 0, panel_h = 0; // nonzero only for immutable, unscaled input
        uint64_t ready_event = 0; // MTLEvent value on queue_ before present_queue_ reads slot
        uint64_t gen = 0;         // monotonic generation; prevents stale callbacks clearing a reused slot
        uint64_t render_submit = 0; // queue_ submission stamp for idle-GPU watchdog
        double busy_since = 0.0;
        id<MTLCommandBuffer> pres_cb = nil;
        id<MTLTexture> scan24 = nil, view24 = nil;
        id<MTLBuffer> heap24 = nil, scratch24 = nil;
        std::shared_ptr<Result24> ticket24;
    };
    id<MTLEvent> streamEvent24_ = nil;
    bool streamDirty24_ = false;
    uint64_t streamVersion24_ = 0;
    double snapshot24_ = 1.3; // initial 13 MB at 10 GB/s effective copy rate
    // The worker will see this exact sequence, including selected-out producers.
    // Never infer death from the end of G: B of the next tick can still read it.
    static const void* root30(id<MTLTexture> t) {
        while (t.parentTexture) t = t.parentTexture;
        return (__bridge const void*)t;
    }
    static bool single30(id<MTLTexture> t) {
        return t && !t.parentTexture && t.textureType == MTLTextureType2D && t.sampleCount == 1 &&
               t.mipmapLevelCount == 1 && t.storageMode == MTLStorageModePrivate;
    }
    // Only one full-sized level, no resolves. Treat packed depth and stencil
    // as one lifetime. A depth-only clear must preserve any live stencil.
    struct Slot30 {
        MTLRenderPassAttachmentDescriptor* a = nil;
        MTLRenderPassAttachmentDescriptor* b = nil;
        bool clear = false;
    };
    static Slot30 slot30(MTLRenderPassDescriptor* rp, MTLRenderPassAttachmentDescriptor* a, bool depth) {
        auto t = a.texture;
        if (!single30(t) || a.slice || a.level || a.resolveTexture) return {};
        if (!rp.renderTargetWidth && !rp.renderTargetHeight) {
            // flush_clear uses a single attachment with implicit full extent.
            if (depth ? rp.colorAttachments[0].texture != nil :
                (rp.depthAttachment.texture || rp.stencilAttachment.texture || a != rp.colorAttachments[0])) return {};
            for (unsigned j = 1; j < 8; ++j) if (rp.colorAttachments[j].texture) return {};
        } else if (rp.renderTargetWidth != t.width || rp.renderTargetHeight != t.height) return {};
        MTLRenderPassAttachmentDescriptor* b = depth && has_stencil(t.pixelFormat) ? rp.stencilAttachment : nil;
        if (b && (b.texture != t || b.slice || b.level || b.resolveTexture)) return {};
        return {a, b, a.loadAction == MTLLoadActionClear && (!b || b.loadAction == MTLLoadActionClear)};
    }
    void discard30(const Slot30& s, Counts30& out) {
        if (!s.a || s.a.storeAction != MTLStoreActionStore ||
            (s.b && s.b.storeAction != MTLStoreActionStore)) return;
        bool replace = false;
        if (transient30_ && s.clear) {
            if (@available(macOS 11.0, *)) {
                if ([device_ supportsFamily:MTLGPUFamilyApple1]) {
                    auto t = s.a.texture;
                    auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixelFormat
                                     width:t.width height:t.height mipmapped:NO];
                    d.usage = MTLTextureUsageRenderTarget;
                    d.storageMode = MTLStorageModeMemoryless;
                    auto tmp = [device_ newTextureWithDescriptor:d];
                    if (tmp) {
                        s.a.texture = tmp;
                        if (s.b) s.b.texture = tmp;
                        ++out.transient;
                        replace = true;
                    }
                }
            }
        }
        if (!replace && !stores30_) return;
        s.a.storeAction = MTLStoreActionDontCare;
        if (s.b) s.b.storeAction = MTLStoreActionDontCare;
        if (!replace) ++out.stores;
    }
    // Signatures from matched G trials. Never match by size alone: F4E90000
    // is also a depth buffer and a smaller bloom target. No visibility pass.
    static unsigned effect30(uint32_t a, uint32_t w, uint32_t h) {
        if (a == 0xf4e90000 && w == 640 && h == 352) return 31;
        if (w != h) return 0;
        auto six = [&](uint32_t base, uint32_t step, unsigned first) {
            return a >= base && a-base < step*6 && (a-base)%step == 0 ? first+(a-base)/step : 0u;
        };
        if (w == 128) return six(0xf5e40000, 65536, 1);
        if (w == 64) return six(0xf5ec0000, 16384, 7);
        if (w != 32) return 0;
        return six(0xf5ee0000, 4096, 13) + six(0x120d4000, 4096, 19) + six(0x120dc000, 4096, 25);
    }
    static bool shader30(unsigned id30, const Draw24& d) {
        if (!id30 || d.discard || (d.count != 4 && d.count != 6) || d.instances != 1 || d.depthAddr) return false;
        auto v = d.shader[0], f = d.shader[1];
        if (id30 <= 18) return v == 0xf88c64c8402c917eULL && f == 0xefdd8c63f0a3e817ULL;
        if (id30 <= 30) return v == 0x92caf84599322889ULL &&
            f == (id30 <= 24 ? 0x387b8ca3942d5db9ULL : 0x7a8f6a2653f958fbULL);
        return v == 0x9bd44272fb72ded1ULL && f == 0xdbfbe4a1884ebfa4ULL;
    }
    // Run after select24. Keep record numbering and every downstream copy.
    // A must-have condition for reusing B is that no other op in G can
    // overwrite that physical result, including via a view or pending clear.
    void reuse30(Tape24& p) {
        std::unordered_map<const void*, unsigned> writers;
        for (auto* rp : p.passes) {
            auto track = [&](MTLRenderPassAttachmentDescriptor* a) {
                if (a.texture) ++writers[root30(a.texture)];
                if (a.resolveTexture) ++writers[root30(a.resolveTexture)];
            };
            for (unsigned j = 0; j < 8; ++j) track(rp.colorAttachments[j]);
            track(rp.depthAttachment);
            track(rp.stencilAttachment);
        }
        for (const auto& [op,i] : p.ops) {
            if (op == Op24::Pass || op == Op24::Draw || op == Op24::Scan) continue;
            const auto& c = p.copies[i];
            ++writers[root30(op == Op24::Mips ? c.from : c.to)];
        }
        std::array<size_t,32> pos{};
        uint32_t seen = 0, duplicate = 0;
        for (size_t n = 0; n+1 < p.ops.size(); ++n) {
            if (p.ops[n].first != Op24::Pass || p.ops[n+1].first != Op24::Draw ||
                (n+2 < p.ops.size() && p.ops[n+2].first == Op24::Draw)) continue;
            const auto& d = p.draws[p.ops[n+1].second];
            unsigned k = d.effect30;
            if (!shader30(k,d)) continue;
            auto* rp = p.passes[p.ops[n].second];
            auto a = rp.colorAttachments[0];
            if (!slot30(rp,a,false).a || a.storeAction != MTLStoreActionStore ||
                rp.depthAttachment.texture || rp.stencilAttachment.texture || writers[root30(a.texture)] != 1)
                continue;
            bool single = true;
            for (unsigned j = 1; j < 8; ++j) if (rp.colorAttachments[j].texture) single = false;
            if (!single) continue;
            uint32_t bit = 1u << k;
            duplicate |= seen & bit;
            seen |= bit;
            pos[k] = n;
        }
        seen &= ~duplicate;
        std::vector<uint8_t> skip(p.passes.size());
        auto group = [&](bool enabled, unsigned first, unsigned last, uint64_t& counter) {
            if (!enabled) return;
            for (unsigned k = first; k <= last; ++k) if (!(seen & (1u << k))) return;
            for (unsigned k = first; k <= last; ++k) skip[p.ops[pos[k]].second] = 1;
            counter += last-first+1;
        };
        auto& x = p.changes30;
        group(mips30_ && probes26_,1,18,x.mips);
        group(filters30_ && probes26_,19,30,x.filters);
        group(mask30_,31,31,x.mask);
        if (!x.mips && !x.filters && !x.mask) return;
        size_t out = 0;
        for (size_t n = 0; n < p.ops.size(); ++n) {
            const auto entry = p.ops[n];
            if (entry.first == Op24::Pass && skip[entry.second]) { ++n; continue; }
            p.ops[out++] = entry;
        }
        p.ops.resize(out);
    }
    void optimize30(Tape24& p) {
        // Copies are reads of the source. Pass loads, partial writes and mip
        // regeneration break the chain. Look through draw bindings only when
        // an overwrite is found. All texture slots used by VS/PS are on tape.
        struct Last {
            size_t stamp = 0;
            Slot30 slot;
            bool copy = false, read = false;
        };
        std::unordered_map<const void*, Last> history;
        history.reserve(128);
        std::vector<uint8_t> remove(p.copies.size());
        auto& out = p.changes30;
        const auto kill = [&](const void* k, const Last& prev, size_t end) {
            if (!prev.stamp || prev.read || (prev.copy ? !blits30_ : !prev.slot.a)) return;
            for (size_t j = prev.stamp; j < end; ++j) {
                auto [op,i] = p.ops[j];
                if (op != Op24::Draw) continue;
                const auto& d = p.draws[i];
                for (unsigned a = d.tex; a < d.endTex; ++a)
                    if (root30(p.textures[a].texture) == k) return;
            }
            if (prev.copy) {
                remove[p.ops[prev.stamp-1].second] = 1;
                ++out.dead;
            } else discard30(prev.slot, out);
        };
        for (size_t n = 0; n < p.ops.size(); ++n) {
            auto [op,i] = p.ops[n];
            if (op == Op24::Draw) continue;
            if (op == Op24::Pass) {
                auto* rp = p.passes[i];
                auto write = [&](MTLRenderPassAttachmentDescriptor* a, bool depth) {
                    if (!a.texture) return;
                    auto key = root30(a.texture);
                    auto& prev = history[key];
                    auto slot = slot30(rp, a, depth);
                    if (slot.clear) kill(key, prev, n);
                    prev = {n+1, slot, false, false};
                    if (a.resolveTexture) history[root30(a.resolveTexture)] = {n+1, {}, false, false};
                };
                for (unsigned j = 0; j < 8; ++j) write(rp.colorAttachments[j], false);
                write(rp.depthAttachment, true);
                if (rp.stencilAttachment.texture != rp.depthAttachment.texture) write(rp.stencilAttachment, false);
                continue;
            }
            const auto& c = p.copies[i];
            auto src = root30(c.from);
            auto& source = history[src];
            source.read = true;
            if (op == Op24::Scan) continue; // private slot, never a guest texture
            if (op == Op24::Mips) { source = {n+1, {}, false, true}; continue; }
            auto dst = root30(c.to);
            auto& prev = history[dst];
            if (!dst || dst == src || !single30(c.to)) {
                prev = {n+1, {}, false, true};
                continue;
            }
            // A read of dst is fine for equality, but forbids deleting the
            // earlier write. Any write to either endpoint defeats equality.
            if (blits30_ && prev.copy && source.stamp < prev.stamp) {
                auto [before,j] = p.ops[prev.stamp-1];
                const auto& b = p.copies[j];
                if (before == op && b.from == c.from && b.to == c.to && b.w == c.w && b.h == c.h &&
                    b.sy == c.sy && b.dy == c.dy && b.slice == c.slice && b.level == c.level && b.pitch == c.pitch) {
                    remove[i] = 1;
                    ++out.repeated;
                    continue;
                }
            }
            if (op == Op24::All || (!c.dy && !c.slice && !c.level && c.w == c.to.width && c.h == c.to.height))
                kill(dst, prev, n);
            prev = {n+1, {}, true, false};
        }
        if (out.dead || out.repeated) std::erase_if(p.ops, [&](const auto& item) {
            return item.first != Op24::Pass && item.first != Op24::Draw && remove[item.second];
        });
    }
    const bool lights33_=Sprites4::enabled("NFS_REPLAY60_T10_LIGHTS");
    unsigned orphan33_=0;
    unsigned lightFrames33_=0,lightCars33_=0,lightLayers33_=0,lightVolume33_=0,lightStatic33_=0,lightProps33_=0;
    // Only an unambiguous emitter within a matched body's oriented bounds.
    // Do not require the same RGB or an active light at A for a new flash.
    bool vehicleLight33(Sprites4::V p,Sprites4::V& mid)const{
        const Vehicles27::Anchor* hit=nullptr;
        for(const auto& q:vehicles27_.anchors){
            if(q.wheel)continue;
            Center delta{p.x-q.from[0],p.y-q.from[1],p.z-q.from[2]};
            if(!(Vehicles27::sq(delta)<13.f &&
                 std::abs(Vehicles27::dot(q.axes[0],delta))<1.45f &&
                 std::abs(Vehicles27::dot(q.axes[1],delta))<2.15f &&
                 std::abs(Vehicles27::dot(q.axes[2],delta))<3.1f))continue;
            if(hit)return false;
            hit=&q;
        }
        if(!hit)return false;
        auto step=Vehicles27::sub(hit->to,hit->from);
        mid=p+Sprites4::V{step[0],step[1],step[2]};
        return true;
    }
    void planLights33(){
        using V=Sprites4::V;
        using Batch=Sprites4::Batch;
        auto& s=sprites4_;
        auto& b=s.frames[epoch30_&1];
        auto& a=s.frames[(epoch30_^1)&1];
        Sprites4::Camera ca,cb;
        if(!blend_frame_ || b.tick!=epoch30_ || a.tick+1!=b.tick ||
           !ca.load(cam_prev_.data()) || !cb.load(cam_cur_.data()))return;
        Batch* probe=nullptr;
        for(auto& q:b.draws)if(q.kind==Sprites4::Probe){
            if(probe)return;
            probe=&q;
        }
        if(!probe)return;
        auto center=[](const uint8_t* v){
            return (Sprites4::xyz(v)+Sprites4::xyz(v+28)+Sprites4::xyz(v+56)+Sprites4::xyz(v+84))*.25f;
        };
        auto world=[](const auto& cam,const Batch& d,V p){
            return cam.world({p.x*d.sx,p.y*d.sy,p.z});
        };
        std::vector<V> old;
        for(const auto& q:a.draws)if(q.kind==Sprites4::Glow)
            for(unsigned k=0;k+3<q.count && old.size()<1024;k+=4)
                old.push_back(world(ca,q,center(a.bytes.data()+q.offset+28*k)));
        struct Pair { V from,to; };
        std::vector<Pair> matched;
        auto shift=[&](Batch& q,unsigned k,V delta){
            const auto* src=b.bytes.data()+q.offset+28*k;
            auto* dst=s.edit(b,q)+28*k;
            for(unsigned i=0;i<112;i+=28)Sprites4::put(dst+i,Sprites4::xyz(src+i)+delta);
        };
        for(auto& q:b.draws)if(q.kind==Sprites4::Glow && q.sx==probe->sx && q.sy==probe->sy){
            for(unsigned k=0;k+3<q.count && matched.size()<1024;k+=4){
                const auto* v=b.bytes.data()+q.offset+28*k;
                const unsigned u=Sprites4::word(v+24),t=Sprites4::word(v+26);
                if(u%128!=64 || t%128!=64 || u>=4096 || t>=4096)continue;
                const unsigned slot=t/128*32+u/128;
                if(slot>=probe->count)continue;
                V p=center(v);
                if(!(p.z>1.f && p.z<500.f))continue;
                const V saved=Sprites4::xyz(b.bytes.data()+probe->offset+16*slot);
                if(!((p*(1.f-.5f/std::sqrt(p.len2()))-saved).len2()<.0004f))continue;
                V now=world(cb,q,p),mid{};
                const bool car=vehicleLight33(now,mid);
                bool prop=false;
                if(!car){
                    const auto nearOld=[&](V pos,float limit){
                        return std::any_of(old.begin(),old.end(),[&](V x){return (x-pos).len2()<limit;});
                    };
                    if(nearOld(now,.0004f))mid=now;
                    else if(props29_.falling && props29_.last==recs_[rec_cur_].frame){
                        // Require a real A light at the rigidly back-projected point.
                        for(const auto& body:props29_.links33){
                            const auto& y=body.second;
                            Center d{now.x-y[3][0],now.y-y[3][1],now.z-y[3][2]};
                            if(!(Props29::dot(d,d)<144.f))continue;
                            auto map=[&](const auto& pose){
                                Center pt=pose[3];
                                for(int j=0;j<3;++j){
                                    float c=Props29::dot(d,y[j]);
                                    for(int m=0;m<3;++m)pt[m]+=c*pose[j][m];
                                }
                                return V{pt[0],pt[1],pt[2]};
                            };
                            if(!nearOld(map(body.first),.01f))continue;
                            V candidate=map(Props29::rigidHalf(body.first,y));
                            if(prop && (candidate-mid).len2()>.0004f){prop=false;break;}
                            prop=true;mid=candidate;
                        }
                        if(!prop)continue;
                    }else continue;
                }
                V clip=(ca.project(mid)+cb.project(mid))*.5f;
                V g{clip.x/q.sx,clip.y/q.sy,clip.z};
                if(!(g.z>1.f && (g-p).len2()<900.f))continue;
                Sprites4::put(s.edit(b,*probe)+slot*16,g*(1.f-.5f/std::sqrt(g.len2())));
                shift(q,k,g-p);
                matched.push_back({p,g});
                if(car)++lightCars33_;else if(prop)++lightProps33_;else ++lightStatic33_;
            }
        }
        for(auto& q:b.draws)if(q.kind==Sprites4::Layer && q.sx==probe->sx && q.sy==probe->sy){
            for(unsigned k=0;k+3<q.count;k+=4){
                V p=center(b.bytes.data()+q.offset+28*k);
                auto it=std::find_if(matched.begin(),matched.end(),[&](const Pair& m){
                    return (m.from-p).len2()<.000025f;
                });
                if(it!=matched.end()){
                    shift(q,k,it->to-it->from);++lightLayers33_;
                }else if(p.z>1.f && p.z<120.f){
                    // A flash may only own a halo, without a probe sprite.
                    // Restrict to flat emitter quads inside a single matched car.
                    const auto* src=b.bytes.data()+q.offset+28*k;
                    bool flat=true;
                    for(unsigned i=0;i<112;i+=28)
                        if(!(std::abs(Sprites4::xyz(src+i).z-p.z)<.01f))flat=false;
                    V mid{};
                    if(!flat || !vehicleLight33(world(cb,q,p),mid))continue;
                    V clip=(ca.project(mid)+cb.project(mid))*.5f;
                    V g{clip.x/q.sx,clip.y/q.sy,clip.z};
                    if(!(g.z>1.f && (g-p).len2()<100.f))continue;
                    shift(q,k,g-p);++orphan33_;
                }
            }
        }
    }
    // Both the colour and depth strip must consume the same edited bytes.
    // A strip can grow or rotate in the VB ring. Never pair by vertex ordinal across ticks.
    void planStrips33(Tape24& p){
        if(stripTick33_!=epoch30_ || !blend_frame_)return;
        for(auto& a:strips33data_){
            if(a.draw>=p.draws.size() || !p.draws[a.draw].strip33 ||
               !colorStrip33(p.draws[a.draw].shader[0],p.draws[a.draw].shader[1]))continue;
            for(const auto& b:strips33data_){
                if(b.draw>=p.draws.size() || !p.draws[b.draw].strip33 ||
                   !depthStrip33(p.draws[b.draw].shader[0],p.draws[b.draw].shader[1]) ||
                   a.base!=b.base || a.bytes!=b.bytes)continue;
                ++stripPairs33_;
                unsigned tips=0;
                for(size_t at=0;at<a.bytes.size();at+=28){
                    auto* v=a.bytes.data()+at;
                    if(Sprites4::word(v+12) || Sprites4::word(v+14))continue; // age zero only
                    auto pt=Sprites4::xyz(v);
                    const Vehicles27::Anchor* hit=nullptr;
                    for(const auto& q:vehicles27_.anchors){
                        if(!q.wheel)continue;
                        float x=pt.x-q.from[0],z=pt.z-q.from[2],drop=q.from[1]-pt.y;
                        if(!(drop>.08f && drop<.95f && x*x+z*z<.04f))continue;
                        if(hit){hit=nullptr;break;}
                        hit=&q;
                    }
                    if(!hit)continue;
                    auto step=Vehicles27::sub(hit->to,hit->from);
                    if(!(Vehicles27::sq(step)>.000001f && Vehicles27::sq(step)<4.f))continue;
                    Sprites4::put(v,pt+Sprites4::V{step[0],step[1],step[2]});
                    ++tips;
                }
                if(tips){
                    stripTips33_+=tips;
                    for(unsigned i:{a.draw,b.draw}){
                        p.draws[i].spriteOffset4=unsigned(sprites4_.output.size());
                        p.draws[i].spriteSize4=unsigned(a.bytes.size());
                    }
                    sprites4_.output.insert(sprites4_.output.end(),a.bytes.begin(),a.bytes.end());
                }
                break;
            }
        }
    }
    void planSprites4(Tape24& p) {
        sprites4_.prepare(epoch30_,cam_prev_.data(),cam_cur_.data());
        if(lights33_)planLights33();
        if(strips33_)planStrips33(p);
        const auto& bytes=sprites4_.output;
        if (bytes.empty()) return;
        // An immutable, tape-owned buffer separate from the guest snapshot.
        // No aliasing between draws, even for overlapping guest descriptors.
        auto scratch=[device_ newBufferWithBytes:bytes.data() length:bytes.size() options:MTLResourceStorageModeShared];
        if (!scratch || !scratch.gpuAddress) return;
        p.sprites4=scratch;
        for (const auto& q : sprites4_.frames[epoch30_&1].draws) {
            if (q.output==~0u || q.draw>=p.draws.size()) continue;
            auto& d=p.draws[q.draw];
            d.spriteOffset4=q.output;
            d.spriteSize4=q.count*q.stride;
        }
    }

    void prepare24(bool admitted) {
        stage23_ = 2;
        send24_ = false;
        if (!admitted) return;
        if (totals24_->disabled.load() || totals24_->busy.load()) {
            ++report24_.pressure;
            gate23_.stop();
            return;
        }
        if (!tape24_ || streamDirty24_ || tape24_->failed || tape24_->scans != 1 || tape24_->draws.empty() ||
            !new_tv_scan_ || !scan_[0] || recs_[rec_cur_].overflow || recs_[rec_cur_^1].overflow) {
            ++report24_.invalid;
            ++report24_.invState;
            if (!tape24_) ++report24_.invNoTape;
            else if (streamDirty24_) ++report24_.invStream;
            else if (tape24_->failed) {
                ++report24_.invFailed;
                if (tape24_->failReason == 1) ++report24_.invFailTiming;
                else if (tape24_->failReason == 2) ++report24_.invFailOmit;
                else if (tape24_->failReason == 3) ++report24_.invFailChunk;
                else if (tape24_->failReason == 4) ++report24_.invFailCap;
            } else if (tape24_->scans != 1) ++report24_.invScans;
            else if (tape24_->draws.empty()) ++report24_.invEmpty;
            else if (!new_tv_scan_ || !scan_[0]) ++report24_.invNoScan;
            else ++report24_.invOverflow;
            return;
        }
        auto& p = *tape24_;
        bool inPass = false;
        for (auto* pass : p.passes) if (!pass) { ++report24_.invalid; ++report24_.invNullPass; return; }
        for (const auto& cp : p.copies) if (!cp.from) { ++report24_.invalid; ++report24_.invNullCopy; return; }
        for (auto [op,i] : p.ops) {
            if (op == Op24::Draw) {
                if (!inPass) { ++report24_.invalid; ++report24_.invOutOfPass; return; }
            } else inPass = op == Op24::Pass;
        }
        const double wall = now_seconds(), cpu = thread_cpu_seconds();
        const bool valid = layout24(p);
        report24_.layout += (now_seconds()-wall)*1000;
        if (!valid) { ++report24_.invalid; ++report24_.invLayout; return; }
        start_blend_replay();
        const double apply = thread_cpu_seconds();
        const bool selected = select24(p);
        if (selected && (sprites4_.lights || sprites4_.dust || strips33_) && cam_state_) planSprites4(p);
        if (selected && (mips30_ || filters30_ || mask30_)) reuse30(p);
        if (selected && (stores30_ || transient30_ || blits30_)) optimize30(p);
        report23_.apply += (thread_cpu_seconds()-apply)*1000;
        planned23_ = (thread_cpu_seconds()-cpu)*1000;
        report23_.select += planned23_;
        ++report23_.attempts;
        if (!selected) { ++report24_.invalid; ++report24_.invSelect; return; }
        const double spent = std::max(planned23_, (now_seconds()-wall)*1000);
        if (budget23_ && gate23_.overAfterSelection(real23_ + spent + priorPresent23_,
                gate23_.predictedGpu + std::max(0., double(bytes24_) / 1.e7 - snapshot24_))) {
            ++report23_.veto;
            gate23_.stop();
            return;
        }
        send24_ = true;
    }
    // Called after the slot's B has been submitted. Only this thread ever
    // changes slots or accesses guest mappings. The final real fence includes
    // the private snapshot, never the optional command buffer.
    bool submit24(PresentSlot& slot, id<MTLTexture> realOutput, bool scaled) {
        const double start = now_seconds();
        auto p = std::move(tape24_);
        if (!p) return false;
        if (!slot.scan24 || slot.scan24.width != scan_[0].width || slot.scan24.height != scan_[0].height ||
            slot.scan24.pixelFormat != scan_[0].pixelFormat || slot.scan24.usage != scan_[0].usage) {
            MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:scan_[0].pixelFormat
                width:scan_[0].width height:scan_[0].height mipmapped:NO];
            desc.usage = scan_[0].usage;
            desc.storageMode = MTLStorageModePrivate;
            slot.scan24 = [device_ newTextureWithDescriptor:desc];
            slot.view24 = nil;
            slot.extra = nil;
        }
        if (!slot.scan24) return false;
        p->scan = slot.scan24;
        id<MTLTexture> input = display_values(slot.scan24, slot.view24);
        if (input.pixelFormat != realOutput.pixelFormat) {
            ++totals24_->rejected;
            return false;
        }
        if (!scaled) {
            slot.extra = input; // real used the sampler too
        } else {
            // Match the CP's actual output (including cap, aspect, rounding and usage).
            // One private destination per slot, written directly by the worker.
            ++report24_.requestedFX;
#if __has_include(<MetalFX/MetalFX.h>)
            if (!slot.extra || slot.extra.width != realOutput.width || slot.extra.height != realOutput.height ||
                slot.extra.pixelFormat != realOutput.pixelFormat || slot.extra.usage != realOutput.usage)
                slot.extra = make_private_tex(device_, realOutput.pixelFormat, uint32_t(realOutput.width),
                                              uint32_t(realOutput.height), realOutput.usage);
            if (!slot.extra) { ++totals24_->rejected; return false; }
#else
            return false;
#endif
        }
        if (bytes24_ && (!slot.heap24 || slot.heap24.length < bytes24_)) {
            const NSUInteger len = (bytes24_ + 0xfffff) & ~NSUInteger(0xfffff);
            slot.heap24 = [device_ newBufferWithLength:len options:MTLResourceStorageModePrivate];
        }
        if (p->staging && (!slot.scratch24 || slot.scratch24.length < p->staging))
            slot.scratch24 = [device_ newBufferWithLength:p->staging options:MTLResourceStorageModePrivate];
        if ((bytes24_ && !slot.heap24) || (p->staging && !slot.scratch24)) return false;
        p->heap = slot.heap24;
        p->scratch = slot.scratch24;
        if (bytes24_) {
            if (!p->heap.gpuAddress || (p->heap.gpuAddress & 3)) return false;
            stage23_ = 3;
            // Guest mappings are untracked. Order any earlier GPU stream-out
            // producer explicitly, even when it belonged to an earlier flush.
            if (streamVersion24_) [cmd() encodeWaitForEvent:streamEvent24_ value:streamVersion24_];
            if (!gather30_ || !gather30(p->heap)) {
                if (gather30_) ++fallbacks30_;
                auto blit = blit_encoder("async guest snapshot");
                if (!blit) { stage23_ = 2; return false; }
                for (const auto& s : spans24_) {
                    id<MTLBuffer> from = guest_[s.region].buffer;
                    [blit copyFromBuffer:from sourceOffset:s.lo-from.gpuAddress toBuffer:p->heap
                       destinationOffset:s.at size:s.hi-s.lo];
                }
            }
            flush();
            stage23_ = 2;
        }
        worker24_.start();
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        if (!cb) return false;
        auto result = std::make_shared<Result24>();
        auto totals = totals24_;
        auto sample = gpu23_;
        auto ub = union_;
        totals->busy.store(true);
        // Optional isolated GPU timing. Reserve both positions before handing off.
        id<MTLCommandBuffer> probe = scaled && timeSpatial28_ ? [queue_ commandBuffer] : nil;
        const bool split = probe != nil;
        sample->pending += split ? 2 : 1;
        sample->replay = true;
        auto complete = ^(id<MTLCommandBuffer> done, bool last) {
            // Holding the packet pins index allocation leases through GPU use.
            (void)p->leases.size();
            const double s = done.GPUEndTime - done.GPUStartTime;
            const bool ok = done.status == MTLCommandBufferStatusCompleted;
            if (ok && s > 0 && s < 1) {
                totals->gpu += uint64_t(s*1e9);
                std::lock_guard lock(ub->m);
                if (last && result->scaled.load()) {
                    ++totals->scaled;
                    if (split) { ++totals->timed; totals->seconds += s; }
                }
                const double a = std::max(done.GPUStartTime, ub->last_end);
                if (done.GPUEndTime > a) ub->total += done.GPUEndTime-a;
                ub->last_end = std::max(ub->last_end,done.GPUEndTime);
            } else {
                ++totals->errors;
                if (!ok) totals->disabled.store(true);
            }
            sample->finish(1,s,ok);
            if (last) {
                ++totals->completed;
                totals->busy.store(false);
            }
        };
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { complete(done, !split); }];
        if (split) [probe addCompletedHandler:^(id<MTLCommandBuffer> done) { complete(done, true); }];
        slot.ticket24 = result;
        // enqueue reserves this position even if another thread commits
        // the next tick first. The CP's submitted_/completed_ stay unchanged.
        submitted30_.add(p->changes30);
        [cb enqueue];
        if (split) [probe enqueue];
        worker24_.submit({std::move(p), result, totals, cb, probe, scaled ? input : nil, scaled ? slot.extra : nil});
        ++report24_.sent;
        ++replay60_count_;
        ++extra_presents_;
        report24_.bytes += bytes24_;
        report24_.spans += spans24_.size();
        report24_.copy += (now_seconds()-start)*1000;
        return true;
    }
    void log24(double elapsed) {
        if (gather30_) {
            std::fprintf(stderr, "nfs: t30 snapshot dispatch %llu fallback %llu ranges %llu MB %.2f\n",
                (unsigned long long)gathers30_, (unsigned long long)fallbacks30_,
                (unsigned long long)ranges30_, double(bytes30_)/1e6);
            gathers30_ = fallbacks30_ = ranges30_ = bytes30_ = 0;
        }
        if (mips30_ || filters30_ || mask30_) {
            std::fprintf(stderr, "nfs: t30 submitted G mips %d skipped %llu filters %d skipped %llu "
                "mask %d skipped %llu reflections %d\n", mips30_, (unsigned long long)submitted30_.mips,
                filters30_, (unsigned long long)submitted30_.filters, mask30_,
                (unsigned long long)submitted30_.mask, probes26_);
        }
        if (slices30_ || stores30_ || transient30_ || blits30_ || present30_ || times30_ ||
            mips30_ || filters30_ || mask30_) {
            const auto& x = submitted30_;
            std::fprintf(stderr, "nfs: t30 cube %d removed %llu/%llu guest-Mpix %.2f | submitted G "
                "stores %d dropped %llu memoryless %d replaced %llu blits %d repeat %llu dead %llu | "
                "present %d full %llu Gtimes %d\n", slices30_, (unsigned long long)slicesCut30_,
                (unsigned long long)slicesSeen30_, double(slicePixels30_)/1e6, stores30_,
                (unsigned long long)x.stores, transient30_, (unsigned long long)x.transient,
                blits30_, (unsigned long long)x.repeated, (unsigned long long)x.dead, present30_,
                (unsigned long long)covers30_.exchange(0), times30_);
            submitted30_ = {};
            slicesSeen30_ = slicesCut30_ = slicePixels30_ = 0;
        }
        if (stats23_) {
            encodeWait24_.report("replay-ticket");
            drawableWait24_.report("nextDrawable");
            if (pool24_) std::fprintf(stderr, "nfs: tape capacity reused %llu/%llu\n",
                (unsigned long long)poolHits24_, (unsigned long long)poolRequests24_);
            poolHits24_ = poolRequests24_ = 0;
        }
        const auto& r = report24_;
        const auto& s = report23_;
        const double n = std::max(1u, s.ticks), a = std::max(1u, s.attempts);
        const auto done = totals24_->completed.exchange(0);
        const double k = 1.e-6/std::max<uint64_t>(1,done);
        const double sent = std::max<uint64_t>(1,r.sent);
        const uint64_t gpuNs = totals24_->gpu.exchange(0);
        double old = gpu_busy_seconds_.load();
        while (!gpu_busy_seconds_.compare_exchange_weak(old,old+gpuNs*1.e-9)) {}
        std::fprintf(stderr,"nfs: t24 real %.2f/s queued %.2f/s completed %.2f/s skipped %u invalid %llu occupied %llu "
            "no-slot %llu CP-ms/tick %.2f capture %.3f layout/attempt %.3f snapshot-encode/job %.3f "
            "worker CPU %.2f wall %.2f GPU %.2f snapshot-GPU %.2f ms %.2f MB %.0f spans errors %llu\n",
            s.ticks/elapsed, r.sent/elapsed, done/elapsed, s.skipped, (unsigned long long)r.invalid,
            (unsigned long long)r.pressure, (unsigned long long)r.late,
            (s.real+s.select+s.present)/n, r.capture/n, r.layout/a, r.copy/sent,
            totals24_->cpu.exchange(0)*k, totals24_->wall.exchange(0)*k, gpuNs*k,
            s.snapshot/std::max(1u,s.pairs), r.bytes/sent/1.e6, r.spans/sent,
            (unsigned long long)totals24_->errors.exchange(0));
        if (r.invalid) {
            std::fprintf(stderr,
                "nfs: t24 invalid-reasons total=%llu state=%llu"
                "(noTape=%llu stream=%llu failed=%llu[time=%llu omit=%llu chunk=%llu cap=%llu] "
                "scans=%llu empty=%llu noScan=%llu overflow=%llu) "
                "nullPass=%llu nullCopy=%llu outOfPass=%llu layout=%llu select=%llu\n",
                (unsigned long long)r.invalid, (unsigned long long)r.invState,
                (unsigned long long)r.invNoTape, (unsigned long long)r.invStream,
                (unsigned long long)r.invFailed, (unsigned long long)r.invFailTiming,
                (unsigned long long)r.invFailOmit, (unsigned long long)r.invFailChunk,
                (unsigned long long)r.invFailCap, (unsigned long long)r.invScans,
                (unsigned long long)r.invEmpty, (unsigned long long)r.invNoScan,
                (unsigned long long)r.invOverflow, (unsigned long long)r.invNullPass,
                (unsigned long long)r.invNullCopy, (unsigned long long)r.invOutOfPass,
                (unsigned long long)r.invLayout, (unsigned long long)r.invSelect);
        }
        if (spatial_requested_) {
            std::lock_guard lock(union_->m);
            const auto samples = totals24_->timed;
            std::fprintf(stderr, "nfs: t28 spatial real-encoded %llu/%llu G-complete %llu/%llu rejected %llu "
                         "G-FX-GPU-ms %.3f samples %llu direct-real %llu\n",
                         (unsigned long long)r.realFX, (unsigned long long)r.realSlots,
                         (unsigned long long)totals24_->scaled.exchange(0), (unsigned long long)r.requestedFX,
                         (unsigned long long)totals24_->rejected.exchange(0),
                         samples ? totals24_->seconds * 1000 / samples : -1., (unsigned long long)samples,
                         (unsigned long long)r.directReal);
            totals24_->timed = 0;
            totals24_->seconds = 0;
        }
        report24_ = {};
    }
    std::array<PresentSlot, 3> slots_{};
    std::deque<int> ready_slots_;
    std::mutex present_mutex_;
    std::condition_variable present_cv_;
    std::thread present_thread_;
    bool present_stop_ = false;
    uint32_t present_slot_next_ = 0;
    std::atomic<uint64_t> present_dropped_{0};

    void show_on_drawable(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable, id<MTLTexture> image) {
        const uint32_t w = static_cast<uint32_t>(drawable.texture.width), h = static_cast<uint32_t>(drawable.texture.height);
#if __has_include(<MetalFX/MetalFX.h>)
        if (gpu1080_blit_present_ && image && w && h && sharpness_ == 0 && fill_mode_ == 0 &&
            layer_.opaque && !drawable.texture.framebufferOnly &&
            image.width == w && image.height == h && image.pixelFormat == drawable.texture.pixelFormat &&
            blit_copy_2d(cb, image, drawable.texture, w, h)) {
            host::note_picture({0, 0, int(w), int(h)}, w, h);
            gpu1080_blit_present_hits_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
#endif
        if (gpu1080_blit_present_ && image) {
            gpu1080_blit_present_fallbacks_.fetch_add(1, std::memory_order_relaxed);
        }
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = drawable.texture;
        const MTLViewport vp30 = image ? picture_viewport(w, h, image) : MTLViewport{};
        // present_vs covers the viewport. Keep the clear for bars and blank frames.
        const bool cover30 = (present30_ || hd60_tiles_) && image && w && h && vp30.originX <= 0 && vp30.originY <= 0 &&
                             vp30.originX + vp30.width >= w && vp30.originY + vp30.height >= h;
        rp.colorAttachments[0].loadAction = cover30 ? MTLLoadActionDontCare : MTLLoadActionClear;
        if (cover30) {
            ++covers30_;
            if (hd60_tiles_) hd60_present_dontcare_.fetch_add(1, std::memory_order_relaxed);
        }
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        if (image) {
            [e setViewport:vp30];
            [e setRenderPipelineState:present_pipeline_];
            [e setFragmentTexture:image atIndex:0];
            [e setFragmentSamplerState:present_sampler_ atIndex:0];
            [e setFragmentBytes:&sharpness_ length:sizeof(sharpness_) atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [e endEncoding];
    }

    // Require an exact full-viewport output. Leave letterbox/crop, smaller
    // output caps and the existing sharpen pass on the ordinary CP path.
    static bool panel_full(uint32_t sw, uint32_t sh, uint32_t w, uint32_t h,
                           bool stretch, uint32_t cap) {
        return sw && sh && w > sw && h > sh && !(w & 1u) && !(h & 1u) &&
               (!cap || cap >= h) && (stretch || uint64_t(w) * sh == uint64_t(h) * sw);
    }

#if __has_include(<MetalFX/MetalFX.h>)
    // Presenter only. These scalers never share mutable state with the CP.
    Spatial28 panel_fx_, panel_fallback_;
    id<MTLTexture> panel_temp_ = nil;

    bool panel_encode(id<MTLCommandBuffer> cb, id<CAMetalDrawable> d, const PresentSlot& slot) {
        if (@available(macOS 13.0, *)) {
            id<MTLTexture> src = slot.real, dst = d.texture;
            const uint32_t w = slot.panel_w, h = slot.panel_h;
            if (dst && dst.width == w && dst.height == h && !dst.framebufferOnly &&
                dst.storageMode == MTLStorageModePrivate && layer_.opaque) {
                panel_fx_.prepare(device_, src, w, h, dst.pixelFormat);
                // encode also checks the scaler's required output texture usage.
                if (panel_fx_.encode(cb, src, dst)) {
                    host::note_picture({0, 0, int(w), int(h)}, w, h);
                    return true;
                }
            }
            // Resize or unsupported drawable usage/format. Still run spatial
            // into a private texture, then present with the normal sampler (or 1:1 blit).
            const MTLPixelFormat fallbackFmt = (gpu1080_blit_present_ && dst && !dst.framebufferOnly &&
                                                sharpness_ == 0 && fill_mode_ == 0 && layer_.opaque &&
                                                dst.width == w && dst.height == h)
                                                   ? dst.pixelFormat : src.pixelFormat;
            if (panel_fallback_.prepare(device_, src, w, h, fallbackFmt)) panel_temp_ = nil;
            if (panel_fallback_.scaler) {
                if (!panel_temp_) panel_temp_ = make_private_tex(device_, fallbackFmt, w, h,
                    panel_fallback_.scaler.outputTextureUsage | MTLTextureUsageShaderRead);
                if (panel_temp_ && panel_fallback_.encode(cb, src, panel_temp_)) {
                    show_on_drawable(cb, d, panel_temp_);
                    return false;
                }
            }
        }
        ++panel_sampler_;
        show_on_drawable(cb, d, slot.real);
        return false;
    }
#endif
    uint64_t panel_probe_ = 0;
    uint64_t panel_shown_ = 0, panel_hits_ = 0, panel_deferred_ = 0, panel_sampler_ = 0;

    // Self-healing watchdog (caller holds present_mutex_): if a committed present CB already
    // finished (or the GPU is idle >250 ms after commit), reclaim the slot so pacing can never stall.
    // Never touches a slot still queued in ready_slots_ or legitimately blocked in nextDrawable().
    bool reclaim_stale_slots_locked() {
        const double now = now_seconds();
        const uint64_t done_submit = completed_.load();
        bool reclaimed = false;
        for (int k = 0; k < 3; ++k) {
            PresentSlot& s = slots_[k];
            if (!s.busy || !s.cb_committed) continue;
            if (std::find(ready_slots_.begin(), ready_slots_.end(), k) != ready_slots_.end()) continue;
            const bool cb_done = s.pres_cb != nil &&
                (s.pres_cb.status == MTLCommandBufferStatusCompleted || s.pres_cb.status == MTLCommandBufferStatusError);
            const bool idle_stuck = s.render_submit != 0 && done_submit >= s.render_submit && (now - s.busy_since) > 0.25;
            if (!cb_done && !idle_stuck) continue;
            const double age_ms = (now - s.busy_since) * 1000.0;
            ++s.gen;
            s.busy = false;
            s.cb_committed = false;
            s.pres_cb = nil;
            ++pres_pace_reclaimed_;
            reclaimed = true;
            static double last_warn = 0.0;
            if (now - last_warn >= 5.0) {
                last_warn = now;
                std::fprintf(stderr, "nfs: pres_pacing: reclaimed stale slot %d (cb_done=%d idle_stuck=%d age=%.0f ms)\n",
                             k, int(cb_done), int(idle_stuck), age_ms);
            }
        }
        return reclaimed;
    }

    void present_loop() {
        CpuScope cpuScope("nfs present");
        cafe_set_thread_qos("nfs present", CafeThreadQos::kUserInteractive);
        // Capture ONLY `this`: every per-frame value (`slot_idx`, `slot_gen`, `counts`) MUST be passed
        // by value so Objective-C blocks inside `show` never capture stack references from `for (;;)`
        // that get overwritten by the next loop iteration (which leaked `slots_[i].busy = true` forever).
        const auto show = [this](int slot_idx, uint64_t slot_gen, id<MTLTexture> image, bool generated, bool last,
                                 std::shared_ptr<Shown> counts) {
            PresentSlot& slot = slots_[slot_idx];
            const bool time_acq = stats23_ || n60_present_;
            const double acquireStart = time_acq ? now_seconds() : 0;
            id<CAMetalDrawable> d = [layer_ nextDrawable];
            if (time_acq) {
                const double acqDt = now_seconds() - acquireStart;
                if (stats23_) {
                    drawableWait24_.add(acqDt);
                    if (!d) ++drawableWait24_.missing;
                }
                if (n60_present_) {
                    if (acqDt > 0.0) pres_drawable_wait_ns_.fetch_add(static_cast<uint64_t>(acqDt * 1e9), std::memory_order_relaxed);
                    pres_drawable_calls_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            // If nextDrawable blocked and another tick arrived, spend
            // this drawable on the real image and retire this slot.
            if ((budget23_ || async24_) && generated && d) {
                std::lock_guard lock(present_mutex_);
                if (!ready_slots_.empty()) {
                    image = slot.real;
                    generated = false;
                    last = true;
                    ++late23_;
                }
            }
            const bool use_ded_queue = pres_ded_queue_ && present_queue_ != nil && present_event_ != nil && slot.ready_event != 0;
            id<MTLCommandBuffer> cb = [use_ded_queue ? present_queue_ : queue_ commandBuffer];
            if (cb == nil) {
                if (last) {
                    std::lock_guard lock(present_mutex_);
                    if (slots_[slot_idx].gen == slot_gen) {
                        slots_[slot_idx].busy = false;
                        slots_[slot_idx].cb_committed = false;
                        slots_[slot_idx].pres_cb = nil;
                    }
                    present_cv_.notify_all();
                }
                return last;
            }
            if (use_ded_queue) {
                [cb encodeWaitForEvent:present_event_ value:slot.ready_event];
                pres_ded_queue_submitted_.fetch_add(1, std::memory_order_relaxed);
            }
            if (d) {
                bool direct_panel = false;
#if __has_include(<MetalFX/MetalFX.h>)
                if (slot.panel_w && !generated) {
                    ++panel_deferred_;
                    direct_panel = panel_encode(cb, d, slot);
                } else
#endif
                {
                    show_on_drawable(cb, d, image);
                }
                if (panel_times_ && n60_present_ && !replay60_ && !interp_requested_ && ++panel_probe_ % 90 == 1)
                    timeOutput30(cb, direct_panel ? "panel-direct-FX" :
                                     (slot.panel_w ? "panel-fallback" : "panel-present"));
                if (panel_enabled()) {
                    panel_hits_ += direct_panel;
                    if (slot.panel_w) {
                        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                            if (done.status == MTLCommandBufferStatusError)
                                std::fprintf(stderr, "nfs: n60_panel: GPU error %s\n",
                                             done.error.localizedDescription.UTF8String);
                        }];
                    }
                    if (++panel_shown_ % 300 == 1)
                        std::fprintf(stderr, "nfs: n60_panel: drawable=%ux%u input=%ux%u encoded=%llu "
                                     "deferred=%llu direct=%llu samplerFallback=%llu\n",
                                     unsigned(d.texture.width), unsigned(d.texture.height),
                                     unsigned(image.width), unsigned(image.height),
                                     (unsigned long long)panel_shown_, (unsigned long long)panel_deferred_,
                                     (unsigned long long)panel_hits_, (unsigned long long)panel_sampler_);
                }
                if (output30_ && ++shows30_[generated ? 1 : 0] % 90 == 1)
                    timeOutput30(cb, generated ? "G-present" : "B-present");
                if (counts) {
                    [d addPresentedHandler:^(id<MTLDrawable> x) {
                        if (x.presentedTime > 0) {
                            (generated ? counts->generated : counts->real).fetch_add(1);
                            counts->presented(x.presentedTime);
                        }
                    }];
                }
                [cb presentDrawable:d];
            }
            if (last) {
                {
                    std::lock_guard lock(present_mutex_);
                    if (slots_[slot_idx].gen == slot_gen) {
                        slots_[slot_idx].pres_cb = cb;
                        slots_[slot_idx].cb_committed = true;
                    }
                }
                [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    const double s = done.GPUEndTime - done.GPUStartTime;
                    if (s > 0.0 && s < 1.0) {
                        pres_gpu_ns_.fetch_add(static_cast<uint64_t>(s * 1e9), std::memory_order_relaxed);
                        pres_gpu_samples_.fetch_add(1, std::memory_order_relaxed);
                    }
                    std::lock_guard lock(present_mutex_);
                    if (slots_[slot_idx].gen == slot_gen) {
                        slots_[slot_idx].busy = false;
                        slots_[slot_idx].cb_committed = false;
                        slots_[slot_idx].pres_cb = nil;
                    }
                    present_cv_.notify_all();
                }];
            }
            [cb commit];
            return last;
        };
        for (;;) {
            int i;
            uint64_t gen;
            {
                std::unique_lock lock(present_mutex_);
                present_cv_.wait(lock, [&] { return present_stop_ || !ready_slots_.empty(); });
                if (present_stop_) return;
                i = ready_slots_.front();
                ready_slots_.pop_front();
                gen = slots_[i].gen;
            }
            PresentSlot& slot = slots_[i];
            auto counts = shown_;
            bool showExtra = slot.hasExtra;
            if (showExtra && slot.ticket24) {
                // Presenter only. Never hold the slot mutex waiting for encoding.
                const double waitStart = stats23_ ? now_seconds() : 0;
                slot.ticket24->encoded.wait(0);
                if (stats23_) encodeWait24_.add(now_seconds() - waitStart);
                showExtra = slot.ticket24->encoded.load() > 0;
            }
            if ((budget23_ || async24_) && showExtra) {
                std::lock_guard lock(present_mutex_);
                if (!ready_slots_.empty()) { showExtra = false; ++late23_; }
            }
            // This is a long-lived std::thread without a Cocoa event loop.
            // Drain temporaries before requesting another display drawable.
            bool retired = false;
            if (showExtra) {
                @autoreleasepool { retired = show(i, gen, slot.extra, true, false, counts); }
            }
            if (!retired) {
                @autoreleasepool { show(i, gen, slot.real, false, true, counts); }
            }
        }
    }

    // Copies `image` into the slot's own texture (the sources are reused next frame).
    id<MTLTexture> slot_copy(id<MTLTexture> image, __strong id<MTLTexture>& keep) {
        if (!image) return nil;
        if (!keep || keep.width != image.width || keep.height != image.height || keep.pixelFormat != image.pixelFormat) {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:image.pixelFormat
                                                                                         width:image.width
                                                                                        height:image.height
                                                                                     mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModePrivate;
            keep = [device_ newTextureWithDescriptor:d];
        }
        if (!keep) return nil;
        auto blit = blit_encoder("present slot");
        if (!blit) return nil;
        [blit copyFromTexture:image toTexture:keep];
        return keep;
    }

    bool present_threaded(double dt, uint64_t after) {
        static const bool on = std::getenv("NFS_METAL_PRESENT_THREAD") != nullptr;
        const bool n60_only = n60_present_ && !(interp_requested_ || replay60_);
        if (!n60_only && ((!on && !budget23_ && !async24_) || !(interp_requested_ || replay60_))) return false; // (NFS_REPLAY60: its image as the extra one)
        if (!present_thread_.joinable()) present_thread_ = std::thread([this] { present_loop(); });
        // A free slot: with NFS_PRES_PACING=1, pace CP to GPU+presenter (never > max_inflight ahead,
        // never drop a rendered frame); otherwise keep existing non-blocking drop behavior.
        int i = -1;
        {
            std::unique_lock lock(present_mutex_);
            if (n60_only && pres_pacing_) {
                const auto busy_count = [&] {
                    int b = 0;
                    for (const auto& s : slots_) if (s.busy) ++b;
                    return b;
                };
                if (busy_count() > pres_max_inflight_) {
                    reclaim_stale_slots_locked();
                }
                if (busy_count() > pres_max_inflight_) {
                    const double wt0 = now_seconds();
                    const bool ok = present_cv_.wait_for(lock, std::chrono::milliseconds(50), [&] {
                        return present_stop_ || busy_count() <= pres_max_inflight_;
                    });
                    const double wdt = now_seconds() - wt0;
                    if (wdt > 0.0) pres_pace_wait_ns_ += static_cast<uint64_t>(wdt * 1e9);
                    ++pres_pace_waits_;
                    if (!ok) {
                        reclaim_stale_slots_locked();
                        if (busy_count() > pres_max_inflight_) ++pres_pace_timeouts_;
                    }
                }
            } else if (!budget23_ && !async24_ && !n60_only) present_cv_.wait_for(lock, std::chrono::milliseconds(40), [&] {
                for (auto& s : slots_) if (!s.busy) return true;
                return false;
            });
            for (int k = 0; k < 3 && i < 0; ++k) {
                const int c = (present_slot_next_ + k) % 3;
                if (!slots_[c].busy) i = c;
            }
            if (i < 0 && reclaim_stale_slots_locked()) {
                for (int k = 0; k < 3 && i < 0; ++k) {
                    const int c = (present_slot_next_ + k) % 3;
                    if (!slots_[c].busy) i = c;
                }
            }
            // Only discard slots still in the deque. A dequeued slot
            // belongs to the presenter until its last GPU read completes.
            if ((budget23_ || n60_only) && i < 0 && !ready_slots_.empty()) {
                i = ready_slots_.front();
                ready_slots_.pop_front();
                ++present_dropped_;
                if (n60_only) {
                    ++n60_present_dropped_;
                    ++n60_present_dropped_evict_;
                }
            }
            if (i >= 0) {
                slots_[i].busy = true;
                ++slots_[i].gen;
                slots_[i].busy_since = now_seconds();
                slots_[i].cb_committed = false;
                slots_[i].pres_cb = nil;
                slots_[i].render_submit = 0;
            }
        }
        if (i < 0) {
            ++present_dropped_;
            if (n60_only) {
                ++n60_present_dropped_;
                ++n60_present_dropped_busy_;
            }
            hd60_scan_target_ = nullptr;
            hd60_scan_tex_ = nil;
            flush();
            return true;
        }
        present_slot_next_ = (i + 1) % 3;
        uint32_t w = 0, h = 0;
        presentation_size(w, h);
        if (w && h && (layer_.drawableSize.width != w || layer_.drawableSize.height != h)) layer_.drawableSize = CGSizeMake(w, h);
        id<MTLTexture> extra = nil;
        if (replay60_) {
            if (replay_scan_valid_) extra = display_values(replay_scan_, replay_values_);
            replay_scan_valid_ = false;
        } else if (!n60_only) {
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
            if (@available(macOS 26.0, *)) {
                if (scan_[0]) extra = interpolate<NfsCameraSnapshot>(display_values(scan_[0], tv_values_), after, dt);
            }
#endif
        }
        PresentSlot& slot = slots_[i];
        if (extra) slot.extra = slot_copy(upscale(extra, w, h), slot.extra);
        else if (!budget23_ && !async24_) slot.extra = nil;
        slot.hasExtra = extra != nil && slot.extra != nil;
        if (n60_only) slot.ticket24.reset();
        __strong id<MTLTexture>& real_keep = slot.real;
        id<MTLTexture> scan_src = scan_[0];
        if (n60_only && hd60_scan_tex_ != nil) {
            scan_src = hd60_scan_tex_;
            hd60_scan_target_ = nullptr;
            hd60_scan_tex_ = nil;
            ++hd60_scan_elided_;
        }
        id<MTLTexture> realInput = display_values(scan_src, tv_values_);
        const bool direct = (async24_ && directReal28_) || (n60_only && hd60_metalfx_);
        // Never queue a pointer to the game's next writable target. The
        // existing slot_copy below snapshots the small input before flush.
        const bool defer = n60_only && panel_active() && panel_direct() && realInput &&
            panel_full(uint32_t(realInput.width), uint32_t(realInput.height), w, h, stretch_, output_cap_);
        slot.panel_w = defer ? w : 0;
        slot.panel_h = defer ? h : 0;
        id<MTLTexture> realOutput = defer ? realInput : upscale(realInput, w, h, direct ? &real_keep : nullptr);
        const bool scaled = realOutput != realInput;
        if (hd60_metalfx_ && scaled) {
            ++hd60_fx_frames_;
            if (direct) ++hd60_fx_direct_;
        }
        if (direct && scaled) {
            if (async24_) ++report24_.directReal;
        } else slot.real = slot_copy(realOutput, real_keep);
        if (defer && !slot.real) {
            ++n60_present_dropped_;
            ++present_dropped_;
            flush();
            std::lock_guard lock(present_mutex_);
            slot.busy = false;
            slot.cb_committed = false;
            slot.pres_cb = nil;
            present_cv_.notify_all();
            return true;
        }
        if (extra) ++extra_presents_;
        ++real_presents_;
        if (pre_hud_scan_valid_) dump_frame(pre_hud_scan_, "prehud");
        dump_frame(slot.real, "real");
        if (slot.hasExtra) dump_frame(slot.extra, "gen");
        slot.ready_event = 0;
        if (pres_ded_queue_ && n60_only && present_event_ != nil) {
            end_encoders();
            const uint64_t ev = ++present_event_val_;
            [cmd() encodeSignalEvent:present_event_ value:ev];
            slot.ready_event = ev;
        }
        last_present_submit_ = flush();
        if (async24_) {
            slot.ticket24.reset();
            ++report24_.realSlots;
            if (!slot.real) {
                // Never publish a black real image or pair a stale copy with a fresh replay.
                ++present_dropped_;
                std::lock_guard lock(present_mutex_);
                slot.busy = false;
                slot.cb_committed = false;
                slot.pres_cb = nil;
                present_cv_.notify_all();
                return true;
            }
            if (scaled) ++report24_.realFX;
            if (send24_) slot.hasExtra = submit24(slot, realOutput, scaled);
        }
        if (n60_only) ++n60_present_queued_;
        {
            std::lock_guard lock(present_mutex_);
            slots_[i].render_submit = last_present_submit_;
            ready_slots_.push_back(i);
        }        present_cv_.notify_all();
        return true;
    }

    void present() {
        struct PresentTimer {
            uint64_t* dst;
            double t0;
            PresentTimer(bool on, uint64_t* out) : dst(on ? out : nullptr), t0(on ? now_seconds() : 0.0) {}
            ~PresentTimer() {
                if (dst) {
                    const double dt = now_seconds() - t0;
                    if (dt > 0) *dst += static_cast<uint64_t>(dt * 1e9);
                }
            }
        } n60_present_timer(n60_times_, &n60_present_ns_);
        const double now = now_seconds(), dt = now - last_swap_time_;
        last_swap_time_ = now;
        if (dt > 0.005 && dt < 0.2) measured_period_ = 0.9 * measured_period_ + 0.1 * dt;
        const uint64_t after = last_swap_event_;
        last_swap_event_ = events_;
        const bool fresh_scan = new_tv_scan_;
        new_tv_scan_ = false;
        uint32_t w = 0, h = 0;
        presentation_size(w, h);
        const bool resized = layer_.drawableSize.width != w || layer_.drawableSize.height != h;
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
        if (resized || !fresh_scan) {
            interp_.seeded = false;
            interp_.reset = true;
        }
#endif
        if (!w || !h) return;
        if (resized) layer_.drawableSize = CGSizeMake(w, h);
        end_encoders();
        if ((budget23_ || async24_) && !fresh_scan) return;
        if (fresh_scan && present_threaded(dt, after)) return;
        materialize_hd60_scan(nullptr);
        double tp0 = now_seconds();
        id<CAMetalDrawable> first = [layer_ nextDrawable];
        double tp1 = now_seconds();
        present_wait_[0] += tp1 - tp0;
        if (!first) {
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
            interp_.seeded = false;
            interp_.reset = true;
#endif
            return;
        }
        id<MTLTexture> extra = nil;
        const double hz = host::window_refresh_rate();
        if (replay60_ && replay_scan_valid_ && fresh_scan && scan_[0]) extra = display_values(replay_scan_, replay_values_);
        replay_scan_valid_ = false;
        if (interp_requested_ && fresh_scan && scan_[0]) {
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
            if (@available(macOS 26.0, *)) {
                const double ti = now_seconds();
                extra = interpolate<NfsCameraSnapshot>(display_values(scan_[0], tv_values_), after, dt);
                present_wait_[1] += now_seconds() - ti;
            } else
#endif
            {
                static bool reported = false;
                if (!reported) std::fprintf(stderr, "ttt2: GPU: frame interpolation requires a macOS 26 SDK and runtime\n");
                reported = true;
            }
        }
        id<CAMetalDrawable> real = first;
        // TTT2_FPS can name a display mode. The two output slots divide one actual title frame.
        double period = frame_seconds_;
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
        static const bool explicit_period = std::getenv("NFS_METAL_FRAME_MS") != nullptr;
        if (interp_.fx && !explicit_period) {
            constexpr double base = 1001.0 / 60000.0;
            period = measured_period_ < base * 1.3 ? base : measured_period_;
        }
#endif
        if (extra) {
            const double t2 = now_seconds();
            id<CAMetalDrawable> second = [layer_ nextDrawable];
            present_wait_[2] += now_seconds() - t2;
            if (second) {
                real = second;
                draw_drawable(first, extra);
                if (replay60_) dump_frame(extra, "replay"); // (NFS_METAL_DUMP: next to the real "frame" image)
                queue_drawable(first, period * 0.5, hz, true);
                flush(); // submit the intermediate before scheduling the real image on the same queue
                ++extra_presents_;
            }
        }
        draw_drawable(real, display_values(scan_[0], tv_values_));
        dump_frame();
        queue_drawable(real, real == first ? period : period * 0.5, hz, false);
        const double tf = now_seconds();
        last_present_submit_ = flush();
        present_wait_[3] += now_seconds() - tf;
        present_wait_[4] += now_seconds() - tp0;
        ++real_presents_;
    }

    // NFS_METAL_DUMP=<dir>: the scan buffer as a 1280-wide BMP every 600 frames (checks without a screen grab).
    void dump_frame(id<MTLTexture> image = nil, const char* tag = "frame") {
        static const char* dir = std::getenv("NFS_METAL_DUMP");
        id<MTLTexture> scan = image ? image : scan_[0];
        if (dir == nullptr || scan == nil) return;
        static const uint64_t every = [] {
            const char* e = std::getenv("NFS_METAL_DUMP_EVERY"); // frames between dumps (diagnosis)
            return e ? std::max<uint64_t>(1, std::strtoull(e, nullptr, 10)) : 0;
        }();
        static const std::pair<uint64_t, uint64_t> range = [] { // NFS_METAL_DUMP_RANGE=a-b: every frame from a to b
            const char* e = std::getenv("NFS_METAL_DUMP_RANGE");
            uint64_t lo = 0, hi = 0;
            if (e) std::sscanf(e, "%llu-%llu", reinterpret_cast<unsigned long long*>(&lo), reinterpret_cast<unsigned long long*>(&hi));
            return std::make_pair(lo, hi);
        }();
        if (range.second) {
            if (frame_number_ < range.first || frame_number_ > range.second) return;
        } else if (every) {
            if (frame_number_ % every) return;
        } else if (frame_number_ % 600 != 300 && !(image && frame_number_ % 600 == 301)) return; // (301: a real/generated/real triple)
        const uint32_t w = 1280, h = static_cast<uint32_t>(1280.0 * scan.height / scan.width);
        if (dump_pipeline_ == nil) {
            NSError* error = nil;
            id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:kPresentSource]
                                                       options:nil
                                                         error:&error];
            MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"present_vs"];
            pd.fragmentFunction = [lib newFunctionWithName:@"present_fs"];
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            dump_pipeline_ = [device_ newRenderPipelineStateWithDescriptor:pd error:&error];
        }
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                     width:w
                                                                                    height:h
                                                                                 mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModeShared;
        id<MTLTexture> out = [device_ newTextureWithDescriptor:d];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = out;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> c = [queue_ commandBuffer];
        id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:dump_pipeline_];
        [e setFragmentTexture:scan atIndex:0];
        [e setFragmentSamplerState:present_sampler_ atIndex:0];
        const float no_sharpening = 0.0f;
        [e setFragmentBytes:&no_sharpening length:sizeof(no_sharpening) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        flush(); // (the frame's own work first: same queue, in order)
        [c commit];
        [c waitUntilCompleted];
        std::vector<uint8_t> px(size_t{w} * h * 4);
        [out getBytes:px.data() bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s_%05llu.bmp", dir, tag, static_cast<unsigned long long>(frame_number_));
        FILE* f = std::fopen(name, "wb");
        if (f == nullptr) return;
        const uint32_t row = w * 3, size = 54 + row * h;
        uint8_t hdr[54] = {'B', 'M'};
        const auto put = [&](int at, uint32_t v) { std::memcpy(hdr + at, &v, 4); };
        put(2, size); put(10, 54); put(14, 40); put(18, w); put(22, h);
        hdr[26] = 1; hdr[28] = 24; put(34, row * h);
        std::fwrite(hdr, 1, 54, f);
        std::vector<uint8_t> line(row);
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* src = px.data() + size_t{h - 1 - y} * w * 4;
            for (uint32_t x = 0; x < w; ++x) {
                line[x * 3] = src[x * 4 + 2];
                line[x * 3 + 1] = src[x * 4 + 1];
                line[x * 3 + 2] = src[x * 4];
            }
            std::fwrite(line.data(), 1, row, f);
        }
        std::fclose(f);
        if (const char* ta = std::getenv("NFS_METAL_DUMP_TARGET")) dump_depth_target(static_cast<uint32_t>(std::strtoul(ta, nullptr, 16)), dir);
        if (const char* tx = std::getenv("NFS_METAL_DUMP_TEXTURE")) {
            const uint32_t want = static_cast<uint32_t>(std::strtoul(tx, nullptr, 16));
            for (auto& [key, t] : textures_) {
                if (t->level_address[0] != want || t->texture == nil) continue;
                id<MTLTexture> img = t->direct != nil ? t->direct : t->texture;
                if (img.pixelFormat != MTLPixelFormatR16Unorm && img.pixelFormat != MTLPixelFormatR32Float) continue;
                const uint32_t w = static_cast<uint32_t>(img.width), h = static_cast<uint32_t>(img.height);
                const uint32_t bpp = img.pixelFormat == MTLPixelFormatR16Unorm ? 2 : 4;
                id<MTLBuffer> buf = [device_ newBufferWithLength:size_t{w} * h * bpp options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> c = [queue_ commandBuffer];
                id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
                [b copyFromTexture:img sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                          toBuffer:buf destinationOffset:0 destinationBytesPerRow:w * bpp destinationBytesPerImage:size_t{w} * h * bpp];
                [b endEncoding];
                [c commit];
                [c waitUntilCompleted];
                for (uint32_t part = 0; part < 3; ++part) {
                    double sum = 0, lo = 1e9, hi = -1e9;
                    const uint32_t y0 = h * part / 3, y1 = h * (part + 1) / 3;
                    for (uint32_t y = y0; y < y1; ++y) {
                        for (uint32_t x = 0; x < w; ++x) {
                            const size_t i = size_t{y} * w + x;
                            const double v = bpp == 2 ? static_cast<const uint16_t*>(buf.contents)[i] / 65535.0 : static_cast<const float*>(buf.contents)[i];
                            sum += v; lo = std::min(lo, v); hi = std::max(hi, v);
                        }
                    }
                    std::fprintf(stderr, "ttt2: gpu: texture %08X %ux%u fmt %u part %u: min %.4f max %.4f mean %.4f (loaded %llu)%c", want, w, h,
                                 (unsigned)img.pixelFormat, part, lo, hi, sum / (double(w) * (y1 - y0)), (unsigned long long)t->loaded, 10);
                }
            }
        }
        std::fprintf(stderr, "ttt2: gpu: dumped %s (scan %ux%u fmt %u)%c", name, static_cast<uint32_t>(scan.width),
                     static_cast<uint32_t>(scan.height), static_cast<uint32_t>(scan.pixelFormat), 10);
    }
    id<MTLRenderPipelineState> dump_pipeline_ = nil;
    std::array<const Target*, 8> draw_colors_{}; // the attachments of the draw binding textures
    const Target* draw_depth_ = nullptr;

    void dump_depth_target(uint32_t address, const char* dir) {
        const auto it = targets_by_addr_.find(address);
        if (it == targets_by_addr_.end()) return;
        for (Target* t : it->second) {
            if (t->depth) dump_depth(t, dir);
        }
    }
    void dump_depth(Target* t, const char* dir) {
        const uint32_t address = t->address;
        const uint32_t w = static_cast<uint32_t>(t->texture.width), h = static_cast<uint32_t>(t->texture.height);
        const uint32_t bpp = t->texture.pixelFormat == MTLPixelFormatDepth16Unorm ? 2u : 4u;
        id<MTLBuffer> buf = [device_ newBufferWithLength:size_t{w} * h * bpp options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> c = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
        id<MTLTexture> image = t->band_live ? shadow_atlas_ : t->texture;
        const NSUInteger y = t->band_live ? t->shadow_band * h : 0;
        [b copyFromTexture:image sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, y, 0)
                sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0 destinationBytesPerRow:w * bpp
                destinationBytesPerImage:size_t{w} * h * bpp options:MTLBlitOptionDepthFromDepthStencil];
        [b endEncoding];
        [c commit];
        [c waitUntilCompleted];
        std::vector<float> v(size_t{w} * h);
        for (size_t i = 0; i < v.size(); ++i) {
            if (bpp == 2) v[i] = static_cast<const uint16_t*>(buf.contents)[i] / 65535.0f;
            else v[i] = static_cast<const float*>(buf.contents)[i];
        }
        float lo = 1e9f, hi = -1e9f;
        double sum = 0;
        size_t at_one = 0;
        for (float x : v) { lo = std::min(lo, x); hi = std::max(hi, x); sum += x; at_one += x >= 0.99999f; }
        std::fprintf(stderr, "ttt2: gpu: depth %08X %ux%u: min %.5f max %.5f mean %.5f, %.1f%% at 1; written %llu ovw %llu pending clear %d%c",
                     address, w, h, lo, hi, sum / v.size(), 100.0 * at_one / v.size(), (unsigned long long)t->written,
                     (unsigned long long)t->overwritten, t->pending_clear ? 1 : 0, 10);
        char name[512];
        std::snprintf(name, sizeof(name), "%s/depth_%08X_%ux%u_%05llu.bmp", dir, address, w, h, static_cast<unsigned long long>(frame_number_));
        FILE* f = std::fopen(name, "wb");
        if (f == nullptr) return;
        const uint32_t row = (w * 3 + 3) & ~3u;
        uint8_t hdr[54] = {'B', 'M'};
        const auto put = [&](int at, uint32_t x) { std::memcpy(hdr + at, &x, 4); };
        put(2, 54 + row * h); put(10, 54); put(14, 40); put(18, w); put(22, h);
        hdr[26] = 1; hdr[28] = 24; put(34, row * h);
        std::fwrite(hdr, 1, 54, f);
        std::vector<uint8_t> line(row);
        const float span = hi > lo ? hi - lo : 1;
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const uint8_t g = static_cast<uint8_t>(255.0f * (v[size_t{h - 1 - y} * w + x] - lo) / span);
                line[x * 3] = line[x * 3 + 1] = line[x * 3 + 2] = g;
            }
            std::fwrite(line.data(), 1, row, f);
        }
        std::fclose(f);
    }
    id<MTLBuffer> depth_staging_ = nil;
    id<MTLBuffer> stencil_staging_ = nil;

    // ------------------------------------------------------------------ state
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandBuffer> cmd_ = nil;
    id<MTLRenderCommandEncoder> pass_ = nil;
    id<MTLBlitCommandEncoder> blit_ = nil;
    Attachments pass_targets_{}, last_logical_{};
    struct Growth { Attachments from, to; };
    std::vector<Growth> previous_growth_, frame_growth_;
    uint64_t pass_serial_ = 0, wide_kept_ = 0, wide_predicted_ = 0;
    uint64_t prediction_candidates_ = 0, prediction_fallbacks_ = 0;
    static bool enabled_pass_option(const char* name) {
        const char* v = std::getenv(name);
        return v && std::strcmp(v, "1") == 0;
    }
    const bool subset_on_ = !enabled_pass_option("NFS_METAL_NO_PASS_SUBSET");
    const bool predict_on_ = enabled_pass_option("NFS_METAL_PASS_PREDICT") || option("NFS_HD60_TILES");
    bool predicted_prefix_ = false, pass_mergeable_ = false;
    uint32_t pass_width_ = 0, pass_height_ = 0;
    id<MTLRenderPipelineState> bound_pipeline_ = nil;
    id<MTLDepthStencilState> bound_dss_ = nil;
    bool stream_out_pending_ = false;
    bool pass_writes_guest_ = false;
    uint64_t submitted_ = 0;
    std::atomic<uint64_t> completed_{0};
    std::mutex in_flight_mutex_;
    std::deque<std::pair<uint64_t, id<MTLCommandBuffer>>> in_flight_;
    uint64_t events_ = 1;
    uint64_t frame_number_ = 0;
    bool draws_on_ = true;

    float scale_ = 1, scale_x_ = 1, scale_y_ = 1;
    std::vector<std::unique_ptr<Target>> targets_;
    std::unordered_map<uint32_t, std::vector<Target*>> targets_by_addr_;
    std::unordered_map<uint64_t, std::unique_ptr<Texture>> textures_;
    std::unordered_map<uint32_t, std::vector<Texture*>> texture_pages_;
    std::unordered_map<uint64_t, id<MTLSamplerState>> samplers_;
    id<MTLTexture> null_texture_ = nil;
    id<MTLTexture> scan_[2] = {nil, nil};
    // MetalFX interpolation HUD layer (as the Vulkan path's pre_hud_image_): the TV target copied right before
    // the last run of flat draws (the HUD), cropped like the scan. Kill switch NFS_METALFX_INTERP_HUD=0.
    std::unordered_set<const Target*> tv_targets_;
    const Target* tv_active_ = nullptr;
    bool tv_scene_written_ = false, pre_hud_valid_ = false, pre_hud_scan_valid_ = false;
    id<MTLTexture> pre_hud_ = nil, pre_hud_scan_ = nil;
    bool pre_hud_wanted() const {
        static const bool on = [] { const char* e = std::getenv("NFS_METALFX_INTERP_HUD"); return !(e && e[0] == '0'); }();
        return on && interp_requested_;
    }

    shaderc_compiler_t compiler_ = nullptr;
    struct ProgramEntry {
        uint64_t hash;
        Program program;
        bool ok;
    };
    std::unordered_map<uint64_t, ProgramEntry> programs_;
    std::unordered_map<uint64_t, Shader*> shaders_;
    std::unordered_map<uint64_t, std::unique_ptr<Shader>> shaders_by_glsl_;
    std::unordered_map<uint64_t, id<MTLRenderPipelineState>> pipelines_;
    std::unordered_map<uint64_t, id<MTLDepthStencilState>> dss_;
    double compile_seconds_ = 0;
    const bool compactKeys_ = replay60_ && option23("NFS_REPLAY60_RAW_PSO") != 1;
    double prior_compile_ = 0, max_pipeline_ = 0;
    size_t prior_pipelines_ = 0;
    uint64_t savedCopies_ = 0, savedStores_ = 0;

    CAMetalLayer* layer_ = nil;
    id<MTLRenderPipelineState> present_pipeline_ = nil;
    id<MTLSamplerState> present_sampler_ = nil;
    // NFS_SHARPEN=0..1 (launcher "Sharpening"): RCAS strength in present_fs.
    const float sharpness_ = [] {
        const char* v = std::getenv("NFS_SHARPEN");
        return v && *v ? std::clamp(static_cast<float>(std::atof(v)), 0.0f, 1.0f) : 0.0f;
    }();
    // NFS_AA=fxaa (launcher "Anti-aliasing"): FXAA when the TV image is copied to the scan buffer.
    bool fxaa_ = [] {
        const char* v = std::getenv("NFS_AA");
        return v && std::strcmp(v, "fxaa") == 0;
    }();
    id<MTLComputePipelineState> fxaa_pipeline_ = nil;
    id<MTLSamplerState> fxaa_sampler_ = nil;
    uint64_t fxaa_passes_ = 0;

    // FXAA from `src` (its top-left width x height) into `dst`; false when not done (then copy as before).
    bool fxaa_copy(id<MTLTexture> src, id<MTLTexture> dst, uint32_t width, uint32_t height) {
        if (!fxaa_ || src == nil || dst == nil || src.textureType != MTLTextureType2D ||
            !(dst.usage & MTLTextureUsageShaderWrite)) return false;
        if (fxaa_pipeline_ == nil) {
            NSError* error = nil;
            id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:kPresentSource]
                                                       options:nil error:&error];
            id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"fxaa_cs"] : nil;
            fxaa_pipeline_ = fn ? [device_ newComputePipelineStateWithFunction:fn error:&error] : nil;
            if (fxaa_pipeline_ == nil) {
                report_once("FXAA pipeline could not be made (NFS_AA=fxaa ignored), fmt", 0);
                fxaa_ = false;
                return false;
            }
            MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
            sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            fxaa_sampler_ = [device_ newSamplerStateWithDescriptor:sd];
            std::fprintf(stderr, "ttt2: gpu: FXAA on (Metal)%c", 10);
        }
        end_encoders("fxaa");
        id<MTLComputeCommandEncoder> c = [cmd() computeCommandEncoder];
        [c setComputePipelineState:fxaa_pipeline_];
        [c setTexture:src atIndex:0];
        [c setTexture:dst atIndex:1];
        [c setSamplerState:fxaa_sampler_ atIndex:0];
        const uint32_t size[4] = {width, height, static_cast<uint32_t>(src.width), static_cast<uint32_t>(src.height)};
        [c setBytes:size length:sizeof(size) atIndex:0];
        [c dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [c endEncoding];
        ++fxaa_passes_;
        return true;
    }

    // Formats a compute shader may write (FXAA's output): not sRGB, not packed/compressed.
    static bool fxaa_writable(MTLPixelFormat f) {
        switch (f) {
        case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRGBA16Float: case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGBA32Float:
            return true;
        default:
            return false;
        }
    }
    double frame_seconds_ = 1.0 / 30;

    static bool reportCpu() {
        static const bool enabled = option23("NFS_METAL_CPU_REPORT") == 1;
        return enabled;
    }
    struct CpuScope {
        explicit CpuScope(const char* name) {
            if (reportCpu()) {
                cafe_set_thread_name(name);
                track_thread_cpu(name);
            }
        }
        ~CpuScope() { if (reportCpu()) untrack_thread_cpu(); }
    };
    double priorProcessCpu_ = -1, priorWallCpu_ = 0;
    void sampleProcessCpu(double now, bool prime) {
        if (!reportCpu()) return;
        timespec ts{};
        const double used = clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0
                          ? double(ts.tv_sec) + 1e-9 * ts.tv_nsec : -1.;
        const double elapsed = now - priorWallCpu_;
        const double cores = elapsed > 0 && priorProcessCpu_ >= 0 && used >= priorProcessCpu_
                           ? (used - priorProcessCpu_) / elapsed : -1.;
        priorWallCpu_ = now;
        priorProcessCpu_ = used;
        const auto threads = thread_cpu_report();
        if (prime) {
            const char* split = std::getenv("NFS_LOCK_SPLIT");
            const char* lock = std::getenv("NFS_GUEST_LOCK");
            std::fprintf(stderr, "nfs: cpu config lock=%s split=%s async=%d index=%d utility-request=%d\n",
                         lock ? lock : "default", split ? split : "g100(default)", int(async24_),
                         int(thread23_), int(thread23_ && option23("NFS_REPLAY60_INDEX_UTILITY")==1));
            return;
        }
        // CPU seconds per wall second. The thread breakdown is a subset of the process.
        std::fprintf(stderr, "nfs: cpu seconds=%.3f process-cores=%.3f tracked %s\n",
                     elapsed, cores, threads.c_str());
    }
    double window_start_ = 0;
    uint64_t frames_ = 0, draws_ = 0, skipped_ = 0, clears_ = 0, copies_ = 0, passes_ = 0, dma_clears_ = 0;
    std::atomic<double> gpu_busy_seconds_{0.0};
    // GPU time with any command buffer running (overlapping buffers counted once).
    struct UnionBusy { std::mutex m; double last_end = 0, total = 0; };
    std::shared_ptr<UnionBusy> union_ = std::make_shared<UnionBusy>();
};

// ------------------------------------------------------------------- draws (gpu/vulkan/draw.cpp's draw())

void Renderer::draw(const Registers& regs, const Draw& d) {
    struct DrawTimer {
        uint64_t* dst;
        double t0;
        DrawTimer(bool on, uint64_t* out) : dst(on ? out : nullptr), t0(on ? now_seconds() : 0.0) {}
        ~DrawTimer() {
            if (dst) {
                const double dt = now_seconds() - t0;
                if (dt > 0) *dst += static_cast<uint64_t>(dt * 1e9);
            }
        }
    } n60_draw_timer(n60_times_, &n60_draw_ns_);
    ++draws_;
    if (!draws_on_) return;
    const auto r = [&](uint32_t address) { return regs[address]; };
    const uint32_t instances = std::max<uint32_t>(d.num_instances, 1);
    enum class Convert { kNone, kQuads, kQuadStrip, kLoop, kFan } convert = Convert::kNone;
    MTLPrimitiveType topology = MTLPrimitiveTypeTriangle;
    uint32_t topology_class = 2;
    switch (r(reg::VGT_PRIMITIVE_TYPE)) {
    case 0x01: topology = MTLPrimitiveTypePoint; topology_class = 0; break;
    case 0x02: topology = MTLPrimitiveTypeLine; topology_class = 1; break;
    case 0x03: topology = MTLPrimitiveTypeLineStrip; topology_class = 1; break;
    case 0x12: topology = MTLPrimitiveTypeLineStrip; topology_class = 1; convert = Convert::kLoop; break;
    case 0x04: topology = MTLPrimitiveTypeTriangle; break;
    case 0x05: case 0x15: topology = MTLPrimitiveTypeTriangle; convert = Convert::kFan; break;
    case 0x06: topology = MTLPrimitiveTypeTriangleStrip; break;
    case 0x13: topology = MTLPrimitiveTypeTriangle; convert = Convert::kQuads; break;
    case 0x14: topology = MTLPrimitiveTypeTriangle; convert = Convert::kQuadStrip; break;
    default:
        report_once("unsupported primitive type", r(reg::VGT_PRIMITIVE_TYPE));
        ++skipped_;
        return;
    }
    if (d.use_opaque) {
        report_once("unsupported stream-out draw", 0);
        ++skipped_;
        return;
    }
    if (d.count == 0) return;
    const bool indexed = d.source != Draw::kAuto || convert != Convert::kNone;
    const bool restart = indexed && (r(reg::VGT_MULTI_PRIM_IB_RESET_EN) & 1) && d.source != Draw::kAuto;

    // Render targets.
    std::array<Target*, 8> colors{};
    uint32_t color_count = 0;
    const uint32_t target_mask = r(reg::CB_TARGET_MASK);
    for (uint32_t t = 0; t < 8; ++t) {
        const uint32_t info = r(reg::CB_COLOR0_INFO + t * 4), base = r(reg::CB_COLOR0_BASE + t * 4);
        if (((target_mask >> (4 * t)) & 0xF) == 0 || ((info >> 2) & 0x3F) == 0 || base == 0) continue;
        const uint32_t size = r(reg::CB_COLOR0_SIZE + t * 4);
        const uint32_t slice = r(reg::CB_COLOR0_VIEW + t * 4) & 0x7FF;
        if (n60_fast_draw_) {
            auto& m = n60_ct_mru_[t];
            if (m.target != nullptr && m.epoch == target_epoch_ && m.base == base && m.size == size &&
                m.info == info && m.slice == slice) {
                m.target->base_reg = m.base_reg;
                colors[t] = m.target;
                ++n60_tgt_hits_;
            } else {
                ++n60_tgt_misses_;
                const uint32_t breg = vk::slice_base(base, size, info, slice);
                colors[t] = color_target(breg, size, info);
                m = {target_epoch_, base, size, info, slice, breg, colors[t]};
            }
        } else {
            colors[t] = color_target(vk::slice_base(base, size, info, slice), size, info);
        }
        if (colors[t]) color_count = t + 1;
    }
    const uint32_t depth_control = r(reg::DB_DEPTH_CONTROL);
    Target* depth = nullptr;
    if ((depth_control & 7) != 0 && (r(reg::DB_DEPTH_INFO) & 7) != 0 && r(reg::DB_DEPTH_BASE) != 0) {
        const uint32_t db = r(reg::DB_DEPTH_BASE), ds = r(reg::DB_DEPTH_SIZE), di = r(reg::DB_DEPTH_INFO);
        if (n60_fast_draw_) {
            if (n60_dt_mru_.target != nullptr && n60_dt_mru_.epoch == target_epoch_ && n60_dt_mru_.base == db &&
                n60_dt_mru_.size == ds && n60_dt_mru_.info == di) {
                depth = n60_dt_mru_.target;
                ++n60_tgt_hits_;
            } else {
                ++n60_tgt_misses_;
                depth = depth_target(db, ds, di);
                n60_dt_mru_ = {target_epoch_, db, ds, di, depth};
            }
        } else {
            depth = depth_target(db, ds, di);
        }
    }
    const bool rasterizer_discard = (r(reg::PA_CL_CLIP_CNTL) >> 22) & 1;
    const bool stream_out = r(reg::VGT_STRMOUT_EN) & 1;
    if (!stream_out && n60_half_world_) {
        if (const unsigned kind = n60_skip_pass(colors, color_count, depth)) {
            ++n60_half_draws_[kind];
            return;
        }
    }
    if (!stream_out && hd60_cube_chain_ && color_count == 1 && depth == nullptr && colors[0] != nullptr) {
        if (const unsigned kind = hd60_cube_chain_target(colors[0]); kind != 0 && hd60_skip_cube_chain_target(colors[0])) {
            ++hd60_cube_draws_[kind];
            return;
        }
    }
    if (!stream_out && gpu1080_half_refl_) {
        if (const unsigned kind = gpu1080_skip_refl_pass(colors, color_count, depth)) {
            ++gpu1080_refl_draws_[kind];
            return;
        }
    }
    if (stream_out && trace_replay_frame()) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t base = r(reg::VGT_STRMOUT_BUFFER_BASE_0 + i * 16) << 8;
            if (base) trace_op(replaying_ ? "stream-out-skipped" : "stream-out-request", 0, base, i);
        }
    }
    if (stream_out && replaying_) return; // (NFS_REPLAY60: stream-out writes guest memory; later draws read the real frame's)
    if (color_count == 0 && depth == nullptr && !stream_out) return;

    const bool only_cube = cube_interval_ >= 2 && color_count > 0 &&
        std::all_of(colors.begin(), colors.begin() + color_count, [](const Target* t) { return !t || t->cube_face; });
    if (!stream_out && color_count && hidden_drc(drc_target_) &&
        std::all_of(colors.begin(), colors.begin() + color_count, [&](const Target* t) { return !t || t == drc_target_; }) &&
        (!depth || (depth->pitch == drc_target_->pitch && depth->height == drc_target_->height))) {
        ++drc_skips_;
        return;
    }
    if (cube_interval_ >= 2 && !stream_out) {
        if (depth && color_count) {
            if (only_cube) depth->cube_depth = true;
            else depth->shared_depth = true;
        }
        if ((only_cube && std::all_of(colors.begin(), colors.begin() + color_count,
                                     [&](const Target* t) { return !t || reuse_cube(t); })) ||
            (!color_count && depth && depth->cube_depth && !depth->shared_depth && reuse_cube(depth))) {
            ++cube_skips_;
            return;
        }
    }

    // Shaders.
    ShaderEnvironment vs_env_local, ps_env_local;
    ShaderEnvironment* vs_env_ptr = &vs_env_local;
    ShaderEnvironment* ps_env_ptr = &ps_env_local;
    uint64_t vs_ek = 0, ps_ek = 0;
    if (bt_cp_opt_) {
        if (&regs != cached_env_regs_) {
            cached_env_regs_ = &regs;
            cached_vs_env_gen_ = 0;
            cached_ps_env_gen_ = 0;
            cached_vs_alu_gen_ = 0;
            cached_ps_alu_gen_ = 0;
        }
        if (regs.vs_env_gen == cached_vs_env_gen_ && cached_vs_env_gen_ != 0) {
            ++bt_env_hits_;
        } else {
            ++bt_env_misses_;
            build_environment(regs.value, Stage::kVertex, cached_vs_env_);
            cached_vs_env_key_ = environment_key(cached_vs_env_);
            cached_vs_env_gen_ = regs.vs_env_gen;
        }
        if (regs.ps_env_gen == cached_ps_env_gen_ && cached_ps_env_gen_ != 0) {
            ++bt_env_hits_;
        } else {
            ++bt_env_misses_;
            build_environment(regs.value, Stage::kPixel, cached_ps_env_);
            cached_ps_env_key_ = environment_key(cached_ps_env_);
            cached_ps_env_gen_ = regs.ps_env_gen;
        }
        vs_env_ptr = &cached_vs_env_;
        ps_env_ptr = &cached_ps_env_;
        vs_ek = cached_vs_env_key_;
        ps_ek = cached_ps_env_key_;
    } else {
        build_environment(regs.value, Stage::kVertex, vs_env_local);
        build_environment(regs.value, Stage::kPixel, ps_env_local);
    }
    const ShaderEnvironment& vs_env = *vs_env_ptr;
    const ShaderEnvironment& ps_env = *ps_env_ptr;
    const uint32_t vs_addr = r(reg::SQ_PGM_START_VS) << 8, vs_size = r(reg::SQ_PGM_START_VS + 4) << 3;
    const uint32_t fs_addr = r(reg::SQ_PGM_START_FS) << 8, fs_size = r(reg::SQ_PGM_START_FS + 4) << 3;
    const uint32_t ps_addr = r(reg::SQ_PGM_START_PS) << 8, ps_size = r(reg::SQ_PGM_START_PS + 4) << 3;
    Shader* vs = nullptr;
    Shader* ps = nullptr;
    if (draw_cache_) {
        if (!bt_cp_opt_) vs_ek = environment_key(vs_env);
        if (last_vs_.shader != nullptr && last_vs_.epoch == shader_epoch_ && last_vs_.addr == vs_addr &&
            last_vs_.size == vs_size && last_vs_.fetch_addr == fs_addr && last_vs_.fetch_size == fs_size &&
            last_vs_.env_key == vs_ek) {
            vs = last_vs_.shader;
            ++dc_shader_hits_;
        } else {
            ++dc_shader_misses_;
            vs = shader(Stage::kVertex, vs_addr, vs_size, fs_addr, fs_size, vs_env);
            last_vs_ = {shader_epoch_, vs_ek, vs_addr, vs_size, fs_addr, fs_size, vs};
        }
        if (!bt_cp_opt_) ps_ek = environment_key(ps_env);
        if (last_ps_.shader != nullptr && last_ps_.epoch == shader_epoch_ && last_ps_.addr == ps_addr &&
            last_ps_.size == ps_size && last_ps_.env_key == ps_ek) {
            ps = last_ps_.shader;
            ++dc_shader_hits_;
        } else {
            ++dc_shader_misses_;
            ps = shader(Stage::kPixel, ps_addr, ps_size, 0, 0, ps_env);
            last_ps_ = {shader_epoch_, ps_ek, ps_addr, ps_size, 0, 0, ps};
        }
    } else {
        vs = shader(Stage::kVertex, vs_addr, vs_size, fs_addr, fs_size, vs_env);
        ps = shader(Stage::kPixel, ps_addr, ps_size, 0, 0, ps_env);
    }
    if (vs == nullptr || ps == nullptr) {
        ++skipped_;
        return;
    }
    const bool band_draw = depth && depth->shadow_band >= 0 && color_count == 0 &&
                           !ps->reads_frag_coord && !rasterizer_discard && !stream_out;
    if (atlas_pass_ && !band_draw) end_pass("shadow band layout");
    static const bool trace_small = option("NFS_METAL_TRACE_SMALL_SHADER");
    if (trace_small && total_frames_ == 3000) {
        for (Target* a : colors) {
            if (a && a->format == 0x019 && a->pitch == 32 && a->height == 32)
                std::fprintf(stderr, "smallshader %08X VS %016llx PS %016llx count %u\n", a->address,
                             (unsigned long long)vs->glsl_hash, (unsigned long long)ps->glsl_hash, d.count);
                for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
                    if (!(ps->info.texture_mask & (1u << slot))) continue;
                    uint32_t words[7];
                    for (int i = 0; i < 7; ++i) words[i] = r(kResourceBase + ((resource::kPsTexture + slot) * resource::kWords + i) * 4);
                    const Resource rr = decode_resource(words);
                    std::fprintf(stderr, "   slot %u base %08X fmt %03X %ux%u dim %u%c", slot, rr.base, rr.format, rr.width, rr.height, rr.dim, 10);
                }
        }
    }

    if (static const char* tw = std::getenv("NFS_METAL_TRACE_WRITER"); tw != nullptr && depth != nullptr &&
        depth->address == static_cast<uint32_t>(std::strtoul(tw, nullptr, 16)) && depth->pitch == 1024) {
        static std::vector<uint64_t> seen;
        static uint64_t frame = 0, count = 0;
        if (frame != frame_number_) {
            if (count && frame % 300 == 0) std::fprintf(stderr, "writer f%llu: %llu draws into the shadow map%c", (unsigned long long)frame, (unsigned long long)count, 10);
            frame = frame_number_;
            count = 0;
        }
        ++count;
        const uint64_t k = vs->glsl_hash ^ (ps->glsl_hash * 31) ^ r(reg::SX_ALPHA_TEST_CONTROL);
        if (std::find(seen.begin(), seen.end(), k) == seen.end() && seen.size() < 40) {
            seen.push_back(k);
            std::fprintf(stderr, "writer f%llu vs %016llx ps %016llx colors %u alpha 0x%X ref %g tex 0x%X cull %u dc 0x%X prim 0x%X count %u%c",
                         (unsigned long long)frame_number_, (unsigned long long)vs->glsl_hash, (unsigned long long)ps->glsl_hash,
                         color_count, r(reg::SX_ALPHA_TEST_CONTROL), std::bit_cast<float>(r(reg::SX_ALPHA_REF)), ps->info.texture_mask,
                         r(reg::PA_SU_SC_MODE_CNTL) & 7, depth_control, r(reg::VGT_PRIMITIVE_TYPE), d.count, 10);
        }
    }
    // Textures, before the pass (they may upload or copy).
    // Trivially destructible (__unsafe_unretained) so 4,280 draws/frame do not run
    // ~460k ARC retain/release calls when NFS_BT_CP_OPT=1; when off, bt_arc_guard_
    // retains bound objects for the draw scope to match previous lifetime exactly.
    struct Bound {
        __unsafe_unretained id<MTLTexture> texture = nil;
        __unsafe_unretained id<MTLSamplerState> sampler = nil;
        bool scaled = false;
        const Target* alias = nullptr;
        __unsafe_unretained id<MTLTexture> root = nil;
    };
    struct ArcGuardScope {
        std::vector<id>* vec;
        ~ArcGuardScope() {
            if (vec != nullptr && !vec->empty()) vec->clear();
        }
    } bt_arc_scope{bt_cp_opt_ ? nullptr : &bt_arc_guard_};
    Solar34 solar34=Other34;
    bool zeroProbe34=false;
    if ((flare34_ || noStall34_ || times34_) && colors[0] && !rasterizer_discard &&
        !stream_out && vs->info.uses_registers) {
        const auto color=colors[0]->address;
        const auto rows=vs->info.register_count;
        const auto vert=vs->glsl_hash, frag=ps->glsl_hash;
        const auto* v=&regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2];
        const bool scene=color==0xf5570000 || (depth && depth->address==0xf58e0000);
        const bool overlay=!depth && (rows==3 || !rows);
        // The guest program survives a different translation or PS. Avoid a
        // second lookup on the common path and on unrelated material draws.
        if (scene && rows==15 && vert==0x47e1b162d848483full) solar34=Dome34;
        else if (scene && vert==0x6cb74c7611a12b54ull) solar34=Disc34;
        else if (overlay && vert==0xa6b8fbc1f0421c22ull) solar34=Fan34;
        else if (overlay && vert==0xaa189bafdf8a0837ull) solar34=Dirt34;
        else if ((scene && (rows==15 || (rows==7 && d.count==4))) ||
                 (overlay && color==0x1224c000)) {
            const auto it=programs_.find((uint64_t{vs_addr}<<32)|vs_size);
            const uint64_t guest=it==programs_.end()?0:it->second.hash;
            if (scene && rows==15 && guest==0x55eae21b5a610371ull) solar34=Dome34;
            else if (scene && (guest==0x695362cf18d39621ull ||
                     (color==0xf5570000 && d.count==4 && rows==7 && !v[0] && !v[1] && !v[4] &&
                      v[5]==0x3f800000u && !v[6] && !v[7] && !(v[8]|v[9]|v[10]|v[11]))))
                solar34=Disc34; // still requires the entire TV VP at c3
            else if (overlay && guest==0xf5386fb7ec9c398aull) solar34=Fan34;
            else if (overlay && guest==0x2e5db081e6cb3eceull) solar34=Dirt34;
        }
        if (solar34!=Other34) {
            const bool fan=solar34==Fan34, dirt=solar34==Dirt34;
            const bool fanPair=fan && vert==0xa6b8fbc1f0421c22ull && frag==0x0d72b3cabd0047cbull;
            const bool dirtPair=dirt && vert==0xaa189bafdf8a0837ull && frag==0x9e57d23ea2dad530ull;
            if (times34_ && !replaying_ && gpu23_) {
                if (solar34==Dome34) gpu23_->sun34=onScreen34(v);
                if (fan) gpu23_->fan34=true;
                if ((fan || dirt) && !zeroSun34(v)) gpu23_->lit34=true;
            }
            if (flare34_ && !replaying_ &&
                ((solar34==Disc34 && (vert!=0x6cb74c7611a12b54ull || frag!=0xe93db4c02238efeaull ||
                  rows!=7 || !depth || depth->address!=0xf58e0000)) ||
                 (fan && !fanPair) || (dirt && !dirtPair))) {
                if (!stats34_.variant++)
                    std::fprintf(stderr,"nfs: t34 variant kind=%u vs=%016llx ps=%016llx rows=%u rt=%08x depth=%08x\n",
                        unsigned(solar34),(unsigned long long)vert,(unsigned long long)frag,rows,
                        color,depth?depth->address:0u);
            }
            // In these exact programs c2=0 forces v1.rgb=0. PS tex1.r
            // only multiplies v1.rgb. Keep tex0, tex2, blend and alpha.
            zeroProbe34=noStall34_ && rows==3 && (fanPair || dirtPair) && zeroSun34(v);
        }
    }
    Bound vs_textures[abi::kTextureSlots]{}, ps_textures[abi::kTextureSlots]{};
    bool samples_target = false; // a texture whose content came from a render target
    const auto bind_textures = [&](const Shader* s, uint32_t stage_idx, uint32_t resource_base, uint32_t sampler_base,
                                   uint32_t border_base, Bound* out) {
        uint32_t mask = s->info.texture_mask & ((1u << abi::kTextureSlots) - 1u);
        while (mask != 0) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(mask));
            mask &= mask - 1;
            uint32_t words[7];
            for (int i = 0; i < 7; ++i) words[i] = r(kResourceBase + ((resource_base + slot) * resource::kWords + i) * 4);
            uint32_t sampler_words[3];
            for (int i = 0; i < 3; ++i) sampler_words[i] = r(kSamplerBase + ((sampler_base + slot) * sampler::kWords + i) * 4);
            float border[4]{};
            if (!n60_fast_draw_) {
                for (int i = 0; i < 4; ++i) border[i] = std::bit_cast<float>(r(border_base + slot * 16 + i * 4));
            }
            const bool compare = (s->info.shadow_mask >> slot) & 1;
            const bool valid = (words[6] >> 30) == (resource::kTypeValidTexture >> 30);
            const bool dead34=zeroProbe34 && stage_idx==1 && slot==1 && valid &&
                !compare && (words[2]<<8)==0xf5f68000 && null_texture()!=nil;
            if (noStall34_ && stage_idx==1 && slot==1 && (solar34==Fan34 || solar34==Dirt34)) {
                if (dead34) ++bypass34_; else ++kept34_;
            }
            const Texture* t = nullptr;
            if (valid && !dead34) {
                if (n60_fast_draw_) {
                    auto& tm = n60_tex_mru_[stage_idx][slot];
                    if (tm.tex != nullptr && tm.target_epoch == target_epoch_ && !tm.tex->dirty &&
                        tm.tex->source == nullptr && std::memcmp(tm.words, words, sizeof(words)) == 0) {
                        tm.tex->used_cb = submitted_ + 1;
                        t = tm.tex;
                        ++n60_tex_hits_;
                    } else {
                        ++n60_tex_misses_;
                        Texture* resolved = texture(words);
                        t = resolved;
                        if (resolved != nullptr && resolved->source == nullptr && !resolved->dirty &&
                            targets_by_addr_.find(resolved->level_address[0]) == targets_by_addr_.end()) {
                            tm.target_epoch = target_epoch_;
                            std::memcpy(tm.words, words, sizeof(words));
                            tm.tex = resolved;
                        } else {
                            tm.tex = nullptr;
                        }
                    }
                } else {
                    t = texture(words);
                }
            }
            auto get_sampler = [&]() -> __unsafe_unretained id<MTLSamplerState> {
                if (n60_fast_draw_) {
                    auto& sm = n60_samp_mru_[stage_idx][slot];
                    if (sm.state != nil && sm.compare == compare && sm.words[0] == sampler_words[0] &&
                        sm.words[1] == sampler_words[1] && sm.words[2] == sampler_words[2]) {
                        ++n60_samp_hits_;
                        return sm.state;
                    }
                    ++n60_samp_misses_;
                    id<MTLSamplerState> st = sampler(sampler_words, border, compare);
                    sm.words[0] = sampler_words[0];
                    sm.words[1] = sampler_words[1];
                    sm.words[2] = sampler_words[2];
                    sm.compare = compare;
                    sm.state = st;
                    return st;
                }
                return sampler(sampler_words, border, compare);
            };
            if (trace_replay_frame() && t && t->source) {
                std::fprintf(stderr, "r60read %s %s=%016llx slot=%u src=%08x written=%llu loaded=%llu rt=%08x z=%08x ztest=%u count=%u\n",
                             replaying_ ? "replay" : "real", resource_base == resource::kVsTexture ? "vs" : "ps",
                             (unsigned long long)s->glsl_hash, slot, t->source->address,
                             (unsigned long long)t->source->written, (unsigned long long)t->loaded,
                             colors[0] ? colors[0]->address : 0u, depth ? depth->address : 0u, (depth_control >> 1) & 1u, d.count);
            }
            if (static const bool trace = std::getenv("NFS_METAL_TRACE_SHADOW") != nullptr; trace && compare) {
                static std::vector<uint64_t> seen;
                const Resource rr = decode_resource(words);
                const uint64_t k = uint64_t{rr.base} << 20 | rr.format << 8 | (t ? (t->stack ? 2 : t->direct ? 1 : 3) : 0);
                if (std::find(seen.begin(), seen.end(), k) == seen.end()) {
                    seen.push_back(k);
                    Target* dt = find_target(strip_swizzle(rr.base, rr.tile_mode), 0, true);
                    std::fprintf(stderr, "shadowtex f%llu slot %u base %08X fmt %03X dim %u %ux%u tile %u: %s; depth target %s %ux%u fmt %u written %llu ovw %llu%c",
                                 (unsigned long long)frame_number_, slot, rr.base, rr.format, rr.dim, rr.width, rr.height, rr.tile_mode,
                                 t == nullptr ? "NULL" : t->stack ? "stack" : t->direct ? "direct" : "own image",
                                 dt ? "yes" : "no", dt ? dt->pitch : 0, dt ? dt->height : 0, dt ? (unsigned)dt->texture.pixelFormat : 0,
                                 dt ? (unsigned long long)dt->written : 0ull, dt ? (unsigned long long)dt->overwritten : 0ull, 10);
                }
            }
            if (t == nullptr || t->view == nil) {
                __unsafe_unretained id<MTLTexture> nt = null_texture();
                __unsafe_unretained id<MTLSamplerState> st = get_sampler();
                if (!bt_cp_opt_) {
                    if (nt != nil) bt_arc_guard_.push_back(nt);
                    if (st != nil) bt_arc_guard_.push_back(st);
                }
                out[slot] = {nt, st, false, nullptr, nil};
                continue;
            }
            samples_target = samples_target || t->source != nullptr;
            static const bool depth_noview = std::getenv("NFS_METAL_DEPTH_NOVIEW") != nullptr;
            const bool raw = depth_noview && t->source != nullptr && t->source->depth && t->direct == nil;
            if (cube_interval_ >= 2 && t->source && t->source->depth) {
                if (only_cube) t->source->cube_depth = true;
                else t->source->shared_depth = true;
            }
            __unsafe_unretained id<MTLTexture> tex_obj = t->direct != nil ? t->direct : raw ? t->texture : t->view;
            __unsafe_unretained id<MTLSamplerState> samp_obj = get_sampler();
            __unsafe_unretained id<MTLTexture> root_obj = t->direct != nil ? t->direct_root : nil;
            if (!bt_cp_opt_) {
                if (tex_obj != nil) bt_arc_guard_.push_back(tex_obj);
                if (samp_obj != nil) bt_arc_guard_.push_back(samp_obj);
                if (root_obj != nil) bt_arc_guard_.push_back(root_obj);
            }
            out[slot] = {tex_obj, samp_obj,
                         t->scale_x != 1.0f || t->scale_y != 1.0f, t->alias ? t->source : nullptr,
                         root_obj};
        }
    };
    const bool stencil_backface = (depth_control >> 7) & 1;
    const uint32_t stencil_ref_early = r(reg::DB_STENCILREFMASK);
    const uint32_t stencil_ref_bf_early = stencil_backface ? r(reg::DB_STENCILREFMASK_BF) : stencil_ref_early;
    const bool draw_writes_depth = draw_writes_depth_stencil(depth, depth_control, stencil_ref_early, stencil_ref_bf_early);
    std::copy(colors.begin(), colors.end(), draw_colors_.begin());
    draw_depth_ = depth;
    draw_depth_writes_ = draw_writes_depth;
    bind_textures(vs, 0, resource::kVsTexture, sampler::kVs, reg::TD_VS_SAMPLER_BORDER0_RED, vs_textures);
    bind_textures(ps, 1, resource::kPsTexture, sampler::kPs, reg::TD_PS_SAMPLER_BORDER0_RED, ps_textures);
    draw_colors_.fill(nullptr);
    draw_depth_ = nullptr;
    draw_depth_writes_ = false;
    if (pre_hud_wanted() && color_count >= 1 && !stream_out && !rasterizer_discard) {
        const bool depth_tested = depth != nullptr && (depth_control & 2);
        if (depth_tested || samples_target) {
            for (uint32_t i = 0; i < color_count; ++i) {
                if (colors[i] != nullptr && tv_targets_.count(colors[i])) {
                    tv_active_ = colors[i];
                    tv_scene_written_ = true;
                    pre_hud_valid_ = false;
                }
            }
        } else if (!pre_hud_valid_ && tv_scene_written_ && color_count == 1 && colors[0] == tv_active_ && depth == nullptr) {
            Target* tv = colors[0];
            id<MTLTexture> src = tv->texture;
            if (pre_hud_ == nil || pre_hud_.width != src.width || pre_hud_.height != src.height || pre_hud_.pixelFormat != src.pixelFormat) {
                MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src.pixelFormat
                                                                                              width:src.width height:src.height mipmapped:NO];
                dd.usage = MTLTextureUsageShaderRead;
                dd.storageMode = MTLStorageModePrivate;
                pre_hud_ = [device_ newTextureWithDescriptor:dd];
            }
            flush_clear(tv);
            if (id<MTLBlitCommandEncoder> blit = blit_encoder("hud snapshot"); blit && pre_hud_) {
                [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(src.width, src.height, 1) toTexture:pre_hud_ destinationSlice:0
                     destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                pre_hud_valid_ = true;
            }
        }
    }
    if (static const char* tr = std::getenv("NFS_METAL_TRACE_READER"); tr != nullptr) {
        const uint32_t watch = static_cast<uint32_t>(std::strtoul(tr, nullptr, 16));
        bool hit = false;
        for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
            if (!(ps->info.texture_mask & (1u << slot))) continue;
            uint32_t w2 = r(kResourceBase + ((resource::kPsTexture + slot) * resource::kWords + 2) * 4);
            if (((w2 << 8) & ~0x700u) == watch) hit = true;
        }
        static std::vector<uint64_t> seen;
        if (hit && std::find(seen.begin(), seen.end(), ps->glsl_hash) == seen.end() && seen.size() < 12) {
            seen.push_back(ps->glsl_hash);
            std::fprintf(stderr, "reader f%llu ps %016llx colors %u [0]=%08X fmt %03X depth %08X:%c", (unsigned long long)frame_number_,
                         (unsigned long long)ps->glsl_hash, color_count, colors[0] ? colors[0]->address : 0u,
                         colors[0] ? colors[0]->format : 0u, depth ? depth->address : 0u, 10);
            for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
                if (!(ps->info.texture_mask & (1u << slot))) continue;
                uint32_t words[7];
                for (int i = 0; i < 7; ++i) words[i] = r(kResourceBase + ((resource::kPsTexture + slot) * resource::kWords + i) * 4);
                const Resource rr = decode_resource(words);
                Texture* t = textures_[fnv(words, 28)].get();
                std::fprintf(stderr, "   slot %2u %08X fmt %03X dim %u %ux%u sel %u%u%u%u tex %s src %08X %s fmt %03X %ux%u%s sampler %08X%c", slot, rr.base, rr.format,
                             rr.dim, rr.width, rr.height, rr.sel[0], rr.sel[1], rr.sel[2], rr.sel[3],
                             t == nullptr ? "none" : t->direct ? "direct" : "image",
                             t && t->source ? t->source->address : 0u, t && t->source ? (t->source->depth ? "depth" : "color") : "-",
                             t && t->source ? t->source->format : 0u, t && t->source ? t->source->pitch : 0u,
                             t && t->source ? t->source->height : 0u, (ps->info.shadow_mask >> slot) & 1 ? " COMPARE" : "",
                             r(kSamplerBase + ((sampler::kPs + slot) * sampler::kWords) * 4), 10);
            }
        }
    }

    const bool subset = subset_on_, predict = predict_on_;
    const Attachments logical{colors, depth};
    const auto samples_depth_target = [&](const Target* d) {
        if (!d) return false;
        if (n60_fast_draw_) {
            const id<MTLTexture> dt = d->texture;
            for (uint32_t m = vs->info.texture_mask & ((1u << abi::kTextureSlots) - 1u); m; m &= m - 1) {
                if (vs_textures[__builtin_ctz(m)].root == dt) return true;
            }
            for (uint32_t m = ps->info.texture_mask & ((1u << abi::kTextureSlots) - 1u); m; m &= m - 1) {
                if (ps_textures[__builtin_ctz(m)].root == dt) return true;
            }
            return false;
        }
        for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
            for (const Bound* b : {&vs_textures[slot], &ps_textures[slot]}) {
                id<MTLTexture> base = b->texture;
                if (base == nil) continue;
                while (id<MTLTexture> parent = base.parentTexture) base = parent;
                if (d->texture == base) return true;
            }
        }
        return false;
    };
    const auto samples_attachment = [&](const Attachments& layout, bool allow_ro_depth) {
        if (n60_fast_draw_) {
            const auto check_root = [&](__unsafe_unretained id<MTLTexture> base) {
                if (base == nil) return false;
                for (const Target* a : layout.colors) if (a && a->texture == base) return true;
                if (layout.depth && layout.depth->texture == base) {
                    if (!allow_ro_depth || pass_depth_written_ || draw_writes_depth) return true;
                }
                return false;
            };
            for (uint32_t m = vs->info.texture_mask & ((1u << abi::kTextureSlots) - 1u); m; m &= m - 1) {
                if (check_root(vs_textures[__builtin_ctz(m)].root)) return true;
            }
            for (uint32_t m = ps->info.texture_mask & ((1u << abi::kTextureSlots) - 1u); m; m &= m - 1) {
                if (check_root(ps_textures[__builtin_ctz(m)].root)) return true;
            }
            return false;
        }
        for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
            for (const Bound* b : {&vs_textures[slot], &ps_textures[slot]}) {
                id<MTLTexture> base = b->texture;
                if (base == nil) continue;
                while (id<MTLTexture> parent = base.parentTexture) base = parent;
                for (const Target* a : layout.colors) if (a && a->texture == base) return true;
                if (layout.depth && layout.depth->texture == base) {
                    if (!allow_ro_depth || pass_depth_written_ || draw_writes_depth) return true;
                }
            }
        }
        return false;
    };
    const bool depth_war = depth_views_ && pass_ != nil && pass_depth_sampled_ && draw_writes_depth &&
                           depth != nullptr && depth == pass_targets_.depth;
    const bool feedback = pass_ != nil && (samples_attachment(pass_targets_, depth_views_) || depth_war);
    const bool eligible = !rasterizer_discard && !stream_out;
    const bool separate = (subset || predict) && pass_ != nil && logical != last_logical_ &&
                          (!eligible || !pass_mergeable_);
    const bool continuing = pass_ != nil && !feedback && !separate;
    // Geometry, depth/stencil tests and guest write tracking use the logical targets throughout the draw.
    // Only the render-pass descriptor and PSO formats use the physical layout.
    Attachments physical = logical;
    if (eligible && continuing && logical != pass_targets_ &&
        ((predicted_prefix_ && logical == last_logical_) ||
         (subset && (logical == last_logical_ || pass_targets_.can_extend(logical))))) {
        physical = pass_targets_;
    }
    const Attachments baseline_layout = physical;
    const bool needs_encoder = !continuing || baseline_layout != pass_targets_;
    if (predict && eligible && needs_encoder) {
        for (const Growth& g : previous_growth_) {
            if (g.from == logical && g.to.can_extend(logical) && !samples_attachment(g.to, false)) {
                physical = g.to;
                ++prediction_candidates_;
                break;
            }
        }
    }

    const auto pipeline_for = [&](const Attachments& layout) {
        MTLPixelFormat formats[8]{};
        uint32_t count = 0, active_channels = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            if (layout.colors[i]) {
                formats[i] = layout.colors[i]->texture.pixelFormat;
                count = i + 1;
            }
            if (colors[i]) active_channels |= 0xFu << (4 * i);
        }
        const MTLPixelFormat df = layout.depth ? layout.depth->texture.pixelFormat : MTLPixelFormatInvalid;
        return pipeline(regs, vs, ps, formats, count, df, topology_class, rasterizer_discard, active_channels);
    };
    id<MTLRenderPipelineState> pipe = pipeline_for(physical);
    if (pipe == nil && physical != baseline_layout) {
        ++prediction_fallbacks_;
        physical = baseline_layout;
        pipe = pipeline_for(physical);
    }
    if (pipe == nil && physical != logical) {
        physical = logical;
        pipe = pipeline_for(logical);
    }
    if (pipe == nil) {
        ++skipped_;
        return;
    }

    // Per-draw constants.
    abi::DrawConstants dc{};
    const auto buffer_at = [&](uint32_t slot) {
        const uint32_t base = kResourceBase + slot * resource::kWords * 4;
        if ((r(base + 24) >> 30) != (resource::kTypeValidBuffer >> 30)) return abi::Buffer{};
        return buffer_descriptor(r(base), r(base + 4) + 1, (r(base + 8) >> 8) & 0x7FF);
    };
    if (n60_fast_draw_) {
        uint32_t active_slots = 0;
        for (uint32_t m = vs->info.constant_bank_mask & 0xFFFFu; m; m &= m - 1) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
            ++active_slots;
            if (const uint32_t a = r(reg::SQ_ALU_CONST_CACHE_VS_0 + i * 4)) {
                dc.vs_cb[i] = buffer_descriptor(a << 8, r(reg::SQ_ALU_CONST_BUFFER_SIZE_VS_0 + i * 4) << 8, 16);
            }
        }
        if (!rasterizer_discard) {
            for (uint32_t m = ps->info.constant_bank_mask & 0xFFFFu; m; m &= m - 1) {
                const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
                ++active_slots;
                if (const uint32_t a = r(reg::SQ_ALU_CONST_CACHE_PS_0 + i * 4)) {
                    dc.ps_cb[i] = buffer_descriptor(a << 8, r(reg::SQ_ALU_CONST_BUFFER_SIZE_PS_0 + i * 4) << 8, 16);
                }
            }
        }
        for (uint32_t m = vs->info.buffer_mask & 0xFFFFu; m; m &= m - 1) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
            ++active_slots;
            dc.vs_buf[i] = buffer_at(resource::kVsBuffer + i);
        }
        if (!rasterizer_discard) {
            for (uint32_t m = ps->info.buffer_mask & 0xFFFFu; m; m &= m - 1) {
                const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
                ++active_slots;
                dc.ps_buf[i] = buffer_at(resource::kPsBuffer + i);
            }
        }
        for (uint32_t i = 0; i < 16; ++i) {
            if (vs->info.vb_extent[i] != 0 || (i == 0 && replay_blend_)) {
                ++active_slots;
                dc.vb[i] = buffer_at(resource::kVsAttrib + i);
            }
        }
        if (active_slots < 80) n60_dc_slots_skipped_ += 80 - active_slots;
    } else {
        for (uint32_t i = 0; i < 16; ++i) {
            if (const uint32_t a = r(reg::SQ_ALU_CONST_CACHE_VS_0 + i * 4)) {
                dc.vs_cb[i] = buffer_descriptor(a << 8, r(reg::SQ_ALU_CONST_BUFFER_SIZE_VS_0 + i * 4) << 8, 16);
            }
            if (const uint32_t a = r(reg::SQ_ALU_CONST_CACHE_PS_0 + i * 4)) {
                dc.ps_cb[i] = buffer_descriptor(a << 8, r(reg::SQ_ALU_CONST_BUFFER_SIZE_PS_0 + i * 4) << 8, 16);
            }
            dc.vs_buf[i] = buffer_at(resource::kVsBuffer + i);
            dc.ps_buf[i] = buffer_at(resource::kPsBuffer + i);
            dc.vb[i] = buffer_at(resource::kVsAttrib + i);
        }
    }
    if (stream_out) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t base = r(reg::VGT_STRMOUT_BUFFER_BASE_0 + i * 16) << 8;
            const uint32_t offset = r(reg::VGT_STRMOUT_BUFFER_OFFSET_0 + i * 16) * 4;
            const uint32_t size = r(reg::VGT_STRMOUT_BUFFER_SIZE_0 + i * 16) * 4;
            if (base == 0 || size <= offset) continue;
            dc.so[i] = buffer_descriptor(base + offset, size - offset, 0);
        }
    }
    dc.base_vertex = r(reg::SQ_VTX_BASE_VTX_LOC);
    dc.start_instance = r(reg::SQ_VTX_START_INST_LOC);
    dc.step_rate[0] = r(reg::VGT_INSTANCE_STEP_RATE_0);
    dc.step_rate[1] = r(reg::VGT_INSTANCE_STEP_RATE_0 + 4);
    replay_vs_regs_ = replay_ps_regs_ = nullptr;
    if (replay_blend_ && !stream_out) {
        RegConstants rc;
        if (replaying_ && position_only_ && (depth_control & 2) && depth) {
            rc.position_regs = &vs->info.position_regs;
            rc.live = &vs->replay_live;
            if (!position_report_done_) ++vs->replay_draw_count;
        }
        rc.shader[0] = vs->glsl_hash;
        rc.shader[1] = ps->glsl_hash;
        rc.solar34 = solar34;
        rc.color = colors[0] ? colors[0]->address : 0;
        rc.depth = depth ? depth->address : 0;
        if (vs->info.uses_registers) {
            rc.data[0] = reinterpret_cast<const uint8_t*>(&regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2]);
            rc.bytes[0] = (vs->info.register_count > 0 ? vs->info.register_count : 256u) * 16;
        }
        if (ps->info.uses_registers && !rasterizer_discard) {
            rc.data[1] = reinterpret_cast<const uint8_t*>(&regs.value[reg::SQ_ALU_CONSTANT0_0 >> 2]);
            rc.bytes[1] = (ps->info.register_count > 0 ? ps->info.register_count : 256u) * 16;
        }
        // (the mesh's own vertex and index buffers too: different props share shaders and counts, 2026-12-11)
        const uint64_t parts[8] = {reinterpret_cast<uintptr_t>(vs), reinterpret_cast<uintptr_t>(ps), d.count,
                                   reinterpret_cast<uintptr_t>(colors[0]), reinterpret_cast<uintptr_t>(depth),
                                   r(reg::VGT_PRIMITIVE_TYPE),
                                   uint64_t{dc.vb[0].address_hi} << 32 | dc.vb[0].address_lo, d.index_address};
        if(propsOn29_ && !replaying_ && (rc.bytes[0]==128 || rc.bytes[0]==144))
            rc.mesh29={props29_.falling ? uint64_t(r(kResourceBase+resource::kVsAttrib*resource::kWords*4)) : parts[6],parts[7],d.count};
        replay_constants(dc, fnv(parts, sizeof(parts)),
                         position_only_ == 3 || ((depth_control & 2) != 0 && depth != nullptr), rc);
    }
    if (((player_shadow_ && cam_state_==2) || (caster32_ && cam_state_)) && replaying_ && !replay_vs_regs_ && !stream_out && !colors[0] && depth &&
        casterMap32(depth->address) && depth->pitch == 1024 && depth->height == 1024 && vs->info.uses_registers &&
        player_shadow(vs->glsl_hash, &regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2], 4096,
                      depth->address==0xf4720000))
        replay_vs_regs_ = player_shadow_regs_.data();
    // Serial replay consumes the original record even for suppressed draws.
    // Keep alias selection current without modifying the retained pixels.
    if (replaying_ && reuse26_ && !stream_out) {
        if (const unsigned kind = pass26(logical)) {
            Target* out = logical.colors[0] ? logical.colors[0] : logical.depth;
            out->written = ++events_;
            ++omitted26_[kind];
            return;
        }
    }
    float pass_scale_x = 0, pass_scale_y = 0;
    const auto take_scale = [&](const Target* t) {
        if (t == nullptr) return;
        pass_scale_x = std::max(pass_scale_x, t->scale_x);
        pass_scale_y = std::max(pass_scale_y, t->scale_y);
    };
    for (uint32_t i = 0; i < color_count; ++i) take_scale(colors[i]);
    take_scale(depth);
    if (pass_scale_x == 0) pass_scale_x = 1;
    if (pass_scale_y == 0) pass_scale_y = 1;
    {
        const Target* t = nullptr;
        for (uint32_t i = 0; i < color_count && t == nullptr; ++i) t = colors[i];
        if (t == nullptr) t = depth;
        if (t != nullptr && t->height > 0 && t->pitch > 0 && (t->scale_x != 1.0f || t->scale_y != 1.0f)) {
            pass_scale_x = static_cast<float>(t->texture.width) / static_cast<float>(t->pitch);
            pass_scale_y = static_cast<float>(t->texture.height) / static_cast<float>(t->height);
        }
    }
    dc.alpha_ref = std::bit_cast<float>(r(reg::SX_ALPHA_REF));
    dc.point_size = static_cast<float>((r(reg::PA_SU_POINT_SIZE) >> 16) & 0xFFFF) / 8.0f * pass_scale_y;
    dc.pixel_scale = pass_scale_x;
    dc.texture_scale = scale_x_;
    dc.pixel_scale_x = pass_scale_x;
    dc.pixel_scale_y = pass_scale_y;
    dc.texture_scale_x = scale_x_;
    dc.texture_scale_y = scale_y_;
    for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
        if (vs_textures[slot].scaled) dc.vs_scaled_textures |= 1u << slot;
        if (ps_textures[slot].scaled) dc.ps_scaled_textures |= 1u << slot;
    }

    // Indices, 32-bit host order (and triangles for quads and fans).
    const bool stream4 = tape24_ && (sprites4_.lights || sprites4_.dust) && !stream_out &&
        vs && ps && colors[0] && d.count <= 4096 && instances == 1 && dc.vb[0].size == 914432;
    const auto kind4 = stream4 ? sprites4_.classify(vs->glsl_hash, ps->glsl_hash, colors[0]->address,
                                             dc.vb[0].stride) : Sprites4::None;
    bool dense4 = d.source == Draw::kAuto;
    uint32_t index_count = d.count;
    id<MTLBuffer> index_buffer = nil;
    size_t index_offset = 0;
    if (indexed) {
        const uint32_t type = r(reg::VGT_DMA_INDEX_TYPE);
        const bool wide = type & 1;
        const uint32_t swap = (type >> 2) & 3;
        const uint32_t restart_index = r(reg::VGT_MULTI_PRIM_IB_RESET_INDX);
        const uint8_t* source = nullptr;
        if (d.source != Draw::kAuto) {
            const uint32_t bytes = d.count * (wide ? 4 : 2);
            if (d.host_indices) {
                source = d.host_indices;
            } else {
                if (!guest_memory_committed(d.index_address, bytes)) {
                    ++skipped_;
                    return;
                }
                source = guest_pointer(d.index_address);
            }
        }
        const auto index = [&](uint32_t i) -> uint32_t {
            if (source == nullptr) return i;
            uint32_t v;
            if (d.source == Draw::kImmediate) {
                const uint32_t word = __builtin_bswap32(reinterpret_cast<const uint32_t*>(source)[wide ? i : i / 2]);
                v = wide ? word : (i & 1 ? word >> 16 : word & 0xFFFF);
            } else if (wide) {
                std::memcpy(&v, source + i * 4, 4);
                if (swap == 2) v = __builtin_bswap32(v);
                else if (swap == 1) v = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
            } else {
                uint16_t h;
                std::memcpy(&h, source + i * 2, 2);
                if (swap != 0) h = static_cast<uint16_t>((h >> 8) | (h << 8));
                v = h;
            }
            if (restart && v == restart_index) return 0xFFFFFFFFu;
            return v;
        };
        if (convert == Convert::kQuads) index_count = d.count / 4 * 6;
        else if (convert == Convert::kQuadStrip) index_count = d.count >= 4 ? (d.count - 2) / 2 * 6 : 0;
        else if (convert == Convert::kLoop) index_count = d.count + 1;
        else if (convert == Convert::kFan) index_count = d.count >= 3 ? (d.count - 2) * 3 : 0;
        if (index_count == 0) return;
        uint32_t* out = reinterpret_cast<uint32_t*>(upload(size_t{index_count} * 4, 4, index_buffer, index_offset));
        switch (convert) {
        case Convert::kNone:
            if (n60_fast_draw_ && d.source == Draw::kIndexBuffer && source != nullptr && !wide && swap != 0) {
                if (!restart) {
                    for (uint32_t i = 0; i < index_count; ++i) {
                        uint16_t h;
                        std::memcpy(&h, source + i * 2, 2);
                        out[i] = static_cast<uint16_t>((h >> 8) | (h << 8));
                    }
                } else {
                    for (uint32_t i = 0; i < index_count; ++i) {
                        uint16_t h;
                        std::memcpy(&h, source + i * 2, 2);
                        const uint32_t v = static_cast<uint16_t>((h >> 8) | (h << 8));
                        out[i] = v == restart_index ? 0xFFFFFFFFu : v;
                    }
                }
                ++n60_fast_idx_;
            } else if (n60_fast_draw_ && d.source == Draw::kIndexBuffer && source != nullptr && !wide && swap == 0 && !restart) {
                for (uint32_t i = 0; i < index_count; ++i) {
                    uint16_t h;
                    std::memcpy(&h, source + i * 2, 2);
                    out[i] = h;
                }
                ++n60_fast_idx_;
            } else if (n60_fast_draw_ && d.source == Draw::kIndexBuffer && source != nullptr && wide && swap == 2 && !restart) {
                for (uint32_t i = 0; i < index_count; ++i) {
                    uint32_t v;
                    std::memcpy(&v, source + i * 4, 4);
                    out[i] = __builtin_bswap32(v);
                }
                ++n60_fast_idx_;
            } else {
                for (uint32_t i = 0; i < index_count; ++i) out[i] = index(i);
            }
            break;
        case Convert::kQuads:
            if (kind4 != Sprites4::None && !dense4) {
                dense4 = true;
                for (uint32_t k=0;k<d.count;++k) if (index(k)!=k) { dense4=false; break; }
            }
            for (uint32_t q = 0; q < d.count / 4; ++q) {
                static constexpr uint32_t kOrder[6] = {0, 1, 2, 0, 2, 3};
                for (int k = 0; k < 6; ++k) out[q * 6 + k] = index(q * 4 + kOrder[k]);
            }
            break;
        case Convert::kQuadStrip:
            for (uint32_t q = 0; q < (d.count - 2) / 2; ++q) {
                static constexpr uint32_t kOrder[6] = {0, 1, 3, 0, 3, 2};
                for (int k = 0; k < 6; ++k) out[q * 6 + k] = index(q * 2 + kOrder[k]);
            }
            break;
        case Convert::kLoop:
            for (uint32_t i = 0; i < d.count; ++i) out[i] = index(i);
            out[d.count] = index(0);
            break;
        case Convert::kFan: {
            uint32_t out_n = 0, run = 0, v0 = 0, prev = 0;
            for (uint32_t i = 0; i < d.count; ++i) {
                const uint32_t v = index(i);
                if (restart && v == 0xFFFFFFFFu) {
                    run = 0;
                    continue;
                }
                if (run == 0) {
                    v0 = v;
                    run = 1;
                } else if (run == 1) {
                    prev = v;
                    run = 2;
                } else {
                    out[out_n++] = v0;
                    out[out_n++] = prev;
                    out[out_n++] = v;
                    prev = v;
                }
            }
            index_count = out_n;
            if (index_count == 0) return;
            break;
        }
        }
    }

    // A blit, materialized clear or flush already closed the encoder. Direct reads of an extra
    // attachment are tracked separately because they can happen without ending the smaller pass.
    // Learn paid growth; renew a successful prediction when its prefix actually expands.
    // Subset reuse already covers an ordinary drop and re-add within the same encoder.
    if (predict && eligible && continuing && (needs_encoder || (predicted_prefix_ && logical == pass_targets_)) &&
        pass_width_ >= 1024 && logical != last_logical_ &&
        logical.can_extend(last_logical_, pass_serial_)) {
        auto it = std::find_if(frame_growth_.begin(), frame_growth_.end(),
                               [&](const Growth& g) { return g.from == last_logical_; });
        if (it == frame_growth_.end()) frame_growth_.push_back({last_logical_, logical});
        else it->to = logical;
    }
    if (feedback) end_pass("feedback");
    else if (separate) end_pass("attachments");
    if ((subset || predict) && continuing && pass_targets_ == physical && last_logical_ != logical &&
        pass_width_ >= 1024) ++wide_kept_;
    if (pass_ == nil || pass_targets_ != physical) {
        if (static const bool trace = std::getenv("NFS_METAL_TRACE_SWITCH") != nullptr; trace && pass_ != nil && pass_width_ >= 1024) {
            static uint64_t shown = 0;
            if (total_frames_ >= 3000 && total_frames_ < 3002 && shown < 80) { // two frames of gameplay
                ++shown;
                auto name = [](const Target* x) {
                    char b[40];
                    if (!x) return std::string("-");
                    std::snprintf(b, sizeof(b), "%08X/%03X/%ux%u", x->address, x->format, (unsigned)x->texture.width, (unsigned)x->texture.height);
                    return std::string(b);
                };
                std::string line = "switch f" + std::to_string(total_frames_) + " from [";
                for (size_t i = 0; i < 8; ++i) if (pass_targets_.colors[i]) line += std::to_string(i) + "=" + name(pass_targets_.colors[i]) + " ";
                line += "| " + name(pass_targets_.depth) + "] to [";
                for (size_t i = 0; i < 8; ++i) if (physical.colors[i]) line += std::to_string(i) + "=" + name(physical.colors[i]) + " ";
                line += "| " + name(physical.depth) + "]";
                std::fprintf(stderr, "%s%c", line.c_str(), 10);
            }
        }
        end_encoders("attachments");
        const auto [width, height] = physical.extent();
        const auto prepare_attachment = [&](Target* t) {
            if (!t) return;
            const bool replace = fully_cleared(*t) && width == t->texture.width && height == t->texture.height;
            detach_copy(*t, !replace);
        };
        for (Target* a : physical.colors) {
            if (a) materialize_hd60_scan(a);
            prepare_attachment(a);
        }
        prepare_attachment(physical.depth);
        const bool use_band = band_draw && physical == logical;
        if (use_band) {
            flush_clear(depth);  // a hardware clear on just the standalone 1024x1024 target
            move_band(*depth, true);
        } else if (physical.depth && physical.depth->band_live) {
            move_band(*physical.depth, false);
        }
        end_blit();
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        for (uint32_t i = 0; i < 8; ++i)
            if (physical.colors[i]) apply_clear(rp, physical.colors[i], i);
        const bool cleared_depth = !use_band && physical.depth && physical.depth->pending_clear;
        if (use_band) {
            rp.depthAttachment.texture = shadow_atlas_;
            rp.depthAttachment.loadAction = MTLLoadActionLoad;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
        } else if (physical.depth) apply_clear(rp, physical.depth);
        rp.renderTargetWidth = width;
        rp.renderTargetHeight = use_band ? shadow_atlas_.height : height;
        if (!color_count && !depth) rp.defaultRasterSampleCount = 1;
        // NFS_METAL_PASS_TIME_EVERY=N (Task 30a): time one real frame every N frames (first at frame 600, or at
        // NFS_METAL_PASS_TIME if given). The tape of a timed frame is dropped, so one in-between frame per N is a copy.
        static const uint64_t every30 = std::getenv("NFS_METAL_PASS_TIME_EVERY") ? std::strtoull(std::getenv("NFS_METAL_PASS_TIME_EVERY"), nullptr, 10) : 0;
        if (pass_time_at_ == UINT64_MAX)
            pass_time_at_ = std::getenv("NFS_METAL_PASS_TIME") ? std::strtoull(std::getenv("NFS_METAL_PASS_TIME"), nullptr, 10)
                            : every30 ? 600 : 0;
        if (const uint64_t when = pass_time_at_; when != 0) {
            if (time_buffer_ == nil && total_frames_ + 5 >= when) {
                id<MTLCounterSet> set = nil;
                for (id<MTLCounterSet> c in device_.counterSets)
                    if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) set = c;
                MTLCounterSampleBufferDescriptor* cd = [MTLCounterSampleBufferDescriptor new];
                cd.counterSet = set;
                cd.storageMode = MTLStorageModeShared;
                cd.sampleCount = 4 * 1024;
                NSError* err = nil;
                if (set != nil && [device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
                    time_buffer_ = [device_ newCounterSampleBufferWithDescriptor:cd error:&err];
                std::fprintf(stderr, "ttt2: gpu: pass timing %s%c", time_buffer_ ? "on" : "UNAVAILABLE", 10);
            }
            time_frame_req_ = when;
            if (time_buffer_ != nil && total_frames_ == when && timed_.size() < 1024) {
                time_frame_ = when;
                TimedPass tp;
                tp.sample = static_cast<uint32_t>(timed_.size() * 4);
                tp.draws_start = draws_;
                char b[64];
                std::snprintf(b, sizeof(b), "%ux%u", width, height);
                tp.label = b;
                for (uint32_t i = 0; i < color_count; ++i)
                    if (colors[i]) {
                        std::snprintf(b, sizeof(b), " c%u:%08X/%03X", i, colors[i]->address, colors[i]->format);
                        tp.label += b;
                    }
                if (depth) {
                    std::snprintf(b, sizeof(b), " d:%08X/%03X", depth->address, depth->format);
                    tp.label += b;
                }
                auto* sa = rp.sampleBufferAttachments[0];
                sa.sampleBuffer = time_buffer_;
                sa.startOfVertexSampleIndex = tp.sample;
                sa.endOfVertexSampleIndex = tp.sample + 1;
                sa.startOfFragmentSampleIndex = tp.sample + 2;
                sa.endOfFragmentSampleIndex = tp.sample + 3;
                timed_.push_back(std::move(tp));
                timing_pass_ = true;
            }
            if (time_buffer_ != nil && !time_reported_ && !timed_.empty() && total_frames_ >= when + 10) {
                time_reported_ = true;
                report_pass_times();
                if (every30 >= 30) { // re-arm for the next sample
                    pass_time_at_ = when + every30;
                    timed_.clear();
                    time_reported_ = false;
                }
            }
        }
        if (!timing_pass_ && n60_times_ && !replay60_ && n60_gpu_cur_ >= 0 &&
            n60_gpu_ring_[n60_gpu_cur_].passes.size() < kN60GpuMaxPasses) {
            auto& slot = n60_gpu_ring_[n60_gpu_cur_];
            const uint32_t sample = static_cast<uint32_t>(slot.passes.size() * 4);
            auto* sa = rp.sampleBufferAttachments[0];
            sa.sampleBuffer = slot.buffer;
            sa.startOfVertexSampleIndex = sample;
            sa.endOfVertexSampleIndex = sample + 1;
            sa.startOfFragmentSampleIndex = sample + 2;
            sa.endOfFragmentSampleIndex = sample + 3;
            slot.passes.push_back({sample, false});
        }
        if (tape24_) {
            if (timing_pass_) tape24_->fail(1);
            // The real encoder always runs. Omit the producer from G at
            // capture, including its load clears and private draw payloads.
            // The real pass has already chosen all consumer texture objects.
            omit26_ = pass26(physical);
            if (omit26_ && timing_pass_ && !timed_.empty()) timed_.back().label += " G:reused";
            if (!omit26_) {
                if (tileStores_ && tape24_->discardDepthBefore(rp)) ++savedStores_;
                tape24_->pass(rp, colors[0] ? colors[0]->address : depth ? depth->address : 0);
            }
        }
        pass_ = [cmd() renderCommandEncoderWithDescriptor:rp];
        atlas_pass_ = use_band;
        if (use_band) ++band_passes_;
        // Guest memory is read only, unless a draw of the pass streams out (then read-write from that draw on):
        // passes that only read it need not wait for each other.
        static const bool guest_rw = std::getenv("NFS_METAL_GUEST_READONLY") == nullptr; // (read-only: no measured win)
        pass_writes_guest_ = guest_rw;
        for (const GuestRegion& g : guest_) {
            [pass_ useResource:g.buffer
                         usage:guest_rw ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead
                        stages:MTLRenderStageVertex | MTLRenderStageFragment];
        }
        if (replay_blend_ && blend_ring_[blend_ring_k_] != nil) { // (NFS_REPLAY60=2: blended constants)
            [pass_ useResource:blend_ring_[blend_ring_k_] usage:MTLResourceUsageRead
                        stages:MTLRenderStageVertex | MTLRenderStageFragment];
        }
        pass_targets_ = physical;
        pass_depth_written_ = cleared_depth;
        pass_depth_sampled_ = false;
        predicted_prefix_ = physical != logical;
        if (predicted_prefix_) ++wide_predicted_;
        pass_mergeable_ = true;
        ++pass_serial_;
        pass_width_ = width;
        pass_height_ = height;
        ++passes_;
    }
    if (logical == physical) predicted_prefix_ = false;
    pass_mergeable_ &= eligible;
    if (subset || predict) last_logical_ = logical;
    id<MTLRenderCommandEncoder> e = pass_;
    if (stream_out && !pass_writes_guest_) {
        pass_writes_guest_ = true;
        for (const GuestRegion& g : guest_) {
            [e useResource:g.buffer
                     usage:MTLResourceUsageRead | MTLResourceUsageWrite
                    stages:MTLRenderStageVertex | MTLRenderStageFragment];
        }
    }
    // Stream-out data a draw wrote into guest memory, read by the draws after it.
    if (stream_out_pending_ && !stream_out) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageVertex beforeStages:MTLRenderStageVertex];
        stream_out_pending_ = false;
    }
    if (bound_pipeline_ != pipe) {
        [e setRenderPipelineState:pipe];
        bound_pipeline_ = pipe;
    }

    if (draw_cache_) {
        const bool dc_same = cached_dc_valid_ && cached_dc_buf_ != nil &&
                             std::memcmp(&cached_dc_, &dc, sizeof(dc)) == 0;
        const uint64_t baseline_dc_bytes = sizeof(dc) * (rasterizer_discard ? 1u : 2u);
        if (!dc_same) {
            id<MTLBuffer> dc_buf = nil;
            size_t dc_off = 0;
            uint8_t* ptr = upload_dc(sizeof(dc), 256, dc_buf, dc_off);
            if (ptr != nullptr && dc_buf != nil) {
                std::memcpy(ptr, &dc, sizeof(dc));
                std::memcpy(&cached_dc_, &dc, sizeof(dc));
                cached_dc_buf_ = dc_buf;
                cached_dc_off_ = dc_off;
                cached_dc_valid_ = true;
                cached_vs_dc_valid_ = false;
                cached_ps_dc_valid_ = false;
                dc_bytes_saved_ += baseline_dc_bytes - sizeof(dc);
            } else {
                cached_dc_buf_ = nil;
                cached_dc_valid_ = cached_vs_dc_valid_ = cached_ps_dc_valid_ = false;
                bound_vs_buf0_ = bound_ps_buf0_ = nil;
                [e setVertexBytes:&dc length:sizeof(dc) atIndex:0];
                ++dc_const_done_;
                if (!rasterizer_discard) {
                    [e setFragmentBytes:&dc length:sizeof(dc) atIndex:0];
                    ++dc_const_done_;
                }
            }
        } else {
            dc_bytes_saved_ += baseline_dc_bytes;
        }
        if (cached_dc_valid_ && cached_dc_buf_ != nil) {
            if (cached_vs_dc_valid_) {
                ++dc_const_skipped_;
            } else {
                if (bound_vs_buf0_ == cached_dc_buf_) [e setVertexBufferOffset:cached_dc_off_ atIndex:0];
                else {
                    [e setVertexBuffer:cached_dc_buf_ offset:cached_dc_off_ atIndex:0];
                    bound_vs_buf0_ = cached_dc_buf_;
                }
                cached_vs_dc_valid_ = true;
                ++dc_const_done_;
            }
            if (!rasterizer_discard) {
                if (cached_ps_dc_valid_) {
                    ++dc_const_skipped_;
                } else {
                    if (bound_ps_buf0_ == cached_dc_buf_) [e setFragmentBufferOffset:cached_dc_off_ atIndex:0];
                    else {
                        [e setFragmentBuffer:cached_dc_buf_ offset:cached_dc_off_ atIndex:0];
                        bound_ps_buf0_ = cached_dc_buf_;
                    }
                    cached_ps_dc_valid_ = true;
                    ++dc_const_done_;
                }
            }
        }
        if (vs->info.uses_registers) {
            const uint32_t count = vs->info.register_count > 0 ? vs->info.register_count : 256u;
            const uint32_t bytes = count * 16;
            const void* vs_regs = replay_vs_regs_ ? static_cast<const void*>(replay_vs_regs_) : &regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2];
            const bool vs_gen_same = bt_cp_opt_ && !replay_vs_regs_ && &regs == cached_env_regs_ &&
                                     cached_vs_alu_gen_ != 0 && regs.vs_alu_gen == cached_vs_alu_gen_ &&
                                     bytes <= cached_vs_regs_len_;
            if (vs_gen_same) {
                ++bt_alu_gen_hits_;
                ++dc_const_skipped_;
                dc_bytes_saved_ += bytes;
            } else if (bytes <= cached_vs_regs_len_ && bytes <= sizeof(cached_vs_regs_) &&
                       std::memcmp(cached_vs_regs_, vs_regs, bytes) == 0) {
                if (bt_cp_opt_ && !replay_vs_regs_ && &regs == cached_env_regs_) cached_vs_alu_gen_ = regs.vs_alu_gen;
                ++dc_const_skipped_;
                dc_bytes_saved_ += bytes;
            } else {
                [e setVertexBytes:vs_regs length:bytes atIndex:1];
                if (bytes <= sizeof(cached_vs_regs_)) {
                    std::memcpy(cached_vs_regs_, vs_regs, bytes);
                    cached_vs_regs_len_ = bytes;
                    cached_vs_alu_gen_ = (bt_cp_opt_ && !replay_vs_regs_ && &regs == cached_env_regs_) ? regs.vs_alu_gen : 0;
                } else {
                    cached_vs_regs_len_ = 0;
                    cached_vs_alu_gen_ = 0;
                }
                ++dc_const_done_;
            }
        }
        if (ps->info.uses_registers && !rasterizer_discard) {
            const uint32_t count = ps->info.register_count > 0 ? ps->info.register_count : 256u;
            const uint32_t bytes = count * 16;
            const void* ps_regs = replay_ps_regs_ ? static_cast<const void*>(replay_ps_regs_) : &regs.value[reg::SQ_ALU_CONSTANT0_0 >> 2];
            const bool ps_gen_same = bt_cp_opt_ && !replay_ps_regs_ && &regs == cached_env_regs_ &&
                                     cached_ps_alu_gen_ != 0 && regs.ps_alu_gen == cached_ps_alu_gen_ &&
                                     bytes <= cached_ps_regs_len_;
            if (ps_gen_same) {
                ++bt_alu_gen_hits_;
                ++dc_const_skipped_;
                dc_bytes_saved_ += bytes;
            } else if (bytes <= cached_ps_regs_len_ && bytes <= sizeof(cached_ps_regs_) &&
                       std::memcmp(cached_ps_regs_, ps_regs, bytes) == 0) {
                if (bt_cp_opt_ && !replay_ps_regs_ && &regs == cached_env_regs_) cached_ps_alu_gen_ = regs.ps_alu_gen;
                ++dc_const_skipped_;
                dc_bytes_saved_ += bytes;
            } else {
                [e setFragmentBytes:ps_regs length:bytes atIndex:1];
                if (bytes <= sizeof(cached_ps_regs_)) {
                    std::memcpy(cached_ps_regs_, ps_regs, bytes);
                    cached_ps_regs_len_ = bytes;
                    cached_ps_alu_gen_ = (bt_cp_opt_ && !replay_ps_regs_ && &regs == cached_env_regs_) ? regs.ps_alu_gen : 0;
                } else {
                    cached_ps_regs_len_ = 0;
                    cached_ps_alu_gen_ = 0;
                }
                ++dc_const_done_;
            }
        }
        for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
            if (vs->info.texture_mask & (1u << slot)) {
                if (predict && vs_textures[slot].alias) vs_textures[slot].alias->sampled_in_pass = pass_serial_;
                if (bound_vs_tex_[slot] != vs_textures[slot].texture) {
                    [e setVertexTexture:vs_textures[slot].texture atIndex:slot];
                    bound_vs_tex_[slot] = vs_textures[slot].texture;
                    ++dc_tex_done_;
                } else {
                    ++dc_tex_skipped_;
                }
                if (bound_vs_samp_[slot] != vs_textures[slot].sampler) {
                    [e setVertexSamplerState:vs_textures[slot].sampler atIndex:slot];
                    bound_vs_samp_[slot] = vs_textures[slot].sampler;
                    ++dc_tex_done_;
                } else {
                    ++dc_tex_skipped_;
                }
            }
            if ((ps->info.texture_mask & (1u << slot)) && !rasterizer_discard) {
                if (predict && ps_textures[slot].alias) ps_textures[slot].alias->sampled_in_pass = pass_serial_;
                if (bound_ps_tex_[slot] != ps_textures[slot].texture) {
                    [e setFragmentTexture:ps_textures[slot].texture atIndex:slot];
                    bound_ps_tex_[slot] = ps_textures[slot].texture;
                    ++dc_tex_done_;
                } else {
                    ++dc_tex_skipped_;
                }
                if (bound_ps_samp_[slot] != ps_textures[slot].sampler) {
                    [e setFragmentSamplerState:ps_textures[slot].sampler atIndex:slot];
                    bound_ps_samp_[slot] = ps_textures[slot].sampler;
                    ++dc_tex_done_;
                } else {
                    ++dc_tex_skipped_;
                }
            }
        }
    } else {
        [e setVertexBytes:&dc length:sizeof(dc) atIndex:0];
        if (!rasterizer_discard) [e setFragmentBytes:&dc length:sizeof(dc) atIndex:0];
        if (vs->info.uses_registers) {
            const uint32_t count = vs->info.register_count > 0 ? vs->info.register_count : 256u;
            const void* vs_regs = replay_vs_regs_ ? static_cast<const void*>(replay_vs_regs_) : &regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2];
            [e setVertexBytes:vs_regs length:count * 16 atIndex:1];
        }
        if (ps->info.uses_registers && !rasterizer_discard) {
            const uint32_t count = ps->info.register_count > 0 ? ps->info.register_count : 256u;
            const void* ps_regs = replay_ps_regs_ ? static_cast<const void*>(replay_ps_regs_) : &regs.value[reg::SQ_ALU_CONSTANT0_0 >> 2];
            [e setFragmentBytes:ps_regs length:count * 16 atIndex:1];
        }
        for (uint32_t slot = 0; slot < abi::kTextureSlots; ++slot) {
            if (vs->info.texture_mask & (1u << slot)) {
                if (predict && vs_textures[slot].alias) vs_textures[slot].alias->sampled_in_pass = pass_serial_;
                [e setVertexTexture:vs_textures[slot].texture atIndex:slot];
                [e setVertexSamplerState:vs_textures[slot].sampler atIndex:slot];
            }
            if ((ps->info.texture_mask & (1u << slot)) && !rasterizer_discard) {
                if (predict && ps_textures[slot].alias) ps_textures[slot].alias->sampled_in_pass = pass_serial_;
                [e setFragmentTexture:ps_textures[slot].texture atIndex:slot];
                [e setFragmentSamplerState:ps_textures[slot].sampler atIndex:slot];
            }
        }
    }

    // Viewport: the Latte transform as is (negative heights flip y, as in Vulkan; MoltenVK passes them on too).
    const float xscale = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0));
    const float xoffset = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 4));
    const float yscale = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 8));
    const float yoffset = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 12));
    const float zscale = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 16));
    const float zoffset = std::bit_cast<float>(r(reg::PA_CL_VPORT_XSCALE_0 + 20));
    MTLViewport vp;
    vp.originX = (xoffset - xscale) * pass_scale_x;
    vp.width = 2.0f * xscale * pass_scale_x;
    const NSUInteger band_y = atlas_pass_ ? pass_targets_.depth->shadow_band * pass_height_ : 0;
    vp.originY = static_cast<double>((yoffset - yscale) * pass_scale_y) + band_y;
    vp.height = 2.0f * yscale * pass_scale_y;
    if (vp.width <= 0.0) {
        vp.originX += vp.width;
        vp.width = std::max(-vp.width, 1.0);
    }
    if (vs_env.clip_space_dx) {
        vp.znear = zoffset;
        vp.zfar = zoffset + zscale;
    } else {
        vp.znear = zoffset - zscale;
        vp.zfar = zoffset + zscale;
    }
    vp.znear = std::clamp(vp.znear, 0.0, 1.0);
    vp.zfar = std::clamp(vp.zfar, 0.0, 1.0);
    if (std::memcmp(&vp, &state_.viewport, sizeof(vp)) != 0 || !state_.valid) {
        [e setViewport:vp];
        state_.viewport = vp;
    }
    const uint32_t tl = r(reg::PA_SC_GENERIC_SCISSOR_TL), br = r(reg::PA_SC_GENERIC_SCISSOR_TL + 4);
    const uint32_t vtl = r(reg::PA_SC_VPORT_SCISSOR_0_TL), vbr = r(reg::PA_SC_VPORT_SCISSOR_0_TL + 4);
    int32_t x0 = std::max<int32_t>(tl & 0x7FFF, vtl & 0x7FFF), y0 = std::max<int32_t>((tl >> 16) & 0x7FFF, (vtl >> 16) & 0x7FFF);
    int32_t x1 = std::min<int32_t>(br & 0x7FFF, vbr & 0x7FFF), y1 = std::min<int32_t>((br >> 16) & 0x7FFF, (vbr >> 16) & 0x7FFF);
    const auto edge = [&](int32_t v, float s) { return static_cast<int32_t>(std::ceil(v * s - 0.5f)); };
    x0 = std::clamp<int32_t>(edge(x0, pass_scale_x), 0, static_cast<int32_t>(pass_width_));
    y0 = std::clamp<int32_t>(edge(y0, pass_scale_y), 0, static_cast<int32_t>(pass_height_));
    x1 = std::clamp<int32_t>(edge(x1, pass_scale_x), x0, static_cast<int32_t>(pass_width_));
    y1 = std::clamp<int32_t>(edge(y1, pass_scale_y), y0, static_cast<int32_t>(pass_height_));
    if (x1 <= x0 || y1 <= y0) return; // nothing inside: Metal takes no empty scissor
    const MTLScissorRect sc{static_cast<NSUInteger>(x0), static_cast<NSUInteger>(y0) + band_y, static_cast<NSUInteger>(x1 - x0),
                            static_cast<NSUInteger>(y1 - y0)};
    if (std::memcmp(&sc, &state_.scissor, sizeof(sc)) != 0 || !state_.valid) {
        [e setScissorRect:sc];
        state_.scissor = sc;
    }
    state_.valid = true;

    const uint32_t mode = r(reg::PA_SU_SC_MODE_CNTL);
    const bool cull_front = mode & 1, cull_back = mode & 2;
    if (cull_front && cull_back && topology_class == 2) return; // everything culled
    static const bool no_cull = std::getenv("NFS_METAL_NO_CULL") != nullptr;
    static const bool flip_winding = std::getenv("NFS_METAL_FLIP_WINDING") != nullptr;
    const MTLCullMode cull = no_cull ? MTLCullModeNone : cull_front ? MTLCullModeFront : cull_back ? MTLCullModeBack : MTLCullModeNone;
    if (state_.cull != static_cast<int>(cull)) {
        [e setCullMode:cull];
        state_.cull = static_cast<int>(cull);
    }
    const MTLWinding winding = (((mode >> 2) & 1) != 0) != flip_winding ? MTLWindingClockwise : MTLWindingCounterClockwise;
    if (state_.winding != static_cast<int>(winding)) {
        [e setFrontFacingWinding:winding];
        state_.winding = static_cast<int>(winding);
    }
    const MTLTriangleFillMode fill =
        ((mode >> 3) & 3) && ((mode >> 5) & 7) == 1 ? MTLTriangleFillModeLines : MTLTriangleFillModeFill;
    if (state_.fill != static_cast<int>(fill)) {
        [e setTriangleFillMode:fill];
        state_.fill = static_cast<int>(fill);
    }
    const uint32_t clip = r(reg::PA_CL_CLIP_CNTL);
    const MTLDepthClipMode clip_mode = ((clip >> 26) & 3) == 3 ? MTLDepthClipModeClamp : MTLDepthClipModeClip;
    if (state_.clip != static_cast<int>(clip_mode)) {
        [e setDepthClipMode:clip_mode];
        state_.clip = static_cast<int>(clip_mode);
    }
    float bias[3] = {0, 0, 0};
    if ((mode >> 11) & 1) {
        bias[0] = std::bit_cast<float>(r(reg::PA_SU_POLY_OFFSET_FRONT_SCALE + 4));
        bias[1] = std::bit_cast<float>(r(reg::PA_SU_POLY_OFFSET_FRONT_SCALE)) / 16.0f;
        bias[2] = std::bit_cast<float>(r(reg::PA_SU_POLY_OFFSET_CLAMP));
    }
    if (std::memcmp(bias, state_.bias, sizeof(bias)) != 0) {
        [e setDepthBias:bias[0] slopeScale:bias[1] clamp:bias[2]];
        std::memcpy(state_.bias, bias, sizeof(bias));
    }
    const float blend[4] = {std::bit_cast<float>(r(reg::CB_BLEND_RED)), std::bit_cast<float>(r(reg::CB_BLEND_RED + 4)),
                            std::bit_cast<float>(r(reg::CB_BLEND_RED + 8)), std::bit_cast<float>(r(reg::CB_BLEND_RED + 12))};
    if (std::memcmp(blend, state_.blend, sizeof(blend)) != 0) {
        [e setBlendColorRed:blend[0] green:blend[1] blue:blend[2] alpha:blend[3]];
        std::memcpy(state_.blend, blend, sizeof(blend));
    }
    const bool stencil_aspect = depth != nullptr && has_stencil(depth->texture.pixelFormat);
    const bool backface = (depth_control >> 7) & 1;
    const uint32_t ref = r(reg::DB_STENCILREFMASK), ref_bf = backface ? r(reg::DB_STENCILREFMASK_BF) : ref;
    id<MTLDepthStencilState> dss = depth_stencil(depth_control, depth != nullptr, stencil_aspect, ref, ref_bf);
    if (dss != bound_dss_) {
        [e setDepthStencilState:dss];
        bound_dss_ = dss;
    }
    if (stencil_aspect) {
        const int64_t sr = int64_t{ref & 0xFF} << 8 | (ref_bf & 0xFF);
        if (state_.stencil_ref != sr) {
            [e setStencilFrontReferenceValue:ref & 0xFF backReferenceValue:ref_bf & 0xFF];
            state_.stencil_ref = sr;
        }
    }

    if (tape24_ && !stream_out && !tape24_->failed && reuse26_) {
        // Never detach a draw from a mixed or predicted wider pass.
        if (omit26_ != pass26(logical)) tape24_->fail(2);
        else if (omit26_) ++omitted26_[omit26_];
    }
    if (tape24_ && !stream_out && !tape24_->failed && !omit26_) {
        auto& p = *tape24_;
        const double start = stats23_ ? now_seconds() : 0;
        p.ops.emplace_back(Op24::Draw, unsigned(p.draws.size()));
        auto& b = p.draws.emplace_back();
        b.pipe = pipe;
        b.depth = dss;
        b.indices = index_buffer;
        b.offset = index_offset;
        b.topology = topology;
        b.state = state_;
        b.instances = instances;
        b.count = indexed ? index_count : d.count;
        b.record = unsigned(recs_[rec_cur_].draws.size()) - 1;
        b.discard = rasterizer_discard;
        // Match the original guest quad before using the converted Metal index count.
        if (d.count == 4 && colors[0] && !depth && (mips30_ || filters30_ || mask30_))
            b.effect30 = effect30(colors[0]->address, colors[0]->pitch, colors[0]->height);
        b.depthAddr = depth ? depth->address : 0;
        b.solar34 = solar34;
        b.shadowCaster = !colors[0] && depth && casterMap32(depth->address) && depth->pitch == 1024 && depth->height == 1024;
        std::memcpy(b.tail, &dc.base_vertex, sizeof b.tail);
        if (indexed) {
            auto& chunk = chunks_[current_chunk_];
            if (chunk.buffer != index_buffer) p.fail(3);
            if (!chunk.lease) chunk.lease = std::make_shared<int>(0);
            if (p.leases.empty() || p.leases.back() != chunk.lease) p.leases.push_back(chunk.lease);
        }
        b.first = unsigned(p.uses.size());
        auto use = [&](const abi::Buffer& v, unsigned slot) {
            if (v.size) p.uses.push_back({v,slot});
        };
        for (unsigned k = 0; k < 16; ++k) {
            if (vs->info.vb_extent[k]) use(dc.vb[k],64+k);
            if (vs->info.constant_bank_mask & (1u<<k)) use(dc.vs_cb[k],k);
            if (ps->info.constant_bank_mask & (1u<<k)) use(dc.ps_cb[k],16+k);
            if (vs->info.buffer_mask & (1u<<k)) use(dc.vs_buf[k],32+k);
            if (ps->info.buffer_mask & (1u<<k)) use(dc.ps_buf[k],48+k);
        }
        b.last = unsigned(p.uses.size());
        b.tex = unsigned(p.textures.size());
        for (unsigned k = 0; k < abi::kTextureSlots; ++k) {
            if (vs->info.texture_mask & (1u<<k))
                p.textures.push_back({vs_textures[k].texture, vs_textures[k].sampler, k});
            if (!rasterizer_discard && (ps->info.texture_mask & (1u<<k)))
                p.textures.push_back({ps_textures[k].texture, ps_textures[k].sampler, 32+k});
        }
        b.endTex = unsigned(p.textures.size());
        if (strips33_ && !stream_out && !rasterizer_discard && depth && depth->address==0xf58e0000 &&
            instances==1 && d.source==Draw::kAuto && r(reg::VGT_PRIMITIVE_TYPE)==6 &&
            dc.vb[0].stride==28 && d.count>=4 && d.count<=4096 &&
            (colorStrip33(vs->glsl_hash,ps->glsl_hash) || depthStrip33(vs->glsl_hash,ps->glsl_hash))){
            if(stripTick33_!=epoch30_){stripTick33_=epoch30_;strips33data_.clear();}
            const uint64_t off=uint64_t{dc.base_vertex}*28;
            const uint64_t addr=uint64_t{r(kResourceBase+resource::kVsAttrib*resource::kWords*4)}+off;
            const unsigned size=d.count*28;
            if(strips33data_.size()<32 && off+size<=dc.vb[0].size && addr+size<=0x100000000ull &&
               guest_memory_committed(uint32_t(addr),size)){
                const auto* v=reinterpret_cast<const uint8_t*>(guest_pointer(uint32_t(addr)));
                strips33data_.push_back({unsigned(p.draws.size()-1),uint32_t(addr),std::vector<uint8_t>(v,v+size)});
            }
        }
        if (kind4 != Sprites4::None && dense4 && !rasterizer_discard &&
            (kind4==Sprites4::Probe ? r(reg::VGT_PRIMITIVE_TYPE)==1 : convert==Convert::kQuads)) {
            const unsigned count4 = kind4==Sprites4::Probe ? d.count : d.count & ~3u;
            const auto& vb4=dc.vb[0];
            const uint64_t offset4=uint64_t{dc.base_vertex}*vb4.stride;
            const uint64_t start4=uint64_t{r(kResourceBase + resource::kVsAttrib*resource::kWords*4)}+offset4;
            if (count4 && offset4+count4*vb4.stride<=vb4.size && start4+count4*vb4.stride<=0x100000000ull &&
                guest_memory_committed(uint32_t(start4),count4*vb4.stride))
                sprites4_.record(epoch30_,unsigned(p.draws.size()-1),kind4,vs->glsl_hash,colors[0]->address,
                         vb4.stride,dc.base_vertex,count4,guest_pointer(uint32_t(start4)),
                         &regs.value[reg::SQ_ALU_CONSTANT0_256 >> 2]);
        }
        for (int k = 0; k < 2; ++k) {
            const auto* s = k ? ps : vs;
            b.shader[k] = s->glsl_hash;
            if (!s->info.uses_registers || (k && rasterizer_discard)) continue;
            const auto* data = reinterpret_cast<const uint8_t*>(&regs.value[
                (k ? reg::SQ_ALU_CONSTANT0_0 : reg::SQ_ALU_CONSTANT0_256) >> 2]);
            b.off[k] = unsigned(p.regs.size());
            b.len[k] = 16 * (s->info.register_count ? s->info.register_count : 256u);
            p.regs.insert(p.regs.end(), data, data + b.len[k]);
        }
        if (p.draws.size() > 16000 || p.regs.size() > (16u<<20)) p.fail(4);
        if (stats23_) report24_.capture += (now_seconds()-start)*1000;
    }
    if (indexed) {
        [e drawIndexedPrimitives:topology
                      indexCount:index_count
                       indexType:MTLIndexTypeUInt32
                     indexBuffer:index_buffer
               indexBufferOffset:index_offset
                   instanceCount:instances];
    } else {
        [e drawPrimitives:topology vertexStart:0 vertexCount:d.count instanceCount:instances];
    }
    if (stream_out) stream_out_pending_ = true;
    if (stream_out && async24_) streamDirty24_ = true;

    const uint64_t now = ++events_;
    if (trace_replay_frame()) {
        std::fprintf(stderr, "r60draw %s serial=%llu vs=%016llx ps=%016llx rt=%08x mask=%x z=%08x dc=%x count=%u\n",
                     replaying_ ? "replay" : "real", (unsigned long long)now, (unsigned long long)vs->glsl_hash,
                     (unsigned long long)ps->glsl_hash, colors[0] ? colors[0]->address : 0u, target_mask,
                     depth ? depth->address : 0u, depth_control, d.count);
    }
    for (uint32_t i = 0; i < color_count; ++i) {
        if (colors[i] && ((target_mask >> (4 * i)) & 0xF) != 0) {
            colors[i]->ever_drawn = true;
            colors[i]->written = now;
            note_written(colors[i]);
        }
    }
    if (depth_views_) {
        if (draw_writes_depth && depth != nullptr && depth == pass_targets_.depth) pass_depth_written_ = true;
        if (samples_depth_target(pass_targets_.depth)) pass_depth_sampled_ = true;
    }
    if (depth && (depth_views_ ? draw_writes_depth : (((depth_control >> 2) & 1) || (stencil_aspect && (depth_control & 1))))) {
        depth->ever_drawn = true;
        depth->written = now;
    }
}

} // namespace
} // namespace mtl

std::unique_ptr<Backend> make_metal_backend() { return std::make_unique<mtl::Renderer>(); }

} // namespace cafe::gpu
