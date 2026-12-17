#include <metal_stdlib>
using namespace metal;

// xy = independent frequency, z = half-plane offset, w = conjugate row or -1.
inline float2 conj2(float2 p) { return float2(p.x, -p.y); }
// All interpolation corners are within one period of the origin.
inline uint wrap(int i, uint d) { return uint(i<0 ? i + int(d) : i); }
inline uint voxel(int3 a, uint d) {
    return (wrap(a.z,d)*d + wrap(a.y,d))*(d/2+1) + uint(a.x);
}

struct Cell {
    int3 base;
    float3 frac;
    bool flip;
};

inline Cell rotate_cell(device const float* r, float2 xy, uint d) {
    #pragma clang fp contract(off)
    float3 q = float3(r[0],r[3],r[6])*xy.x + float3(r[1],r[4],r[7])*xy.y;
    bool flip = q.x < 0;
    if (flip) q = -q;
    // SO(3) inputs are assumed. Clamp before conversion to protect buffer bounds.
    float h = float(d/2-1);
    q = clamp(q, float3(0,-h,-h), float3(h));
    float3 base = floor(q);
    return {int3(base), q-base, flip};
}

inline float2 shift_by(float2 p, float2 xy, float2 shift, uint d) {
    // Keep large box-scale shifts out of the FP32 phase product. The
    // integer dot is exact; fractional residuals stay below half a pixel.
    float2 whole = rint(shift.yx);
    int cycles = int(xy.x)*int(whole.x) + int(xy.y)*int(whole.y);
    float bounded = float(cycles % int(d)) + dot(xy,shift.yx-whole);
    float a = bounded * (6.283185307179586f / float(d));
    float s = precise::sin(a), c = precise::cos(a);
    return float2(p.x*c-p.y*s, p.x*s+p.y*c);
}

// CTF(chi + shift) = a*cos(shift) + b*sin(shift). Callers using only
// the first coordinate leave the complementary component dead.
inline float2 ctf_basis(device const float* a, float2 xy) {
    // Match the quadratic reference's order, including separate sin and cos.
    #pragma clang fp contract(off)
    float x2 = xy.x*xy.x, y2 = xy.y*xy.y, u = x2+y2;
    float chi = a[0]*x2 + a[1]*(xy.x*xy.y) + a[2]*y2 - a[3]*(u*u) + a[5];
    float s = precise::sin(chi), c = precise::cos(chi);
    return -precise::exp(-a[4]*u) * float2(a[6]*s + a[7]*c, a[6]*c - a[7]*s);
}

inline float ctf_at(device const float* a, float2 xy) {
    return ctf_basis(a,xy).x;
}

inline float2 linear_sample(device const float2* v, Cell a, uint d) {
    float2 sum = 0;
    // Adjacent x samples share the wrapped row and plane address.
    for (int z=0; z<2; ++z) {
        float wz = z ? a.frac.z : 1-a.frac.z;
        for (int y=0; y<2; ++y) {
            uint row = voxel(a.base+int3(0,y,z),d);
            float wyz = wz*(y ? a.frac.y : 1-a.frac.y);
            sum += wyz*((1-a.frac.x)*v[row] + a.frac.x*v[row+1]);
        }
    }
    if (a.flip) sum = conj2(sum);
    return sum;
}

inline float4 catmull_rom(float t) {
    float u = 1.0f-t;
    return float4(-0.5f*t*u*u, 1.0f+t*t*(1.5f*t-2.5f),
                  0.5f*t*(1.0f+t*(4.0f-3.0f*t)), -0.5f*t*t*u);
}

// A stencil may cross kx=0 even when its centre is in the stored half.
inline float2 cubic_sample(device const float2* v, Cell a, uint d) {
    float4 wx=catmull_rom(a.frac.x), wy=catmull_rom(a.frac.y), wz=catmull_rom(a.frac.z);
    float2 sum = 0;
    // The interior uses four adjacent x values and one address calculation
    // per row. The slow edge handles Hermitian reflection corner by corner.
    if (a.base.x>0 && a.base.x+2<=int(d/2)) {
        for(int z=0; z<4; ++z) for(int y=0; y<4; ++y) {
            uint i=voxel(a.base+int3(-1,y-1,z-1),d);
            float2 row=wx.x*v[i]+wx.y*v[i+1]+wx.z*v[i+2]+wx.w*v[i+3];
            sum+=(wy[y]*wz[z])*row;
        }
        return a.flip ? conj2(sum) : sum;
    }
    for(int z=0; z<4; ++z) for(int y=0; y<4; ++y) {
        float2 row = 0;
        for(int x=0; x<4; ++x) {
            int3 t = a.base+int3(x,y,z)-1;
            if (abs(t.x)>int(d/2)) continue;
            float2 value = t.x<0 ? conj2(v[voxel(-t,d)]) : v[voxel(t,d)];
            row += wx[x]*value;
        }
        sum += (wy[y]*wz[z])*row;
    }
    return a.flip ? conj2(sum) : sum;
}

kernel void project_slice(device const float2* v, device const float* rot,
                          device const int4* coords, device const float2* shifts,
                          device float2* out, constant uint& d, constant uint& k,
                          constant uint& compact, constant uint& shifted,
                          uint id [[thread_position_in_grid]]) {
    uint m = id/k;
    int4 g = coords[id%k];
    Cell a = rotate_cell(rot+9*m, float2(g.xy), d);
    float2 sum = (compact & 2u) ? cubic_sample(v,a,d) : linear_sample(v,a,d);
    if (shifted) sum = shift_by(sum,float2(g.xy),-shifts[m],d);
    if (g.z==0) sum.y = 0;
    if (compact & 1u) out[id] = sum;
    else {
        uint start = m*d*(d/2+1);
        out[start+g.z] = sum;
        if (g.w >= 0) out[start+g.w] = conj2(sum);
    }
}

inline float4 observation(device const float2* p, device const float* coeff,
                          device const float2* shifts, uint n, int4 g, uint d, uint flags) {
    float2 obs = p[n*d*(d/2+1)+g.z];
    if (flags & 2u) obs = shift_by(obs,float2(g.xy),shifts[n],d);
    float c = (flags & 1u) ? ctf_at(coeff+8*n,float2(g.xy)) : 1.0f;
    return float4(obs,c,g.z==0 ? 1.0f : 2.0f);
}

kernel void pack_obs(device const float2* p, device const float* coeff,
                     device const float2* shifts, device const int4* coords,
                     device float4* out, constant uint& d, constant uint& k,
                     constant uint& flags, uint id [[thread_position_in_grid]]) {
    out[id] = observation(p,coeff,shifts,id/k,coords[id%k],d,flags);
}

// One SIMD group owns a particle-by-pose tile. Each lane streams every
// 32nd frequency; intermediate pairwise residuals never enter global memory.
template <uint A, uint B>
inline void score_tile(device const float4* f, device const float2* s,
                       device float* scores, uint n, uint m, uint k, uint splits,
                       uint id, uint lane) {
    uint tile = id/32, part = tile % splits;
    tile /= splits;
    uint cols = (m+B-1)/B, row = (tile/cols)*A, col = (tile%cols)*B;
    float acc[A][B] = {};
    for (uint j=part*32+lane; j<k; j+=32*splits) {
        float2 v[B];
        #pragma unroll
        for (uint b=0; b<B; ++b) v[b] = s[min(col+b,m-1)*k+j];
        #pragma unroll
        for (uint a=0; a<A; ++a) {
            float4 u = f[min(row+a,n-1)*k+j];
            #pragma unroll
            for (uint b=0; b<B; ++b) {
                float2 diff = u.z*v[b]-u.xy;
                acc[a][b] = fma(u.w,dot(diff,diff),acc[a][b]);
            }
        }
    }
    #pragma unroll
    for (uint a=0; a<A; ++a) {
        #pragma unroll
        for (uint b=0; b<B; ++b) {
            float val = simd_sum(acc[a][b]);
            if (lane==0 && row+a<n && col+b<m)
                scores[((row+a)*m+col+b)*splits+part] = val;
        }
    }
}

#define SCORE_KERNEL(NAME,A,B) \
kernel void NAME(device const float4* f, device const float2* s, device float* scores, \
                 constant uint& n, constant uint& m, constant uint& k, constant uint& splits, \
                 uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    score_tile<A,B>(f,s,scores,n,m,k,splits,id,lane); \
}
SCORE_KERNEL(score11,1,1)
SCORE_KERNEL(score24,2,4)
SCORE_KERNEL(score44,4,4)
SCORE_KERNEL(score48,4,8)
SCORE_KERNEL(score88,8,8)

inline void deposit_linear(Cell a, float3 value, device atomic_float* num, device atomic_float* den, uint d) {
    for (int z=0; z<2; ++z) {
        float wz = z ? a.frac.z : 1-a.frac.z;
        for (int y=0; y<2; ++y) {
            uint row = voxel(a.base+int3(0,y,z),d);
            float wyz = wz*(y ? a.frac.y : 1-a.frac.y);
            for (uint x=0; x<2; ++x) {
                float scale = wyz*(x ? a.frac.x : 1-a.frac.x);
                if (scale==0) continue;
                uint t = row+x;
                atomic_fetch_add_explicit(num+2*t,scale*value.x,memory_order_relaxed);
                atomic_fetch_add_explicit(num+2*t+1,scale*value.y,memory_order_relaxed);
                atomic_fetch_add_explicit(den+t,scale*value.z,memory_order_relaxed);
            }
        }
    }
}

inline float3 plane_source(device const float2* p, device const float* rot,
                           device const int4* coords, device const float* coeff,
                           device const float2* shifts, device const float* weights,
                           device const int* order, device const int* offsets,
                           uint d, uint k, uint flags, uint id, thread Cell& a) {
    uint group = id/k;
    int4 g = coords[id%k];
    bool grouped = flags & 8u;
    uint begin = grouped ? uint(offsets[group]) : group;
    uint end = grouped ? uint(offsets[group+1]) : group+1;
    uint first = grouped ? uint(order[begin]) : group;
    a = rotate_cell(rot+9*first,float2(g.xy),d);
    // Equal rotations share the same interpolation stencil. Evaluate CTF, weight
    // and shift separately before summing; never average the CTF itself.
    float3 value = 0;
    for (uint i=begin; i<end; ++i) {
        uint n = grouped ? uint(order[i]) : i;
        if (flags & 32u) {
            value += float3(p[n*k+id%k],coeff[n*k+id%k]);
            continue;
        }
        float4 u = observation(p,coeff,shifts,n,g,d,flags);
        float w = (flags & 4u) ? weights[n] : 1.0f;
        value += float3(u.xy*u.z,u.z*u.z)*w;
    }
    if (a.flip) value.y = -value.y;
    if (g.z==0) value *= 0.5f;
    return value;
}

kernel void scatter_plane(device const float2* p, device const float* rot,
                          device const int4* coords, device const float* coeff,
                          device const float2* shifts, device const float* weights,
                          device atomic_float* num, device atomic_float* den,
                          device const int* order, device const int* offsets,
                          constant uint& d, constant uint& k, constant uint& flags,
                          uint id [[thread_position_in_grid]]) {
    Cell a;
    float3 value=plane_source(p,rot,coords,coeff,shifts,weights,order,offsets,d,k,flags,id,a);
    if (flags & 16u) {
        float4 wx=catmull_rom(a.frac.x), wy=catmull_rom(a.frac.y), wz=catmull_rom(a.frac.z);
        for(int z=0; z<4; ++z) for(int y=0; y<4; ++y) for(int x=0; x<4; ++x) {
            int3 pos=a.base+int3(x,y,z)-1;
            float w=wx[x]*wy[y]*wz[z];
            if (w==0 || abs(pos.x)>int(d/2)) continue;
            uint t=voxel(pos.x<0 ? -pos : pos,d);
            atomic_fetch_add_explicit(num+2*t,w*value.x,memory_order_relaxed);
            atomic_fetch_add_explicit(num+2*t+1,(pos.x<0 ? -w : w)*value.y,memory_order_relaxed);
            atomic_fetch_add_explicit(den+t,abs(w)*value.z,memory_order_relaxed);
        }
        return;
    }
    deposit_linear(a,value,num,den,d);
}

// Boundary voxels got half multiplicity. One thread per unordered pair
// restores both partners, doubling a self-pair's real part and cancelling Im.
kernel void fold_boundary(device float2* num, device float* den, constant uint& d,
                          uint i [[thread_position_in_grid]]) {
    uint z=i/d, y=i%d, j=((d-z)%d)*d+(d-y)%d;
    if (i>j) return;
    uint h=d/2+1;
    for (uint c=0; c<2; ++c) {
        uint a=i*h+c*(h-1), b=j*h+c*(h-1);
        float2 v=num[a]+conj2(num[b]);
        float w=den[a]+den[b];
        num[a]=v; den[a]=w;
        if (a!=b) {num[b]=conj2(v); den[b]=w;}
    }
}

// Alternative for many distinct planes. Build one linked list per lower
// corner. No floating-point atomics, only one 32-bit exchange per sample.
struct Record {
    packed_float3 frac;
    uint next;
    packed_float3 value;
    uint pad;
};

kernel void index_cells(device const float2* p, device const float* rot,
                        device const int4* coords, device const float* coeff,
                        device const float2* shifts, device const float* weights,
                        device atomic_uint* heads, device Record* records,
                        device const int* order, device const int* offsets,
                        constant uint& d, constant uint& k, constant uint& flags,
                        uint id [[thread_position_in_grid]]) {
    Cell a;
    float3 value=plane_source(p,rot,coords,coeff,shifts,weights,order,offsets,d,k,flags,id,a);
    uint last = atomic_exchange_explicit(heads+voxel(a.base,d),id+1,memory_order_relaxed);
    records[id] = {packed_float3(a.frac),last,packed_float3(value),0};
}

// A 4^3 cell block produces a 5^3 vertex block, not 8*4^3 records.
// The local reduction has no write conflicts; only faces cross blocks.
kernel void reduce_bricks(device const uint* heads, device const Record* records,
                          device packed_float3* vertices, constant uint& d,
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float3 corner[8][64];
    uint bx = (d+7)/8, by = (d+3)/4;
    uint3 tile = uint3(group%bx,(group/bx)%by,group/(bx*by));
    uint3 pos = 4*tile+uint3(lane%4,(lane/4)%4,lane/16);
    uint cell = (pos.z*d+pos.y)*(d/2+1)+pos.x;
    float3 acc[8] = {};
    bool active = all(pos < uint3(d/2,d,d));
    for (uint ptr=active ? heads[cell] : 0; ptr; ) {
        Record rec = records[ptr-1];
        ptr = rec.next;
        float3 t = rec.frac, v = rec.value;
        #pragma unroll
        for (uint j=0; j<8; ++j) {
            float a = (j&4 ? t.z : 1-t.z)*(j&2 ? t.y : 1-t.y)*(j&1 ? t.x : 1-t.x);
            acc[j] += a*v;
        }
    }
    #pragma unroll
    for (uint j=0; j<8; ++j) corner[j][lane] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane; i<125; i+=64) {
        uint3 v = uint3(i%5,(i/5)%5,i/25);
        float3 sum = 0;
        #pragma unroll
        for (uint j=0; j<8; ++j) {
            uint3 a = v-uint3(j&1,(j>>1)&1,j>>2);
            if (all(a<4u)) sum += corner[j][a.x+4*a.y+16*a.z];
        }
        vertices[group*125+i]=packed_float3(sum);
    }
}

kernel void gather_bricks(device const packed_float3* vertices, device float2* num,
                          device float* den, constant uint& d, uint i [[thread_position_in_grid]]) {
    uint h = d/2+1, bx = (d+7)/8, by = (d+3)/4;
    // For a partial last block, its actual outer face wraps to row zero.
    uint last = (d-1)%4+1;
    uint3 p = uint3(i%h,(i/h)%d,i/(h*d));
    uint3 t = p/4, v = p%4;
    float3 sum = 0;
    for (uint z=0; z<=uint(v.z==0); ++z) {
        uint tz = (t.z+by-z)%by;
        for (uint y=0; y<=uint(v.y==0); ++y) {
            uint ty = (t.y+by-y)%by;
            uint base = (tz*by+ty)*bx;
            uint j = (v.z+(t.z==0 ? last : 4)*z)*25 + (v.y+(t.y==0 ? last : 4)*y)*5 + v.x;
            if (t.x<bx) sum += float3(vertices[(base+t.x)*125+j]);
            if (v.x==0 && t.x>0) sum += float3(vertices[(base+t.x-1)*125+j+4]);
        }
    }
    num[i]=sum.xy;
    den[i]=sum.z;
}

inline float2 cmul(float2 x,float2 y) {
    return float2(x.x*y.x-x.y*y.y,x.x*y.y+x.y*y.x);
}

kernel void compact_features(device const float2* y, device const float* coeff,
                             device const float2* shifts, device const int4* grid,
                             device const float* weights, device float4* features,
                             constant uint& k, constant uint& d0,
                             constant uint& weight_stride, constant uint& quadrature,
                             uint i [[thread_position_in_grid]]) {
    uint n=i/k, j=i%k;
    float2 xy=float2(grid[j].xy);
    float2 ctf=ctf_basis(coeff+8*n,xy);
    // Local pose search can visit 4x4 spatial tiles without rearranging Y.
    uint src=grid[j].w<0 ? j : uint(grid[j].w);
    features[i]=float4(shift_by(y[n*k+src],xy,shifts[n],d0),ctf.x,
                       quadrature ? ctf.y : weights[n*weight_stride+src]);
}

kernel void phase_table(device const int4* grid, device const float2* shifts,
                        device float2* out, constant uint& k, constant uint& d0,
                        uint i [[thread_position_in_grid]]) {
    out[i]=shift_by(float2(1,0),float2(grid[i%k].xy),shifts[i/k],d0);
}

// A one-use scorer can pass an already projected compact array (d=0).
inline float2 local_sample(device const float2* volume, device const float* rot,
                           device const int4* grid, uint d, uint k, uint pose, uint j) {
    if (!d) return volume[pose*k+j];
    Cell a=rotate_cell(rot+9*pose,float2(grid[j].xy),d);
    float2 v=linear_sample(volume,a,d);
    if (grid[j].z==0) v.y=0;
    return v;
}

// Reuse one trilinear projection for eight neighboring shift hypotheses.
// Each SIMD group reduces the full active frequency support for one pose.
kernel void local_scores(device const float2* volume, device const float* rot,
                         device const int4* grid, device const float4* features,
                         device const float2* phases, device float* scores,
                         constant uint& d, constant uint& k, constant uint& m,
                         constant uint& q, constant uint& shared_bank,
                         uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint blocks=(q+7)/8, row=id/32/blocks, first=(id/32%blocks)*8;
    uint n=row/m, pose=shared_bank ? row%m : row;
    float sums[8]={};
    for(uint j=lane;j<k;j+=32){
        float4 f=features[n*k+j];
        float2 pred=local_sample(volume,rot,grid,d,k,pose,j)*f.z;
        #pragma unroll
        for(uint b=0;b<8;++b){
            if(first+b<q){
                float2 residual=pred-cmul(f.xy,phases[(first+b)*k+j]);
                sums[b]=fma(f.w,dot(residual,residual),sums[b]);
            }
        }
    }
    #pragma unroll
    for(uint b=0;b<8;++b){
        float s=simd_sum(sums[b]);
        if(lane==0 && first+b<q) scores[row*q+first+b]=s;
    }
}

// CTF coefficients include the common astigmatic part and the per-candidate
// defocus. The projection and translated observation are evaluated only once.
kernel void defocus_scores(device const float2* projection, device const float4* features,
                           device const float* coeff, device const int4* grid, device float* scores,
                           constant uint& k, constant uint& q,
                           uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=id/32,n=row/q;
    float acc=0;
    for(uint j=lane;j<k;j+=32){
        float4 f=features[n*k+j];
        float c=ctf_at(coeff+8*row,float2(grid[j].xy));
        float2 e=projection[n*k+j]*c-f.xy;
        acc=fma(f.w,dot(e,e),acc);
    }
    float s=simd_sum(acc);
    if(lane==0) scores[row]=s;
}

// One task per retained orientation and frequency. Fold the translation
// mixture into the observation in registers, then deposit directly. No
// [particle,rotation,shift,frequency] tensor or intermediate source grid.
kernel void posterior_scatter(device const float4* features, device const float2* phases,
                              device const int* rows, device const float* prob,
                              device const float* mass, device const float* precision,
                              device const float* rot, device const int4* grid,
                              device atomic_float* num, device atomic_float* den,
                              constant uint& k, constant uint& q, constant uint& per_image,
                              constant uint& d, constant float& group_scale,
                              device atomic_uint* heads, device Record* records,
                              constant uint& indexed, uint id [[thread_position_in_grid]]) {
    uint t=id/k, j=id%k, n=rows[t];
    float2 z=0;
    for(uint a=0;a<q;++a) z+=prob[t*q+a]*phases[a*k+j];
    float4 f=features[n*k+j];
    float wc=precision[(per_image ? n*k : 0)+j]*f.z*group_scale;
    float3 value=float3(cmul(f.xy,z),max(mass[t],1.0e-8f)*f.z)*wc;
    int4 g=grid[j];
    Cell cell=rotate_cell(rot+9*t,float2(g.xy),d);
    if(cell.flip) value.y=-value.y;
    if(g.z==0) value*=0.5f;
    if(indexed){
        uint last=atomic_exchange_explicit(heads+voxel(cell.base,d),id+1,memory_order_relaxed);
        records[id]={packed_float3(cell.frac),last,packed_float3(value),0};
    }else{
        deposit_linear(cell,value,num,den,d);
    }
}

// Knuth TwoSum followed by renormalization. Floating-point reassociation
// would discard the residual, so rounding points are explicit here.
kernel void compensated_add(device float* hi, device float* lo, device const float* batch,
                            uint i [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float a=hi[i], b=batch[i];
    volatile float s=a+b;
    volatile float t=s-a;
    volatile float u=s-t;
    volatile float v=(a-u)+(b-t);
    volatile float low=lo[i]+v;
    volatile float high=s+low;
    volatile float delta=high-s;
    hi[i]=high;
    lo[i]=low-delta;
}

// One central translation and four exact opposite pairs fit in two float4
// vectors. The projection and the four complex phases are each loaded once.
kernel void local_nine(device const float2* volume, device const float* rot,
                       device const int4* grid, device const float4* features,
                       device const float2* phases, device const int* order,
                       device float* scores, constant uint& d, constant uint& k,
                       constant uint& m, constant uint& shared_bank,
                       uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=id/32, n=row/m, pose=shared_bank ? row%m : row;
    float4 pos=0, neg=0;
    float zero=0;
    for(uint j=lane;j<k;j+=32) {
        float4 f=features[n*k+j];
        float2 pred=local_sample(volume,rot,grid,d,k,pose,j)*f.z;
        float2 e=pred-f.xy;
        zero=fma(f.w,dot(e,e),zero);
        float4 c,s;
        #pragma unroll
        for(uint b=0;b<4;++b) {
            float2 p=phases[b*k+j];
            c[b]=p.x;
            s[b]=p.y;
        }
        float4 x=pred.x-f.x*c, y=pred.y-f.y*c, dx=f.y*s, dy=f.x*s;
        pos+=f.w*((x+dx)*(x+dx)+(y-dy)*(y-dy));
        neg+=f.w*((x-dx)*(x-dx)+(y+dy)*(y+dy));
    }
    zero=simd_sum(zero);
    pos=simd_sum(pos);
    neg=simd_sum(neg);
    if(lane==0){
        scores[row*9+order[0]]=zero;
        for(uint b=0;b<4;++b){
            scores[row*9+order[b+1]]=pos[b];
            scores[row*9+order[b+5]]=neg[b];
        }
    }
}

// The phase change from adding the same defocus to both axes depends only
// on squared radius. Share it across particles with the same optics.
kernel void defocus_basis(device const int4* grid, device const float* rates,
                          device float2* table, constant uint& width, constant uint& shell,
                          uint i [[thread_position_in_grid]]) {
    uint j=i%width;
    float u=float(j);
    if(!shell) {
        float2 xy=float2(grid[j].xy);
        u=dot(xy,xy);
    }
    float a=rates[i/width]*u;
    table[i]=float2(precise::cos(a),precise::sin(a));
}

// One SIMD group handles four positive/negative pairs and one frequency
// stripe. Sum squared complex residuals directly to preserve close fits.
kernel void defocus_pairs(device const float2* proj, device const float4* features,
                          device const float* weights, device const float2* basis,
                          device const int4* grid, device const int* order,
                          device float* partial, constant uint& k, constant uint& q,
                          constant uint& width, constant uint& shell,
                          constant uint& weight_stride, constant uint& stripes,
                          uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint tile=id/32, stripe=tile%stripes;
    uint pairs=(q+1)/2, blocks=(pairs+3)/4;
    uint n=tile/stripes/blocks, first=(tile/stripes%blocks)*4;
    float4 pos=0, neg=0;
    for(uint j=stripe*32+lane;j<k;j+=32*stripes) {
        float4 f=features[n*k+j];
        float2 p=proj[n*k+j];
        float w=weights[n*weight_stride+j];
        uint u=j;
        if(shell) {
            int2 xy=grid[j].xy;
            u=uint(xy.x*xy.x+xy.y*xy.y);
        }
        float4 c=0, s=0;
        #pragma unroll
        for(uint b=0;b<4;++b) {
            if(first+b<pairs) {
                float2 cs=basis[(first+b)*width+u];
                c[b]=cs.x;
                s[b]=cs.y;
            }
        }
        float4 ce=f.z*c, se=f.w*s;
        float4 x=p.x*ce-f.x, y=p.y*ce-f.y;
        float4 dx=p.x*se, dy=p.y*se;
        pos+=w*((x+dx)*(x+dx)+(y+dy)*(y+dy));
        neg+=w*((x-dx)*(x-dx)+(y-dy)*(y-dy));
    }
    pos=simd_sum(pos);
    neg=simd_sum(neg);
    if(lane==0) {
        for(uint b=0;b<4 && first+b<pairs;++b) {
            uint a=first+b;
            partial[(n*q+order[a])*stripes+stripe]=pos[b];
            if(a<q/2) partial[(n*q+order[q-1-a])*stripes+stripe]=neg[b];
        }
    }
}

// Cubic deposition covers 4^3 neighbors. Reduce 4^3 source cells into a
// 7^3 halo tile before committing to device memory. Evaluating one z offset
// per pass uses 21872 bytes of vector storage and two occupancy flags.
kernel void reduce_cubic(device const uint* heads, device const Record* records,
                         device atomic_float* num, device atomic_float* den,
                         constant uint& d, uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float3 plane[16][64];
    threadgroup float3 halo[343];
    uint bx=(d+7)/8, by=(d+3)/4;
    uint3 origin=4*uint3(group%bx,(group/bx)%by,group/(bx*by));
    uint3 c=origin+uint3(lane%4,(lane/4)%4,lane/16);
    uint i=(c.z*d+c.y)*(d/2+1)+c.x;
    uint head=all(c<uint3(d/2,d,d)) ? heads[i] : 0;
    // Every subgroup must reach the same barriers. An empty block can
    // return collectively before reading any records.
    threadgroup uint occupied[2];
    bool active=simd_any(head!=0);
    if(lane%32==0) occupied[lane/32]=uint(active);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!(occupied[0]|occupied[1])) return;
    for(uint oz=0;oz<4;++oz) {
        float3 acc[16]={};
        for(uint ptr=head;ptr;) {
            Record rec=records[ptr-1];
            ptr=rec.next;
            float3 t=rec.frac,v=rec.value;
            float4 wx=catmull_rom(t.x), wy=catmull_rom(t.y)*catmull_rom(t.z)[oz];
            #pragma unroll
            for(uint j=0;j<16;++j) {
                float w=wx[j%4]*wy[j/4];
                acc[j]+=float3(w*v.xy,abs(w)*v.z);
            }
        }
        #pragma unroll
        for(uint j=0;j<16;++j) plane[j][lane]=acc[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=lane;j<196;j+=64) {
            uint2 xy=uint2(j%7,(j/7)%7);
            float3 sum=0;
            #pragma unroll
            for(uint p=0;p<16;++p) {
                uint2 src=xy-uint2(p%4,p/4);
                if(all(src<4u)) sum+=plane[p][(j/49)*16+4*src.y+src.x];
            }
            uint pos=49*oz+j;
            if(oz>0 && j<147) sum+=halo[pos];
            halo[pos]=sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint j=lane;j<343;j+=64) {
        float3 v=halo[j];
        int3 p=int3(origin)+int3(j%7,(j/7)%7,j/49)-1;
        if(abs(p.x)>int(d/2) || all(v==0)) continue;
        if(p.x<0) {p=-p; v.y=-v.y;}
        // Last partial blocks and negative-x reflections both cross seams.
        p.yz=(p.yz+2*int(d))%int(d);
        uint dst=voxel(p,d);
        atomic_fetch_add_explicit(num+2*dst,v.x,memory_order_relaxed);
        atomic_fetch_add_explicit(num+2*dst+1,v.y,memory_order_relaxed);
        atomic_fetch_add_explicit(den+dst,v.z,memory_order_relaxed);
    }
}

// Canonical D2 on a cubic rFFT grid. Each signed permutation lands on the
// grid. For interior x the two negative-x samples are stored at the antipode.
// At x=0 and Nyquist both signs are explicit aliases; do not conjugate there.
kernel void d2_average(device const float2* value, device const float* weight,
                       device float2* out, device float* out_weight,
                       constant uint& d, constant uint& with_weight,
                       uint i [[thread_position_in_grid]]) {
    uint h=d/2+1, x=i%h, y=(i/h)%d, z=i/(h*d);
    uint yr=y ? d-y : 0, zr=z ? d-z : 0;
    uint j=(z*d+yr)*h+x, k=(zr*d+y)*h+x, l=(zr*d+yr)*h+x;
    float2 a=0.25f*value[i]+0.25f*value[l];
    float2 b=0.25f*value[j]+0.25f*value[k];
    if(x && x<d/2) b.y=-b.y;
    out[i]=a+b;
    if(with_weight) {
        float p=0.25f*weight[i]+0.25f*weight[l];
        float q=0.25f*weight[j]+0.25f*weight[k];
        out_weight[i]=p+q;
    }
}

// The polar grid is in native Fourier pixels. Callers supply coordinates
// already scaled to the twice-oversampled box. The raw table is real-Hermitian.
kernel void template_rings(device const float2* fine, device const float* frames,
                           device const float2* xy, device float2* values,
                           constant uint& d, constant uint& k,
                           uint i [[thread_position_in_grid]]) {
    values[i] = cubic_sample(fine, rotate_cell(frames+9*(i/k),xy[i%k],d),d);
}

kernel void particle_rings(device const float2* fine, device const float2* xy,
                           device float2* values, constant uint& d, constant uint& k,
                           uint i [[thread_position_in_grid]]) {
    float2 p=xy[i%k], b=floor(p), w=p-b;
    float4 wx=catmull_rom(w.x), wy=catmull_rom(w.y);
    device const float2* img = fine+(i/k)*d*(d/2+1);
    float2 s = 0;
    for (int y=0; y<4; ++y) {
        float2 row = 0;
        for (int x=0; x<4; ++x) {
            int2 ij=int2(b)+int2(x,y)-1;
            bool neg = ij.x < 0;
            if (neg) ij = -ij;
            float2 a = img[uint((ij.y+int(d))%int(d))*(d/2+1)+uint(ij.x)];
            row += wx[x] * (neg ? conj2(a) : a);
        }
        s += wy[y]*row;
    }
    values[i]=s;
}

// One thread per angle. The log partition is accumulated over translations
// before sampling rotations. Read only the matching conditional rows later.
kernel void polar_lse(device const float* cross, device const float* logp,
                      device const float* energy, device float* z,
                      constant uint& views, constant uint& q,
                      uint i [[thread_position_in_grid]]) {
    const uint span=views*256, n=i/span;
    float mx=-INFINITY, mass=0;
    for(uint r=0; r<q; ++r) {
        float x=cross[i+(n*(q-1)+r)*span] + logp[n*q+r];
        float next=max(mx,x);
        mass = mass*exp(mx-next) + exp(x-next);
        mx=next;
    }
    z[i]=mx+log(mass)-0.5f*energy[i];
}
