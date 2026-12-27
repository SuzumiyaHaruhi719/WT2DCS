// Collapse the two ray lists into covered runs of 32 samples. The cache is
// independent of the DCS colours, so all three rounds reuse the intersections.
struct Hit { f:u32, a:f32, b:f32, depth:f32 }
struct Tri { uv:array<vec2f,3>, id:u32, decal:u32, normal:vec3f, pad:u32 }
struct Pic { w:u32, h:u32, offset:u32, pad:u32 }
struct Sample { paint:u32, f:u32, pixel:u32 }
struct Run { start:u32, pixels:array<Sample,32> }
@group(0) @binding(0) var<storage,read> wa:array<Hit>;
@group(0) @binding(1) var<storage,read> da:array<Hit>;
@group(0) @binding(2) var<storage,read> wt:array<Tri>;
@group(0) @binding(3) var<storage,read> dcs:array<Tri>;
@group(0) @binding(4) var<storage,read> layers:array<vec2f>;
@group(0) @binding(5) var<storage,read> pics:array<Pic>;
@group(0) @binding(6) var<storage,read> rgb:array<u32>;
@group(0) @binding(7) var<storage,read_write> count:atomic<u32>;
@group(0) @binding(8) var<storage,read_write> runs:array<Run>;
@group(0) @binding(9) var<storage,read> size:array<u32>;

fn pixel(u:vec2f,i:u32)->u32{
    let p=pics[i];
    let xy=min(vec2u(vec2f(u.x,1.-u.y)*vec2f(f32(p.w),f32(p.h))),vec2u(p.w-1u,p.h-1u));
    return xy.x+xy.y*p.w;
}
fn uv(t:Tri,h:Hit)->vec2f{
    return t.uv[0]*h.a+t.uv[1]*h.b+t.uv[2]*(1.-h.a-h.b);
}
fn sample_pair(k:u32)->Sample{
    if k>=size[0]{return Sample();}
    let a=wa[k];
    if a.f==0xffffffffu{return Sample();}
    let t=wt[a.f];
    if t.id==0xffffffffu{return Sample();}
    let w=rgb[pics[t.id].offset+pixel(fract(uv(t,a)),t.id)];
    let no=Sample(w,0xffffffffu,0u);
    let b=da[k];
    if b.f==0xffffffffu||abs(a.depth-b.depth)>=0.035{return no;}
    let s=dcs[b.f];
    if abs(dot(t.normal,s.normal))<=0.5{return no;}
    if s.decal!=0xffffffffu{
        let i=b.f*3u;
        let q=layers[i]*b.a+layers[i+1u]*b.b+layers[i+2u]*(1.-b.a-b.b);
        let j=pixel(clamp(q,vec2f(0.),vec2f(1.)),s.decal);
        // Alpha occupies the beginning of rgb. DCS offsets index voting cells.
        if rgb[j]>127u{return Sample(w|((s.decal+1u)<<24u),b.f,j);}
    }
    if s.id==0xffffffffu{return no;}
    return Sample(w|((s.id+1u)<<24u),b.f,pixel(fract(uv(s,b)),s.id));
}
var<workgroup> active_run:array<atomic<u32>,4>;
var<workgroup> slot:array<u32,4>;
@compute @workgroup_size(128)
fn compact(@builtin(global_invocation_id) g:vec3u,@builtin(local_invocation_id) l:vec3u){
    let s=sample_pair(g.x);
    let i=l.x/32u;
    if s.paint>=0x1000000u||s.f==0xffffffffu{atomicOr(&active_run[i],1u);}
    workgroupBarrier();
    if l.x%32u==0u&&atomicLoad(&active_run[i])!=0u{
        let j=atomicAdd(&count,1u);
        runs[j].start=g.x;
        slot[i]=j+1u;
    }
    workgroupBarrier();
    if slot[i]>0u{runs[slot[i]-1u].pixels[l.x%32u]=s;}
}
