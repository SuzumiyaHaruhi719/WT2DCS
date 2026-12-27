struct Packed {px:u32,tri:u32,b:u32,wt:u32,w:u32,flags:u32,mult:u32}
struct Expanded {
    pos:vec3f,tri:u32,nrm:vec3f,px:u32,wtpos:vec3f,id:i32,
    uv:vec2f,cosine:f32,lift:f32,far:f32,open:f32,flags:u32,mult:u32
}
@group(0) @binding(0) var<storage,read> dcs:array<Dcs>;
@group(0) @binding(1) var<storage,read> wt:array<Surface>;
@group(0) @binding(2) var<storage,read> rows:array<Packed>;
@group(0) @binding(3) var<storage,read> inside:array<u32>;
@group(0) @binding(4) var<storage,read_write> table:array<Expanded>;
fn unpack(v:u32)->vec2f{return vec2f(f32(v&65535u),f32(v>>16u))/65535.;}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if(i>=arrayLength(&rows)){return;}
    let x=rows[i];
    if(x.tri==0xffffffffu){
        var e:Expanded;
        e.tri=x.tri;
        e.id=-1;
        e.mult=x.mult;
        table[i]=e;
        return;
    }
    let f=dcs[x.tri];
    let p=point(f,unpack(x.b));
    let n=normal(f);
    let hit=x.wt!=0xffffffffu;
    let g=wt[select(0u,x.wt,hit)];
    let w=unpack(x.w);
    let uv=(1.-(w.x+w.y))*g.uv0+w.x*g.uv1+w.y*g.uv2;
    let sure=(x.flags&65536u)!=0u;
    let q=select(location(g,w),p,sure);
    let d=q-p;
    let cosine=dot(n,select(g.n,n,sure));
    let o=unpack2x16float(x.flags).x;
    let openness=select(select(g.open[u32(cosine<0.)],o,o>=0.),1.,sure);
    let flags=u32(hit) | (u32(sure)<<1u) | (u32(hit && inside[g.part+1u]!=0u)<<2u);
    table[i]=Expanded(p,x.tri,n,x.px,select(vec3f(0.),q,inside[0]!=0u),select(-1,i32(g.id),hit),uv,cosine,dot(d,n),length(d),openness,flags,x.mult);
}
