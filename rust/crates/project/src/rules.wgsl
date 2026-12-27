@group(0) @binding(2) var<storage,read> samples:array<Sample>;
@group(0) @binding(5) var<storage,read> dcs:array<Dcs>;
@group(0) @binding(6) var<storage,read> wt:array<Surface>;
@group(0) @binding(7) var<storage,read_write> counts:array<atomic<u32>>;
var<workgroup> total:atomic<u32>;
var<workgroup> turned:atomic<u32>;

fn tally(h:Hit,n:vec3f){
    if(h.face!=0xffffffffu){
        atomicAdd(&total,1u);
        if(dot(wt[h.face].n,n)< -0.3){atomicAdd(&turned,1u);}
    }
}
fn flush(id:u32,slot:u32){
    workgroupBarrier();
    if(id%64u==0u){
        atomicAdd(&counts[slot],atomicLoad(&total));
        atomicAdd(&counts[slot+1u],atomicLoad(&turned));
    }
}
@compute @workgroup_size(64)
fn first(@builtin(global_invocation_id) id:vec3u){
    if(id.x<params.count){
        let i=params.offset+id.x;
        let x=samples[i-params.kind];
        let f=dcs[x.tri];
        let n=normal(f);
        let r=Ray(point(f,x.b)+0.12*n,0.,-n,0.36);
        var h=trace(r,0u,0u,0u,i);
        if(params.exclude!=0u && h.face!=0xffffffffu && (wt[h.face].flags&1u)!=0u){
            let v=trace(r,0u,1u,0u,i);
            if(v.face!=0xffffffffu && abs(v.t-0.12)<0.06 && abs(dot(wt[v.face].n,n))>0.6){h=v;}
        }
        result[i]=h;
        tally(h,n);
    }
    flush(id.x,params.pad.x);
}
@compute @workgroup_size(64)
fn thickness(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=params.count){return;}
    let i=params.offset+id.x;
    let x=samples[i-params.kind];
    let f=dcs[x.tri];
    let n=normal(f);
    let h=result[i];
    if(h.face==0xffffffffu || h.t-0.12<=0.0015 || (5u*atomicLoad(&counts[params.pad.x+1u])<max(1u,atomicLoad(&counts[params.pad.x])) && dot(wt[h.face].n,n)>0.8 && h.t-0.12<0.03)){
        result[params.width+id.x].face=0xffffffffu;
        return;
    }
    result[params.width+id.x]=trace(Ray(point(f,x.b)-0.003*n,0.,-n,0.36),0u,1u,0u,i);
}
// Thin edges use the pre-filter chunk vote. Glove seals use the post-filter map vote.
@compute @workgroup_size(64)
fn thin(@builtin(global_invocation_id) id:vec3u){
    if(id.x<params.count){
        let i=params.offset+id.x;
        let x=samples[i-params.kind];
        let f=dcs[x.tri];
        let n=normal(f);
        var h=result[i];
        let d=result[params.width+id.x];
        let outward=5u*atomicLoad(&counts[params.pad.x+1u])<max(1u,atomicLoad(&counts[params.pad.x]));
        if(h.face!=0xffffffffu && d.face!=0xffffffffu && h.t-0.12>0.5*(d.t+0.003)
          && !(outward && dot(wt[h.face].n,n)>0.8 && h.t-0.12<0.03)){
            let r=Ray(point(f,x.b)+n*(0.12-h.t-0.002),0.,-n,0.3);
            if(trace(r,2u,0u,0u,i).face==0xffffffffu){h.face=0xffffffffu;result[i]=h;}
        }
        tally(h,n);
    }
    flush(id.x,0u);
}
@compute @workgroup_size(64)
fn backs(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=params.count || 5u*atomicLoad(&counts[1])>=atomicLoad(&counts[0])){return;}
    let i=params.offset+id.x;
    let h=result[i];
    if(h.face==0xffffffffu){return;}
    let x=samples[i-params.kind];
    let f=dcs[x.tri];
    let n=normal(f);
    if(dot(wt[h.face].n,n)>= -0.3){return;}
    var t=h.t;
    for(var depth=0u;depth<6u;depth++){
        t+=0.0003;
        var v=trace(Ray(point(f,x.b)+n*(0.12-t),0.,-n,0.025),0u,0u,0u,i);
        t+=v.t;
        if(v.face==0xffffffffu || t>=h.t+0.025){break;}
        if(dot(wt[v.face].n,n)>0.8){v.t=t;result[i]=v;break;}
    }
}

@group(0) @binding(7) var<storage,read> relief:array<vec4f>;
fn local_at(p:vec3f,k:u32)->vec3f{
    let q=p-relief[k].xyz;
    let a=relief[k+1u];
    let b=relief[k+2u];
    return vec3f((vec2f(dot(q,a.xyz),dot(q,b.xyz))-vec2f(a.w,b.w))/0.005,dot(q,relief[k+3u].xyz));
}
fn cell(q:vec3f,k:u32)->vec4f{
    let dim=relief[k+4u];
    if(any(q.xy<vec2f(0.))||any(q.xy>=dim.xy)){return vec4f(0.);}
    let tile=(u32(q.y)/16u)*u32(dim.w)+u32(q.x)/16u;
    let base=u32(relief[u32(dim.z)+tile/4u][tile%4u]);
    if(base==0u){return vec4f(0.);}
    return relief[base+(u32(q.y)%16u)*16u+u32(q.x)%16u];
}
@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=params.count){return;}
    let i=params.offset+id.x;
    var h=result[i];
    let x=samples[i-params.kind];
    let f=dcs[x.tri];
    let n=normal(f);
    let p=point(f,x.b);
    var sure=false;
    for(var j=0u;j<params.pad.y;j++){
        let k=5u*j;
        let q=local_at(p,k);
        let z=cell(q,k);
        let flags=bitcast<u32>(z.w);
        if((flags&3u)==0u || q.z>=z.y+0.004 || q.z<=z.x-0.02){continue;}
        let on=(flags&1u)!=0u && q.z-z.x>0.004;
        var hon=false;
        if(h.face!=0xffffffffu){
            let a=local_at(p+n*(0.12-h.t),k);
            let v=cell(a,k);
            hon=(bitcast<u32>(v.w)&2u)!=0u && a.z-v.z>0.004;
        }
        let dest=flags>>2u;
        if(on!=hon && dest!=0u && (on || (flags&1u)==0u)){
            let r=Ray(relief[dest].xyz,0.,-relief[k+3u].xyz,0.06);
            let v=trace(r,0u,params.exclude,0u,i);
            sure=v.face!=0xffffffffu;
            if(sure){h=v;}
            break;
        }
        sure=sure || (on && hon);
    }
    var openness=-1.;
    if(h.face!=0xffffffffu && (wt[h.face].flags&2u)!=0u){
        let g=wt[h.face];
        let o=location(g,vec2f(h.v,1.-h.u-h.v));
        let axis=select(-g.n,g.n,dot(g.n,n)>=0.);
        let a=cross(axis,select(vec3f(0.,0.,1.),vec3f(1.,0.,0.),abs(axis.x)<0.9));
        let u=a/max(length(a),1e-30);
        let v=cross(axis,u);
        var count=0u;
        for(var j=0u;j<9u;j++){
            let angle=f32(j)*0.78539816339;
            let d=select(axis*0.64278761+0.76604444*(u*cos(angle)+v*sin(angle)),axis,j==8u);
            let r=Ray(o+0.002*d,0.,d,0.25);
            if(trace(r,2u,params.exclude,0u,i).face==0xffffffffu){count++;}
        }
        openness=f32(count)/9.;
    }
    let w=select(vec2f(h.v,1.-h.u-h.v),vec2f(0.),h.face==0xffffffffu);
    let b=vec2u(round(clamp(x.b,vec2f(0.),vec2f(1.))*65535.));
    let uv=vec2u(round(clamp(w,vec2f(0.),vec2f(1.))*65535.));
    result[i]=Hit(h.face,bitcast<f32>(b.x|(b.y<<16u)),bitcast<f32>(uv.x|(uv.y<<16u)),
        bitcast<f32>(pack2x16float(vec2f(openness,0.)) | (u32(sure)<<16u)));
}
