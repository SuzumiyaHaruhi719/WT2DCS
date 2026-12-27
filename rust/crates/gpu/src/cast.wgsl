struct Node {
    base: vec3f, x0: u32, step: vec3f, x1: u32,
    y0: u32, y1: u32, z0: u32, z1: u32, links: vec4u,
}
struct Triangle {
    a: vec3f, face: u32, b: vec3f, group: u32, c: vec3f, collapsed: u32, normal: vec3f, order: u32,
}
struct Ray { origin: vec3f, near: f32, direction: vec3f, far: f32 }
struct Params {
    ray: Ray, right: vec3f, step: f32, up: vec3f, width: u32,
    exclude: u32, cull: u32, k: u32, kind: u32, offset: u32, count: u32, pad: vec2u,
}
struct Hit { face: u32, u: f32, v: f32, t: f32 }
@group(0) @binding(0) var<storage,read> nodes: array<Node>;
@group(0) @binding(1) var<storage,read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage,read> rays: array<Ray>;
@group(0) @binding(3) var<storage,read> params: Params;
@group(0) @binding(4) var<storage,read_write> result: array<Hit>;

fn bytes(q:u32)->vec4f {
    return vec4f((vec4u(q)>>vec4u(0,8,16,24))&vec4u(255));
}

// Axis permutation and shear put the ray on the z axis. Each edge depends
// only on its two endpoints, including when adjacent faces reverse the edge.
alias Precise = vec3<Real>;
struct Projection { axis: vec3u, scale: Precise }
fn projection(d:Precise)->Projection {
    let v=abs(d);
    var z=select(0u,1u,v.y>v.x);
    z=select(z,2u,v.z>v[z]);
    let x=(z+1u)%3u;
    let y=(z+2u)%3u;
    return Projection(vec3u(x,y,z),Precise(d[x],d[y],1.)/d[z]);
}
struct Projected { p:Precise, tail:vec2f }
fn project(p:Precise,s:Projection)->Projected {
    let t=p[s.axis.z]*s.scale;
    return Projected(Precise(vec2<Real>(p[s.axis.x],p[s.axis.y])-t.xy,t.z),vec2f(0.));
}
fn edge(u:Projected,v:Projected)->Real {
    let a=u.p;
    let b=v.p;
    if((compensate || adaptive) && params.kind!=3u && (compensate || any(u.tail!=vec2f(0.)) || any(v.tail!=vec2f(0.)))){
        let ah=vec2f(a.xy);
        let bh=vec2f(b.xy);
        let al=u.tail;
        let bl=v.tail;
        return Real((ah.x*bh.y-ah.y*bh.x)+((ah.x*bl.y-ah.y*bl.x)+(al.x*bh.y-al.y*bh.x))+(al.x*bl.y-al.y*bl.x));
    }
    // Use the same product order even when the driver contracts a multiply-add.
    let swap=a.x>b.x || (a.x==b.x && a.y>b.y);
    let x=select(a,b,swap);
    let y=select(b,a,swap);
    let e=x.x*y.y-x.y*y.x;
    return select(select(e,-e,swap),Real(0.),all(a.xy==b.xy));
}
fn intersect(a:Projected,b:Projected,c:Projected)->Precise {
    let e=Precise(edge(b,c),edge(c,a),edge(a,b));
    let det=e.x+e.y+e.z;
    if (det==0. || (any(e<Precise(0.)) && any(e>Precise(0.)))) {return Precise(-1.);}
    return Precise(e.xy,dot(e,Precise(a.p.z,b.p.z,c.p.z)))/det;
}
// A grazing ray can lose the sign of an edge in the shear. Bound each
// endpoint error separately so neighbouring triangles make the same decision.
fn uncertain(a:Precise,b:Precise)->bool {
    let error=Real(0.0000008)*(max(abs(a.x),abs(a.y))*max(abs(b.z),max(abs(b.x),abs(b.y)))+
        max(abs(b.x),abs(b.y))*max(abs(a.z),max(abs(a.x),abs(a.y))));
    return abs(a.x*b.y-a.y*b.x)<=error;
}
fn segment(a:Precise,b:Precise)->vec2<Real> {
    let d=b-a;
    let t=clamp(-dot(a,d)/max(dot(d,d),1e-35),0.,1.);
    let q=a+t*d;
    return vec2<Real>(t,dot(q,q));
}
fn nearest(a:Precise,b:Precise,c:Precise)->Precise {
    let n=cross(b-a,c-a);
    if (dot(n,n)>0.) {
        let s=projection(n);
        let p=intersect(project(a,s),project(b,s),project(c,s));
        if (p.x>=0.) {return Precise(p.xy,abs(p.z)*length(n));}
    }
    let ab=segment(a,b);
    let bc=segment(b,c);
    let ca=segment(c,a);
    if (ab.y<=min(bc.y,ca.y)){return Precise(1.-ab.x,ab.x,sqrt(ab.y));}
    if (bc.y<=ca.y){return Precise(0.,1.-bc.x,sqrt(bc.y));}
    return Precise(ca.x,0.,sqrt(ca.y));
}
// Split both factors on power-of-two grids. The leading cross products
// have at most 24 significant bits, even when distant points almost cancel.
fn grid(p:vec3f)->f32 {
    let m=max(max(p.x,p.y),max(p.z,1e-25));
    return bitcast<f32>(bitcast<u32>(m)&0x7f800000u)/1024.;
}
fn projected(v:vec3f,ray:Ray,s:Projection)->Projected {
    if(!compensate){return project(Precise(v)-Precise(ray.origin),s);}
    return split_project(v,ray,s);
}
fn split_project(v:vec3f,ray:Ray,s:Projection)->Projected {
    let d=ray.direction;
    let g=grid(max(abs(v),abs(ray.origin)));
    let h=grid(abs(d));
    let vh=round(v/g)*g;
    let oh=round(ray.origin/g)*g;
    let dh=round(d/h)*h;
    let dl=d-dh;
    let hi=vh-oh;
    let lo=(v-vh)-(ray.origin-oh);
    let mid=round(lo/(g/1024.))*(g/1024.);
    let dm=round(dl/(h/1024.))*(h/1024.);
    let leading=cross(hi,dh);
    let middle=cross(hi,dm)+cross(mid,dh);
    let rest=cross(hi,dl-dm)+cross(lo-mid,dh)+cross(lo,dl);
    // Keep cancellation in the leading word exact and carry the residual
    // through the edge determinant instead of rounding each projected vertex.
    let carry=round(middle/(g*h))*(g*h);
    let head=leading+carry;
    let tail=(middle-carry)+rest;
    let x=vec2f(-head[s.axis.y],head[s.axis.x]);
    let y=vec2f(-tail[s.axis.y],tail[s.axis.x]);
    let unit=grid(vec3f(abs(x+y),0.));
    let main=round((x+y)/unit)*unit;
    let z=(v[s.axis.z]-ray.origin[s.axis.z])/d[s.axis.z];
    return Projected(Precise(vec3f(main,z)),(x-main)+y);
}
fn gap(lo:vec4f,hi:vec4f)->vec4f {
    return max(max(lo,-hi),vec4f(0.));
}
fn trace(ray:Ray,mode:u32,exclude:u32,cull:u32,index:u32)->Hit {
    let point=mode==3u;
    let k=select(1u,params.k,mode==1u);
    var hits:array<Hit,8>;
    let inf=bitcast<f32>(0x7f800000u);
    let miss=Hit(0xffffffffu,0.,0.,inf);
    for(var i=0u;i<k;i++){hits[i]=miss;}
    var far=ray.far;
    let near=select(ray.near,0.,point);
    let d=ray.direction;
    let inv=select(vec3f(1.)/d,vec3f(1e30),d==vec3f(0.));
    let s=projection(Precise(select(d,vec3f(0.,0.,1.),point || all(d==vec3f(0.)))));
    var stack:array<vec2u,64>;
    var top=1u;
    stack[0]=vec2u(0u,bitcast<u32>(near));
    while(top>0u && (point || any(d!=vec3f(0.)))){
        top--;
        let pending=stack[top];
        if(bitcast<f32>(pending.y)>far){continue;}
        let link=pending.x;
        let count=link>>28u;
        if (count==0u){
            let node=nodes[link];
            let base=node.base-ray.origin;
            let x0=base.x+bytes(node.x0)*node.step.x;
            let x1=base.x+bytes(node.x1)*node.step.x;
            let y0=base.y+bytes(node.y0)*node.step.y;
            let y1=base.y+bytes(node.y1)*node.step.y;
            let z0=base.z+bytes(node.z0)*node.step.z;
            let z1=base.z+bytes(node.z1)*node.step.z;
            var ok:vec4<bool>;
            var entry:vec4f;
            if (point){
                let x=gap(x0,x1);
                let y=gap(y0,y1);
                let z=gap(z0,z1);
                entry=sqrt(x*x+y*y+z*z);
                ok=entry<=vec4f(far);
            }else{
                let a=min(x0*inv.x,x1*inv.x);
                let b=min(y0*inv.y,y1*inv.y);
                let c=min(z0*inv.z,z1*inv.z);
                let e=max(x0*inv.x,x1*inv.x);
                let f=max(y0*inv.y,y1*inv.y);
                let g=max(z0*inv.z,z1*inv.z);
                entry=max(max(a,b),max(c,vec4f(near)));
                ok=entry<=min(min(e,f),min(g,vec4f(far)));
            }
            var next=vec2u(0u,bitcast<u32>(inf));
            for(var j=0u;j<4u;j++){
                let child=node.links[j];
                if(ok[j] && child!=0u){
                    let candidate=vec2u(select(child,child+link,(child>>28u)==0u),bitcast<u32>(entry[j]));
                    let closer=entry[j]<bitcast<f32>(next.y);
                    let later=select(candidate,next,closer);
                    next=select(next,candidate,closer);
                    if (later.x!=0u){stack[top]=later;top++;}
                }
            }
            if (next.x!=0u){stack[top]=next;top++;}
            continue;
        }
        let first=link&0x0fffffffu;
        for(var i=first;i<first+count;i++){
            let tri=triangles[i];
            if(!point && tri.collapsed!=0u){continue;}
            let facing=dot(tri.normal,d);
            if ((tri.group&exclude)!=0u || (cull==1u && facing>=0.) || (cull==2u && facing<=0.)){continue;}
            let a=Precise(tri.a)-Precise(ray.origin);
            let b=Precise(tri.b)-Precise(ray.origin);
            let c=Precise(tri.c)-Precise(ray.origin);
            var p:vec3f;
            if(point){p=vec3f(nearest(a,b,c));}
            else{
                let pa=projected(tri.a,ray,s);
                let pb=projected(tri.b,ray,s);
                let pc=projected(tri.c,ray,s);
                if(adaptive && (uncertain(pa.p,pb.p)||uncertain(pb.p,pc.p)||uncertain(pc.p,pa.p))){
                    p=vec3f(intersect(split_project(tri.a,ray,s),split_project(tri.b,ray,s),split_project(tri.c,ray,s)));
                }else{p=vec3f(intersect(pa,pb,pc));}
            }
            // An origin on an axis-aligned sheet has exactly zero distance.
            // Barycentric interpolation can otherwise round it below the near bound.
            if(!point && p.x>=0. && any((tri.a==ray.origin)&(tri.b==ray.origin)&(tri.c==ray.origin))){
                p.z=0.;
            }
            if (!(p.x>=0. && p.z>=near && p.z<=far)){continue;}
            let weights=vec3f(p.xy,1.-p.x-p.y);
            var h=Hit(tri.face,weights[tri.order&3u],weights[(tri.order>>2u)&3u],p.z);
            if(mode==2u){return h;}
            if(mode!=1u){
                if(h.t<far || h.face<hits[0].face){
                    hits[0]=h;far=h.t;
                }
                continue;
            }
            for(var j=0u;j<k;j++){
                let old=hits[j];
                if(h.face==old.face){break;}
                if(h.t<old.t || (h.t==old.t && h.face<old.face)){
                    hits[j]=h;
                    h=old;
                }
            }
            far=min(far,hits[k-1u].t);
        }
    }
    if(mode==1u){for(var j=0u;j<k;j++){result[index*k+j]=hits[j];}}
    return hits[0];
}
fn trace_rays(id:vec3u,mode:u32) {
    if (id.x>=params.count){return;}
    var ray:Ray;
    if (params.kind==4u){
        let i=params.offset+id.x;
        ray=params.ray;
        ray.origin+=params.step*(params.right*f32(i%params.width)+params.up*f32(i/params.width));
    }else{
        ray=rays[id.x];
    }
    let h=trace(ray,mode,params.exclude,params.cull,id.x);
    if(mode!=1u){result[id.x]=h;}
}
@compute @workgroup_size(64)
fn first_hit(@builtin(global_invocation_id) id:vec3u){trace_rays(id,0u);}
@compute @workgroup_size(64)
fn multi_hit(@builtin(global_invocation_id) id:vec3u){trace_rays(id,1u);}
@compute @workgroup_size(64)
fn visible(@builtin(global_invocation_id) id:vec3u){trace_rays(id,2u);}
@compute @workgroup_size(64)
fn closest(@builtin(global_invocation_id) id:vec3u){trace_rays(id,3u);}
