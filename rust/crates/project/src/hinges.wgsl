struct Face { normal:vec3f,slot:u32 }
@group(0) @binding(7) var<storage,read> wt:array<Surface>;
@group(0) @binding(2) var<storage,read> faces:array<Face>;
@group(0) @binding(5) var<storage,read> samples:array<Sample>;
@group(0) @binding(6) var<storage,read> dcs:array<Dcs>;
@compute @workgroup_size(64)
fn above(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=params.count){return;}
    let i=params.offset+id.x;
    var h=result[i];
    if(h.face==0xffffffffu){return;}
    let n=normal(dcs[samples[i-params.kind].tri]);
    for(var phase=0u;phase<2u;phase++){
        if(phase==1u && (wt[h.face].flags&4u)==0u){break;}
        for(var step=0u;step<3u;step++){
            let f=faces[h.face];
            let v=1.-h.u-h.v;
            let tri=triangles[f.slot];
            let p=array<vec3f,3>(tri.a,tri.b,tri.c);
            let o=(1.-h.v-v)*p[tri.order&3u]+h.v*p[(tri.order>>2u)&3u]+v*p[(tri.order>>4u)&3u];
            let d=dot(n,f.normal);
            var up=f.normal*sign(select(dot(n,wt[h.face].n),d,abs(d)>0.3));
            if(phase==1u){
                let axis=select(1u,2u,abs(up.z)>=abs(up.y));
                let comp=up[axis];
                if(abs(comp)<=0.1){break;}
                up=select(vec3f(0.,sign(comp),0.),vec3f(0.,0.,sign(comp)),axis==2u);
            }
            var t=0.;
            var found=false;
            for(var depth=0u;depth<4u;depth++){
                t+=0.0004;
                let q=trace(Ray(o+t*up,0.,up,0.04),0u,params.exclude,0u,i);
                t+=q.t;
                if(q.face==0xffffffffu||t>=0.04){break;}
                let side=dot(faces[q.face].normal,up);
                if(side>select(0.8,0.5,phase==1u)){
                    h=Hit(q.face,q.u,q.v,h.t);
                    found=true;
                    break;
                }
                if(side>= -0.3){break;}
            }
            if(!found){break;}
        }
    }
    result[i]=h;
}
