@group(0) @binding(2) var<storage,read> points:array<f64>;
@group(0) @binding(5) var<storage,read_write> visible_count:array<atomic<u32>>;

@compute @workgroup_size(64)
fn cones(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x/18u;
    if (i>=params.count){return;}
    let k=i*6u;
    let p=vec3<f64>(points[k],points[k+1u],points[k+2u]);
    let side=(id.x/9u)%2u;
    let n=vec3<f64>(points[k+3u],points[k+4u],points[k+5u])*select(f64(1.),f64(-1.),side==1u);
    let j=id.x%9u;
    var d=n;
    if (j>0u) {
        let axis=select(vec3<f64>(0.,0.,1.),vec3<f64>(1.,0.,0.),abs(n.x)<0.9);
        let a=cross(n,axis);
        let u=a/max(length(a),f64(1e-30));
        let v=cross(n,u);
        let t=params.count*6u+j*2u;
        d=n*points[params.count*6u]+points[params.count*6u+1u]*(u*points[t]+v*points[t+1u]);
    }
    let r=Ray(vec3f(p+d*f64(0.002)),0.,vec3f(d),0.25);
    let h=trace(r,2u,params.exclude,0u,0u);
    if(h.face==0xffffffffu){atomicAdd(&visible_count[2u*i+side],1u);}
}
