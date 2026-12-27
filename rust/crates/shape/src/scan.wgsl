// Two planes of short normal rays over each 5 mm grid. The input has
// one height interval per 10 x 10 block, in the same frame as the sheet.
@group(0) @binding(2) var<storage,read> grid_heights:array<vec4f>;
@group(0) @binding(5) var<storage,read> basis:array<f64>;
fn axis(k:u32)->vec3<f64>{return vec3<f64>(basis[k],basis[k+1u],basis[k+2u]);}
@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=params.count){return;}
    let i=params.offset+id.x;
    let x=i%params.width;
    let y=i/params.width;
    let g=grid_heights[(y/10u)*params.pad.x+x/10u];
    if(g.z>=0.16){return;}
    let o=axis(0u);
    let u=axis(3u);
    let v=axis(6u);
    let n=axis(9u);
    let p=basis[12]+(f64(x)+0.5)*0.005;
    let q=basis[13]+(f64(y)+0.5)*0.005;
    var z=vec2f(g.y,-g.x)+0.12;
    for(var j=0u;j<2u;j++){
        let dir=select(n,-n,j==1u);
        let r=Ray(vec3f(u*p+v*q+dir*f64(z[j])+o),0.,vec3f(-dir),0.30);
        let h=trace(r,0u,params.exclude,0u,id.x);
        z[j]=select(-1e20,z[j]-h.t,h.face!=0xffffffffu);
    }
    if(params.pad.y==0u){
        result[id.x].face=bitcast<u32>(z.x);
        result[id.x].u=z.y;
    }else{
        result[id.x].v=z.x;
        result[id.x].t=z.y;
    }
}
