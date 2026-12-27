struct Span{
 origin:vec3f,start:u32,step:vec3f,end:u32,n:vec3f,bounds:u32,
}
@group(0) @binding(2) var<storage,read> spans:array<Span>;
@compute @workgroup_size(64)
fn span(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) i:u32){
 let j=g.x*64u+i;
 if(j>=params.count){return;}
 let b=spans[g.x].bounds;
 let row=params.offset+j;
 var lo=b&65535u;
 var hi=b>>16u;
 while(lo<hi){
    let mid=(lo+hi)>>1u;
    if(row>=spans[mid].end){lo=mid+1u;}else{hi=mid;}
 }
 let x=spans[lo];
 let down=params.pad.x;
 let origin=x.origin+f32(row-x.start)*x.step+x.n*select(0.12,-0.003,down==1u);
 result[j+params.count*down]=trace(Ray(origin,0.,-x.n,0.36),0u,down,0u,j);
}
