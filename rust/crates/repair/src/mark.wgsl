// Keep a halo wider than the full chain of image operators around each
// patch. A run may straddle a row boundary.
struct Run { start:u32, pixels:array<u32,96> }
struct Pic { w:u32,h:u32,base:u32,unused:u32 }
@group(0) @binding(0) var<storage,read> data:array<Run>;
@group(0) @binding(1) var<storage,read> size:array<u32>;
@group(0) @binding(2) var<storage,read_write> active_blocks:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> pics:array<Pic>;
@group(0) @binding(4) var<storage,read> labels:array<u32>;

fn block(index:u32)->u32{
    return (index/size[0]/32u+1u)*size[1]+(index%size[0])/32u+1u;
}
@compute @workgroup_size(128)
fn mark(@builtin(global_invocation_id) g:vec3u){
    let i=g.x/32u;
    if i>=arrayLength(&data){return;}
    let j=g.x%32u;
    let sheet=data[i].pixels[3u*j]>>24u;
    if sheet==0u{return;}
    let p=pics[sheet-1u];
    let k=data[i].pixels[3u*j+2u];
    let cell=p.base+min(k/p.w/2u,p.h/2u-1u)*(p.w/2u)+min(k%p.w/2u,p.w/2u-1u);
    if ((labels[cell/32u]>>(cell%32u))&1u)==0u{return;}
    let a=block(data[i].start+j);
    for(var y=a-size[1];y<=a+size[1];y+=size[1]){
        atomicStore(&active_blocks[y-1u],1u);
        atomicStore(&active_blocks[y],1u);
        atomicStore(&active_blocks[y+1u],1u);
    }
}
