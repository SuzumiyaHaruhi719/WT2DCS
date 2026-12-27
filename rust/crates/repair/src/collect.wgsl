// Keep a halo wider than the full chain of image operators around each
// patch. A run may straddle a row boundary.
struct Run { start:u32, pixels:array<u32,96> }
struct Pic { w:u32,h:u32,base:u32,unused:u32 }
@group(0) @binding(0) var<storage,read> data:array<Run>;
@group(0) @binding(1) var<storage,read> size:array<u32>;
@group(0) @binding(2) var<storage,read_write> active_blocks:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read_write> count:atomic<u32>;
@group(0) @binding(4) var<storage,read_write> out:array<Run>;
fn block(index:u32)->u32{
    return (index/size[0]/32u+1u)*size[1]+(index%size[0])/32u+1u;
}

var<workgroup> keep:array<atomic<u32>,4>;
var<workgroup> slots:array<u32,4>;
@compute @workgroup_size(128)
fn collect(@builtin(global_invocation_id) g:vec3u,@builtin(local_invocation_id) l:vec3u){
    let i=g.x/32u;
    let j=g.x%32u;
    let u=l.x/32u;
    if i<arrayLength(&data)&&atomicLoad(&active_blocks[block(data[i].start+j)])!=0u{atomicStore(&keep[u],1u);}
    workgroupBarrier();
    if j==0u&&atomicLoad(&keep[u])!=0u{
        let t=atomicAdd(&count,1u);
        slots[u]=t+1u;
        out[t].start=data[i].start;
    }
    workgroupBarrier();
    if slots[u]>0u{
        for(var k=j*3u;k<j*3u+3u;k++){out[slots[u]-1u].pixels[k]=data[i].pixels[k];}
    }
}
