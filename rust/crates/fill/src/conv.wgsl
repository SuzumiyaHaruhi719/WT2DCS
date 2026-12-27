// NHWC. A group multiplies 64 pixels by 64 channels, 16 inputs at a time.
// Each thread keeps an 8x8 output tile in registers. Dynamic indexing
// of the accumulators spills them to memory on Vulkan.
struct Params {
    w:u32, h:u32, ow:u32, end:u32,
    ic:u32, oc:u32, cin:u32, cout:u32,
    kernel:u32, stride:i32, relu:u32, begin:u32,
    input_base:u32,output_base:u32,
}
@group(0) @binding(0) var<storage,read> p:Params;
@group(0) @binding(1) var<storage,read> x:array<vec4f>;
@group(0) @binding(2) var<storage,read> weights:array<vec4f>;
@group(0) @binding(3) var<storage,read> extra:array<vec4f>;
@group(0) @binding(4) var<storage,read> skip:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> y:array<vec4f>;

// Pad successive rows to avoid shared memory bank conflicts.
var<workgroup> a:array<vec4f,272>;
var<workgroup> b:array<vec4f,256>;


// In transpose layers each group covers just one of four output parities.
// A pixel then uses 1, 2 or 4 taps instead of 9.
fn source(i:u32,t:u32)->u32{
    let start=select(0u,128u,p.ic==512u && p.cin==384u);
    if p.kernel==1u {return (i*p.ic+start)/4u;}
    var pos=vec2i(i32(i%p.w),i32(i/p.w));
    let tap=vec2i(i32(t%3u),i32(t/3u));
    if p.stride<0 {
        pos+=max(vec2i(0),vec2i(1)-tap);
        if pos.x>=i32(p.w) || pos.y>=i32(p.h) {return 0xffffffffu;}
    }else{
        let bound=vec2i(i32(p.w),i32(p.h))-vec2i(1);
        pos=vec2i(i32(i%p.ow),i32(i/p.ow));
        pos=bound-abs(bound-abs(pos*p.stride+tap-vec2i(1)));
    }
    return ((u32(pos.y)*p.w+u32(pos.x))*p.ic+start-p.input_base)/4u;
}

fn load(start:u32,k:u32)->vec4f{
    return select(x[select(start,0u,start==0xffffffffu)+k],vec4f(0.),start==0xffffffffu);
}

@compute @workgroup_size(8,8)
fn conv(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) tid:u32){
    let up=p.stride<0;
    let parity=select(0u,g.y%4u,up);
    let ex=parity%2u;
    let ey=parity/2u;
    let row=select(p.begin+g.y*64u,p.begin/4u+g.y/4u*64u,up);
    let last=select(p.end,p.end/4u,up)-1u;
    let col=g.x*16u+l.x;
    let pitch=p.cout/4u;
    let count=p.kernel*p.kernel*p.cin;
    let lane=tid/4u;
    let chan=tid%4u;
    var lo:array<vec4f,8>;
    var hi:array<vec4f,8>;
    let taps=select(p.kernel*p.kernel,(1u+ex)*(1u+ey),up);
    for(var tap=0u;tap<taps;tap++){
        let tx=1u-ex+2u*(tap%(1u+ex));
        let ty=1u-ey+2u*(tap/(1u+ex));
        let t=select(tap,ty*3u+tx,up);
        let a0=source(min(row+lane,last),t);
        let a1=source(min(row+lane+16u,last),t);
        let a2=source(min(row+lane+32u,last),t);
        let a3=source(min(row+lane+48u,last),t);

        for(var k=0u;k<p.cin;k+=16u){
            let wk=(t*p.cin+k+tid/16u)*pitch+g.x*16u+tid%16u;
            workgroupBarrier();
            a[chan*68u+lane]=load(a0,k/4u+chan);
            b[tid]=weights[wk];
            a[chan*68u+lane+16u]=load(a1,k/4u+chan);
            b[tid+64u]=weights[wk+4u*pitch];
            a[chan*68u+lane+32u]=load(a2,k/4u+chan);
            b[tid+128u]=weights[wk+8u*pitch];
            a[chan*68u+lane+48u]=load(a3,k/4u+chan);
            b[tid+192u]=weights[wk+12u*pitch];
            workgroupBarrier();
            for(var j=0u;j<4u;j++){
                let v0=a[j*68u+l.y];
                let v1=a[j*68u+l.y+8u];
                let v2=a[j*68u+l.y+16u];
                let v3=a[j*68u+l.y+24u];
                let v4=a[j*68u+l.y+32u];
                let v5=a[j*68u+l.y+40u];
                let v6=a[j*68u+l.y+48u];
                let v7=a[j*68u+l.y+56u];
                let bl0=b[j*64u+0u+l.x];
                let bh0=b[j*64u+8u+l.x];
                lo[0]+=bl0*v0.x; hi[0]+=bh0*v0.x;
                lo[1]+=bl0*v1.x; hi[1]+=bh0*v1.x;
                lo[2]+=bl0*v2.x; hi[2]+=bh0*v2.x;
                lo[3]+=bl0*v3.x; hi[3]+=bh0*v3.x;
                lo[4]+=bl0*v4.x; hi[4]+=bh0*v4.x;
                lo[5]+=bl0*v5.x; hi[5]+=bh0*v5.x;
                lo[6]+=bl0*v6.x; hi[6]+=bh0*v6.x;
                lo[7]+=bl0*v7.x; hi[7]+=bh0*v7.x;
                let bl1=b[j*64u+16u+l.x];
                let bh1=b[j*64u+24u+l.x];
                lo[0]+=bl1*v0.y; hi[0]+=bh1*v0.y;
                lo[1]+=bl1*v1.y; hi[1]+=bh1*v1.y;
                lo[2]+=bl1*v2.y; hi[2]+=bh1*v2.y;
                lo[3]+=bl1*v3.y; hi[3]+=bh1*v3.y;
                lo[4]+=bl1*v4.y; hi[4]+=bh1*v4.y;
                lo[5]+=bl1*v5.y; hi[5]+=bh1*v5.y;
                lo[6]+=bl1*v6.y; hi[6]+=bh1*v6.y;
                lo[7]+=bl1*v7.y; hi[7]+=bh1*v7.y;
                let bl2=b[j*64u+32u+l.x];
                let bh2=b[j*64u+40u+l.x];
                lo[0]+=bl2*v0.z; hi[0]+=bh2*v0.z;
                lo[1]+=bl2*v1.z; hi[1]+=bh2*v1.z;
                lo[2]+=bl2*v2.z; hi[2]+=bh2*v2.z;
                lo[3]+=bl2*v3.z; hi[3]+=bh2*v3.z;
                lo[4]+=bl2*v4.z; hi[4]+=bh2*v4.z;
                lo[5]+=bl2*v5.z; hi[5]+=bh2*v5.z;
                lo[6]+=bl2*v6.z; hi[6]+=bh2*v6.z;
                lo[7]+=bl2*v7.z; hi[7]+=bh2*v7.z;
                let bl3=b[j*64u+48u+l.x];
                let bh3=b[j*64u+56u+l.x];
                lo[0]+=bl3*v0.w; hi[0]+=bh3*v0.w;
                lo[1]+=bl3*v1.w; hi[1]+=bh3*v1.w;
                lo[2]+=bl3*v2.w; hi[2]+=bh3*v2.w;
                lo[3]+=bl3*v3.w; hi[3]+=bh3*v3.w;
                lo[4]+=bl3*v4.w; hi[4]+=bh3*v4.w;
                lo[5]+=bl3*v5.w; hi[5]+=bh3*v5.w;
                lo[6]+=bl3*v6.w; hi[6]+=bh3*v6.w;
                lo[7]+=bl3*v7.w; hi[7]+=bh3*v7.w;
            }
        }
    }
    let dst=select(0u,32u,p.oc==512u && p.cout==384u);
    store(row+l.y+0u,col+0u,lo[0],count,pitch,dst,parity);
    store(row+l.y+0u,col+8u,hi[0],count,pitch,dst,parity);
    store(row+l.y+8u,col+0u,lo[1],count,pitch,dst,parity);
    store(row+l.y+8u,col+8u,hi[1],count,pitch,dst,parity);
    store(row+l.y+16u,col+0u,lo[2],count,pitch,dst,parity);
    store(row+l.y+16u,col+8u,hi[2],count,pitch,dst,parity);
    store(row+l.y+24u,col+0u,lo[3],count,pitch,dst,parity);
    store(row+l.y+24u,col+8u,hi[3],count,pitch,dst,parity);
    store(row+l.y+32u,col+0u,lo[4],count,pitch,dst,parity);
    store(row+l.y+32u,col+8u,hi[4],count,pitch,dst,parity);
    store(row+l.y+40u,col+0u,lo[5],count,pitch,dst,parity);
    store(row+l.y+40u,col+8u,hi[5],count,pitch,dst,parity);
    store(row+l.y+48u,col+0u,lo[6],count,pitch,dst,parity);
    store(row+l.y+48u,col+8u,hi[6],count,pitch,dst,parity);
    store(row+l.y+56u,col+0u,lo[7],count,pitch,dst,parity);
    store(row+l.y+56u,col+8u,hi[7],count,pitch,dst,parity);
}
fn store(i:u32,col:u32,sum:vec4f,count:u32,pitch:u32,dst:u32,parity:u32){
    let r=select(i, (i/p.w*2u+parity/2u)*p.ow+i%p.w*2u+parity%2u, p.stride<0);
    if r<p.end{
        let j=r*(p.oc/4u)+dst+col;
        var v=sum;
        if arrayLength(&extra)>1u {v+=extra[r*pitch+col];}
        v=v*weights[count*pitch+col]+weights[(count+1u)*pitch+col];
        if p.relu!=0u{v=max(v,vec4f(0));}
        if arrayLength(&skip)>1u{v+=skip[j];}
        y[j-p.output_base/4u]=v;
    }
}

// The 7x7 layers have only four input or output channels. A row of
// sixteen threads either fans out across channels or reduces them.
var<workgroup> partial:array<vec4f,128>;
@compute @workgroup_size(16,8)
fn edge(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) tid:u32){
    let i=p.begin+g.y*8u+l.y;
    let pos=vec2i(i32(i%p.w),i32(i/p.w));
    let bound=vec2i(i32(p.w),i32(p.h))-vec2i(1);
    let first=p.ic==4u;
    let lane=select(l.x,0u,first);
    let col=select(0u,l.x,first);
    let pitch=p.cout/4u;
    var sum=vec4f(0.);
    for(var t=0u;t<49u;t++){
        let tap=vec2i(i32(t%7u),i32(t/7u))-vec2i(3);
        let q=bound-abs(bound-abs(pos+tap));
        let a=x[((u32(q.y)*p.w+u32(q.x))*p.ic-p.input_base)/4u+lane];
        let k=(t*p.ic+lane*4u)*pitch+col;
        sum+=a.x*weights[k];
        sum+=a.y*weights[k+pitch];
        sum+=a.z*weights[k+2u*pitch];
        sum+=a.w*weights[k+3u*pitch];
    }
    partial[tid]=sum;
    workgroupBarrier();
    if !first {
        sum+=partial[(tid+4u)%128u]+partial[(tid+8u)%128u]+partial[(tid+12u)%128u];
    }
    workgroupBarrier();
    partial[tid]=sum;
    workgroupBarrier();
    if first || l.x==0u{
        if !first{sum+=partial[tid+1u]+partial[tid+2u]+partial[tid+3u];}
        store(i,col,sum,49u*p.ic,pitch,0u,0u);
    }
}
