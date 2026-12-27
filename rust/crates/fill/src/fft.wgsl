// A Fourier unit operates at 1/8 image size. Transform one row or column
// per group, beginning with the odd factors, then radix-2 butterflies.
struct Params {w:u32,h:u32,vertical:u32,inverse:u32,odd:u32,bits:u32}
@group(0) @binding(0) var<storage,read> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> twiddle:array<vec2f>;
@group(0) @binding(3) var<storage,read> residual:array<f32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
var<workgroup> values:array<vec2f,128>;
fn mul(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}

@compute @workgroup_size(128)
fn fft(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) i:u32){
    let vert=p.vertical!=0u;
    let inv=p.inverse!=0u;
    let n=select(p.w,p.h,vert);
    let fw=p.w/2u+1u;
    let c=g.x;
    let t=select(i,p.w-i,inv&&!vert&&i>=fw);
    let idx=select(g.y*fw+t,t*fw+g.y,vert)*192u+c;
    if i<n{
        if !vert&&!inv{values[i]=vec2f(x[(g.y*p.w+i)*192u+c],0.);}
        else{values[i]=vec2f(x[2u*idx],select(1.,-1.,t!=i)*x[2u*idx+1u]);}
    }
    workgroupBarrier();
    let step=n/p.odd;
    let group=reverseBits(i/p.odd)>>((32u-p.bits)%32u);
    var v=vec2f(0.);
    if i<n{
        for(var j=0u;j<p.odd;j++){
            v+=mul(values[group+j*step],twiddle[(j*i*step)%n]);
        }
    }
    workgroupBarrier();
    if i<n{values[i]=v;}
    workgroupBarrier();
    for(var half_n=p.odd;half_n<n;half_n*=2u){
        if i<n/2u{
            let k=i%half_n;
            let j=2u*(i-k)+k;
            let a=values[j];
            let b=mul(values[j+half_n],twiddle[k*n/(2u*half_n)]);
            values[j]=a+b;
            values[j+half_n]=a-b;
        }
        workgroupBarrier();
    }
    if i<n{
        let value=values[i]*inverseSqrt(f32(n));
        if !vert&&inv{
            let j=(g.y*p.w+i)*192u+c;
            y[j]=value.x+residual[j];
        }else if vert||i<fw{
            y[idx*2u]=value.x;
            y[idx*2u+1u]=value.y;
        }
    }
}
