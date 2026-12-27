struct Dcs {a:vec3f,nx:f32,b:vec3f,ny:f32,c:vec3f,nz:f32}
struct Surface {
    a:vec3f,id:u32,b:vec3f,part:u32,c:vec3f,flags:u32,n:vec3f,pad:u32,
    uv0:vec2f,uv1:vec2f,uv2:vec2f,open:vec2f
}
struct Sample {px:u32,tri:u32,b:vec2f}
fn point(f:Dcs,b:vec2f)->vec3f{return b.x*f.a+b.y*f.b+(1.-(b.x+b.y))*f.c;}
fn normal(f:Dcs)->vec3f{return vec3f(f.nx,f.ny,f.nz);}
fn location(f:Surface,w:vec2f)->vec3f{return (1.-w.x-w.y)*f.a+w.x*f.b+w.y*f.c;}
