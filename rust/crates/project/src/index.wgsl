struct Tri {a:vec3f,face:u32,tail:array<vec4u,3>}
struct Index {n:vec3f,slot:atomic<u32>}
@group(0) @binding(0) var<storage,read> triangles:array<Tri>;
@group(0) @binding(1) var<storage,read_write> faces:array<Index>;
@compute @workgroup_size(64)
fn index_faces(@builtin(global_invocation_id) id:vec3u){
    if(id.x<arrayLength(&triangles)){atomicStore(&faces[triangles[id.x].face].slot,id.x);}
}
