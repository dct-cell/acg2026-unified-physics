#version 330
uniform mat4 view,projection;
uniform float radius;
in vec3 particle;
out vec2 local;
flat out vec3 centre;
void main(){
    centre=(view*vec4(particle,1.)).xyz;
    local=vec2(gl_VertexID==1 || gl_VertexID==3?1.:-1.,gl_VertexID>=2?1.:-1.);
    gl_Position=projection*vec4(centre+vec3(local*radius,0.),1.);
}
