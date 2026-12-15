#version 330
out vec2 st;
void main(){
    st = vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);
    gl_Position=vec4(st*2.-1.,0.,1.);
}
