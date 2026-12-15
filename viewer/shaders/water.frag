#version 330
uniform float radius;
uniform mat4 projection;
in vec2 local;
flat in vec3 centre;
out float distanceEye;
void main(){
    float d=dot(local,local);
    if(d>1.) discard;
    distanceEye=-centre.z-radius*sqrt(1.-d);
    gl_FragDepth=.5+.5*(projection[3][2]/distanceEye-projection[2][2]);
}
