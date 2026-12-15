#version 330
uniform sampler2D base, solidZ, surface;
uniform vec2 pixel;
uniform float projA,projB;
uniform vec2 scale;
uniform vec3 light;
uniform bool raw;
in vec2 st;
out vec4 color;
float solidDepth(vec2 q) {return projB/(2.*texture(solidZ,q).r-1.+projA);}
vec3 eyePoint(vec2 uv,float z) {return vec3((2.*uv-1.)*scale*z,-z);}
vec3 diff(vec2 stepUV, vec3 p) {
    vec2 a=st-stepUV, b=st+stepUV;
    float u=texture(surface,a).r, v=texture(surface,b).r;
    if(abs(u+p.z)>.037) u=-p.z;
    if(abs(v+p.z)>.037) v=-p.z;
    return eyePoint(b,v)-eyePoint(a,u);
}
void main(){
    vec3 scene=texture(base,st).rgb;
    float z=texture(surface,st).r;
    float gap=solidDepth(st)-z;
    if(z>0. && gap>0.){
        vec3 p=eyePoint(st,z), V=normalize(-p);
        vec3 N=normalize(cross(diff(vec2(pixel.x,0.),p),diff(vec2(0.,pixel.y),p)));
        float nv=clamp(dot(N,V),0.,1.);
        float h=pow(max(0.,dot(normalize(V+light),N)),90.);
        vec3 R=reflect(-V,N);
        if(raw) {
            scene=mix(vec3(.04,.33,.79),vec3(.20,.89,1.),max(dot(light,N),0.))+.7*h;
        } else {
            vec2 q=st-N.xy*.016*min(gap*9.,1.);
            if(solidDepth(q)<z) q=st;
            vec3 through=texture(base,q).rgb;
            vec3 tint=mix(vec3(.12,.84,.93),vec3(.02,.48,.78),smoothstep(.015,.16,min(gap,.16)));
            tint*=.84+.26*max(0.,dot(light,N));
            scene=mix(through*vec3(.44,.9,1.),tint,.33+.43*smoothstep(0.,.125,gap));
            float fresnel=.06+.80*pow(1.-nv,3.);
            vec3 sky=mix(vec3(.27,.67,.84),vec3(.88,1.,1.),smoothstep(-.5,.65,R.y));
            scene=mix(scene,sky,fresnel+.12*smoothstep(.12,.35,R.y));
            scene+=.88*h+.11*pow(max(0.,R.y),9.);
        }
    }
    scene*=1.-.19*dot(st-.5,st-.5);
    color=vec4(scene,1.);
}
