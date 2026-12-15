#version 330
uniform sampler2D depths;
uniform vec2 axis;
in vec2 st;
out float depth;
void main(){
    float c=texture(depths,st).r;
    depth=c;
    if(c<=0.) return;
    float total=1.;
    for(int i=-5;i<=5;i++){
        if(i==0) continue;
        float d=texture(depths,st+axis*float(i)).r;
        float diff=(d-c)*26.;
        float w=exp(-float(i*i)*.071-diff*diff);
        depth+=w*d;
        total+=w;
    }
    depth/=total;
}
