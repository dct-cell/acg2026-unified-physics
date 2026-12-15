#version 330
uniform sampler2D diffuse;
uniform sampler2DShadow shadow;
uniform vec3 eye, light;
uniform int kind;
uniform float hover;
in vec3 p, n, albedo, sun;
in vec2 st;
out vec4 color;

float visibility(float cosine) {
    if (any(lessThan(sun,vec3(0.))) || any(greaterThan(sun,vec3(1.)))) return 1.;
    float bias = .00026+.00068*(1.-cosine);
    float v = 0.;
    vec2 stepUV = vec2(1.7)/vec2(textureSize(shadow,0));
    for(int i=-1;i<=1;i++)
        for(int j=-1;j<=1;j++) v+=texture(shadow,vec3(sun.xy+stepUV*vec2(i,j),sun.z-bias));
    return v/9.;
}

vec3 canvasColor(vec2 uv) {
    float x = uv.x*5.;
    float d = abs(fract(x)-.5);
    vec3 cream=vec3(1.,.90,.71), jade=vec3(.075,.54,.55), coral=vec3(.96,.30,.17);
    vec3 stripe = (floor(x)==2.) ? coral : jade;
    vec3 col = mix(stripe,cream,smoothstep(.21,.219,d));
    col=mix(col,stripe,.77*step(.286,d)*step(d,.317));
    vec2 edge=min(uv,1.-uv);
    if(edge.y<.045) col=mix(col,jade,.85);
    if(min(edge.x,edge.y)<.013) col=vec3(.12,.31,.32);
    if(abs(edge.y-.022)<.0017 && fract(uv.x*86.)<.63) col=cream;
    return col;
}

void main(){
    vec3 V=normalize(eye-p), N=normalize(n);
    if(dot(N,V)<0.) N=-N;
    vec3 base=albedo;
    float spec=.055, shine=32., wrap=.16, occ=1.;
    if(kind==1){
        vec3 tex=texture(diffuse,p.xy*.53).rgb;
        float grain=dot(tex,vec3(.33));
        base=mix(vec3(.42,.235,.12),vec3(1.,.82,.59),clamp(grain*1.5,.0,1.));
        vec2 g=abs(fract(p.xy*vec2(.65,5.7))-.5);
        base*=1.-.24*smoothstep(.486,.50,g.y);
        float d=length(abs(p.xy)-.59);
        occ-=.43*exp(-16.*d);
        occ-=.26*exp(-dot(p.xy,p.xy)*2.45);
        occ-=.38*exp(-length(p.xy-vec2(-.89,.14))*5.5);
        spec=.038;
    }else if(kind==2){
        vec3 weave=texture(diffuse,st*2.1).rgb;
        base=canvasColor(st)*(.73+.39*weave.r);
        base*=1.-.22*albedo.r;
        occ=.86+.14*smoothstep(.28,.61,p.z);
        wrap=.36;
        spec=.045+.13*albedo.r;
    }else if(kind==3){
        vec3 tex=texture(diffuse,st).rgb;
        base=clamp(tex*vec3(1.18,1.46,1.)+vec3(.018,.006,.023),0.,1.);
        spec=.45;shine=62.;
    }else if(kind==4){
        vec3 tex=texture(diffuse,st).rgb;
        float c=dot(tex,vec3(.333));
        base=vec3(.055,.53,.53)*(.62+.83*c);
        if(albedo.r>.5)base=vec3(.93,.58,.19)*(.75+.62*c);
        if(albedo.g>.5)base=vec3(.07,.42,.42);
        shine=53.; spec=.64;
    }else if(kind==0){
        occ=.75+.25*smoothstep(0.,.27,p.z);
        spec=.025;
    }
    float ndl=dot(N,light);
    float shade=visibility(max(0.,ndl));
    float ndv=clamp(dot(N,V),0.,1.);
    vec3 ambient=vec3(.58,.64,.71)+.075*N.z;
    vec3 lit=ambient+vec3(.52,.47,.36)*max(0.,(ndl+wrap)/(1.+wrap))*shade;
    float sparkle=pow(max(dot(normalize(light+V),N),0.),shine)*spec*shade;
    vec3 result=base*lit*occ+sparkle;
    result+=vec3(.77,.97,1.)*pow(1.-ndv,3.2)*spec*.66;
    if(hover>0.) result+=vec3(.6,.96,.83)*(.08+.62*pow(1.-ndv,2.6))*hover;
    float fog=smoothstep(3.45,6.35,length(p-eye));
    result=mix(result,vec3(.73,.87,.79),.62*fog);
    color=vec4(result,1.);
}
