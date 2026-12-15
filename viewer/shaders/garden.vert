#version 330
uniform mat4 vp, model, lightVP;
uniform vec3 eye;
uniform int kind;
in vec3 position, normal, tint;
in vec2 uv;
out vec3 p, n, albedo, sun;
out vec2 st;
void main() {
    vec4 world = model * vec4(position, 1.);
    p = world.xyz;
    gl_Position = vp * world;
    // Camera-side backdrop trees can engulf a low or zoomed-out camera.
    // The separate shadow pass still sees them, so lighting stays fixed.
    if (kind == 0 && dot(uv, eye.xy) > 1.3 * length(eye.xy))
        gl_Position = vec4(0., 0., -2., 1.);
    sun = (lightVP * world).xyz * .5 + .5;
    n = mat3(model) * normal;
    st = uv;
    albedo = tint;
}
