#version 330
uniform mat4 vp, model, lightVP;
in vec3 position, normal, tint;
in vec2 uv;
out vec3 p, n, albedo, sun;
out vec2 st;
void main() {
    vec4 world = model * vec4(position, 1.);
    p = world.xyz;
    gl_Position = vp * world;
    sun = (lightVP * world).xyz * .5 + .5;
    n = mat3(model) * normal;
    st = uv;
    albedo = tint;
}
