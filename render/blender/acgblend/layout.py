"""Where parts of the set stand, from the render settings alone (no Blender needed), so that the
storyboard (render/storyboard.py) draws them where the renderer puts them."""

import numpy as np

POST_SIDE = 0.07  # m, square timber


def post_positions(cfg):
    """[x, y, top] of the posts: at the cloth corners they hold ("posts"), or with "rigging" moved
    outwards (away from the middle of all posts) by its offset, the corner hanging from a rope."""
    posts = np.asarray(cfg["posts"], float).reshape(-1, 3)
    if cfg["rigging"] and len(posts):
        out = posts[:, :2] - posts[:, :2].mean(0)
        posts[:, :2] += cfg["rigging"]["offset"] * out / np.linalg.norm(out, axis=1, keepdims=True)
    return posts
