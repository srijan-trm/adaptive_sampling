#!/usr/bin/env python3
"""Step 1 — normal-shaded sphere + sky gradient.  Saves out/test_step1.png."""

import os
import sys
import numpy as np

# Allow running from the repo root or from renderer/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from renderer.vec3 import vec3, dot, unit_vector
from renderer.ray import Ray
from renderer.hit import Sphere, T_MIN
from renderer.camera import Camera

# ---------------------------------------------------------------------------
# Scene: one sphere at (0, 0, -1), radius 0.5
# ---------------------------------------------------------------------------
sphere = Sphere(center=vec3(0.0, 0.0, -1.0), radius=0.5)

# ---------------------------------------------------------------------------
# Colour functions
# ---------------------------------------------------------------------------

def sky_colour(ray: Ray) -> np.ndarray:
    """Vertical gradient: white at bottom → light-blue at top."""
    unit_dir = unit_vector(ray.direction)
    t = 0.5 * (unit_dir[1] + 1.0)          # map y from [-1,1] to [0,1]
    return (1.0 - t) * vec3(1.0, 1.0, 1.0) + t * vec3(0.5, 0.7, 1.0)


def ray_colour(ray: Ray) -> np.ndarray:
    """Return colour for this ray: normal-mapped sphere or sky."""
    rec = sphere.hit(ray, T_MIN, 1e30)
    if rec is not None:
        # Map normal (components in [-1,1]) to colour [0,1].
        return 0.5 * (rec.normal + vec3(1.0, 1.0, 1.0))
    return sky_colour(ray)

# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 400, 300
cam = Camera(WIDTH, HEIGHT)

# float64 buffer for accumulation
image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)

for j in range(HEIGHT):
    for i in range(WIDTH):
        u = (i + 0.5) / WIDTH
        v = (j + 0.5) / HEIGHT   # j=0 is bottom row
        ray = cam.get_ray(u, v)
        image[j, i] = ray_colour(ray)

# ---------------------------------------------------------------------------
# Verification checks (printed to stdout)
# ---------------------------------------------------------------------------

# 1. Sphere should sit near the centre of the image.
#    Centre pixel of sphere (roughly pixel (200, 150) in the buffer).
centre_px = image[HEIGHT // 2, WIDTH // 2]
print(f"Centre pixel (should be normal≈(0,0,1) → colour≈(0.5,0.5,1.0)): "
      f"({centre_px[0]:.4f}, {centre_px[1]:.4f}, {centre_px[2]:.4f})")

# 2. Top-right corner should be sky (blue-ish).
sky_px = image[HEIGHT - 1, WIDTH - 1]
print(f"Top-right pixel (sky): "
      f"({sky_px[0]:.4f}, {sky_px[1]:.4f}, {sky_px[2]:.4f})")

# 3. The sphere should NOT be mirrored.  The normal at the right edge of the
#    sphere (u>0.5) must have a *positive* x component (red channel > 0.5).
right_edge_col = WIDTH // 2 + int(0.4 * HEIGHT)  # a bit right of centre
right_px = image[HEIGHT // 2, min(right_edge_col, WIDTH - 1)]
print(f"Right-of-centre pixel normal-R (should be > 0.5): "
      f"{right_px[0]:.4f}")

# 4. The sphere should look smooth: check that neighbouring pixels on the
#    sphere surface differ by a small amount.
p1 = image[HEIGHT // 2, WIDTH // 2]
p2 = image[HEIGHT // 2, WIDTH // 2 + 1]
diff = np.max(np.abs(p1 - p2))
print(f"Adjacent pixel max diff (smoothness, should be small): {diff:.6f}")

# 5. No NaN or negative values.
assert not np.any(np.isnan(image)), "Image contains NaN!"
assert np.all(image >= 0.0), "Image contains negative values!"
print("No NaN, no negatives ✓")

# ---------------------------------------------------------------------------
# Save PNG (apply gamma 2.2 only here)
# ---------------------------------------------------------------------------
os.makedirs("out", exist_ok=True)

# Clamp, then gamma-correct for display.
img_clamped = np.clip(image, 0.0, 1.0)
img_gamma = np.power(img_clamped, 1.0 / 2.2)

# Flip vertically: row 0 in our buffer is the bottom of the image.
img_gamma = img_gamma[::-1]

# Convert to uint8 and save.
img_uint8 = (img_gamma * 255.0 + 0.5).astype(np.uint8)

from PIL import Image
Image.fromarray(img_uint8, "RGB").save("out/test_step1.png")
print("Saved out/test_step1.png")
