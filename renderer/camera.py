"""Camera with optional thin-lens depth of field (RTIOW ch. 4-6, 11)."""

import numpy as np

from .vec3 import vec3
from .ray import Ray


def _random_in_unit_disk(rng: np.random.Generator) -> tuple[float, float]:
    while True:
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        if x * x + y * y < 1.0:
            return x, y


class Camera:
    """Fixed camera with optional thin-lens aperture and focus distance."""

    def __init__(self, image_width: int = 400, image_height: int = 300,
                 aperture: float = 0.0, focus_dist: float = 1.0):
        self.image_width = image_width
        self.image_height = image_height
        self.aperture = float(aperture)
        self.lens_radius = self.aperture / 2.0
        self.focus_dist = float(focus_dist)

        # Viewport geometry
        aspect_ratio = image_width / image_height
        viewport_height = 2.0
        viewport_width = viewport_height * aspect_ratio
        focal_length = 1.0

        self.origin = vec3(0.0, 0.0, 0.0)
        self.horizontal = vec3(viewport_width, 0.0, 0.0)
        self.vertical = vec3(0.0, viewport_height, 0.0)
        # lower-left corner of the viewport
        self.lower_left = (self.origin
                           - self.horizontal / 2.0
                           - self.vertical / 2.0
                           - vec3(0.0, 0.0, focal_length))

    def get_ray(self, u: float, v: float,
                rng: np.random.Generator | None = None) -> Ray:
        """Return a ray for normalised viewport coordinates (u, v) in [0,1]."""
        direction = (self.lower_left
                     + u * self.horizontal
                     + v * self.vertical
                     - self.origin)
        if self.lens_radius <= 0.0:
            return Ray(self.origin, direction)

        if rng is None:
            raise ValueError("rng is required when aperture > 0")

        rx, ry = _random_in_unit_disk(rng)
        offset = vec3(rx * self.lens_radius, ry * self.lens_radius, 0.0)
        ray_origin = self.origin + offset
        focus_point = self.origin + self.focus_dist * direction
        return Ray(ray_origin, focus_point - ray_origin)
