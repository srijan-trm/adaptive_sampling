"""Simple fixed camera matching Ray Tracing in One Weekend ch. 4-6."""

import numpy as np

from .vec3 import vec3
from .ray import Ray


class Camera:
    """Pinhole camera with the standard RTIOW defaults."""

    def __init__(self, image_width: int = 400, image_height: int = 300):
        self.image_width = image_width
        self.image_height = image_height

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

    def get_ray(self, u: float, v: float) -> Ray:
        """Return a ray for normalised viewport coordinates (u, v) in [0,1]."""
        direction = (self.lower_left
                     + u * self.horizontal
                     + v * self.vertical
                     - self.origin)
        return Ray(self.origin, direction)
