"""Hit record and hittable objects (sphere for now)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .vec3 import dot, unit_vector
from .ray import Ray

T_MIN = 0.001  # minimum hit distance to avoid self-intersection


@dataclass
class HitRecord:
    point: np.ndarray
    normal: np.ndarray      # always points against the incident ray
    t: float
    front_face: bool


class Sphere:
    __slots__ = ("center", "radius")

    def __init__(self, center: np.ndarray, radius: float):
        self.center = center
        self.radius = radius

    def hit(self, ray: Ray, t_min: float = T_MIN,
            t_max: float = 1e30) -> Optional[HitRecord]:
        oc = ray.origin - self.center
        a = dot(ray.direction, ray.direction)
        half_b = dot(oc, ray.direction)
        c = dot(oc, oc) - self.radius * self.radius
        discriminant = half_b * half_b - a * c
        if discriminant < 0.0:
            return None

        sqrtd = np.sqrt(discriminant)

        # Find the nearest root in [t_min, t_max].
        root = (-half_b - sqrtd) / a
        if root < t_min or root > t_max:
            root = (-half_b + sqrtd) / a
            if root < t_min or root > t_max:
                return None

        point = ray.at(root)
        outward_normal = (point - self.center) / self.radius
        front_face = dot(ray.direction, outward_normal) < 0.0
        normal = outward_normal if front_face else -outward_normal

        return HitRecord(point=point, normal=normal, t=root,
                         front_face=front_face)
