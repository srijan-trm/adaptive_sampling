"""S4: control — evenly lit diffuse objects, large soft overhead light, no hard features."""

from renderer.vec3 import vec3
from renderer.hit import Sphere
from renderer.step4_test import (
    Diffuse,
    Emissive,
)

APERTURE = 0.0
FOCUS_DIST = 1.0


def build_scene():
    ground_mat = Diffuse(vec3(0.6, 0.6, 0.6))
    left_mat = Diffuse(vec3(0.6, 0.45, 0.45))
    right_mat = Diffuse(vec3(0.45, 0.55, 0.65))
    light_mat = Emissive(vec3(1.0, 1.0, 1.0), 1.8)

    return [
        (Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0), ground_mat),
        (Sphere(center=vec3(-0.55, 0.0, -2.0), radius=0.45), left_mat),
        (Sphere(center=vec3(0.55, 0.0, -2.0), radius=0.45), right_mat),
        (Sphere(center=vec3(0.0, 12.0, -2.0), radius=9.0), light_mat),
    ]
