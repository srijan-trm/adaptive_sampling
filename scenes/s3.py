"""S3: depth of field — near, middle (focused), and far spheres with APERTURE=0.3."""

from renderer.vec3 import vec3
from renderer.hit import Sphere
from renderer.step4_test import (
    LIGHT_RADIUS,
    LIGHT_BRIGHTNESS,
    LIGHT_COLOUR,
    LIGHT_CENTER,
    Diffuse,
    Metal,
    Emissive,
)

APERTURE = 0.3
FOCUS_DIST = 2.4


def build_scene():
    ground_mat = Diffuse(vec3(0.5, 0.5, 0.5))
    near_mat = Diffuse(vec3(0.7, 0.3, 0.3))
    middle_mat = Diffuse(vec3(0.3, 0.6, 0.4))
    far_mat = Metal(vec3(0.8, 0.7, 0.5), fuzz=0.05)
    light_mat = Emissive(LIGHT_COLOUR, LIGHT_BRIGHTNESS)

    return [
        (Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0), ground_mat),
        (Sphere(center=vec3(-0.7, -0.1, -1.3), radius=0.4), near_mat),
        (Sphere(center=vec3(0.0, 0.0, -2.5), radius=0.5), middle_mat),
        (Sphere(center=vec3(1.5, 0.1, -4.2), radius=0.6), far_mat),
        (Sphere(center=LIGHT_CENTER, radius=LIGHT_RADIUS), light_mat),
    ]
