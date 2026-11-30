"""S2: glossy reflections — ground, three metal spheres (fuzz 0.0, 0.2, 0.6), area light."""

from renderer.vec3 import vec3
from renderer.hit import Sphere
from renderer.step4_test import (
    LIGHT_RADIUS,
    LIGHT_BRIGHTNESS,
    LIGHT_COLOUR,
    Diffuse,
    Metal,
    Emissive,
)

APERTURE = 0.0
FOCUS_DIST = 1.0


def build_scene():
    ground_mat = Diffuse(vec3(0.5, 0.5, 0.5))
    mirror_mat = Metal(vec3(0.8, 0.8, 0.85), fuzz=0.0)
    glossy_mat = Metal(vec3(0.8, 0.7, 0.5), fuzz=0.2)
    rough_mat = Metal(vec3(0.7, 0.5, 0.5), fuzz=0.6)
    light_mat = Emissive(LIGHT_COLOUR, LIGHT_BRIGHTNESS)

    return [
        (Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0), ground_mat),
        (Sphere(center=vec3(-0.95, 0.0, -2.0), radius=0.42), mirror_mat),
        (Sphere(center=vec3(0.0, 0.0, -2.0), radius=0.42), glossy_mat),
        (Sphere(center=vec3(0.95, 0.0, -2.0), radius=0.42), rough_mat),
        (Sphere(center=vec3(0.0, 3.2, -1.5), radius=LIGHT_RADIUS), light_mat),
    ]
