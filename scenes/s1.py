"""S1: soft shadows — ground, diffuse spheres of varied sizes, large side area light."""

from renderer.vec3 import vec3
from renderer.hit import Sphere
from renderer.step4_test import (
    LIGHT_RADIUS,
    LIGHT_BRIGHTNESS,
    LIGHT_COLOUR,
    Diffuse,
    Emissive,
)

APERTURE = 0.0
FOCUS_DIST = 1.0


def build_scene():
    ground_mat = Diffuse(vec3(0.5, 0.5, 0.5))
    red_mat = Diffuse(vec3(0.7, 0.3, 0.3))
    green_mat = Diffuse(vec3(0.3, 0.6, 0.4))
    blue_mat = Diffuse(vec3(0.3, 0.4, 0.7))
    light_mat = Emissive(LIGHT_COLOUR, LIGHT_BRIGHTNESS)

    return [
        (Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0), ground_mat),
        (Sphere(center=vec3(-0.75, -0.15, -1.5), radius=0.35), red_mat),
        (Sphere(center=vec3(0.0, 0.0, -2.0), radius=0.5), green_mat),
        (Sphere(center=vec3(0.95, 0.15, -2.6), radius=0.65), blue_mat),
        (Sphere(center=vec3(1.8, 3.2, -0.8), radius=LIGHT_RADIUS), light_mat),
    ]
