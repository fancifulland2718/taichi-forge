import numpy as np

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_direct_raster_host_attribute_uploads():
    p = ti.hardware.raster.RasterPass((160, 96))
    try:
        camera = ti.ui.Camera()
        camera.position(0, 0, 3)
        camera.lookat(0, 0, 0)
        camera.up(0, 1, 0)
        camera.fov(50)
        p.set_camera(camera)
        p.ambient_light((1, 1, 1))
        centers = np.zeros((1, 3), np.float32)
        colors = np.array([[1, 0, 0]], np.float32)
        p.particles(centers, .22, per_vertex_color=colors)
        p.execute()
        first = p.color_numpy()
        assert np.max(first[..., 0]) > np.max(first[..., 1])
        colors[0] = [0, 1, 0]
        p.execute()
        second = p.color_numpy()
        assert np.max(second[..., 1]) > np.max(second[..., 0])
        p.clear()
        vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
        normals = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
        p.mesh(vertices, normals=normals, color=(0, 0, 1), two_sided=True)
        p.execute()
        image = p.color_numpy()
        assert np.max(image[..., 2]) > np.max(image[..., 1])
    finally:
        p.destroy()
