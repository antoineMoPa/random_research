"""Run with python -m unittest test_mesh_udf from this directory."""
import unittest

import numpy as np
import trimesh

from mesh_udf import query


class TriangleTargets(unittest.TestCase):
    def test_face_edge_vertex_and_opposite_sides(self):
        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                               faces=[[0, 1, 2]], process=False)
        obj = dict(mesh=mesh, rgba=np.eye(3, 4))
        values = query(obj, np.array([[.25, .25, .1], [.25, .25, -.1], [.5, -.3, 0],
                                      [-.3, -.4, 0], [.5, .5, 0]]))
        np.testing.assert_allclose(values[:, 3], [.1, .1, .3, .5, 0], atol=1e-7)
        np.testing.assert_allclose(values[:2, 4:], [[.5, .25, .25, 0]] * 2)

    def test_collapsed_triangle(self):
        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [.5, 0, 0]],
                               faces=[[0, 1, 2]], process=False)
        values = query(dict(mesh=mesh, rgba=np.eye(3, 4)), np.array([[.25, 0, .1]]))
        np.testing.assert_allclose(values[0, 3:], [.1, .75, .25, 0, 0], atol=1e-7)
