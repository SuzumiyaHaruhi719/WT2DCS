import unittest

import numpy as np

from wt2dcs.lookfix import Model, improve


class RepairTest(unittest.TestCase):
    def test_wrong_patch_and_stock_vent(self):
        uv = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], np.float32)
        p = np.pad(uv, ((0, 0), (0, 0), (0, 1)))

        def panel(pic):
            return Model(p, uv, np.zeros(2, int), [pic], both=np.ones(2, bool), dev="cpu")

        paint = np.full((128, 128, 3), [95, 135, 165], np.uint8)
        stock = np.full_like(paint, 190)
        stock[48:80:4, 80:104] = 20
        wrong = paint.copy()
        wrong[48:80, 24:48] = [245, 225, 45]
        wrong[48:80, 80:104] = stock[48:80, 80:104]
        dcs = panel(wrong)
        self.assertGreater(improve(panel(paint), dcs, [stock]), 0)
        np.testing.assert_array_equal(dcs.pics[0][48:80, 24:48], paint[48:80, 24:48])
        np.testing.assert_array_equal(dcs.pics[0][48:80, 80:104], stock[48:80, 80:104])
