import unittest
import numpy as np
from sequence_features import resample, model_features

class TestFeatures(unittest.TestCase):
    def test_empty_hand(self):
        p = np.full((30,75,3), np.nan)
        v = np.zeros((30,75))
        x = model_features(p,v,640,480)
        self.assertEqual(x.shape,(30,333))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x == 0).all())

    def test_resample(self):
        p = np.arange(11*75*3).reshape(11,75,3).astype(float)
        v = np.ones((11,75))
        a,b = resample(p,v,np.arange(11)*.1)
        self.assertEqual(a.shape,(30,75,3))
        np.testing.assert_equal(a[0],p[0])
        np.testing.assert_equal(a[-1],p[-1])
        self.assertEqual(b.shape,(30,75))

    def test_missing_mask(self):
        p = np.zeros((2,75,3))
        p[:,33:54] = np.nan
        x = model_features(p,np.ones((2,75)),640,480)
        self.assertTrue((x[:,225+33:225+54] == 0).all())
        self.assertTrue(np.isfinite(x).all())

    def test_bad_timestamps(self):
        with self.assertRaises(ValueError):
            resample(np.zeros((2,75,3)), np.zeros((2,75)), [0,0])

if __name__ == "__main__":
    unittest.main()
