from types import SimpleNamespace

import numpy as np

from ctwin.preprocessing import dicom_to_hu


def test_hu_conversion_ignores_the_photometric_interpretation():
    pixels = np.array([[0, 1024], [1064, 4095]], dtype=np.uint16)
    for photometric in ("MONOCHROME1", "MONOCHROME2"):
        ds = SimpleNamespace(pixel_array=pixels, PhotometricInterpretation=photometric, BitsStored=12,
                             RescaleSlope="1", RescaleIntercept="-1024")
        np.testing.assert_array_equal(dicom_to_hu(ds), [[-1024, 0], [40, 3071]])
