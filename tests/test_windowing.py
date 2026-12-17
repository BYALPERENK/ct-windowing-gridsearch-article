import numpy as np

from ctwin.windowing import apply_window, hu_extrema, raw_minmax_normalize, window_bounds


def test_bounds_of_brain_window():
    assert window_bounds(80, 40) == (0.0, 80.0)


def test_apply_window_clips_and_scales():
    hu = np.array([[-100, 0, 40], [80, 200, 20]], dtype=np.int16)
    out = apply_window(hu, 80, 40)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.0, 0.0, 0.5], [1.0, 1.0, 0.25]])
    assert hu[0, 0] == -100  # input untouched


def test_raw_minmax_applies_training_constants_to_every_split():
    train = np.stack([np.full((2, 2), -1000), np.full((2, 2), 1000)]).astype(np.int16)
    test = np.array([[[-1000, 0], [1000, 3000]]], dtype=np.int16)
    constants = hu_extrema(train)
    assert constants == (-1000, 1000)
    out = raw_minmax_normalize(train, *constants)
    assert out.dtype == np.float32 and out.min() == 0.0 and out.max() == 1.0
    # same HU value -> same input value; values beyond the training range are not clipped
    np.testing.assert_allclose(raw_minmax_normalize(test, *constants), [[[0.0, 0.5], [1.0, 2.0]]])
    assert test[0, 1, 1] == 3000  # input untouched


def test_constant_input_does_not_divide_by_zero():
    out = raw_minmax_normalize(np.zeros((2, 2), dtype=np.int16), 0, 0)
    assert np.isfinite(out).all()
