"""keep= label lookup tables and row-strided (windowed) inputs."""

import numpy as np
import pytest
from contourrs import contours, contours_arrow, shapes, shapes_arrow

LABEL_DTYPES = ["uint8", "uint16", "uint32", "int16", "int32"]
TRANSFORM = (10.0, 0.0, 500000.0, 0.0, -10.0, 4500000.0)


def _labels(shape, n_labels, seed, dtype="int32"):
    return np.random.default_rng(seed).integers(0, n_labels, size=shape).astype(dtype)


def _lut_mask(source, keep):
    """Reference mask with keep= semantics, including out-of-range labels."""
    values = source.astype(np.int64)
    in_range = (values >= 0) & (values < len(keep))
    mask = np.zeros(source.shape, dtype=bool)
    mask[in_range] = keep[values[in_range]]
    return mask


@pytest.mark.parametrize("dtype", LABEL_DTYPES)
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("seed", range(3))
def test_keep_matches_mask(dtype, connectivity, seed):
    source = _labels((48, 61), 9, seed, dtype)
    keep = np.random.default_rng(seed + 100).random(9) < 0.5
    kwargs = {"connectivity": connectivity, "transform": TRANSFORM}
    assert shapes(source, keep=keep, **kwargs) == shapes(
        source, mask=keep[source], **kwargs
    )
    assert shapes_arrow(source, keep=keep, **kwargs).equals(
        shapes_arrow(source, mask=keep[source], **kwargs)
    )


@pytest.mark.parametrize("function", [shapes, shapes_arrow])
def test_keep_combines_with_mask_and_nodata(function):
    source = _labels((40, 33), 6, 7)
    keep = np.array([True, False, True, True, False, True])
    mask = np.random.default_rng(3).random(source.shape) < 0.8
    expected = function(source, mask=keep[source] & mask & (source != 3))
    actual = function(source, mask=mask, nodata=3, keep=keep)
    if function is shapes_arrow:
        assert actual.equals(expected)
    else:
        assert actual == expected


def test_keep_excludes_negative_and_out_of_range_labels():
    source = np.array([[-1, 0, 1], [7, 2, -5], [1, 1, 9]], dtype=np.int32)
    keep = np.array([True, True, True])
    result = shapes(source, keep=keep)
    assert {value for _, value in result} == {0.0, 1.0, 2.0}
    assert result == shapes(source, mask=_lut_mask(source, keep))


@pytest.mark.parametrize("dtype", ["int16", "int32"])
def test_keep_negative_labels_match_reference(dtype):
    source = _labels((30, 30), 12, 5, dtype) - 3
    keep = np.random.default_rng(9).random(7) < 0.6
    assert shapes(source, keep=keep, connectivity=8) == shapes(
        source, mask=_lut_mask(source, keep), connectivity=8
    )


@pytest.mark.parametrize(
    "keep", [np.zeros(0, dtype=bool), np.zeros(10, dtype=bool)], ids=["len0", "false"]
)
def test_empty_keep_yields_no_shapes(keep):
    source = _labels((16, 16), 5, 1)
    assert shapes(source, keep=keep) == []
    assert shapes_arrow(source, keep=keep).num_rows == 0


def test_keep_accepts_bool_list_and_strided_lut():
    source = _labels((20, 20), 4, 2)
    keep = np.array([True, False, False, True])
    expected = shapes(source, keep=keep)
    assert shapes(source, keep=[True, False, False, True]) == expected
    strided = np.repeat(keep, 2)[::2]
    assert not strided.flags.c_contiguous
    assert shapes(source, keep=strided) == expected


@pytest.mark.parametrize("function", [shapes, shapes_arrow])
def test_keep_rejects_float_sources(function):
    with pytest.raises(TypeError, match="keep requires an integer source dtype"):
        function(np.ones((3, 3), dtype=np.float32), keep=np.array([True, True]))


@pytest.mark.parametrize(
    "keep",
    [np.array([1, 3]), np.ones((2, 2), dtype=bool)],
    ids=["label-ids", "2d"],
)
def test_keep_rejects_non_lut_arrays(keep):
    with pytest.raises(TypeError, match="keep must be a 1D bool array"):
        shapes(np.ones((3, 3), dtype=np.int32), keep=keep)


def _windows(full):
    rows, cols = full.shape
    return {
        "columns": full[:, 5 : cols - 7],
        "block": full[4 : rows - 3, 9 : cols - 2],
        "single-column": full[:, 3:4],
        "reversed-rows": full[::-1, 2 : cols - 2],
    }


@pytest.mark.parametrize(
    "window", ["columns", "block", "single-column", "reversed-rows"]
)
@pytest.mark.parametrize("connectivity", [4, 8])
def test_window_views_match_contiguous_copies(window, connectivity):
    full = _labels((50, 64), 7, 11)
    full_mask = np.random.default_rng(12).random(full.shape) < 0.85
    view = _windows(full)[window]
    mask = _windows(full_mask)[window]
    assert not view.flags.c_contiguous or window == "single-column"
    copy, mask_copy = np.ascontiguousarray(view), np.ascontiguousarray(mask)
    keep = np.array([True, True, False, True, False, True, True])
    kwargs = {"connectivity": connectivity, "transform": TRANSFORM}
    assert shapes(view, **kwargs) == shapes(copy, **kwargs)
    assert shapes(view, mask=mask, **kwargs) == shapes(copy, mask=mask_copy, **kwargs)
    assert shapes(view, mask=mask, keep=keep, **kwargs) == shapes(
        copy, mask=mask_copy & keep[copy], **kwargs
    )
    assert shapes_arrow(view, mask=mask, keep=keep, **kwargs).equals(
        shapes_arrow(copy, mask=mask_copy, keep=keep, **kwargs)
    )


def test_window_transform_offsets_coordinates():
    full = np.zeros((40, 50), dtype=np.int32)
    full[10:20, 30:45] = 5
    r0, c0 = 8, 25
    view = full[r0:, c0:]
    a, _, c, _, e, f = TRANSFORM
    window_transform = (a, 0.0, c + c0 * a, 0.0, e, f + r0 * e)
    keep = np.zeros(6, dtype=bool)
    keep[5] = True
    ((geometry, value),) = shapes(view, keep=keep, transform=window_transform)
    assert value == 5.0
    xs, ys = zip(*geometry["coordinates"][0], strict=True)
    assert (min(xs), max(xs)) == (c + 30 * a, c + 45 * a)
    assert (min(ys), max(ys)) == (f + 20 * e, f + 10 * e)
    ((full_geometry, _),) = shapes(full, keep=keep, transform=TRANSFORM)
    assert sorted(geometry["coordinates"][0]) == sorted(full_geometry["coordinates"][0])


@pytest.mark.parametrize("function", [contours, contours_arrow])
def test_contours_accept_window_views(function):
    full = np.random.default_rng(4).random((30, 40))
    view, mask = full[3:27, 6:33], (full > 0.1)[3:27, 6:33]
    copy, mask_copy = np.ascontiguousarray(view), np.ascontiguousarray(mask)
    thresholds = [0.0, 0.3, 0.6, 1.0]
    actual = function(view, thresholds, mask=mask, transform=TRANSFORM)
    expected = function(copy, thresholds, mask=mask_copy, transform=TRANSFORM)
    assert actual.equals(expected) if function is contours_arrow else actual == expected


@pytest.mark.parametrize("layout", ["source", "mask"])
@pytest.mark.parametrize("function", [shapes, shapes_arrow])
def test_non_row_contiguous_views_rejected(function, layout):
    full = _labels((8, 12), 3, 0)
    source, mask = full[:, ::2], np.ones((8, 6), dtype=bool)
    if layout == "source":
        source = np.ascontiguousarray(source)
        source = source[:, ::-1]
    else:
        source = np.ascontiguousarray(source)
        mask = np.ones((8, 12), dtype=bool)[:, ::2]
    with pytest.raises(ValueError, match=f"{layout} must be C-contiguous or have"):
        function(source, mask=mask)
