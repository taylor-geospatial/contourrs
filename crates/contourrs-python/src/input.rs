//! Validate NumPy inputs and dispatch each supported dtype to the Rust core.

use std::borrow::Cow;

use contourrs::{AffineTransform, Connectivity, RasterGrid, RasterValue, RowView};
use geo_types::Polygon;
use numpy::ndarray::{ArrayView2, Axis};
use numpy::{
    Element, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::{Bound, PyAny, PyAnyMethods, PyResult, Python};

pub(crate) type Transform = Option<(f64, f64, f64, f64, f64, f64)>;

type Polygons = Vec<(Polygon<f64>, f64)>;

#[derive(Clone, Copy)]
pub(crate) enum Operation<'thresholds> {
    Shapes(Connectivity),
    Contours(&'thresholds [f64]),
}

pub(crate) fn parse_connectivity(value: u8) -> PyResult<Connectivity> {
    match value {
        4 => Ok(Connectivity::Four),
        8 => Ok(Connectivity::Eight),
        _ => Err(PyValueError::new_err("connectivity must be 4 or 8")),
    }
}

fn parse_transform(transform: Transform) -> AffineTransform {
    transform.map_or_else(AffineTransform::identity, |(a, b, c, d, e, f)| {
        AffineTransform::new(a, b, c, d, e, f)
    })
}

/// Borrow every row of a 2D view whose rows are each contiguous in memory.
///
/// This covers C-contiguous arrays and windows such as `a[r0:r1, c0:c1]` of
/// them, without copying. Returns `None` for any other layout.
fn row_slices<T>(view: ArrayView2<'_, T>) -> Option<Vec<&[T]>> {
    (0..view.nrows())
        .map(|row| view.index_axis_move(Axis(0), row).to_slice())
        .collect()
}

fn layout_error(name: &str) -> pyo3::PyErr {
    PyValueError::new_err(format!(
        "{name} must be C-contiguous or have contiguous rows \
         (e.g. a[r0:r1, c0:c1] of a C-contiguous array); use np.ascontiguousarray()"
    ))
}

fn view_of<'a, T>(rows: &'a [&'a [T]], width: usize, name: &str) -> PyResult<RowView<'a, T>> {
    RowView::try_new(rows, width).map_err(|_| layout_error(name))
}

/// Contiguous samples for the contour path: borrowed when the array is
/// C-contiguous, otherwise gathered from its rows.
fn contiguous<'a, T: Clone>(slice: Option<&'a [T]>, rows: &[&'a [T]]) -> Cow<'a, [T]> {
    slice.map_or_else(|| Cow::Owned(rows.concat()), Cow::Borrowed)
}

fn extract_mask<'py>(
    mask: Option<&Bound<'py, PyAny>>,
    source: &Bound<'py, PyAny>,
) -> PyResult<Option<PyReadonlyArray2<'py, bool>>> {
    let Some(mask) = mask else { return Ok(None) };
    let array = mask
        .cast::<PyArray2<bool>>()
        .map_err(|_| PyTypeError::new_err("mask must be a 2D bool array"))?;
    let guard = array.try_readonly()?;
    let source_shape: Vec<usize> = source
        .getattr("shape")
        .and_then(|shape| shape.extract())
        .map_err(|_| PyValueError::new_err("source must have a 2D 'shape' attribute"))?;
    if source_shape.len() < 2 {
        return Err(PyValueError::new_err("source must be at least 2D"));
    }
    let mask_shape = guard.shape();
    if mask_shape != &source_shape[..2] {
        return Err(PyValueError::new_err(format!(
            "mask shape {mask_shape:?} does not match source shape {:?}",
            &source_shape[..2]
        )));
    }
    Ok(Some(guard))
}

fn extract_keep<'py>(
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<PyReadonlyArray1<'py, bool>>> {
    let Some(keep) = keep else { return Ok(None) };
    let array = keep
        .cast::<PyArray1<bool>>()
        .map_err(|_| PyTypeError::new_err("keep must be a 1D bool array indexed by label value"))?;
    Ok(Some(array.try_readonly()?))
}

/// Validated mask and lookup table shared by every dtype.
struct Selection<'a> {
    mask_rows: Option<Vec<&'a [bool]>>,
    mask_slice: Option<&'a [bool]>,
    keep: Option<Cow<'a, [bool]>>,
}

pub(crate) fn polygons<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    mask: Option<&Bound<'py, PyAny>>,
    keep: Option<&Bound<'py, PyAny>>,
    operation: Operation<'_>,
    transform: Transform,
) -> PyResult<Polygons> {
    let dtype: String = source.getattr("dtype")?.getattr("name")?.extract()?;
    let mask_guard = extract_mask(mask, source)?;
    let keep_guard = extract_keep(keep)?;
    let selection = Selection {
        mask_rows: mask_guard
            .as_ref()
            .map(|mask| row_slices(mask.as_array()).ok_or_else(|| layout_error("mask")))
            .transpose()?,
        mask_slice: mask_guard.as_ref().and_then(|mask| mask.as_slice().ok()),
        keep: keep_guard.as_ref().map(|keep| {
            keep.as_slice()
                .map_or_else(|_| Cow::Owned(keep.as_array().to_vec()), Cow::Borrowed)
        }),
    };
    let transform = parse_transform(transform);

    // Runtime NumPy dtypes select statically typed Rust slices. All validation
    // and computation live in the generic function, independent of output format.
    macro_rules! dispatch {
        ($($name:literal => $ty:ty),+ $(,)?) => {
            match dtype.as_str() {
                $($name => process_array::<$ty>(
                    py, source, $name, &selection, operation, transform,
                ),)+
                other => Err(PyTypeError::new_err(format!("Unsupported dtype: {other}"))),
            }
        };
    }
    dispatch!(
        "uint8" => u8, "uint16" => u16, "uint32" => u32,
        "int16" => i16, "int32" => i32, "float32" => f32, "float64" => f64,
    )
}

type KeepFn<T> = fn(
    RowView<'_, T>,
    Option<RowView<'_, bool>>,
    &[bool],
    Connectivity,
    AffineTransform,
) -> Polygons;

/// Dtypes that can be polygonized, and whether they accept a label table.
trait Source: Element + RasterValue {
    const KEEP: Option<KeepFn<Self>>;
}

macro_rules! impl_source {
    (labels: $($label:ty),+; values: $($value:ty),+) => {
        $(impl Source for $label {
            const KEEP: Option<KeepFn<Self>> = Some(contourrs::polygonize_rows_keep::<$label>);
        })+
        $(impl Source for $value {
            const KEEP: Option<KeepFn<Self>> = None;
        })+
    };
}

impl_source!(labels: u8, u16, u32, i16, i32; values: f32, f64);

fn process_array<T: Source>(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    dtype: &str,
    selection: &Selection<'_>,
    operation: Operation<'_>,
    transform: AffineTransform,
) -> PyResult<Polygons> {
    let array = source
        .cast::<PyArray2<T>>()
        .map_err(|_| PyTypeError::new_err(format!("Cannot interpret source as {dtype}")))?;
    let guard = array.try_readonly()?;
    let rows = row_slices(guard.as_array()).ok_or_else(|| layout_error("source"))?;
    let width = guard.shape()[1];
    let source_view = view_of(&rows, width, "source")?;
    let mask_view = selection
        .mask_rows
        .as_deref()
        .map(|mask| view_of(mask, width, "mask"))
        .transpose()?;

    // Both NumPy guards remain alive while Rust works without the GIL.
    match operation {
        Operation::Shapes(connectivity) => match (&selection.keep, T::KEEP) {
            (Some(keep), Some(keep_fn)) => {
                Ok(py.detach(|| keep_fn(source_view, mask_view, keep, connectivity, transform)))
            }
            (Some(_), None) => Err(PyTypeError::new_err(format!(
                "keep requires an integer source dtype, got {dtype}"
            ))),
            (None, _) => Ok(py.detach(|| {
                contourrs::polygonize_rows(source_view, mask_view, connectivity, transform)
            })),
        },
        Operation::Contours(thresholds) => {
            // Contours sample a flat buffer; strided windows are gathered first.
            let data = contiguous(guard.as_slice().ok(), &rows);
            let mask = selection
                .mask_rows
                .as_deref()
                .map(|rows| contiguous(selection.mask_slice, rows));
            let grid = RasterGrid::try_new(&data, width, rows.len())
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            Ok(py.detach(|| contourrs::contours(&grid, thresholds, mask.as_deref(), transform)))
        }
    }
}
