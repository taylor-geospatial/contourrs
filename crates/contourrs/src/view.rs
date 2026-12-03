//! Row-sliced raster views that borrow strided buffers without copying.

use std::error::Error;
use std::fmt;

/// Read-only 2D view made of equal-length row slices.
///
/// Rows may live anywhere in memory, so a column window of a larger row-major
/// buffer, or a NumPy view whose rows are contiguous, is borrowed as is.
/// Height is the number of rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowView<'a, T> {
    rows: &'a [&'a [T]],
    width: usize,
}

impl<'a, T> RowView<'a, T> {
    /// Borrow rows that each hold exactly `width` samples.
    ///
    /// # Examples
    /// ```
    /// use contourrs::RowView;
    /// let data = [1u8, 2, 3, 4, 5, 6];
    /// // Columns 1..3 of a 2x3 row-major buffer.
    /// let rows = [&data[1..3], &data[4..6]];
    /// let view = RowView::try_new(&rows, 2)?;
    /// assert_eq!(view.height(), 2);
    /// # Ok::<(), contourrs::view::RowViewError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`RowViewError`] if any row length differs from `width`.
    pub fn try_new(rows: &'a [&'a [T]], width: usize) -> Result<Self, RowViewError> {
        if let Some((row, slice)) = rows
            .iter()
            .enumerate()
            .find(|(_, slice)| slice.len() != width)
        {
            return Err(RowViewError {
                row,
                len: slice.len(),
                width,
            });
        }
        Ok(Self { rows, width })
    }

    /// Number of columns.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of rows.
    #[must_use]
    pub fn height(&self) -> usize {
        self.rows.len()
    }

    /// Row slices, each `width` samples long.
    #[must_use]
    pub fn rows(&self) -> &'a [&'a [T]] {
        self.rows
    }

    /// Read the sample at `(col, row)`, or `None` outside the view.
    #[must_use]
    #[inline]
    pub fn get(&self, col: usize, row: usize) -> Option<&'a T> {
        self.rows.get(row).and_then(|slice| slice.get(col))
    }
}

/// A row slice does not have the declared view width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowViewError {
    row: usize,
    len: usize,
    width: usize,
}

impl fmt::Display for RowViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { row, len, width } = self;
        write!(f, "row {row} has {len} samples, expected width {width}")
    }
}

impl Error for RowViewError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_ragged_rows() {
        let data = [1u8, 2, 3];
        let rows = [&data[..2], &data[..1]];
        let error = RowView::try_new(&rows, 2).unwrap_err();
        assert_eq!(error.to_string(), "row 1 has 1 samples, expected width 2");
    }

    #[test]
    fn get_is_bounds_checked() {
        let data = [1u8, 2, 3, 4];
        let rows = [&data[2..4]];
        let view = RowView::try_new(&rows, 2).unwrap();
        assert_eq!(view.get(1, 0), Some(&4));
        assert_eq!(view.get(2, 0), None);
        assert_eq!(view.get(0, 1), None);
    }
}
