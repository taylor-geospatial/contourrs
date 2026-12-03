//! Label lookup tables and row-sliced views match explicit masks and copies.

use crate::{
    polygonize, polygonize_rows, polygonize_rows_keep, AffineTransform, Connectivity, LabelValue,
    RasterGrid, RowView,
};

const CONNECTIVITIES: [Connectivity; 2] = [Connectivity::Four, Connectivity::Eight];

/// Deterministic labels in `0..labels` from a linear congruential generator.
fn random_labels(len: usize, labels: u64, seed: u64) -> Vec<u64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % labels
        })
        .collect()
}

fn rows_of<T>(data: &[T], width: usize) -> Vec<&[T]> {
    data.chunks_exact(width).collect()
}

fn mask_from_keep<T: LabelValue>(data: &[T], keep: &[bool]) -> Vec<bool> {
    data.iter()
        .map(|value| {
            value
                .label_index()
                .is_some_and(|index| keep.get(index) == Some(&true))
        })
        .collect()
}

fn assert_keep_matches_mask<T: LabelValue>(data: &[T], width: usize, keep: &[bool]) {
    let height = data.len() / width;
    let grid = RasterGrid::new(data, width, height);
    let rows = rows_of(data, width);
    let view = RowView::try_new(&rows, width).unwrap();
    let mask = mask_from_keep(data, keep);
    let transform = AffineTransform::new(10.0, 0.0, 500.0, 0.0, -10.0, 900.0);
    for connectivity in CONNECTIVITIES {
        let expected = polygonize(&grid, Some(&mask), connectivity, transform);
        let actual = polygonize_rows_keep(view, None, keep, connectivity, transform);
        assert_eq!(actual, expected);
    }
}

#[test]
fn keep_matches_mask_for_random_labels() {
    let (width, height) = (37, 29);
    let keep: Vec<bool> = (0..12).map(|label| label % 3 != 1).collect();
    for seed in 0..4 {
        let labels = random_labels(width * height, 12, seed);
        let i32_data: Vec<i32> = labels.iter().map(|&v| i32::try_from(v).unwrap()).collect();
        let u16_data: Vec<u16> = labels.iter().map(|&v| u16::try_from(v).unwrap()).collect();
        let u8_data: Vec<u8> = labels.iter().map(|&v| u8::try_from(v).unwrap()).collect();
        assert_keep_matches_mask(&i32_data, width, &keep);
        assert_keep_matches_mask(&u16_data, width, &keep);
        assert_keep_matches_mask(&u8_data, width, &keep);
    }
}

#[test]
fn keep_and_mask_combine_by_and() {
    let (width, height) = (23, 19);
    let data: Vec<i32> = random_labels(width * height, 6, 7)
        .into_iter()
        .map(|v| i32::try_from(v).unwrap())
        .collect();
    let keep = [true, false, true, true, false, true];
    let user_mask: Vec<bool> = random_labels(width * height, 4, 11)
        .into_iter()
        .map(|v| v != 0)
        .collect();
    let combined: Vec<bool> = mask_from_keep(&data, &keep)
        .iter()
        .zip(&user_mask)
        .map(|(a, b)| *a && *b)
        .collect();
    let grid = RasterGrid::new(&data, width, height);
    let rows = rows_of(&data, width);
    let mask_rows = rows_of(&user_mask, width);
    let view = RowView::try_new(&rows, width).unwrap();
    let mask_view = RowView::try_new(&mask_rows, width).unwrap();
    for connectivity in CONNECTIVITIES {
        let expected = polygonize(
            &grid,
            Some(&combined),
            connectivity,
            AffineTransform::identity(),
        );
        let actual = polygonize_rows_keep(
            view,
            Some(mask_view),
            &keep,
            connectivity,
            AffineTransform::identity(),
        );
        assert_eq!(actual, expected);
    }
}

#[test]
fn negative_and_out_of_range_labels_are_excluded() {
    let data = [-1i32, 0, 1, 7, 2, -5, 1, 1, 9];
    let keep = [true, true, true];
    let rows = rows_of(&data, 3);
    let view = RowView::try_new(&rows, 3).unwrap();
    let result = polygonize_rows_keep(
        view,
        None,
        &keep,
        Connectivity::Four,
        AffineTransform::identity(),
    );
    let mut values: Vec<f64> = result.iter().map(|(_, value)| *value).collect();
    values.sort_by(f64::total_cmp);
    values.dedup();
    assert_eq!(values, [0.0, 1.0, 2.0]);
    assert_keep_matches_mask(&data, 3, &keep);
}

#[test]
fn empty_keep_selects_nothing() {
    let data = [0u16, 1, 2, 3];
    let rows = rows_of(&data, 2);
    let view = RowView::try_new(&rows, 2).unwrap();
    for keep in [&[][..], &[false; 4][..]] {
        let result = polygonize_rows_keep(
            view,
            None,
            keep,
            Connectivity::Eight,
            AffineTransform::identity(),
        );
        assert!(result.is_empty());
    }
}

#[test]
fn column_window_matches_contiguous_copy() {
    let (width, height) = (31, 17);
    let data: Vec<i32> = random_labels(width * height, 5, 3)
        .into_iter()
        .map(|v| i32::try_from(v).unwrap())
        .collect();
    let mask: Vec<bool> = random_labels(width * height, 5, 5)
        .into_iter()
        .map(|v| v != 0)
        .collect();
    let (c0, c1, r0, r1) = (4, 22, 3, 15);
    let window_rows: Vec<&[i32]> = (r0..r1)
        .map(|r| &data[r * width + c0..r * width + c1])
        .collect();
    let mask_rows: Vec<&[bool]> = (r0..r1)
        .map(|r| &mask[r * width + c0..r * width + c1])
        .collect();
    let copy: Vec<i32> = window_rows.concat();
    let mask_copy: Vec<bool> = mask_rows.concat();
    let window = RowView::try_new(&window_rows, c1 - c0).unwrap();
    let mask_window = RowView::try_new(&mask_rows, c1 - c0).unwrap();
    let grid = RasterGrid::new(&copy, c1 - c0, r1 - r0);
    let transform = AffineTransform::new(30.0, 0.0, 120.0, 0.0, -30.0, 600.0);
    let keep = [true, true, false, true, true];
    for connectivity in CONNECTIVITIES {
        assert_eq!(
            polygonize_rows(window, None, connectivity, transform),
            polygonize(&grid, None, connectivity, transform)
        );
        assert_eq!(
            polygonize_rows(window, Some(mask_window), connectivity, transform),
            polygonize(&grid, Some(&mask_copy), connectivity, transform)
        );
        let copy_rows = rows_of(&copy, c1 - c0);
        let copy_view = RowView::try_new(&copy_rows, c1 - c0).unwrap();
        assert_eq!(
            polygonize_rows_keep(window, Some(mask_window), &keep, connectivity, transform),
            polygonize_rows_keep(copy_view, Some(mask_window), &keep, connectivity, transform)
        );
    }
}

#[test]
fn empty_views_return_no_polygons() {
    let rows: [&[u8]; 3] = [&[], &[], &[]];
    let view = RowView::try_new(&rows, 0).unwrap();
    let none: [&[u8]; 0] = [];
    let empty = RowView::try_new(&none, 4).unwrap();
    for source in [view, empty] {
        assert!(polygonize_rows(
            source,
            None,
            Connectivity::Four,
            AffineTransform::identity()
        )
        .is_empty());
        assert!(polygonize_rows_keep(
            source,
            None,
            &[true],
            Connectivity::Four,
            AffineTransform::identity()
        )
        .is_empty());
    }
}
