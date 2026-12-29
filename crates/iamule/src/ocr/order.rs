//! Reading order: the page is straightened, then cut again and again at its widest gaps,
//! between columns of running text first and between blocks next (XY cut). What is left is
//! read row by row.

use super::{Quad, distance};

/// A line and its upright box.
struct Line {
    text: String,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

impl Line {
    fn width(&self) -> f32 {
        self.right - self.left
    }

    fn height(&self) -> f32 {
        self.bottom - self.top
    }

    fn middle(&self) -> f32 {
        (self.top + self.bottom) / 2.0
    }
}

/// The lines of a page in reading order, one row each.
pub(super) fn text(lines: Vec<(String, Quad)>) -> String {
    let mut rows = Vec::new();
    cut(upright(lines), &mut rows);
    rows.join("\n")
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// The boxes with the tilt of the scan taken out, as its long lines tell it.
fn upright(lines: Vec<(String, Quad)>) -> Vec<Line> {
    let tilts = (lines.iter())
        .filter(|(_, [tl, tr, _, bl])| tr[0] - tl[0] > 4.0 * (bl[1] - tl[1]).abs())
        .map(|(_, [tl, tr, ..])| (tr[1] - tl[1]).atan2(tr[0] - tl[0]))
        .collect();
    let (sin, cos) = (-median(tilts)).sin_cos();
    (lines.into_iter())
        .map(|(text, [tl, tr, br, bl])| {
            let x = (tl[0] + tr[0] + br[0] + bl[0]) / 4.0;
            let y = (tl[1] + tr[1] + br[1] + bl[1]) / 4.0;
            let (x, y) = (x * cos - y * sin, x * sin + y * cos);
            let (w, h) = (distance(tl, tr) / 2.0, distance(tl, bl) / 2.0);
            Line {
                text,
                left: x - w,
                top: y - h,
                right: x + w,
                bottom: y + h,
            }
        })
        .collect()
}

/// The empty stretches between the boxes along one axis, as their size and middle, the
/// widest first.
fn gaps(lines: &[Line], span: impl Fn(&Line) -> (f32, f32)) -> Vec<(f32, f32)> {
    let mut spans: Vec<(f32, f32)> = lines.iter().map(span).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut end = f32::NAN;
    let mut gaps = Vec::new();
    for (from, to) in spans {
        if from > end {
            gaps.push((from - end, (from + end) / 2.0));
        }
        end = end.max(to);
    }
    gaps.sort_by(|a, b| b.0.total_cmp(&a.0));
    gaps
}

fn cut(mut lines: Vec<Line>, out: &mut Vec<String>) {
    let height = median(lines.iter().map(Line::height).collect());
    // Columns: both sides must look like running text, not like the cells of a table.
    let columns = gaps(&lines, |l| (l.left, l.right))
        .into_iter()
        .find(|&(size, at)| {
            let running = |left: bool| {
                let side: Vec<f32> = (lines.iter())
                    .filter(|l| (l.left < at) == left)
                    .map(Line::width)
                    .collect();
                side.len() >= 4 && median(side) > 9.0 * height
            };
            size > 0.8 * height && running(true) && running(false)
        });
    if let Some((_, at)) = columns {
        let (first, second) = lines.into_iter().partition(|l| l.left < at);
        cut(first, out);
        cut(second, out);
        return;
    }
    let block = gaps(&lines, |l| (l.top, l.bottom))
        .into_iter()
        .find(|&(size, _)| size > 0.9 * height);
    if let Some((_, at)) = block {
        let (first, second) = lines.into_iter().partition(|l| l.top < at);
        cut(first, out);
        cut(second, out);
        return;
    }
    lines.sort_by(|a, b| a.middle().total_cmp(&b.middle()));
    let mut rows: Vec<(f32, f32, Vec<Line>)> = Vec::new();
    for line in lines {
        match rows.last_mut() {
            Some((middle, height, row)) if (line.middle() - *middle).abs() <= 0.5 * *height => {
                row.push(line);
            }
            _ => rows.push((line.middle(), line.height(), vec![line])),
        }
    }
    for (_, _, mut row) in rows {
        row.sort_by(|a, b| a.left.total_cmp(&b.left));
        let words: Vec<String> = row.into_iter().map(|l| l.text).collect();
        out.push(words.join(" "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, left: f32, top: f32, width: f32) -> (String, Quad) {
        let (right, bottom) = (left + width, top + 10.0);
        let quad = [[left, top], [right, top], [right, bottom], [left, bottom]];
        (text.to_string(), quad)
    }

    #[test]
    fn a_column_is_read_to_its_end_before_the_next() {
        let mut lines = vec![line("title", 0.0, 0.0, 400.0)];
        for row in (0..4).rev() {
            let top = 40.0 + 14.0 * row as f32;
            lines.push(line(&format!("b{row}"), 210.0, top, 180.0));
            lines.push(line(&format!("a{row}"), 0.0, top, 180.0));
        }
        assert_eq!(text(lines), "title\na0\na1\na2\na3\nb0\nb1\nb2\nb3");
    }

    #[test]
    fn the_cells_of_a_table_stay_in_their_row() {
        let mut lines = Vec::new();
        for row in 0..4 {
            let top = 14.0 * row as f32;
            lines.push(line(&format!("v{row}"), 200.0, top, 30.0));
            lines.push(line(&format!("k{row}"), 0.0, top, 40.0));
        }
        assert_eq!(text(lines), "k0 v0\nk1 v1\nk2 v2\nk3 v3");
        assert_eq!(text(Vec::new()), "");
    }
}
