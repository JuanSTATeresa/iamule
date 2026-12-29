//! Text of a scanned page: PP-OCRv6 tiny on the CPU with `rten`. A detector marks where
//! the lines are, each one is cut out upright and read by a recognizer, and the lines are
//! put in reading order.

mod order;

use std::fs;
use std::path::Path;

use anyhow::{Context as _, anyhow, ensure};
use image::RgbImage;
use rten::Model;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView};

use crate::models::PPOCR;

/// The longest side of the page as the detector sees it.
const DET_SIDE: f32 = 960.0;
/// The mean and deviation of the detector's input, in BGR order, from its `inference.yml`,
/// as the three limits below.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const THRESHOLD: f32 = 0.2;
const BOX_SCORE: f32 = 0.4;
/// How much a box grows: the detector marks the core of a line.
const UNCLIP: f32 = 1.4;
/// The smallest side of a box, in pixels of the detector's map.
const MIN_SIDE: f32 = 3.0;
const MAX_BOXES: usize = 3000;
/// The height and the least and most width of a line as the recognizer sees it.
const REC_HEIGHT: usize = 48;
const REC_WIDTH: usize = 320;
const MAX_REC_WIDTH: usize = 4096;
/// A line read with less confidence is dropped.
const MIN_CONFIDENCE: f32 = 0.5;
/// A page with fewer characters than this goes as a picture too.
const FEW_CHARS: usize = 200;
/// As does one with more than this share of its pixels darker than the paper outside the
/// lines of text: a photo or a filled chart.
const DRAWN_SHARE: f32 = 0.10;
/// With no text and less than this, the page is blank.
const BLANK_SHARE: f32 = 0.002;
/// How much darker than the paper a pixel must be to be drawn on it.
const INK: u8 = 48;

type Point = [f32; 2];
/// The corners of a line: top left, top right, bottom right, bottom left.
type Quad = [Point; 4];

/// What is read of a page.
pub struct Page {
    /// The lines in reading order; empty if there is none.
    pub text: String,
    /// The text does not say enough of the page: it has to be seen.
    pub picture: bool,
}

pub struct Ocr {
    detector: Model,
    recognizer: Model,
    /// The characters of the recognizer's outputs: blank, the dictionary and the space.
    classes: Vec<String>,
}

impl Ocr {
    /// Loads the files of [`PPOCR`] from `dir`.
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let [detector, recognizer, dictionary] = PPOCR.map(|file| dir.join(file.name));
        let load = |path: &Path| {
            Model::load_file(path).map_err(|e| anyhow!("cannot load the OCR model: {e}"))
        };
        let yml = fs::read_to_string(dictionary).context("cannot read the OCR dictionary")?;
        let classes = classes(&yml);
        ensure!(classes.len() > 2, "the OCR dictionary is empty");
        Ok(Self {
            detector: load(&detector)?,
            recognizer: load(&recognizer)?,
            classes,
        })
    }

    pub fn read(&self, image: &RgbImage) -> anyhow::Result<Page> {
        let quads = self.detect(image)?;
        let mut lines = Vec::new();
        for quad in &quads {
            let Some(line) = self.recognize(image, quad)? else {
                continue;
            };
            lines.push((line, *quad));
        }
        let text = order::text(lines);
        let picture = needs_picture(image, &quads, &text);
        Ok(Page { text, picture })
    }

    /// Where the lines of text are, in pixels of `image`.
    fn detect(&self, image: &RgbImage) -> anyhow::Result<Vec<Quad>> {
        let (width, height) = (image.width() as f32, image.height() as f32);
        let scale = (DET_SIDE / width.max(height)).min(1.0);
        let side = |n: f32| ((n * scale / 32.0).round() as usize).max(1) * 32;
        let (w, h) = (side(width), side(height));
        let (sx, sy) = (width / w as f32, height / h as f32);
        let mut input = vec![0.0; 3 * w * h];
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = ((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5);
                let pixel = sample(image, fx, fy);
                for (c, (mean, std)) in MEAN.into_iter().zip(STD).enumerate() {
                    input[c * w * h + y * w + x] = (pixel[2 - c] / 255.0 - mean) / std;
                }
            }
        }
        let input = NdTensorView::from_data([1, 3, h, w], input.as_slice());
        let output = (self.detector.run_one(input.into(), None))
            .map_err(|e| anyhow!("the OCR detector failed: {e}"))?;
        let output: NdTensor<f32, 4> = output.try_into()?;
        ensure!(output.shape() == [1, 1, h, w], "unexpected detector output");
        let on_page = |p: Point| {
            [
                (p[0] * sx).clamp(0.0, width - 1.0),
                (p[1] * sy).clamp(0.0, height - 1.0),
            ]
        };
        Ok(boxes(&output.to_vec(), w, h)
            .into_iter()
            .map(|quad| quad.map(on_page))
            .collect())
    }

    /// The text of the line at `quad`, if it can be read.
    fn recognize(&self, image: &RgbImage, quad: &Quad) -> anyhow::Result<Option<String>> {
        let Some((pixels, used)) = crop(image, quad) else {
            return Ok(None);
        };
        let width = used.div_ceil(8).max(REC_WIDTH / 8) * 8;
        // Zero, mid grey, to the right of the line.
        let mut input = vec![0.0; 3 * REC_HEIGHT * width];
        for y in 0..REC_HEIGHT {
            for x in 0..used {
                let pixel = pixels[y * used + x];
                for c in 0..3 {
                    input[(c * REC_HEIGHT + y) * width + x] = pixel[2 - c] / 127.5 - 1.0;
                }
            }
        }
        let input = NdTensorView::from_data([1, 3, REC_HEIGHT, width], input.as_slice());
        let output = (self.recognizer.run_one(input.into(), None))
            .map_err(|e| anyhow!("the OCR recognizer failed: {e}"))?;
        let output: NdTensor<f32, 3> = output.try_into()?;
        ensure!(
            output.shape()[2] == self.classes.len(),
            "the OCR dictionary does not match the model"
        );
        let (text, confidence) = decode(&output.to_vec(), &self.classes);
        let text = text.trim();
        Ok((!text.is_empty() && confidence >= MIN_CONFIDENCE).then(|| text.to_string()))
    }
}

/// The classes of the recognizer, from the `character_dict` list of its `inference.yml`.
fn classes(yml: &str) -> Vec<String> {
    let dictionary = (yml.lines())
        .skip_while(|line| line.trim() != "character_dict:")
        .skip(1)
        .map_while(|line| line.strip_prefix("  - "))
        .map(|item| {
            let quoted = item.strip_prefix('\'').and_then(|s| s.strip_suffix('\''));
            quoted.map_or_else(|| item.to_string(), |s| s.replace("''", "'"))
        });
    // Index 0 is the blank of CTC.
    (std::iter::once(String::new()))
        .chain(dictionary)
        .chain([" ".to_string()])
        .collect()
}

/// Greedy CTC: the best class of each step, repeats joined and blanks dropped. With the
/// text, the mean probability of its characters.
fn decode(probabilities: &[f32], classes: &[String]) -> (String, f32) {
    let mut text = String::new();
    let (mut sum, mut count, mut last) = (0.0, 0u32, 0);
    for step in probabilities.chunks_exact(classes.len()) {
        let (mut best, mut top) = (0, step[0]);
        for (class, &p) in step.iter().enumerate().skip(1) {
            if p > top {
                (best, top) = (class, p);
            }
        }
        if best != 0 && best != last {
            text.push_str(&classes[best]);
            sum += top;
            count += 1;
        }
        last = best;
    }
    (text, sum / count.max(1) as f32)
}

/// The colour at a point of the image, between its four nearest pixels; the border goes on
/// outside it.
fn sample(image: &RgbImage, x: f32, y: f32) -> [f32; 3] {
    let (right, bottom) = (image.width() - 1, image.height() - 1);
    let x = x.clamp(0.0, right as f32);
    let y = y.clamp(0.0, bottom as f32);
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = ((x0 + 1).min(right), (y0 + 1).min(bottom));
    let (dx, dy) = (x - x0 as f32, y - y0 as f32);
    let [a, b, c, d] =
        [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| image.get_pixel(x, y).0);
    std::array::from_fn(|i| {
        let upper = f32::from(a[i]) * (1.0 - dx) + f32::from(b[i]) * dx;
        let lower = f32::from(c[i]) * (1.0 - dx) + f32::from(d[i]) * dx;
        upper * (1.0 - dy) + lower * dy
    })
}

fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The line at `quad` straightened to [`REC_HEIGHT`] pixels of height, and its width. A
/// tall one is text written upwards and is turned.
fn crop(image: &RgbImage, quad: &Quad) -> Option<(Vec<[f32; 3]>, usize)> {
    let [tl, tr, br, bl] = *quad;
    let width = distance(tl, tr).max(distance(bl, br));
    let height = distance(tl, bl).max(distance(tr, br));
    if width < 2.0 || height < 2.0 {
        return None;
    }
    let (origin, right, down, width, height) = if height / width >= 1.5 {
        (tr, br, tl, height, width)
    } else {
        (tl, tr, bl, width, height)
    };
    let scale = REC_HEIGHT as f32 / height;
    let out = ((width * scale).round() as usize).clamp(1, MAX_REC_WIDTH);
    // Shrinking takes several samples a pixel, or thin strokes are lost.
    let samples = if scale < 0.75 {
        (1.0 / scale).ceil() as usize
    } else {
        1
    };
    let offset = |k: usize| (k as f32 + 0.5) / samples as f32 - 0.5;
    let mut pixels = Vec::with_capacity(out * REC_HEIGHT);
    for y in 0..REC_HEIGHT {
        for x in 0..out {
            let mut sum = [0.0; 3];
            for (i, j) in (0..samples).flat_map(|i| (0..samples).map(move |j| (i, j))) {
                let u = (x as f32 + offset(i)) / out as f32;
                let v = (y as f32 + offset(j)) / REC_HEIGHT as f32;
                let at =
                    |n: usize| origin[n] + (right[n] - origin[n]) * u + (down[n] - origin[n]) * v;
                let pixel = sample(image, at(0), at(1));
                (0..3).for_each(|c| sum[c] += pixel[c]);
            }
            pixels.push(sum.map(|s| s / (samples * samples) as f32));
        }
    }
    Some((pixels, out))
}

/// A rectangle at any angle: `axis` is the direction of its first side.
struct Rect {
    center: Point,
    axis: Point,
    size: Point,
}

impl Rect {
    /// A point from the centre, along the two sides.
    fn local(&self, p: Point) -> Point {
        let (x, y) = (p[0] - self.center[0], p[1] - self.center[1]);
        let [c, s] = self.axis;
        [x * c + y * s, y * c - x * s]
    }

    fn corners(&self) -> [Point; 4] {
        let [c, s] = self.axis;
        let [w, h] = self.size.map(|side| side / 2.0);
        [[-w, -h], [w, -h], [w, h], [-w, h]].map(|[u, v]| {
            [
                self.center[0] + u * c - v * s,
                self.center[1] + u * s + v * c,
            ]
        })
    }
}

/// The boxes of the detector's probability map of `w` by `h`, in its pixels.
fn boxes(map: &[f32], w: usize, h: usize) -> Vec<Quad> {
    // Dilated by 2×2, which closes the gaps of one pixel.
    let mut marked: Vec<bool> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(1)..=y)
                .any(|y| (x.saturating_sub(1)..=x).any(|x| map[y * w + x] > THRESHOLD))
        })
        .collect();
    let mut found = Vec::new();
    for start in 0..w * h {
        if !marked[start] {
            continue;
        }
        marked[start] = false;
        let mut stack = vec![start];
        let mut points = Vec::new();
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            points.push([x as f32, y as f32]);
            for y in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for x in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    if std::mem::take(&mut marked[y * w + x]) {
                        stack.push(y * w + x);
                    }
                }
            }
        }
        let mut rect = smallest_rect(&hull(points));
        let [rw, rh] = rect.size;
        if rw.min(rh) < MIN_SIDE || score(map, w, h, &rect) < BOX_SCORE {
            continue;
        }
        let grow = rw * rh * UNCLIP / (2.0 * (rw + rh));
        rect.size = [rw + 2.0 * grow, rh + 2.0 * grow];
        if rect.size[0].min(rect.size[1]) < MIN_SIDE + 2.0 {
            continue;
        }
        found.push(ordered(rect.corners()));
        if found.len() == MAX_BOXES {
            break;
        }
    }
    found
}

/// The convex hull, by Andrew's monotone chain.
fn hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    if points.len() < 3 {
        return points;
    }
    let turns_right = |o: Point, a: Point, b: Point| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]) <= 0.0
    };
    let chain = |points: &mut dyn Iterator<Item = &Point>| {
        let mut chain: Vec<Point> = Vec::new();
        for &p in points {
            while chain.len() >= 2 && turns_right(chain[chain.len() - 2], chain[chain.len() - 1], p)
            {
                chain.pop();
            }
            chain.push(p);
        }
        // The last point starts the other half.
        chain.pop();
        chain
    };
    let mut lower = chain(&mut points.iter());
    lower.extend(chain(&mut points.iter().rev()));
    lower
}

/// The rectangle of least area around a convex hull: one of its sides lies on an edge.
fn smallest_rect(hull: &[Point]) -> Rect {
    let mut best = Rect {
        center: [0.0; 2],
        axis: [1.0, 0.0],
        size: [0.0; 2],
    };
    let mut least = f32::INFINITY;
    for (i, &a) in hull.iter().enumerate() {
        let b = hull[(i + 1) % hull.len()];
        let length = distance(a, b);
        if length == 0.0 {
            continue;
        }
        let [c, s] = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
        let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in hull {
            let along = [p[0] * c + p[1] * s, p[1] * c - p[0] * s];
            low = std::array::from_fn(|n| low[n].min(along[n]));
            high = std::array::from_fn(|n| high[n].max(along[n]));
        }
        let size = [high[0] - low[0], high[1] - low[1]];
        if size[0] * size[1] < least {
            least = size[0] * size[1];
            let [u, v] = [(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0];
            best = Rect {
                center: [u * c - v * s, u * s + v * c],
                axis: [c, s],
                size,
            };
        }
    }
    best
}

/// The mean probability inside `rect`.
fn score(map: &[f32], w: usize, h: usize, rect: &Rect) -> f32 {
    let corners = rect.corners();
    let span = |n: usize, side: usize| {
        let low = corners.iter().map(|p| p[n]).fold(f32::INFINITY, f32::min);
        let high = corners.iter().map(|p| p[n]).fold(0.0, f32::max);
        (low.floor().max(0.0) as usize)..=(high.ceil() as usize).min(side - 1)
    };
    let (mut sum, mut count) = (0.0, 0u32);
    for y in span(1, h) {
        for x in span(0, w) {
            let [u, v] = rect.local([x as f32, y as f32]);
            if u.abs() <= rect.size[0] / 2.0 + 0.5 && v.abs() <= rect.size[1] / 2.0 + 0.5 {
                sum += map[y * w + x];
                count += 1;
            }
        }
    }
    sum / count.max(1) as f32
}

/// Four corners as top left, top right, bottom right, bottom left.
fn ordered(mut points: [Point; 4]) -> Quad {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let [a, b, c, d] = points;
    let (tl, bl) = if a[1] <= b[1] { (a, b) } else { (b, a) };
    let (tr, br) = if c[1] <= d[1] { (c, d) } else { (d, c) };
    [tl, tr, br, bl]
}

/// Whether the page has to be seen besides read: it has little text, or much of it is a
/// picture. A blank one does not.
fn needs_picture(image: &RgbImage, quads: &[Quad], text: &str) -> bool {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let luma = |x: usize, y: usize| {
        let [r, g, b] = image.get_pixel(x as u32, y as u32).0.map(u32::from);
        ((r * 299 + g * 587 + b * 114) / 1000) as u8
    };
    // One pixel of every four each way is enough to measure.
    let every = |side: usize| (0..side).step_by(4);
    let mut counts = [0usize; 256];
    for y in every(height) {
        for x in every(width) {
            counts[usize::from(luma(x, y))] += 1;
        }
    }
    let total: usize = counts.iter().sum();
    // The paper: a tenth of the page is lighter.
    let mut above = 0;
    let paper = (0..=255u8).rev().find(|&l| {
        above += counts[usize::from(l)];
        above * 10 >= total
    });
    let dark = paper.unwrap_or(255).saturating_sub(INK);
    let spans: Vec<[f32; 4]> = (quads.iter())
        .map(|quad| {
            let of = |n: usize| quad.map(|p| p[n]);
            let low = |v: [f32; 4]| v.into_iter().fold(f32::INFINITY, f32::min);
            let high = |v: [f32; 4]| v.into_iter().fold(0.0, f32::max);
            [low(of(0)), low(of(1)), high(of(0)), high(of(1))]
        })
        .collect();
    let mut drawn = 0usize;
    for y in every(height) {
        for x in every(width) {
            let (fx, fy) = (x as f32, y as f32);
            let in_line = || {
                spans
                    .iter()
                    .any(|&[l, t, r, b]| fx >= l && fx <= r && fy >= t && fy <= b)
            };
            if luma(x, y) < dark && !in_line() {
                drawn += 1;
            }
        }
    }
    let share = drawn as f32 / total.max(1) as f32;
    let chars = text.chars().filter(|c| !c.is_whitespace()).count();
    let blank = chars == 0 && share < BLANK_SHARE;
    !blank && (chars < FEW_CHARS || share > DRAWN_SHARE)
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    /// A map of `w` by `h` with the probability 0.9 inside the rectangles.
    fn map(w: usize, h: usize, marks: &[[usize; 4]]) -> Vec<f32> {
        let mut map = vec![0.0; w * h];
        for &[left, top, right, bottom] in marks {
            for y in top..bottom {
                map[y * w + left..y * w + right].fill(0.9);
            }
        }
        map
    }

    #[test]
    fn each_patch_of_the_map_is_a_grown_box() {
        let found = boxes(
            &map(
                100,
                60,
                &[[10, 10, 50, 20], [60, 30, 90, 40], [5, 50, 6, 51]],
            ),
            100,
            60,
        );
        assert_eq!(found.len(), 2, "{found:?}");
        let [tl, tr, br, bl] = found[0];
        // The dilated patch is 40×10 between pixel centres, grown by 1.4×40×10/100 each way.
        assert!(
            (tl[0] - 4.4).abs() < 1.0 && (tl[1] - 4.4).abs() < 1.0,
            "{tl:?}"
        );
        assert!(
            (br[0] - 55.6).abs() < 1.0 && (br[1] - 25.6).abs() < 1.0,
            "{br:?}"
        );
        assert!(tr[0] > bl[0] && bl[1] > tr[1]);
    }

    #[test]
    fn a_tall_line_is_turned() {
        // White on the upper half of a tall box, which goes to the left of the line.
        let image = RgbImage::from_fn(20, 100, |_, y| Rgb([if y < 50 { 255 } else { 0 }; 3]));
        let quad = [[0.0, 0.0], [20.0, 0.0], [20.0, 100.0], [0.0, 100.0]];
        let (pixels, width) = crop(&image, &quad).unwrap();
        assert_eq!((width, pixels.len()), (240, 240 * REC_HEIGHT));
        assert!(pixels[10][0] > 254.0 && pixels[width - 10][0] < 1.0);
    }

    #[test]
    fn repeats_are_joined_and_blanks_dropped() {
        let classes = classes("x:\n  character_dict:\n  - a\n  - ''''\n  - 　\n");
        assert_eq!(classes, ["", "a", "'", "　", " "]);
        let steps = [1, 1, 0, 1, 2, 4, 4];
        let probabilities: Vec<f32> = steps
            .iter()
            .flat_map(|&best| (0..5).map(move |c| if c == best { 0.8 } else { 0.05 }))
            .collect();
        let (text, confidence) = decode(&probabilities, &classes);
        assert_eq!(text, "aa' ");
        assert!((confidence - 0.8).abs() < 1e-6);
    }

    #[test]
    fn a_page_with_little_text_or_a_picture_is_seen_too() {
        let white = RgbImage::from_pixel(200, 200, Rgb([255; 3]));
        let long = "a".repeat(FEW_CHARS);
        assert!(!needs_picture(&white, &[], ""));
        assert!(!needs_picture(&white, &[], &long));
        let photo = RgbImage::from_fn(200, 200, |_, y| Rgb([if y < 80 { 60 } else { 255 }; 3]));
        assert!(needs_picture(&photo, &[], &long));
        assert!(needs_picture(&photo, &[], ""));
        // The same dark share inside a line of text is text.
        let line = [[0.0, 0.0], [199.0, 0.0], [199.0, 80.0], [0.0, 80.0]];
        assert!(!needs_picture(&photo, &[line], &long));
        assert!(needs_picture(&photo, &[line], "Figure 1"));
    }

    #[test]
    #[ignore = "downloads PP-OCRv6 tiny (6 MB)"]
    fn a_drawn_page_is_read() {
        use crate::models;
        use crate::pdf_images::PdfImages;

        let dir = std::env::temp_dir().join("iamule-test-ocr");
        fs::create_dir_all(&dir).unwrap();
        for file in &PPOCR {
            models::download(file, &dir, |_| {}).unwrap();
        }
        let content = "BT /F1 24 Tf 60 700 Td (The quick brown fox) Tj \
                       0 -60 Td (jumps over 1234 dogs) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_string(),
            format!(
                "<< /Length {} >>\nstream\n{content}\nendstream",
                content.len()
            ),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        ];
        let mut data = "%PDF-1.4\n".to_string();
        let mut offsets = Vec::new();
        for (n, body) in objects.iter().enumerate() {
            offsets.push(data.len());
            data.push_str(&format!("{} 0 obj\n{body}\nendobj\n", n + 1));
        }
        let (xref, size) = (data.len(), objects.len() + 1);
        data.push_str(&format!("xref\n0 {size}\n0000000000 65535 f \n"));
        for offset in offsets {
            data.push_str(&format!("{offset:010} 00000 n \n"));
        }
        data.push_str(&format!(
            "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ));
        let doc = PdfImages::from_bytes(data.into_bytes(), &|_| true).unwrap();
        let ocr = Ocr::open(&dir).unwrap();
        let mut read = None;
        doc.render(&[1], &|_| true, &mut |page| {
            let image = RgbImage::from_raw(page.width, page.height, page.rgb).unwrap();
            read = Some(ocr.read(&image)?);
            Ok(())
        })
        .unwrap();
        let page = read.unwrap();
        let text = page.text.to_lowercase();
        let (first, second) = (text.find("quick"), text.find("1234"));
        assert!(first.is_some() && first < second, "{text}");
        assert!(page.picture, "little text");
    }
}
