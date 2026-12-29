//! The pictures of a conversation: the ids their rows take in it, where those
//! rows sit, and how they replace the embedding of their ids.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use candle_core::Tensor;

use crate::positions::PositionMap;
use crate::stage::Stage;

/// The bit no vocabulary reaches: an id with it stands for a row of a picture.
const MEDIA: u32 = 1 << 31;

/// A picture as the model reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedImage {
    /// Values per row: the model's hidden size.
    pub width: usize,
    /// Row by row.
    pub rows: Vec<f32>,
    /// `[t, h, w]` of each row, from the picture's own base.
    pub positions: Vec<[u32; 3]>,
    /// Positions the text after it goes on from that base.
    pub advance: u32,
}

impl EncodedImage {
    /// Memory it takes.
    pub fn bytes(&self) -> u64 {
        (size_of_val(self.rows.as_slice()) + size_of_val(self.positions.as_slice())) as u64
    }

    /// Fails unless it is 1..=max_rows finite rows of `width`, each with a
    /// position below `advance`.
    pub fn check(&self, width: usize, max_rows: usize) -> Result<()> {
        ensure!(
            self.width == width && width > 0,
            "a picture of rows of {} values for a model of {width}",
            self.width
        );
        let rows = self.rows.len() / width;
        ensure!(
            self.rows.len().is_multiple_of(width) && (1..=max_rows).contains(&rows),
            "a picture of {} values, not 1 to {max_rows} rows of {width}",
            self.rows.len()
        );
        ensure!(
            self.positions.len() == rows,
            "a picture of {rows} rows with {} positions",
            self.positions.len()
        );
        ensure!(
            self.rows.iter().all(|v| v.is_finite()),
            "a picture with values that are not finite"
        );
        ensure!(
            self.advance > 0 && self.positions.iter().flatten().all(|&p| p < self.advance),
            "a picture with positions past its advance of {}",
            self.advance
        );
        Ok(())
    }
}

/// The ids of `rows` rows of the picture whose SHA-256 is `hash`: row `i` takes
/// the word `i % 8` of the hash.
pub fn media_ids(hash: &[u8; 32], rows: usize) -> impl Iterator<Item = u32> {
    let (words, _) = hash.as_chunks::<4>();
    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(words[i]) | MEDIA);
    (0..rows).map(move |row| words[row % words.len()])
}

/// Whether `id` stands for a row of a picture.
pub fn is_media(id: u32) -> bool {
    id & MEDIA != 0
}

/// `common` positions shared with a conversation, or fewer: never up to the
/// middle of a picture of `prompt`. Two pictures always have text between them.
pub fn align_to_media(prompt: &[u32], mut common: usize) -> usize {
    let media = |at: usize| prompt.get(at).is_some_and(|&id| is_media(id));
    while common > 0 && media(common) && media(common - 1) {
        common -= 1;
    }
    common
}

/// The pictures of a conversation, by the row each begins at.
#[derive(Debug, Clone, Default)]
pub struct MediaRows {
    /// In row order, none overlapping.
    spans: Vec<(usize, Arc<EncodedImage>)>,
    positions: PositionMap,
}

impl MediaRows {
    /// The picture whose first row is row `start` of the conversation; rows go
    /// in order.
    pub fn push(&mut self, start: usize, image: Arc<EncodedImage>) -> Result<()> {
        self.positions
            .push(start, image.positions.clone(), image.advance)?;
        self.spans.push((start, image));
        Ok(())
    }

    /// The same pictures at the rows their ids take in `ids`, the conversation
    /// with its text tokenized another way.
    pub fn moved_to(&self, ids: &[u32]) -> Result<Self> {
        let mut starts =
            (0..ids.len()).filter(|&at| is_media(ids[at]) && (at == 0 || !is_media(ids[at - 1])));
        let mut moved = Self::default();
        for (_, image) in &self.spans {
            moved.push(
                starts.next().context("a picture is missing")?,
                image.clone(),
            )?;
        }
        Ok(moved)
    }

    /// Whether the whole conversation is text.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Where each row of the conversation sits for the rotary embedding.
    pub fn positions(&self) -> &PositionMap {
        &self.positions
    }

    /// The rows of each picture, in order.
    pub fn picture_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.spans.iter().map(|(_, image)| image.positions.len())
    }

    /// The picture of row `row`, and which of its rows it is.
    fn at(&self, row: usize) -> Option<(&EncodedImage, usize)> {
        let before = self.spans.partition_point(|(start, _)| *start <= row);
        let (start, image) = self.spans.get(before.checked_sub(1)?)?;
        let of = row - start;
        (of < image.positions.len()).then_some((image, of))
    }
}

impl Stage {
    /// [`Stage::embed_chunk`], the rows of pictures taken from `media`. Every id
    /// of a picture must have its row there, and every row there its id.
    pub fn embed_media(
        &self,
        seen: &[u32],
        from: usize,
        chunk: &[u32],
        media: &MediaRows,
    ) -> Result<Tensor> {
        if media.is_empty() && !chunk.iter().any(|&id| is_media(id)) {
            return self.embed_chunk(seen, from, chunk);
        }
        let config = self.config();
        ensure!(
            config.mrope.is_some()
                && self.ngram.is_none()
                && config.gemma.is_none()
                && config.hyper.is_none(),
            "this model reads no pictures"
        );
        for (i, &id) in chunk.iter().enumerate() {
            let row = from + i;
            ensure!(
                is_media(id) == media.at(row).is_some(),
                "row {row} of the conversation and its picture do not agree"
            );
        }
        // Their ids are not tokens: embedded as token 0, then replaced.
        let tokens: Vec<u32> = (chunk.iter())
            .map(|&id| if is_media(id) { 0 } else { id })
            .collect();
        let text = self.embed(&tokens)?;
        // Runs of rows of text, or of one picture.
        let mut parts = Vec::new();
        let mut i = 0;
        while i < chunk.len() {
            let Some((image, first)) = media.at(from + i) else {
                let end = (i + 1..chunk.len())
                    .find(|&j| media.at(from + j).is_some())
                    .unwrap_or(chunk.len());
                parts.push(text.narrow(1, i, end - i)?);
                i = end;
                continue;
            };
            let rows = (image.positions.len() - first).min(chunk.len() - i);
            let width = image.width;
            ensure!(
                width == config.hidden_size,
                "a picture of rows of {width} values for a model of {}",
                config.hidden_size
            );
            let values = &image.rows[first * width..(first + rows) * width];
            let picture = Tensor::from_slice(values, (1, rows, width), text.device())?;
            parts.push(picture.to_dtype(text.dtype())?);
            i += rows;
        }
        Ok(Tensor::cat(&parts, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;
    use crate::positions::Positions;
    use crate::stage::StageSpec;
    use crate::testing::{TINY_VOCAB, TinyGguf, tiny_qwen35_mrope_gguf};

    fn stage(tag: &str) -> (TinyGguf, Stage) {
        let tiny = TinyGguf::new(tag, &tiny_qwen35_mrope_gguf());
        let stage = Stage::load(&mut tiny.source(), StageSpec::full(&tiny.cfg), &Device::Cpu);
        (tiny, stage.unwrap())
    }

    /// `rows` rows of `width`, each value telling its row and column.
    fn picture(rows: usize, width: usize) -> EncodedImage {
        EncodedImage {
            width,
            rows: (0..rows * width).map(|i| i as f32 / 1000.0).collect(),
            positions: (0..rows as u32).map(|i| [0, i / 2, i % 2]).collect(),
            advance: rows.div_ceil(2).max(2) as u32,
        }
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Two text ids, the six rows of a picture, two text ids.
    fn prompt() -> Vec<u32> {
        let mut tokens = vec![3, 4];
        tokens.extend(media_ids(&[9; 32], 6));
        tokens.extend([5 % TINY_VOCAB as u32, 6]);
        tokens
    }

    #[test]
    fn two_pictures_of_one_size_never_share_ids() {
        let ids = |b: u8| media_ids(&[b; 32], 12).collect::<Vec<_>>();
        assert!(ids(1).iter().all(|&id| is_media(id)));
        assert_eq!(ids(1), ids(1));
        assert!(ids(1).iter().zip(ids(2)).all(|(a, b)| *a != b));
        assert!(!is_media(248_056));
    }

    #[test]
    fn reuse_never_stops_inside_a_picture() {
        let m = 1u32 << 31;
        let prompt = [5, 6, m | 1, m | 2, m | 3, 7, 8];
        let aligned: Vec<_> = (0..=7)
            .map(|common| align_to_media(&prompt, common))
            .collect();
        assert_eq!(aligned, [0, 1, 2, 2, 2, 5, 6, 7]);
    }

    #[test]
    fn picture_rows_take_the_place_of_their_ids() {
        let (_file, stage) = stage("media-place");
        let width = stage.config().hidden_size;
        let image = Arc::new(picture(6, width));
        let mut media = MediaRows::default();
        media.push(2, image.clone()).unwrap();
        assert!(!media.is_empty());
        assert!(image.bytes() >= (6 * width * 4) as u64);
        assert_eq!(media.picture_rows().collect::<Vec<_>>(), [6]);
        assert!(matches!(media.positions().of(2..8), Positions::Grid(_)));

        let tokens = prompt();
        let whole = stage.embed_media(&tokens, 0, &tokens, &media).unwrap();
        let text = stage.embed(&[3, 4, 5, 6]).unwrap();
        let row = |t: &Tensor, i: usize| bits(&t.narrow(1, i, 1).unwrap());
        for (at, of) in [(0, 0), (1, 1), (8, 2), (9, 3)] {
            assert_eq!(row(&whole, at), row(&text, of), "row {at}");
        }
        let want: Vec<u32> = image.rows.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits(&whole.narrow(1, 2, 6).unwrap()), want);
        // A chunk that starts inside the picture, and one that ends inside it.
        for (from, to) in [(5, 10), (0, 4), (3, 6)] {
            let chunk = stage
                .embed_media(&tokens, from, &tokens[from..to], &media)
                .unwrap();
            assert_eq!(
                bits(&chunk),
                bits(&whole.narrow(1, from, to - from).unwrap()),
                "rows {from}..{to}"
            );
        }
    }

    #[test]
    fn text_alone_embeds_the_same_bits() {
        let (_file, stage) = stage("media-text");
        let tokens = [1, 2, 3, 4];
        let want = stage.embed_chunk(&tokens, 1, &tokens[1..]).unwrap();
        let got = stage
            .embed_media(&tokens, 1, &tokens[1..], &MediaRows::default())
            .unwrap();
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn an_id_without_its_picture_is_an_error() {
        let (_file, stage) = stage("media-orphan");
        let width = stage.config().hidden_size;
        let tokens = prompt();
        // No picture at all, one at the wrong row, and text where one is.
        assert!(
            stage
                .embed_media(&tokens, 0, &tokens, &MediaRows::default())
                .is_err()
        );
        let mut late = MediaRows::default();
        late.push(3, Arc::new(picture(6, width))).unwrap();
        assert!(stage.embed_media(&tokens, 0, &tokens, &late).is_err());
        let mut long = MediaRows::default();
        long.push(2, Arc::new(picture(7, width))).unwrap();
        assert!(stage.embed_media(&tokens, 0, &tokens, &long).is_err());
    }

    #[test]
    fn a_bad_encoding_is_refused() {
        let good = picture(6, 4);
        assert!(good.check(4, 6).is_ok());
        assert!(good.check(4, 5).is_err());
        assert!(good.check(8, 6).is_err());
        let bad = |change: fn(&mut EncodedImage)| {
            let mut image = picture(6, 4);
            change(&mut image);
            assert!(image.check(4, 6).is_err(), "{image:?}");
        };
        bad(|i| i.rows[5] = f32::NAN);
        bad(|i| i.rows[5] = f32::INFINITY);
        bad(|i| {
            i.rows.pop();
        });
        bad(|i| {
            i.positions.pop();
        });
        bad(|i| i.advance = 0);
        bad(|i| i.positions[0] = [0, i.advance, 0]);
        bad(|i| {
            i.rows.clear();
            i.positions.clear();
        });
    }
}
