//! Where each row of a call sits for the rotary embedding. The cache counts
//! rows; a picture takes many of them and only a few positions.

use std::ops::Range;

use anyhow::{Result, ensure};

/// Where the rows of a call sit for the rotary embedding, apart from where
/// they go in the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Positions {
    /// Row `i` at `base + i` on every axis: text.
    Run(u32),
    /// One `[t, h, w]` per row.
    Grid(Vec<[u32; 3]>),
}

impl Positions {
    /// Whether these are the positions of plain text whose cache holds `offset` rows.
    pub fn is_plain(&self, offset: usize) -> bool {
        matches!(self, Self::Run(base) if *base as usize == offset)
    }

    /// Fails unless they are `rows` positions, all below `max`.
    pub fn check(&self, rows: usize, max: usize) -> Result<()> {
        match self {
            Self::Run(base) => {
                let end = u32::try_from(rows)
                    .ok()
                    .and_then(|rows| base.checked_add(rows));
                ensure!(
                    end.is_some_and(|end| end as usize <= max),
                    "{rows} rows from position {base} go past {max}"
                );
            }
            Self::Grid(grid) => {
                ensure!(
                    grid.len() == rows,
                    "{} positions for {rows} rows",
                    grid.len()
                );
                ensure!(
                    grid.iter().flatten().all(|&p| (p as usize) < max),
                    "a position is past {max}"
                );
            }
        }
        Ok(())
    }
}

/// A stretch of rows that come from media.
#[derive(Debug, Clone)]
struct Span {
    start: usize,
    /// The position of row `start`: what a text row there would have had.
    base: u32,
    relative: Vec<[u32; 3]>,
    advance: u32,
}

impl Span {
    fn end(&self) -> usize {
        self.start + self.relative.len()
    }
}

/// The rows of a conversation that come from media; the rest are text.
#[derive(Debug, Clone, Default)]
pub struct PositionMap {
    /// In row order, none overlapping.
    spans: Vec<Span>,
}

impl PositionMap {
    /// Media whose first row is row `start`, with positions relative to its own
    /// base; the text after it goes on `advance` positions past that base.
    pub fn push(&mut self, start: usize, relative: Vec<[u32; 3]>, advance: u32) -> Result<()> {
        ensure!(!relative.is_empty(), "media of no rows");
        let held = self.spans.last().map_or(0, Span::end);
        ensure!(
            start >= held,
            "media at row {start} overlaps the one ending at row {held}"
        );
        ensure!(
            advance > 0 && relative.iter().flatten().all(|&p| p < advance),
            "media positions must be below their advance of {advance}"
        );
        let base = self.text_at(start);
        self.spans.push(Span {
            start,
            base,
            relative,
            advance,
        });
        Ok(())
    }

    /// Whether the whole conversation is text.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// The positions of `rows`, whatever calls they come in.
    pub fn of(&self, rows: Range<usize>) -> Positions {
        let media = |span: &Span| span.start < rows.end && rows.start < span.end();
        if !self.spans.iter().any(media) {
            return Positions::Run(self.text_at(rows.start));
        }
        let grid = rows.map(|row| {
            let inside = self
                .spans
                .iter()
                .find(|s| (s.start..s.end()).contains(&row));
            match inside {
                Some(span) => span.relative[row - span.start].map(|p| span.base + p),
                None => [self.text_at(row); 3],
            }
        });
        Positions::Grid(grid.collect())
    }

    /// The position of a text row `row`: it goes on from the last media before it.
    fn text_at(&self, row: usize) -> u32 {
        let before = self.spans.iter().rev().find(|span| span.end() <= row);
        before.map_or(row as u32, |span| {
            span.base + span.advance + (row - span.end()) as u32
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 640x448 picture measured with mtmd: 20 columns, 14 rows, 20 positions.
    fn picture() -> Vec<[u32; 3]> {
        (0..280).map(|i| [0, i / 20, i % 20]).collect()
    }

    #[test]
    fn text_alone_keeps_the_row_as_its_position() {
        let map = PositionMap::default();
        assert_eq!(map.of(0..512), Positions::Run(0));
        assert_eq!(map.of(512..513), Positions::Run(512));
        assert!(map.of(7..9).is_plain(7));
    }

    #[test]
    fn text_after_a_picture_goes_on_from_its_advance() {
        let mut map = PositionMap::default();
        map.push(10, picture(), 20).unwrap();
        assert_eq!(map.of(0..10), Positions::Run(0));
        let Positions::Grid(grid) = map.of(10..290) else {
            panic!("a picture is a grid")
        };
        assert_eq!((grid[0], grid[279]), ([10, 10, 10], [10, 23, 29]));
        // 290 rows held, but position 30.
        assert_eq!(map.of(290..291), Positions::Run(30));
        assert!(!map.of(290..291).is_plain(290));
        // A second picture starts from there.
        map.push(292, picture(), 20).unwrap();
        let Positions::Grid(grid) = map.of(292..572) else {
            panic!()
        };
        assert_eq!(grid[0], [32, 32, 32]);
        assert_eq!(map.of(572..573), Positions::Run(52));
    }

    #[test]
    fn a_call_cut_anywhere_gives_the_same_positions() {
        let mut map = PositionMap::default();
        map.push(10, picture(), 20).unwrap();
        let at = |rows: Range<usize>| -> Vec<[u32; 3]> {
            match map.of(rows.clone()) {
                Positions::Run(base) => (0..rows.len() as u32).map(|i| [base + i; 3]).collect(),
                Positions::Grid(grid) => grid,
            }
        };
        let whole = at(0..300);
        for cut in [1, 10, 11, 150, 289, 290, 299] {
            assert_eq!([at(0..cut), at(cut..300)].concat(), whole, "cut at {cut}");
        }
    }

    #[test]
    fn bad_media_and_bad_positions_are_refused() {
        let mut map = PositionMap::default();
        assert!(map.push(0, vec![], 1).is_err());
        assert!(map.push(0, vec![[0, 0, 5]], 5).is_err());
        map.push(4, vec![[0; 3]; 3], 1).unwrap();
        assert!(map.push(6, vec![[0; 3]], 1).is_err()); // overlaps
        assert!(Positions::Grid(vec![[0; 3]; 2]).check(3, 100).is_err());
        assert!(Positions::Grid(vec![[0, 100, 0]]).check(1, 100).is_err());
        assert!(Positions::Run(98).check(3, 100).is_err());
        assert!(Positions::Run(u32::MAX).check(2, usize::MAX).is_err()); // overflows
        assert!(Positions::Run(97).check(3, 100).is_ok());
    }
}
