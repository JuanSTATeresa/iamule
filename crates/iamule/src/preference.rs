//! Which coordinator to ask first. A node's own word on how fast it is counts
//! for nothing: this PC's node goes first when it has the whole model on its
//! GPU, then those this PC has measured answering, the fastest first.

use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;
use std::time::Duration;

use iamule_net::PeerId;
use tokio::time::Instant;

use crate::models::ModelId;
use crate::node::lock;

/// One new conversation in this many tries a node not measured yet.
const EXPLORE_EVERY: u64 = 10;
/// The answer whose time nodes are compared by, in tokens.
const TYPICAL_ANSWER: f64 = 256.0;
/// Conversations whose coordinator is remembered.
const CHATS: usize = 256;

/// Where a node stands before any measurement, the lower the better: whether it
/// holds the model whole, is of a chain, or neither, and then whether it can
/// coordinate and is the host.
pub(crate) type Tier = (u8, u8, u8);

/// What a node's answer showed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Speed {
    pub first_word: Duration,
    pub tokens_per_sec: f64,
}

/// Bytes of text taken for a token, the same for every coordinator.
const BYTES_PER_TOKEN: usize = 4;
/// What has to arrive, and over how long, for an answer to measure its
/// coordinator: less says nothing of its speed.
const LEAST_PIECES: usize = 8;
const LEAST_TOKENS: usize = 32;
const LEAST_TIMED: Duration = Duration::from_millis(250);

/// The text of one answer as it arrives at this PC. What the coordinator says
/// it generated counts for nothing.
#[derive(Default)]
pub(crate) struct Arrival {
    /// When the first piece and the latest one arrived.
    span: Option<(Instant, Instant)>,
    pieces: usize,
    bytes: usize,
    /// Those of the first piece: the time to it is not spent writing them.
    first_bytes: usize,
}

impl Arrival {
    pub(crate) fn text(&mut self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let now = Instant::now();
        match &mut self.span {
            Some((_, last)) => *last = now,
            None => {
                self.span = Some((now, now));
                self.first_bytes = bytes;
            }
        }
        self.pieces += 1;
        self.bytes += bytes;
    }

    /// The speed of an answer asked for at `asked`, if enough of it arrived.
    pub(crate) fn speed(&self, asked: Instant) -> Option<Speed> {
        let (first, last) = self.span?;
        let timed = last - first;
        let enough = self.pieces >= LEAST_PIECES
            && self.bytes / BYTES_PER_TOKEN >= LEAST_TOKENS
            && timed >= LEAST_TIMED;
        enough.then(|| Speed {
            first_word: first - asked,
            tokens_per_sec: (self.bytes - self.first_bytes) as f64
                / BYTES_PER_TOKEN as f64
                / timed.as_secs_f64(),
        })
    }
}

/// What is decided once for a question, so that it holds through its retries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Draw {
    chat: u64,
    explore: bool,
    seed: u64,
}

pub(crate) struct Preference {
    /// [`EXPLORE_EVERY`]; tests that fix the order raise it out of reach.
    pub(crate) explore_every: u64,
    measured: Mutex<HashMap<(ModelId, PeerId), Speed>>,
    /// The coordinator of each conversation, the oldest first.
    chats: Mutex<VecDeque<((ModelId, u64), PeerId)>>,
}

impl Default for Preference {
    fn default() -> Self {
        Self {
            explore_every: EXPLORE_EVERY,
            measured: Default::default(),
            chats: Default::default(),
        }
    }
}

impl Speed {
    /// How long an answer of [`TYPICAL_ANSWER`] tokens takes at this speed.
    fn cost(&self) -> Duration {
        let writing = Duration::try_from_secs_f64(TYPICAL_ANSWER / self.tokens_per_sec);
        self.first_word
            .saturating_add(writing.unwrap_or(Duration::MAX))
    }
}

fn pinned(chats: &VecDeque<((ModelId, u64), PeerId)>, key: (ModelId, u64)) -> Option<PeerId> {
    chats.iter().find(|(k, _)| *k == key).map(|(_, peer)| *peer)
}

impl Preference {
    /// For a question of conversation `chat`, `roll` being a random number.
    pub(crate) fn draw(&self, model: ModelId, chat: u64, roll: u64) -> Draw {
        let new = pinned(&lock(&self.chats), (model, chat)).is_none();
        Draw {
            chat,
            explore: new && roll.is_multiple_of(self.explore_every),
            seed: roll,
        }
    }

    /// `candidates` in the order to ask them; `own` is this PC's node if it has
    /// the model whole on its GPU.
    pub(crate) fn order(
        &self,
        model: ModelId,
        candidates: &[(PeerId, Tier)],
        own: Option<PeerId>,
        draw: Draw,
    ) -> Vec<PeerId> {
        let kept = pinned(&lock(&self.chats), (model, draw.chat));
        let measured = lock(&self.measured);
        let cost = |peer: PeerId| measured.get(&(model, peer)).map(Speed::cost);
        let shuffled = |peer: PeerId| {
            let mut hasher = DefaultHasher::new();
            (draw.seed, peer).hash(&mut hasher);
            hasher.finish()
        };
        // Exploring, one not measured yet goes ahead of the measured ones, if
        // it is as well placed as any: one holding the model whole, or else one
        // of a chain.
        let best = candidates.iter().map(|(_, tier)| tier.0).min();
        let tried = (draw.explore)
            .then(|| {
                (candidates.iter())
                    .filter(|(peer, tier)| Some(tier.0) == best && cost(*peer).is_none())
                    .min_by_key(|(peer, tier)| (*tier, shuffled(*peer)))
                    .map(|(peer, _)| *peer)
            })
            .flatten();
        let mut ranked: Vec<_> = (candidates.iter())
            .map(|&(peer, tier)| {
                let group = match Some(peer) {
                    p if p == own => 0,
                    p if p == kept => 1,
                    p if p == tried => 2,
                    _ => 3,
                };
                // The measured by what they showed; the others by their place,
                // at random among equals.
                let rank = match cost(peer) {
                    Some(cost) => (0, cost, (0, 0, 0), 0),
                    None => (1, Duration::ZERO, tier, shuffled(peer)),
                };
                (group, rank, peer)
            })
            .collect();
        ranked.sort_by_key(|&(group, rank, _)| (group, rank));
        ranked.into_iter().map(|(.., peer)| peer).collect()
    }

    #[cfg(test)]
    pub(crate) fn speed_of(&self, model: ModelId, peer: PeerId) -> Option<Speed> {
        lock(&self.measured).get(&(model, peer)).copied()
    }

    /// `peer` answered a question of `draw`'s conversation, showing `speed`.
    pub(crate) fn answered(&self, model: ModelId, draw: Draw, peer: PeerId, speed: Option<Speed>) {
        if let Some(new) = speed {
            lock(&self.measured)
                .entry((model, peer))
                .and_modify(|old| {
                    old.first_word = (old.first_word + new.first_word) / 2;
                    old.tokens_per_sec = (old.tokens_per_sec + new.tokens_per_sec) / 2.0;
                })
                .or_insert(new);
        }
        let key = (model, draw.chat);
        let mut chats = lock(&self.chats);
        chats.retain(|(k, _)| *k != key);
        chats.push_back((key, peer));
        if chats.len() > CHATS {
            chats.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: ModelId = ModelId::Qwen3_4b;
    const WHOLE: Tier = (0, 0, 0);

    fn speed(tokens_per_sec: f64) -> Speed {
        Speed {
            first_word: Duration::from_millis(300),
            tokens_per_sec,
        }
    }

    fn whole(peers: &[PeerId]) -> Vec<(PeerId, Tier)> {
        peers.iter().map(|&peer| (peer, WHOLE)).collect()
    }

    fn measure(preference: &Preference, peer: PeerId, tokens_per_sec: f64) {
        let draw = preference.draw(MODEL, u64::MAX, 1);
        preference.answered(MODEL, draw, peer, Some(speed(tokens_per_sec)));
    }

    /// Who is asked first in `chats` new conversations.
    fn first(
        preference: &Preference,
        candidates: &[(PeerId, Tier)],
        own: Option<PeerId>,
        chats: u64,
    ) -> Vec<PeerId> {
        (0..chats)
            .map(|i| {
                let draw = preference.draw(MODEL, i, i);
                preference.order(MODEL, candidates, own, draw)[0]
            })
            .collect()
    }

    fn times(of: PeerId, chosen: &[PeerId]) -> usize {
        chosen.iter().filter(|&&p| p == of).count()
    }

    #[test]
    fn an_unmeasured_node_is_only_tried_now_and_then() {
        let [liar, measured] = [(); 2].map(|_| PeerId::random());
        let preference = Preference::default();
        measure(&preference, measured, 30.0);
        let chosen = first(&preference, &whole(&[liar, measured]), None, 1000);
        let tries = times(liar, &chosen);
        assert!((1..=120).contains(&tries), "{tries} of 1000");
    }

    #[test]
    fn this_pc_with_the_model_on_its_gpu_goes_before_a_faster_stranger() {
        let [own, fast] = [(); 2].map(|_| PeerId::random());
        let preference = Preference::default();
        measure(&preference, own, 20.0);
        measure(&preference, fast, 500.0);
        let chosen = first(&preference, &whole(&[fast, own]), Some(own), 1000);
        assert_eq!(times(own, &chosen), 1000);
    }

    #[test]
    fn the_fastest_measured_node_takes_the_new_conversations() {
        let peers = [(); 5].map(|_| PeerId::random());
        let speeds = [20.0, 45.0, 90.0, 60.0, 30.0];
        let preference = Preference::default();
        for (peer, tok_s) in peers.iter().zip(speeds) {
            measure(&preference, *peer, tok_s);
        }
        let chosen = first(&preference, &whole(&peers), None, 1000);
        let mut got: Vec<f64> = (chosen.iter())
            .map(|p| speeds[peers.iter().position(|q| q == p).unwrap()])
            .collect();
        got.sort_by(f64::total_cmp);
        assert!(got[500] >= 0.97 * 90.0, "median {}", got[500]);
    }

    /// With none measured, any of the best placed may be asked; a node worse
    /// placed is not, whatever it says of its speed.
    #[test]
    fn with_none_measured_the_best_placed_share_the_conversations() {
        let [a, b, piece] = [(); 3].map(|_| PeerId::random());
        let preference = Preference::default();
        let candidates = [(a, WHOLE), (b, WHOLE), (piece, (2, 0, 1))];
        let chosen = first(&preference, &candidates, None, 1000);
        assert!(times(a, &chosen) > 300 && times(b, &chosen) > 300);
        assert_eq!(times(piece, &chosen), 0);
    }

    #[test]
    fn a_conversation_keeps_its_coordinator() {
        let [slow, fast] = [(); 2].map(|_| PeerId::random());
        let preference = Preference::default();
        measure(&preference, fast, 90.0);
        let candidates = whole(&[fast, slow]);
        let draw = preference.draw(MODEL, 7, 1);
        preference.answered(MODEL, draw, slow, Some(speed(10.0)));
        for roll in 0..30 {
            let draw = preference.draw(MODEL, 7, roll);
            assert_eq!(preference.order(MODEL, &candidates, None, draw)[0], slow);
        }
        // Gone, the others take it.
        let draw = preference.draw(MODEL, 7, 1);
        assert_eq!(preference.order(MODEL, &whole(&[fast]), None, draw), [fast]);
    }
}
