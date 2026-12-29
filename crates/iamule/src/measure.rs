//! Where the time of an answer went (`iamule ask --local --measure FILE`): each
//! node's computing and network, and this machine's own share. Figures only, never
//! the text of the conversation.

use std::fs::OpenOptions;
use std::io::Write;
use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use iamule_net::PeerId;
use serde::Serialize;

use crate::client::Completion;
use crate::remote::HopCall;

/// What one node of the chain took per call: medians, in milliseconds.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Phase {
    pub calls: usize,
    /// `None` if the node does not say how long it computes.
    pub computing_ms: Option<f64>,
    /// The rest of the round trip; `None` when the computing is not known.
    pub network_ms: Option<f64>,
    pub round_trip_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Node {
    pub peer: String,
    pub first_layer: u32,
    pub end_layer: u32,
    pub rtt_ms: Option<f64>,
    /// Calls that waited for a verifier too: counted here, left out of the medians.
    pub audited_calls: usize,
    /// While it read the question.
    pub prompt: Phase,
    /// While it wrote the answer.
    pub answer: Phase,
}

/// One answer, as a line of the file.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Measured {
    pub at: u64,
    pub version: &'static str,
    pub model: String,
    pub prompt_tokens: usize,
    pub tokens: usize,
    /// From sending the question, with the nodes already found, to the first text.
    pub first_text_ms: Option<f64>,
    /// The whole generation, reading the question included.
    pub generation_ms: f64,
    pub tokens_per_sec: f64,
    pub calls: u32,
    pub drafted: usize,
    pub accepted: usize,
    /// Of the generation: waiting for the nodes, and everything done here.
    pub waiting_ms: f64,
    pub here_ms: f64,
    pub rebuilds: usize,
    /// One node ran the model whole in llama.cpp: there are no calls to tell apart.
    pub whole: bool,
    pub nodes: Vec<Node>,
}

impl Measured {
    pub fn of(
        done: &Completion,
        first_text: Option<Duration>,
        rtt: impl Fn(&PeerId) -> Option<Duration>,
    ) -> Self {
        let (stats, timing) = (&done.stats, &done.timing);
        let elapsed = stats.elapsed;
        let log = timing.log.as_deref().unwrap_or_default();
        Self {
            at: crate::unix_now(),
            version: env!("CARGO_PKG_VERSION"),
            model: done.model.to_string(),
            prompt_tokens: done.prompt_tokens,
            tokens: stats.tokens,
            first_text_ms: first_text.map(ms),
            generation_ms: ms(elapsed),
            tokens_per_sec: if elapsed.is_zero() {
                0.0
            } else {
                stats.tokens_per_sec()
            },
            calls: timing.calls,
            drafted: stats.drafted,
            accepted: stats.accepted,
            waiting_ms: ms(timing.round_trips),
            here_ms: ms(elapsed.saturating_sub(timing.round_trips)),
            rebuilds: done.rebuilds,
            whole: done.whole,
            nodes: nodes(log, done.prompt_tokens, rtt),
        }
    }

    /// Adds it to `file` as a line of its own.
    pub fn append(&self, file: &Path) -> Result<()> {
        let mut line = serde_json::to_string(self)?;
        line.push('\n');
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(file)
            .and_then(|mut f| f.write_all(line.as_bytes()))
            .with_context(|| format!("could not write the measurement to {}", file.display()))
    }

    /// What a person reads: a line per node, per call of the answer.
    pub fn table(&self) -> String {
        let cell = |v: Option<f64>| v.map_or("?".into(), |v| format!("{v:.1} ms"));
        let mut out = format!(
            "\nof {:.0} ms: waiting for the nodes {:.0} ms, this machine {:.0} ms ({} calls)\n",
            self.generation_ms, self.waiting_ms, self.here_ms, self.calls
        );
        if self.tokens > 0 {
            let per_token = |v: f64| v / self.tokens as f64;
            out.push_str(&format!(
                "per token: {:.1} ms, {:.1} waiting for the nodes, {:.1} this machine\n",
                per_token(self.generation_ms),
                per_token(self.waiting_ms),
                per_token(self.here_ms),
            ));
        }
        if self.whole {
            out.push_str("one node ran the model whole: nothing to tell apart\n");
        }
        for n in &self.nodes {
            out.push_str(&format!(
                "  layers {:>2}..{:<2} on {} | per call: computing {}, network {} (rtt {})\n",
                n.first_layer,
                n.end_layer,
                n.peer,
                cell(n.answer.computing_ms),
                cell(n.answer.network_ms),
                cell(n.rtt_ms),
            ));
        }
        out
    }
}

/// The calls of each node and layers, in the order the chain first used them.
fn nodes(
    log: &[HopCall],
    prompt_tokens: usize,
    rtt: impl Fn(&PeerId) -> Option<Duration>,
) -> Vec<Node> {
    let mut chain: Vec<(PeerId, Range<u32>)> = Vec::new();
    for call in log {
        let hop = (call.peer, call.layers.clone());
        if !chain.contains(&hop) {
            chain.push(hop);
        }
    }
    (chain.into_iter())
        .map(|(peer, layers)| {
            let own = || log.iter().filter(|c| c.peer == peer && c.layers == layers);
            let phase = |prompt: bool| {
                phase(own().filter(|c| !c.audited && (c.offset < prompt_tokens) == prompt))
            };
            Node {
                peer: peer.to_string(),
                first_layer: layers.start,
                end_layer: layers.end,
                rtt_ms: rtt(&peer).map(ms),
                audited_calls: own().filter(|c| c.audited).count(),
                prompt: phase(true),
                answer: phase(false),
            }
        })
        .collect()
}

fn phase<'a>(calls: impl Iterator<Item = &'a HopCall>) -> Phase {
    let calls: Vec<_> = calls.collect();
    // One call without its computing would pass for all network.
    let computing: Option<Vec<Duration>> = calls.iter().map(|c| c.computing).collect();
    let network = computing.as_ref().map(|computing| {
        (calls.iter().zip(computing))
            .map(|(c, computing)| c.round_trip.saturating_sub(*computing))
            .collect()
    });
    Phase {
        calls: calls.len(),
        computing_ms: computing.and_then(median_ms),
        network_ms: network.and_then(median_ms),
        round_trip_ms: median_ms(calls.iter().map(|c| c.round_trip).collect()),
    }
}

fn median_ms(mut times: Vec<Duration>) -> Option<f64> {
    times.sort_unstable();
    times.get(times.len() / 2).copied().map(ms)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(peer: PeerId, offset: usize, computing: Option<u64>, round_trip: u64) -> HopCall {
        HopCall {
            peer,
            layers: 0..16,
            offset,
            computing: computing.map(Duration::from_millis),
            round_trip: Duration::from_millis(round_trip),
            audited: false,
        }
    }

    #[test]
    fn each_node_gets_its_own_figures_and_the_question_is_apart() {
        let [a, b] = [(); 2].map(|_| PeerId::random());
        let second = |offset, computing, round_trip| HopCall {
            layers: 16..32,
            ..call(b, offset, computing, round_trip)
        };
        let log = [
            call(a, 0, Some(300), 400),
            second(0, Some(100), 150),
            call(a, 10, Some(5), 20),
            second(10, Some(9), 40),
            call(a, 11, Some(7), 21),
            second(11, Some(9), 41),
            call(a, 12, Some(6), 90),
            second(12, Some(9), 42),
        ];
        let got = nodes(&log, 10, |p| (*p == a).then(|| Duration::from_millis(12)));
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].first_layer, got[0].end_layer), (0, 16));
        assert_eq!(got[0].rtt_ms, Some(12.0));
        assert_eq!(got[0].prompt.calls, 1);
        assert_eq!(got[0].prompt.network_ms, Some(100.0));
        // One slow call does not move the median.
        assert_eq!(got[0].answer.calls, 3);
        assert_eq!(got[0].answer.computing_ms, Some(6.0));
        assert_eq!(got[0].answer.network_ms, Some(15.0));
        assert_eq!(got[1].rtt_ms, None);
        assert_eq!(got[1].answer.computing_ms, Some(9.0));
        assert_eq!(got[1].answer.network_ms, Some(32.0));
    }

    #[test]
    fn a_node_that_does_not_say_its_computing_is_not_all_network() {
        let peer = PeerId::random();
        let log = [call(peer, 5, Some(4), 20), call(peer, 6, None, 22)];
        let answer = &nodes(&log, 5, |_| None)[0].answer;
        assert_eq!((answer.computing_ms, answer.network_ms), (None, None));
        assert_eq!(answer.round_trip_ms, Some(22.0));
    }

    #[test]
    fn an_audited_call_is_counted_but_does_not_enter_the_medians() {
        let peer = PeerId::random();
        let audited = HopCall {
            audited: true,
            ..call(peer, 6, Some(4), 500)
        };
        let log = [call(peer, 5, Some(4), 20), audited];
        let node = &nodes(&log, 5, |_| None)[0];
        assert_eq!((node.audited_calls, node.answer.calls), (1, 1));
        assert_eq!(node.answer.round_trip_ms, Some(20.0));
    }

    #[test]
    fn each_answer_is_a_line_added_to_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("speed.jsonl");
        let measured = Measured {
            at: 1,
            version: "0",
            model: "m".into(),
            prompt_tokens: 0,
            tokens: 0,
            first_text_ms: None,
            generation_ms: 0.0,
            tokens_per_sec: 0.0,
            calls: 0,
            drafted: 0,
            accepted: 0,
            waiting_ms: 0.0,
            here_ms: 0.0,
            rebuilds: 0,
            whole: false,
            nodes: nodes(&[], 0, |_| None),
        };
        measured.append(&file).unwrap();
        measured.append(&file).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        let lines: Vec<serde_json::Value> = (text.lines())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["model"], "m");
        assert!(measured.append(dir.path()).is_err());
    }
}
