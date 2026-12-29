//! Speech to text with Whisper small on the CPU: audio in, timed segments out.

mod decoder;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self, Config, audio, model::Whisper};
use tokenizers::Tokenizer;

use self::decoder::{Audio, Decoder, Past};

use crate::audio::SAMPLE_RATE;
use crate::local_gguf::is_exact;
use crate::models::WHISPER_SMALL;

/// Token ids of the multilingual models.
const EOT: u32 = 50257;
const SOT: u32 = 50258;
const FIRST_LANGUAGE: u32 = 50259;
const LAST_LANGUAGE: u32 = 50357;
const TRANSCRIBE: u32 = 50359;
const NO_SPEECH: u32 = 50362;
/// The first timestamp token, 0.00 s; each one after it is 0.02 s later.
const TIME_ZERO: u32 = 50364;
const TIMES_PER_SECOND: f32 = 50.0;
/// The first token of a window is a timestamp no later than 1.00 s.
const LAST_FIRST_TIME: u32 = TIME_ZERO + 50;
/// The most tokens decoded from one window.
const MAX_TOKENS: usize = 224;
/// The seconds of audio the model reads at once.
const WINDOW: f32 = whisper::CHUNK_LENGTH as f32;
/// Samples and frames of the window.
const WINDOW_SAMPLES: usize = whisper::N_SAMPLES;
const WINDOW_FRAMES: usize = whisper::N_FRAMES;
/// Audio in which no stretch of 20 ms reaches this RMS holds no speech.
const VOICE_RMS: f32 = 0.003;
const VOICE_STRETCH: usize = SAMPLE_RATE as usize / 50;

/// A stretch of speech, in seconds from the start of the audio.
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// `skipped`: stretches left without text, in seconds: windows and segments thrown
/// away or with nothing written, and what is left unread at the end of a window.
/// Pauses between the segments of a window are not listed.
pub struct Transcript {
    pub language: String,
    pub segments: Vec<Segment>,
    pub skipped: Vec<(f32, f32)>,
}

/// Whisper small, loaded on the CPU.
pub struct Transcriber {
    /// Only its encoder and configuration are used.
    model: Whisper,
    decoder: Decoder,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
}

/// What the model wrote for one window.
struct Window {
    tokens: Vec<u32>,
    average_logprob: f32,
    /// The probability that the window holds no speech.
    no_speech: f32,
}

#[derive(serde::Deserialize)]
struct Preprocessor {
    mel_filters: Vec<Vec<f32>>,
}

impl Transcriber {
    /// Loads the model from the verified files in `dir`; it never downloads. The
    /// weights (967 MB) are mapped from the file and copied into tensors.
    pub fn open(dir: &Path) -> Result<Self> {
        let [config, tokenizer, preprocessor, weights] = WHISPER_SMALL.map(|file| {
            let path = dir.join(file.name);
            ensure!(
                is_exact(&path, &file),
                "missing or damaged model file: {}",
                path.display()
            );
            Ok(path)
        });
        let config: Config = serde_json::from_slice(&std::fs::read(config?)?)?;
        let preprocessor: Preprocessor = serde_json::from_slice(&std::fs::read(preprocessor?)?)?;
        let mel_filters = preprocessor.mel_filters.concat();
        ensure!(
            mel_filters.len() == config.num_mel_bins * (whisper::N_FFT / 2 + 1),
            "unexpected size of the mel filters"
        );
        let tokenizer = Tokenizer::from_file(tokenizer?)
            .map_err(|err| anyhow::anyhow!("could not read the tokenizer: {err}"))?;
        // Mapped, not read: a copy of the file in memory would double what loading takes.
        // SAFETY: the file was just checked and nothing rewrites a finished model file.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights?], whisper::DTYPE, &Device::Cpu)?
        };
        let (model, decoder) = decoder::load(vb, config)?;
        Ok(Self {
            model,
            decoder,
            tokenizer,
            mel_filters,
        })
    }

    /// Transcribes 16 kHz mono audio. `keep_going` gets the seconds done before each
    /// window and at each step of its decoding, where they advance with each segment
    /// written; returning false stops with an error.
    pub fn run(&mut self, pcm: &[f32], keep_going: &dyn Fn(f32) -> bool) -> Result<Transcript> {
        let (language, mut transcript) =
            in_windows(self, pcm, keep_going, Self::window, Self::text)?;
        transcript.language = language
            .and_then(|token| self.tokenizer.id_to_token(token))
            .map(|token| token.trim_matches(['<', '|', '>']).to_string())
            .unwrap_or_default();
        Ok(transcript)
    }

    /// What the model wrote for a window of audio, and in which language: the one
    /// given, or else the one it hears.
    fn window(
        &mut self,
        chunk: &[f32],
        language: Option<u32>,
        keep_going: &dyn Fn(f32) -> bool,
    ) -> Result<(u32, Window)> {
        let features = self.encode(chunk)?;
        let audio = self.decoder.audio(&features)?;
        let language = match language {
            Some(language) => language,
            None => self.detect_language(&audio)?,
        };
        Ok((language, self.decode(&audio, language, keep_going)?))
    }

    fn text(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|err| anyhow::anyhow!("could not decode the text: {err}"))
    }

    fn encode(&mut self, chunk: &[f32]) -> Result<Tensor> {
        let mut samples = chunk.to_vec();
        samples.resize(WINDOW_SAMPLES, 0.0);
        let config = &self.model.config;
        let mel = audio::pcm_to_mel(config, &samples, &self.mel_filters);
        let frames = mel.len() / config.num_mel_bins;
        let mel = Tensor::from_vec(mel, (1, config.num_mel_bins, frames), &Device::Cpu)?.narrow(
            2,
            0,
            WINDOW_FRAMES,
        )?;
        Ok(self.model.encoder.forward(&mel, true)?)
    }

    fn detect_language(&self, audio: &Audio) -> Result<u32> {
        let hidden = self.decoder.hidden(&[SOT], audio, &mut Past::default())?;
        let logits = self.decoder.logits(&hidden, 0)?;
        (FIRST_LANGUAGE..=LAST_LANGUAGE)
            .max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]))
            .context("no language tokens")
    }

    /// Greedy decoding of one window. `keep_going` gets the seconds of the window
    /// covered by the segments written so far.
    fn decode(
        &self,
        audio: &Audio,
        language: u32,
        keep_going: &dyn Fn(f32) -> bool,
    ) -> Result<Window> {
        let mut tokens = vec![SOT, language, TRANSCRIBE];
        let prompt = tokens.len();
        let mut no_speech = 0.0;
        let mut logprobs = 0.0;
        let mut past = Past::default();
        let mut reached = 0.0;
        for step in 0..MAX_TOKENS {
            if !keep_going(reached) {
                bail!("transcription cancelled");
            }
            // The whole prompt first; then only the token just written.
            let new = if step == 0 {
                &tokens[..]
            } else {
                &tokens[tokens.len() - 1..]
            };
            let hidden = self.decoder.hidden(new, audio, &mut past)?;
            if step == 0 {
                no_speech = no_speech_probability(&self.decoder.logits(&hidden, 0)?);
            }
            let mut logits = self.decoder.logits(&hidden, new.len() - 1)?;
            for &token in &self.model.config.suppress_tokens {
                logits[token as usize] = f32::NEG_INFINITY;
            }
            // Task and language tokens, and <|notimestamps|>, are never text.
            logits[SOT as usize..TIME_ZERO as usize].fill(f32::NEG_INFINITY);
            let (token, logprob) = next_token(logits, &tokens[prompt..]);
            logprobs += logprob;
            // A timestamp after text closes a segment.
            if token >= TIME_ZERO && tokens.last().is_some_and(|&last| last < EOT) {
                reached = (token - TIME_ZERO) as f32 / TIMES_PER_SECOND;
            }
            tokens.push(token);
            // A looping window is thrown away: no point in finishing it.
            if token == EOT || looping(&tokens) {
                break;
            }
        }
        tokens.drain(..prompt);
        Ok(Window {
            average_logprob: logprobs / tokens.len() as f32,
            tokens,
            no_speech,
        })
    }
}

/// The windows of `run`, with the model behind `write` and `text`; also gives the
/// language token, `None` when no window gave reliable text.
fn in_windows<M>(
    model: &mut M,
    pcm: &[f32],
    keep_going: &dyn Fn(f32) -> bool,
    mut write: impl FnMut(&mut M, &[f32], Option<u32>, &dyn Fn(f32) -> bool) -> Result<(u32, Window)>,
    text: impl Fn(&M, &[u32]) -> Result<String>,
) -> Result<(Option<u32>, Transcript)> {
    let rate = SAMPLE_RATE as f32;
    let mut language = None;
    let mut segments = Vec::new();
    let mut skipped = Vec::new();
    let mut offset = 0;
    while offset < pcm.len() {
        let start = offset as f32 / rate;
        if !keep_going(start) {
            bail!("transcription cancelled");
        }
        let chunk = &pcm[offset..pcm.len().min(offset + WINDOW_SAMPLES)];
        let length = chunk.len() as f32 / rate;
        let window = if voiced(chunk) {
            let (spoken, window) = write(model, chunk, language, &|reached| {
                keep_going(start + reached.min(length))
            })?;
            Some((spoken, window))
                .filter(|(_, w)| !unreliable(w.no_speech, w.average_logprob, &w.tokens))
        } else {
            None
        };
        let Some((spoken, window)) = window else {
            skipped.push((start, start + length));
            offset += WINDOW_SAMPLES;
            continue;
        };
        let (spans, advance) = split(&window.tokens, length);
        let (segments_before, skipped_before) = (segments.len(), skipped.len());
        // How far into the window the model's timestamps reach.
        let mut reached = 0.0;
        for span in spans {
            reached = span.end;
            let (from, to) = (start + span.start, start + span.end);
            let sample = |seconds: f32| ((seconds * rate) as usize).min(chunk.len());
            let audio = sample(span.start)..sample(span.end);
            if !chunk.get(audio).is_some_and(voiced) {
                if from < to {
                    skipped.push((from, to));
                }
                continue;
            }
            let text = text(model, &span.tokens)?;
            if text.trim().is_empty() {
                if from < to {
                    skipped.push((from, to));
                }
            } else {
                segments.push(Segment {
                    start: from,
                    end: to,
                    text: text.trim().to_string(),
                });
            }
        }
        let read = advance.min(length);
        if segments.len() == segments_before {
            // No text at all: the whole window, in one piece.
            skipped.truncate(skipped_before);
            skipped.push((start, start + read));
        } else {
            // A window without segments says nothing about the language.
            language = Some(spoken);
            if reached < read {
                skipped.push((start + reached, start + read));
            }
        }
        offset += (advance * rate).round() as usize;
    }
    let transcript = Transcript {
        language: String::new(),
        segments,
        skipped,
    };
    Ok((language, transcript))
}

/// The probability that a window holds no speech, from the logits at its first token.
fn no_speech_probability(logits: &[f32]) -> f32 {
    (logits[NO_SPEECH as usize] - log_sum_exp(logits)).exp()
}

/// Whether any 20 ms of `pcm` are loud enough to be speech.
pub(crate) fn voiced(pcm: &[f32]) -> bool {
    pcm.chunks(VOICE_STRETCH).any(|stretch| {
        let energy: f32 = stretch.iter().map(|s| s * s).sum();
        energy >= VOICE_RMS * VOICE_RMS * stretch.len() as f32
    })
}

/// The next token of a window after `sampled`, and its log-probability. `logits` are
/// the model's, with the tokens it must never write already at minus infinity.
fn next_token(mut logits: Vec<f32>, sampled: &[u32]) -> (u32, f32) {
    let end = logits.len() as u32;
    let mut ban = |from: u32, to: u32| {
        if from < to {
            logits[from as usize..to as usize].fill(f32::NEG_INFINITY);
        }
    };
    let is_time = |token: &u32| *token >= TIME_ZERO;
    match sampled {
        [] => {
            ban(0, TIME_ZERO);
            ban(LAST_FIRST_TIME + 1, end);
        }
        [.., last] => {
            // Timestamps come as `<start> text <end>`, and pairs follow one another.
            let closing =
                is_time(last) && sampled.len() > 1 && !is_time(&sampled[sampled.len() - 2]);
            if closing {
                ban(0, EOT);
            } else if is_time(last) {
                ban(TIME_ZERO, end);
            }
            if let Some(&time) = sampled.iter().rev().find(|t| is_time(t)) {
                // Only the next opening timestamp may repeat the one before it.
                ban(TIME_ZERO, if closing { time } else { time + 1 });
            }
        }
    }
    let best = |from: u32, to: u32| {
        (from..to)
            .map(|token| (token, logits[token as usize]))
            .fold(
                (from, f32::NEG_INFINITY),
                |a, b| if b.1 > a.1 { b } else { a },
            )
    };
    let word = best(0, EOT + 1);
    // Speech timestamps share their probability among many close values: together they
    // can outweigh the best word while none of them alone does.
    let (token, logit) = if log_sum_exp(&logits[TIME_ZERO as usize..]) > word.1 {
        best(TIME_ZERO, end)
    } else {
        word
    };
    (token, logit - log_sum_exp(&logits))
}

/// The logarithm of the sum of the exponentials; minus infinity for no probability.
fn log_sum_exp(logits: &[f32]) -> f32 {
    let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if highest == f32::NEG_INFINITY {
        return highest;
    }
    let sum: f32 = logits.iter().map(|l| (l - highest).exp()).sum();
    highest + sum.ln()
}

/// A segment as the model wrote it, in seconds from the start of its window.
#[derive(Debug, PartialEq)]
struct Span {
    start: f32,
    end: f32,
    tokens: Vec<u32>,
}

/// The segments in the tokens of a window holding `length` seconds of audio, and how
/// far the next window starts after this one.
fn split(tokens: &[u32], length: f32) -> (Vec<Span>, f32) {
    let seconds = |token: u32| (token - TIME_ZERO) as f32 / TIMES_PER_SECOND;
    let mut spans = Vec::new();
    let mut open: Option<Span> = None;
    let mut closed = None;
    for &token in tokens.iter().take_while(|&&token| token != EOT) {
        if token < EOT {
            if let Some(span) = &mut open {
                span.tokens.push(token);
            }
            continue;
        }
        match open.take() {
            Some(mut span) if !span.tokens.is_empty() => {
                closed = Some(seconds(token));
                span.end = seconds(token).min(length);
                spans.push(span);
            }
            _ => {
                open = Some(Span {
                    start: seconds(token).min(length),
                    end: length,
                    tokens: Vec::new(),
                });
            }
        }
    }
    // A lone closing timestamp says that the rest of the window holds no more speech,
    // as in OpenAI's Whisper: reading that short tail again makes it invent text.
    let ends_closed = matches!(
        tokens,
        [.., text, time, EOT] if *text < EOT && *time >= TIME_ZERO
    );
    // Otherwise, with a closed segment the next window reads the unclosed rest again.
    match closed.filter(|_| !ends_closed) {
        Some(end) => (spans, end.max(1.0)),
        None => {
            spans.extend(open.filter(|span| !span.tokens.is_empty()));
            (spans, WINDOW)
        }
    }
}

/// Whether the text of a window looks made up.
fn unreliable(no_speech: f32, average_logprob: f32, tokens: &[u32]) -> bool {
    f64::from(no_speech) > whisper::NO_SPEECH_THRESHOLD
        || f64::from(average_logprob) < whisper::LOGPROB_THRESHOLD
        || looping(tokens)
}

/// Whether some 4 words in a row come more than 4 times.
fn looping(tokens: &[u32]) -> bool {
    let words: Vec<u32> = tokens.iter().copied().filter(|&t| t < EOT).collect();
    let mut seen = HashMap::new();
    words.windows(4).any(|four| {
        let times = seen.entry(four).or_insert(0);
        *times += 1;
        *times > 4
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::audio::read_audio;
    use crate::models::{ModelFile, download, test_models_dir};

    /// The token of a timestamp.
    fn at(seconds: f32) -> u32 {
        TIME_ZERO + (seconds * TIMES_PER_SECOND).round() as u32
    }

    /// Logits that favour `best`, over everything else at minus infinity but `others`.
    fn logits(best: &[(u32, f32)]) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; 51865];
        for &(token, logit) in best {
            out[token as usize] = logit;
        }
        out
    }

    #[test]
    fn only_loud_enough_audio_is_voiced() {
        assert!(!voiced(&[0.0; 16_000]));
        assert!(!voiced(&[0.002; 16_000]));
        let mut pcm = vec![0.0; 16_000];
        pcm[8_000..8_320].fill(0.01);
        assert!(voiced(&pcm));
        assert!(!voiced(&[]));
    }

    #[test]
    fn a_window_opens_with_an_early_timestamp() {
        let l = logits(&[(7, 9.0), (at(0.5), 1.0), (at(2.0), 8.0)]);
        assert_eq!(next_token(l.clone(), &[]).0, at(0.5));
    }

    #[test]
    fn timestamps_come_in_pairs_and_never_go_back() {
        let l = logits(&[(7, 9.0), (at(1.0), 8.0), (at(3.0), 1.0), (EOT, 0.0)]);
        // After the opening one, text.
        assert_eq!(next_token(l.clone(), &[at(2.0)]).0, 7);
        // After the closing one, the next opening one (or the end), not earlier.
        assert_eq!(next_token(l.clone(), &[at(2.0), 7, at(3.0)]).0, at(3.0));
        // Between pairs, text again.
        assert_eq!(next_token(l.clone(), &[at(0.0), 7, at(1.0), at(1.0)]).0, 7);
    }

    #[test]
    fn a_closing_timestamp_is_later_than_the_opening_one() {
        let l = logits(&[(at(2.0), 9.0), (at(2.02), 8.0)]);
        assert_eq!(next_token(l.clone(), &[at(2.0), 7]).0, at(2.02));
    }

    #[test]
    fn many_likely_timestamps_outweigh_one_likely_word() {
        let word = (7, 2.0);
        let l = logits(&[word, (at(1.0), 1.5), (at(1.02), 1.5), (at(1.04), 1.4)]);
        assert_eq!(next_token(l.clone(), &[at(0.0), 8]).0, at(1.0));
        let l = logits(&[word, (at(1.0), 0.0)]);
        let (token, logprob) = next_token(l.clone(), &[at(0.0), 8]);
        assert_eq!(token, 7);
        assert!((logprob - -0.1269).abs() < 1e-3, "{logprob}");
    }

    fn span(start: f32, end: f32, tokens: &[u32]) -> Span {
        Span {
            start,
            end,
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn the_next_window_starts_at_the_last_closed_segment() {
        let tokens = [at(0.0), 1, at(2.0), at(2.0), 2, at(12.0), at(12.0), 3, EOT];
        let (spans, advance) = split(&tokens, 30.0);
        assert_eq!(spans, [span(0.0, 2.0, &[1]), span(2.0, 12.0, &[2])]);
        assert_eq!(advance, 12.0);
    }

    #[test]
    fn a_window_advances_at_least_a_second_and_keeps_unclosed_text() {
        assert_eq!(split(&[at(0.0), 1, at(0.4)], 30.0).1, 1.0);
        let (spans, advance) = split(&[at(0.5), 1, 2], 20.0);
        assert_eq!(spans, [span(0.5, 20.0, &[1, 2])]);
        assert_eq!(advance, 30.0);
        assert_eq!(split(&[at(0.0), EOT], 30.0), (Vec::new(), 30.0));
    }

    #[test]
    fn times_past_the_audio_are_clamped() {
        let (spans, _) = split(&[at(1.0), 1, at(9.0)], 5.0);
        assert_eq!(spans, [span(1.0, 5.0, &[1])]);
    }

    #[test]
    fn invented_text_is_recognised() {
        let text = [1, 2, 3, 4, 5];
        assert!(!unreliable(0.1, -0.3, &text));
        assert!(unreliable(0.7, -0.3, &text));
        assert!(unreliable(0.1, -1.1, &text));
        let looped: Vec<u32> = [1, 2, 3, 4].repeat(5);
        assert!(unreliable(0.1, -0.3, &looped));
        assert!(!unreliable(0.1, -0.3, &[1, 2, 3, 4].repeat(4)));
    }

    /// Loud enough to be speech.
    fn speech(seconds: usize) -> Vec<f32> {
        vec![0.1; seconds * SAMPLE_RATE as usize]
    }

    /// A reliable window holding `tokens`.
    fn wrote(tokens: &[u32]) -> Window {
        Window {
            tokens: tokens.to_vec(),
            average_logprob: -0.1,
            no_speech: 0.0,
        }
    }

    /// Runs `pcm` through a model that writes `windows`, one after another, in
    /// language 7. Its text is the token ids; token 0 gives none. Also returns the
    /// language it was given for each window.
    fn scripted(pcm: &[f32], windows: &[&[u32]]) -> (Vec<Option<u32>>, Option<u32>, Transcript) {
        let mut asked = Vec::new();
        let (language, transcript) = in_windows(
            &mut asked,
            pcm,
            &|_| true,
            |asked, _, language, _| {
                asked.push(language);
                Ok((7, wrote(windows[asked.len() - 1])))
            },
            |_, tokens| {
                Ok(tokens
                    .iter()
                    .filter(|&&t| t != 0)
                    .map(u32::to_string)
                    .collect())
            },
        )
        .unwrap();
        (asked, language, transcript)
    }

    fn times(transcript: &Transcript) -> Vec<(f32, f32)> {
        transcript
            .segments
            .iter()
            .map(|s| (s.start, s.end))
            .collect()
    }

    #[test]
    fn audio_longer_than_a_window_is_read_in_several() {
        let windows: [&[u32]; 3] = [
            // The unclosed rest is read again, from 20 s.
            &[at(0.0), 1, at(20.0), at(20.0), 2, EOT],
            &[at(1.0), 3, at(4.0), EOT],
            &[at(2.0), 4, at(5.0), EOT],
        ];
        let (_, language, transcript) = scripted(&speech(70), &windows);
        assert_eq!(language, Some(7));
        assert_eq!(
            times(&transcript),
            [(0.0, 20.0), (21.0, 24.0), (52.0, 55.0)]
        );
    }

    #[test]
    fn a_window_without_segments_does_not_set_the_language() {
        let windows: [&[u32]; 3] = [
            &[at(0.0), EOT],
            &[at(0.0), 0, at(2.0), at(2.0), EOT],
            &[at(0.0), 1, at(2.0), EOT],
        ];
        // The second one advances 2 s only.
        let (asked, language, _) = scripted(&speech(60), &windows);
        assert_eq!(asked, [None, None, None]);
        assert_eq!(language, Some(7));
    }

    #[test]
    fn a_single_closing_timestamp_ends_the_window() {
        let tokens = [at(0.0), 1, at(2.0), at(2.0), 2, at(5.0), EOT];
        assert_eq!(split(&tokens, 30.0).1, 30.0);
        assert_eq!(split(&[at(0.0), 1, at(2.0), EOT], 30.0).1, 30.0);
        // A pair, or a segment left open, is read on from the last closed one.
        assert_eq!(split(&[at(0.0), 1, at(2.0), at(2.0), EOT], 30.0).1, 2.0);
        assert_eq!(split(&[at(0.0), 1, at(2.0), at(2.0), 2, EOT], 30.0).1, 2.0);
    }

    #[test]
    fn stretches_without_text_are_listed() {
        // Nothing written; then only marks around no text; then a tail left unread.
        let windows: [&[u32]; 3] = [
            &[at(0.0), EOT],
            &[at(1.0), 0, at(3.0), EOT],
            &[at(0.0), 1, at(2.0), at(2.0), 0, at(4.0), EOT],
        ];
        let (_, _, transcript) = scripted(&speech(90), &windows);
        assert_eq!(times(&transcript), [(60.0, 62.0)]);
        assert_eq!(
            transcript.skipped,
            [(0.0, 30.0), (30.0, 60.0), (62.0, 64.0), (64.0, 90.0)]
        );
    }

    #[test]
    fn a_cancelled_transcription_stops_between_windows() {
        let seen = std::cell::RefCell::new(Vec::new());
        let result = in_windows(
            &mut (),
            &speech(90),
            &|done| {
                seen.borrow_mut().push(done);
                done < 30.0
            },
            |_, _, _, _| Ok((7, wrote(&[at(0.0), 1, at(2.0), EOT]))),
            |_, _| Ok("text".to_string()),
        );
        assert!(result.err().unwrap().to_string().contains("cancelled"));
        assert_eq!(*seen.borrow(), [0.0, 30.0]);
    }

    /// A model small enough to decode with in a test; all its weights are zero.
    fn zero_model() -> Transcriber {
        let config = Config {
            num_mel_bins: 80,
            max_source_positions: 1500,
            d_model: 4,
            encoder_attention_heads: 1,
            encoder_layers: 1,
            vocab_size: 51865,
            max_target_positions: 448,
            decoder_attention_heads: 1,
            decoder_layers: 1,
            suppress_tokens: Vec::new(),
        };
        let vb = VarBuilder::zeros(whisper::DTYPE, &Device::Cpu);
        let (model, decoder) = decoder::load(vb, config).unwrap();
        Transcriber {
            model,
            decoder,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            mel_filters: vec![0.0; 80 * (whisper::N_FFT / 2 + 1)],
        }
    }

    #[test]
    fn a_cancelled_transcription_stops_while_decoding() {
        let features = Tensor::zeros((1, 1500, 4), whisper::DTYPE, &Device::Cpu).unwrap();
        let asked = std::cell::Cell::new(0);
        let model = zero_model();
        let audio = model.decoder.audio(&features).unwrap();
        let result = model.decode(&audio, FIRST_LANGUAGE, &|_| {
            asked.set(asked.get() + 1);
            asked.get() < 3
        });
        assert!(result.err().unwrap().to_string().contains("cancelled"));
        assert_eq!(asked.get(), 3);
    }

    #[test]
    fn missing_or_damaged_files_do_not_open() {
        let dir = tempfile::tempdir().unwrap();
        let error = || Transcriber::open(dir.path()).err().unwrap().to_string();
        assert!(error().contains("missing or damaged"), "{}", error());
        for file in &WHISPER_SMALL {
            std::fs::write(dir.path().join(file.name), b"{}").unwrap();
        }
        assert!(error().contains("missing or damaged"), "{}", error());
        // The right size is not enough.
        let config = &WHISPER_SMALL[0];
        std::fs::write(dir.path().join(config.name), vec![0; config.size as usize]).unwrap();
        assert!(error().contains(config.name), "{}", error());
    }

    /// Downloads `file` into the test models directory unless it is already there.
    pub(crate) fn fetch(file: &ModelFile) -> std::path::PathBuf {
        let dir = test_models_dir();
        let path = dir.join(file.name);
        if !is_exact(&path, file) {
            download(file, &dir, |_| {}).unwrap();
        }
        path
    }

    /// Downloads what is missing into the test models directory and loads the model.
    pub(crate) fn whisper_small() -> Transcriber {
        for file in &WHISPER_SMALL {
            fetch(file);
        }
        Transcriber::open(&test_models_dir()).unwrap()
    }

    /// "Vivir, conjugación en presente de indicativo", CC BY 3.0, Wikimedia Commons.
    pub(crate) const VIVIR: ModelFile = ModelFile {
        name: "whisper-test-vivir.ogg",
        url: "https://upload.wikimedia.org/wikipedia/commons/9/92/Vivir_Conjugaci%C3%B3n_en_presente_de_indicativo.ogg",
        size: 105_058,
        sha256: "5803eafdd58066b83fd0ce901890599635dc0b1d811adcea4c5eccd87eedb161",
    };

    #[test]
    #[ignore = "needs Whisper small (~1 GB) and a Wikimedia recording"]
    fn transcribes_spanish() {
        let mut transcriber = whisper_small();
        let bytes = std::fs::read(fetch(&VIVIR)).unwrap();
        let pcm = read_audio(bytes, Some("ogg")).unwrap();
        let started = std::time::Instant::now();
        let transcript = transcriber.run(&pcm, &|_| true).unwrap();
        println!(
            "{:.1} s of audio in {:.1} s, language {}",
            pcm.len() as f32 / SAMPLE_RATE as f32,
            started.elapsed().as_secs_f32(),
            transcript.language
        );
        for s in &transcript.segments {
            println!("[{:.2} - {:.2}] {}", s.start, s.end, s.text);
        }
        println!("skipped: {:?}", transcript.skipped);
        assert_eq!(transcript.language, "es");
        let text: String = transcript
            .segments
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert!(text.to_lowercase().contains("vivimos"), "{text}");
    }

    #[test]
    #[ignore = "needs Whisper small (~1 GB) and a Wikimedia recording"]
    fn times_the_encoder_and_the_decoder() {
        let mut transcriber = whisper_small();
        let bytes = std::fs::read(fetch(&VIVIR)).unwrap();
        let pcm = read_audio(bytes, Some("ogg")).unwrap();
        let chunk = &pcm[..pcm.len().min(WINDOW_SAMPLES)];
        let started = std::time::Instant::now();
        let features = transcriber.encode(chunk).unwrap();
        println!("encoder: {:.2} s", started.elapsed().as_secs_f32());
        let started = std::time::Instant::now();
        let audio = transcriber.decoder.audio(&features).unwrap();
        let language = transcriber.detect_language(&audio).unwrap();
        let window = transcriber.decode(&audio, language, &|_| true).unwrap();
        println!(
            "decoder: {:.2} s, {} tokens",
            started.elapsed().as_secs_f32(),
            window.tokens.len()
        );
    }

    #[test]
    #[ignore = "needs Whisper small (~1 GB)"]
    fn silence_and_noise_give_no_text() {
        let mut transcriber = whisper_small();
        let samples = 35 * SAMPLE_RATE as usize;
        // Uniform noise from a fixed xorshift sequence.
        let mut state = 0x2545_f491u32;
        let noise: Vec<f32> = (0..samples)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * 0.02
            })
            .collect();
        for (name, pcm) in [("silence", vec![0.0; samples]), ("noise", noise)] {
            let transcript = transcriber.run(&pcm, &|_| true).unwrap();
            let text: Vec<&str> = transcript
                .segments
                .iter()
                .map(|s| s.text.as_str())
                .collect();
            println!("{name}: {text:?}, skipped {:?}", transcript.skipped);
            assert!(text.is_empty(), "{name}: {text:?}");
            assert!(!transcript.skipped.is_empty(), "{name}");
        }
    }
}
