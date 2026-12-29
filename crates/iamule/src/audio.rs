//! Audio files to the mono 16 kHz samples Whisper reads.

use std::f64::consts::PI;
use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

use anyhow::{Context, Result, anyhow, bail, ensure};
use opus_decoder::OpusDecoder;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::{CODEC_ID_AAC, CODEC_ID_OPUS};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use tracing::warn;

/// The sample rate of the decoded audio.
pub const SAMPLE_RATE: u32 = 16_000;
/// The sample rate Opus is decoded at.
const OPUS_RATE: u32 = 48_000;
/// The largest file that is read.
pub const MAX_BYTES: usize = 100 << 20;
/// The longest audio that is read.
pub const MAX_SECONDS: u64 = 3600;
/// Zero crossings of the resampling filter on each side of its centre.
const CROSSINGS: f64 = 16.0;

/// Decodes a WAV, MP3, M4A or OGG (Vorbis or Opus) file to mono 16 kHz samples.
/// `extension` is only a hint for the container.
#[cfg_attr(not(test), allow(dead_code))]
pub fn read_audio(bytes: Vec<u8>, extension: Option<&str>) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() <= MAX_BYTES,
        "the audio file is larger than {} MiB",
        MAX_BYTES >> 20
    );
    guarded(|| {
        let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
        let sound = decode(stream, extension, &|| true)?.context("the file has no audio track")?;
        ensure!(!sound.cut, "the audio is longer than {MAX_SECONDS} seconds");
        Ok(sound.pcm)
    })
}

/// The sound of a media file; `cut` when it was longer than the limit.
pub struct Sound {
    pub pcm: Vec<f32>,
    pub cut: bool,
}

/// The audio track of `stream` as mono 16 kHz samples, at most `MAX_SECONDS` of it;
/// `None` when the file has no audio track. `keep_going` stops the work by returning false.
pub fn read_soundtrack(
    stream: MediaSourceStream,
    extension: Option<&str>,
    keep_going: &dyn Fn() -> bool,
) -> Result<Option<Sound>> {
    guarded(|| decode(stream, extension, keep_going))
}

/// The decoders read untrusted files: a panic in one is a bad file, not a crash.
fn guarded<T>(read: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(read))
        .map_err(|_| anyhow!("the audio file could not be decoded"))?
}

/// Opens the container of `stream`; `extension` is only a hint.
pub fn probe<'a>(
    stream: MediaSourceStream<'a>,
    extension: Option<&str>,
) -> symphonia::core::errors::Result<Box<dyn FormatReader + 'a>> {
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    symphonia::default::get_probe().probe(&hint, stream, Default::default(), Default::default())
}

/// Audio over `MAX_SECONDS` is left out, and `Sound::cut` says so.
fn decode(
    stream: MediaSourceStream,
    extension: Option<&str>,
    keep_going: &dyn Fn() -> bool,
) -> Result<Option<Sound>> {
    let mut format = probe(stream, extension).context("unknown audio format")?;
    let Some(track) = format.default_track(TrackType::Audio) else {
        return Ok(None);
    };
    let id = track.id;
    let mut params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .context("the audio track has no codec parameters")?
        .clone();

    let mut mixer = Mixer::default();
    if params.codec == CODEC_ID_OPUS {
        let channels = params.channels.as_ref().map_or(0, |c| c.count());
        ensure!(
            (1..=2).contains(&channels),
            "Opus audio must be mono or stereo"
        );
        // Always 48 kHz, resampled here: opus-decoder 0.1.1 only resamples its speech
        // mode (SILK) for that rate, and garbles 8 and 12 kHz voice for any other.
        let mut decoder = OpusDecoder::new(OPUS_RATE, channels)?;
        // The longest Opus packet lasts 120 ms.
        let mut pcm = vec![0.0; 5760 * channels];
        while !mixer.cut
            && let Some(packet) = next_packet(format.as_mut(), id)
        {
            ensure!(keep_going(), "stopped");
            if let Ok(frames) = decoder.decode_float(&packet.data, &mut pcm, false) {
                mixer.push(&pcm[..frames * channels], OPUS_RATE, channels)?;
            }
        }
    } else {
        if params.codec == CODEC_ID_AAC
            && let Some(core) = params.extra_data.as_deref().and_then(aac_core_config)
        {
            params.extra_data = Some(core);
        }
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .context("unsupported audio codec")?;
        let mut pcm = Vec::new();
        while !mixer.cut
            && let Some(packet) = next_packet(format.as_mut(), id)
        {
            ensure!(keep_going(), "stopped");
            let buffer = match decoder.decode(&packet) {
                Ok(buffer) => buffer,
                Err(Error::DecodeError(_) | Error::IoError(_)) => continue,
                Err(Error::ResetRequired) => break,
                Err(err) => return Err(err.into()),
            };
            let (rate, channels) = (buffer.spec().rate(), buffer.num_planes());
            buffer.copy_to_vec_interleaved::<f32>(&mut pcm);
            mixer.push(&pcm, rate, channels)?;
        }
    }
    let cut = mixer.cut;
    let pcm = mixer.finish()?;
    Ok(Some(Sound { pcm, cut }))
}

/// The AudioSpecificConfig of the AAC-LC core of an HE-AAC one (SBR, and PS in v2);
/// `None` when `config` does not name HE-AAC, or its core is not AAC-LC.
///
/// HE-AAC is AAC-LC at half the rate plus data that rebuilds the high band. Symphonia
/// skips that data, but refuses a config that announces it. The core alone holds up to
/// about 11 kHz, more than the 16 kHz audio made here keeps. Configs that announce SBR
/// only after the LC fields, or not at all, are read by Symphonia as they are.
fn aac_core_config(config: &[u8]) -> Option<Box<[u8]>> {
    const LC: u32 = 2;
    const SBR: u32 = 5;
    const PS: u32 = 29;
    /// The rate index after which the rate itself is written.
    const ESCAPE: u32 = 15;
    let mut head = [0; 16];
    let len = config.len().min(head.len());
    head[..len].copy_from_slice(&config[..len]);
    let head = u128::from_be_bytes(head);
    let mut at = 0;
    let mut read = |bits: u32| {
        let value = (head << at >> (128 - bits)) as u32;
        at += bits;
        value
    };
    if !matches!(read(5), SBR | PS) {
        return None;
    }
    let rate_index = read(4);
    let rate = (rate_index == ESCAPE).then(|| read(24));
    let channels = read(4);
    // The rate of the rebuilt sound, which is not made here.
    if read(4) == ESCAPE {
        read(24);
    }
    if read(5) != LC {
        return None;
    }
    let short_frames = read(1);
    if at as usize > len * 8 {
        return None;
    }

    let mut core = 0u64;
    let mut size = 0;
    let mut write = |value: u32, bits: u32| {
        core = core << bits | u64::from(value);
        size += bits;
    };
    write(LC, 5);
    write(rate_index, 4);
    if let Some(rate) = rate {
        write(rate, 24);
    }
    write(channels, 4);
    // Kept, so 960-sample frames are still refused rather than decoded wrong.
    write(short_frames, 1);
    // No core coder, no extension.
    write(0, 2);
    Some(core.to_be_bytes()[8 - size as usize / 8..].into())
}

/// The next packet of a track; `None` at the end, or where the file stops
/// making sense, which is logged: what was read until then is kept.
pub fn next_packet(
    format: &mut dyn FormatReader,
    track: u32,
) -> Option<symphonia::core::packet::Packet> {
    loop {
        match format.next_packet() {
            Ok(Some(packet)) if packet.track_id == track => return Some(packet),
            Ok(Some(_)) => {}
            Ok(None) => return None,
            Err(error) => {
                warn!(%error, "the audio file stops being readable: keeping what came before");
                return None;
            }
        }
    }
}

/// Mixes decoded blocks to mono and resamples them, checking the limits as they arrive.
#[derive(Default)]
struct Mixer {
    /// Set by the first block, for its sample rate.
    resampler: Option<Resampler>,
    frames: u64,
    mono: Vec<f32>,
    out: Vec<f32>,
    /// Something over the limit was dropped.
    cut: bool,
}

impl Mixer {
    fn push(&mut self, mut interleaved: &[f32], rate: u32, channels: usize) -> Result<()> {
        if interleaved.is_empty() {
            return Ok(());
        }
        ensure!(
            (8_000..=192_000).contains(&rate),
            "unsupported sample rate: {rate} Hz"
        );
        ensure!(
            (1..=8).contains(&channels),
            "unsupported channel count: {channels}"
        );
        let resampler = self.resampler.get_or_insert_with(|| Resampler::new(rate));
        if resampler.rate != u64::from(rate) {
            bail!("the sample rate changes in the middle of the file");
        }
        let limit = MAX_SECONDS * u64::from(rate);
        let room = limit - self.frames;
        if room == 0 {
            self.cut = true;
            return Ok(());
        }
        if (interleaved.len() / channels) as u64 > room {
            interleaved = &interleaved[..room as usize * channels];
            self.cut = true;
        }
        self.frames += (interleaved.len() / channels) as u64;
        self.mono.clear();
        // A float file may hold infinities or NaN, which would spoil a whole window.
        let finite = |s: &f32| if s.is_finite() { *s } else { 0.0 };
        self.mono.extend(
            interleaved
                .chunks_exact(channels)
                .map(|frame| frame.iter().map(finite).sum::<f32>() / channels as f32),
        );
        resampler.push(&self.mono, &mut self.out);
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<f32>> {
        if let Some(resampler) = &mut self.resampler {
            resampler.finish(&mut self.out);
        }
        ensure!(!self.out.is_empty(), "the file has no audio samples");
        Ok(self.out)
    }
}

/// Streaming resampler to 16 kHz: a sinc filter under a Hann window, cut at the lower of
/// the two Nyquist frequencies.
struct Resampler {
    rate: u64,
    /// Input samples the filter reaches on each side.
    reach: usize,
    /// Filter taps for every fractional position an output sample can fall on, one after
    /// another; positions are `step / 16000` apart.
    taps: Vec<f32>,
    step: u64,
    /// Input still needed; `buffer[0]` is input sample `start`.
    buffer: Vec<f32>,
    start: u64,
    /// Output samples written.
    written: u64,
}

impl Resampler {
    fn new(rate: u32) -> Self {
        let (mut step, mut rest) = (u64::from(SAMPLE_RATE), u64::from(rate));
        while rest != 0 {
            (step, rest) = (rest, step % rest);
        }
        // Cutoff, in cycles per input sample.
        let cutoff = 0.5 * (f64::from(SAMPLE_RATE) / f64::from(rate)).min(1.0);
        let half = CROSSINGS / (2.0 * cutoff);
        let reach = half.ceil() as usize;
        let taps = (0..u64::from(SAMPLE_RATE) / step)
            .flat_map(|phase| {
                let fraction = (phase * step) as f64 / f64::from(SAMPLE_RATE);
                (0..=2 * reach + 1).map(move |k| {
                    let x = k as f64 - reach as f64 - fraction;
                    if x.abs() >= half {
                        return 0.0;
                    }
                    let angle = 2.0 * PI * cutoff * x;
                    let sinc = if x == 0.0 { 1.0 } else { angle.sin() / angle };
                    let window = 0.5 + 0.5 * (PI * x / half).cos();
                    (2.0 * cutoff * sinc * window) as f32
                })
            })
            .collect();
        Self {
            rate: u64::from(rate),
            reach,
            taps,
            step,
            buffer: Vec::new(),
            start: 0,
            written: 0,
        }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.buffer.extend_from_slice(input);
        let end = self.start + self.buffer.len() as u64;
        while self.position() + self.reach as u64 + 1 < end {
            self.emit(out);
        }
        let keep = self.position().saturating_sub(self.reach as u64);
        let unused = (keep.saturating_sub(self.start) as usize).min(self.buffer.len());
        self.buffer.drain(..unused);
        self.start += unused as u64;
    }

    /// Writes the samples left at the end of the input, which count as followed by silence.
    fn finish(&mut self, out: &mut Vec<f32>) {
        let end = self.start + self.buffer.len() as u64;
        while self.written < end * u64::from(SAMPLE_RATE) / self.rate {
            self.emit(out);
        }
    }

    /// The input sample at or just before the next output sample.
    fn position(&self) -> u64 {
        self.written * self.rate / u64::from(SAMPLE_RATE)
    }

    fn emit(&mut self, out: &mut Vec<f32>) {
        let width = 2 * self.reach + 2;
        let phase = (self.written * self.rate % u64::from(SAMPLE_RATE) / self.step) as usize;
        let taps = &self.taps[phase * width..][..width];
        // Index in `buffer` of the sample under the first tap; negative before the input.
        let first = self.position() as i64 - self.reach as i64 - self.start as i64;
        let skip = (-first).max(0) as usize;
        let from = (first.max(0) as usize).min(self.buffer.len());
        out.push(
            taps.iter()
                .skip(skip)
                .zip(&self.buffer[from..])
                .map(|(tap, sample)| tap * sample)
                .sum(),
        );
        self.written += 1;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::f32::consts::TAU;

    use super::*;

    /// A 16-bit PCM WAV file holding `samples` (interleaved).
    pub(crate) fn wav(rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let data = samples.len() as u32 * 2;
        let block = channels * 2;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
        }
        out
    }

    fn tone(hz: f32, rate: u32, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .map(|i| 0.5 * (TAU * hz * i as f32 / rate as f32).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn a_stereo_tone_keeps_its_length_and_level() {
        let stereo: Vec<f32> = tone(1_000.0, 48_000, 1.0)
            .iter()
            .flat_map(|&s| [s, s])
            .collect();
        let out = read_audio(wav(48_000, 2, &stereo), Some("wav")).unwrap();
        assert_eq!(out.len(), 16_000);
        let want = 0.5 / 2f32.sqrt();
        assert!((rms(&out[100..15_900]) - want).abs() < 0.01);
    }

    #[test]
    fn a_tone_above_the_new_nyquist_is_attenuated() {
        let samples = tone(10_000.0, 48_000, 1.0);
        let out = read_audio(wav(48_000, 1, &samples), None).unwrap();
        assert!(rms(&out[100..15_900]) < 0.02, "{}", rms(&out));
    }

    #[test]
    fn resampling_in_blocks_matches_resampling_at_once() {
        let input = tone(700.0, 44_100, 0.5);
        let mut whole = Vec::new();
        let mut resampler = Resampler::new(44_100);
        resampler.push(&input, &mut whole);
        resampler.finish(&mut whole);
        let mut blocks = Vec::new();
        let mut resampler = Resampler::new(44_100);
        for block in input.chunks(333) {
            resampler.push(block, &mut blocks);
        }
        resampler.finish(&mut blocks);
        assert_eq!(whole.len(), 8_000);
        assert_eq!(whole, blocks);
    }

    #[test]
    fn empty_and_junk_files_are_errors() {
        assert!(read_audio(Vec::new(), None).is_err());
        assert!(read_audio(vec![7; 4096], Some("mp3")).is_err());
        assert!(read_audio(wav(16_000, 1, &[]), Some("wav")).is_err());
    }

    #[test]
    fn files_outside_the_limits_are_errors() {
        let second = [0.0; 1_000];
        assert!(read_audio(wav(4_000, 1, &second), None).is_err());
        assert!(read_audio(wav(384_000, 1, &second), None).is_err());
        assert!(read_audio(wav(16_000, 9, &[0.0; 900]), None).is_err());
        assert!(read_audio(vec![0; MAX_BYTES + 1], None).is_err());
    }

    #[test]
    fn length_is_counted_while_decoding() {
        // Headers that claim some 37 hours, over one second and over just over an hour.
        let lying = |seconds: usize| {
            let mut file = wav(8_000, 1, &vec![0.0; 8_000 * seconds]);
            file[4..8].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
            file[40..44].copy_from_slice(&(u32::MAX - 37).to_le_bytes());
            file
        };
        assert_eq!(read_audio(lying(1), None).unwrap().len(), 16_000);
        let err = read_audio(lying(MAX_SECONDS as usize + 1), None).unwrap_err();
        assert!(err.to_string().contains("longer"), "{err}");
    }

    #[test]
    fn a_soundtrack_longer_than_the_limit_is_cut() {
        let file = wav(8_000, 1, &vec![0.0; 8_000 * (MAX_SECONDS as usize + 1)]);
        let stream = MediaSourceStream::new(Box::new(Cursor::new(file)), Default::default());
        let sound = read_soundtrack(stream, Some("wav"), &|| true)
            .unwrap()
            .unwrap();
        assert!(sound.cut);
        assert_eq!(sound.pcm.len(), 16_000 * MAX_SECONDS as usize);
    }

    #[test]
    fn a_soundtrack_can_be_stopped() {
        let file = wav(16_000, 1, &[0.0; 16_000]);
        let stream = MediaSourceStream::new(Box::new(Cursor::new(file)), Default::default());
        let err = read_soundtrack(stream, Some("wav"), &|| false)
            .err()
            .unwrap();
        assert!(err.to_string().contains("stopped"), "{err}");
    }

    #[test]
    fn a_file_without_audio_has_no_soundtrack() {
        let file = include_bytes!("../tests/data/video/silent.mp4").to_vec();
        let stream = MediaSourceStream::new(Box::new(Cursor::new(file)), Default::default());
        assert!(
            read_soundtrack(stream, Some("mp4"), &|| true)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn he_aac_configs_name_their_core() {
        let core = |config: &[u8]| aac_core_config(config).map(Vec::from);
        // HE-AAC v2 as phones record it: a mono 22 050 Hz core, rebuilt at 44 100 Hz.
        assert_eq!(core(&[0xeb, 0x8a, 0x08, 0x00]), Some(vec![0x13, 0x88]));
        // HE-AAC v1, stereo.
        assert_eq!(core(&[0x2b, 0x92, 0x08, 0x00]), Some(vec![0x13, 0x90]));
        // LC, LC that announces SBR after its fields, and a config cut short.
        assert_eq!(core(&[0x13, 0x88]), None);
        assert_eq!(core(&[0x13, 0x88, 0x56, 0xe5, 0xa5]), None);
        assert_eq!(core(&[0xeb, 0x8a]), None);
    }

    /// `clip.mp4`, whose sound is AAC-LC at 48 kHz mono, saying it is something else.
    pub(crate) fn clip_with_aac_config(config: [u8; 5]) -> Vec<u8> {
        const LC: [u8; 5] = [0x11, 0x88, 0x56, 0xe5, 0x00];
        let mut file = include_bytes!("../tests/data/video/clip.mp4").to_vec();
        let at = file.windows(LC.len()).position(|w| w == LC).unwrap();
        file[at..at + config.len()].copy_from_slice(&config);
        file
    }

    #[test]
    fn he_aac_sound_is_read_from_its_core() {
        let lc = read_audio(clip_with_aac_config([0x11, 0x88, 0x56, 0xe5, 0x00]), None).unwrap();
        // v1 and v2 with the clip's own rate and channels as their core.
        for config in [[0x29, 0x88, 0x08, 0, 0], [0xe9, 0x88, 0x08, 0, 0]] {
            let he = read_audio(clip_with_aac_config(config), Some("mp4")).unwrap();
            assert_eq!(he, lc);
            assert!(rms(&he) > 0.05, "{}", rms(&he));
        }
    }

    /// A real HE-AAC file, with its SBR data: none can be made without an encoder.
    #[test]
    #[ignore = "needs IAMULE_HE_AAC_FILE"]
    fn reads_a_real_he_aac_file() {
        let path = std::env::var("IAMULE_HE_AAC_FILE").expect("IAMULE_HE_AAC_FILE");
        let stream = MediaSourceStream::new(
            Box::new(std::fs::File::open(&path).unwrap()),
            Default::default(),
        );
        let extension = std::path::Path::new(&path).extension();
        let sound = read_soundtrack(stream, extension.and_then(|e| e.to_str()), &|| true)
            .unwrap()
            .unwrap();
        let seconds = sound.pcm.len() as f32 / SAMPLE_RATE as f32;
        println!("{seconds:.3} s, rms {:.4}", rms(&sound.pcm));
        // IAMULE_HE_AAC_SECONDS, if set, is the length a player shows.
        if let Ok(want) = std::env::var("IAMULE_HE_AAC_SECONDS") {
            let want: f32 = want.parse().unwrap();
            assert!((seconds - want).abs() < 0.5, "{seconds}");
        }
        assert!(rms(&sound.pcm) > 0.001, "silence");
    }

    #[test]
    fn samples_that_are_not_numbers_become_silence() {
        // A float WAV: the header of `wav` with format 3 and 32 bits per sample.
        let mut file = wav(16_000, 1, &[]);
        file[20..22].copy_from_slice(&3u16.to_le_bytes());
        file[28..32].copy_from_slice(&64_000u32.to_le_bytes());
        file[32..34].copy_from_slice(&4u16.to_le_bytes());
        file[34..36].copy_from_slice(&32u16.to_le_bytes());
        let samples = [0.25f32, f32::INFINITY, f32::NAN, 0.25];
        file[40..44].copy_from_slice(&16u32.to_le_bytes());
        file.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
        file[4..8].copy_from_slice(&52u32.to_le_bytes());
        let out = read_audio(file, Some("wav")).unwrap();
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|s| s.is_finite()), "{out:?}");
    }

    #[test]
    fn a_truncated_file_does_not_panic() {
        let full = wav(16_000, 1, &tone(440.0, 16_000, 0.5));
        for len in [10, 30, 44, 45, full.len() / 2] {
            let _ = read_audio(full[..len].to_vec(), Some("wav"));
        }
    }

    /// 0.5 s of a 440 Hz tone, Opus SILK narrowband from 8 kHz mono: ffmpeg `-c:a libopus -application voip -b:a 8k`.
    const NARROWBAND_VOICE: &str = "\
        4f67675300020000000000000000000000000000000064b9c46a01134f7075734865616401013801401f0000\
        0000004f6767530000000000000000000000000000010000004995be54012e4f707573546167730600000066\
        666d7065670100000014000000656e636f6465723d4c617663206c69626f7075734f6767530004f85e000000\
        00000000000000020000009870f8271a1814131610141215171314141112131416141412121314171b120884\
        9df4e01c634b564f6d6e44b4d7bc333c8be289c5478008af981d853c55c01e936d1be65d3f4aecac0b7a08a7\
        cf4afafee2c8c895698f3e1dc51cb9f8d008a7cf4afafa6728d5f2a8c73f44036aec20d394e1c008a7cf4afa\
        fee2c93bc15c295afd7f1808a7cf4afafee2c93bfae05a2906fbd18bd0840808a7cf4afafee2bebea4ae5871\
        0cf148755008a7cf4afafee2c8c89569539feff9bee6abfcea2508a7cf4afafa6728d5f32e4f9f9516436c67\
        2c2730466808a7cf4afafee2c93bc42b05fd16b09ca2384808a7cf4afafee2c93bf8fc86e0e0fc486f2252e9\
        08a7cf4904f3ee59f8c5e0d403ce5ca40253bc2c08a7cf4afafee2c8c695b2d9d3e38827e408a7cf4afafee2\
        c936edc9ce23cb01f3ec8008a7cf4afafee2c93bc2cb133f920eb819869c08a7cf4afaf4f46e80453ad38661\
        f45c6672ab0c08a7cf4904f3ee59f8c71aaccfba02540bfd3ad6d3ca08a7cf4904fab5acbf3882291b8ed5fa\
        d5f9ffe008a7cf4afafee2c618c222c813ff04486aa7cccb08a7cf4afafee2c91f7c1d298d96f6350ba008a7\
        cf4afaf4f4722f6df8b5a0bdc51e7f7008a7cf4904f3ee5faae2279271a0dd01140eb808a7cf4afafee2c914\
        4849c60636137e4f52229908a7fa9ceee5fa2db502e5b3ef9d40e62e6a316704695008a9ab2fad6224b2f7f9\
        1e7e5592f50c95b0be459510bf338fd46008066ed3900aed07d144893632077b8feb9d\
    ";
    /// The same from 12 kHz, mediumband: `-b:a 10k -cutoff 6000`.
    const MEDIUMBAND_VOICE: &str = "\
        4f676753000200000000000000000000000000000000b8eb1b4a01134f7075734865616401013801e02e0000\
        0000004f6767530000000000000000000000000000010000004995be54012e4f707573546167730600000066\
        666d7065670100000014000000656e636f6465723d4c617663206c69626f7075734f6767530004f85e000000\
        0000000000000002000000a1df0f3e1a251a1418141e192321171e172021151d1917151d1e201e2120142884\
        55aaa2f0b718e248ef2b89b453fd1845a85f23ffc2aef9699782c8291cb39ea0d20e1028b149d0862044e314\
        9db75e7ae6f4cf3b16a7ceaade84f0a35328a66247939e866d8593f326550eb95ad408cdc028a5fce12121d4\
        a45749602cedfbb562b8303a6fcfb387e028a51082b7588b916018737449adf904a14f7ac028a51082b7588b\
        a9fbf9119b8c40cd46a3cc6bd9bb477c1e3ef2fa01752028a51082b7588b91544fdf0336ff081a4120744504\
        abc722ce28a51082b7588baa84fc259a5eca86173a3a8f31d5549afb8c8d2dbc5893a2f93145a028a51082b7\
        588ba08a984e7eb2461019df7d0722cfa35c82e31f8f1ba969393fa028a5806a1b36b7e72fdb6edcc5afe04d\
        f1353df739893528a658e2b7588ba9fbfa0b69d4ef37fce2b420f761edfd18ee21918430e028a658e2b7588b\
        915ba35d035a3bfecef9e900b1bfdac028a658e2b7588b8fe1c30f8aad7ef68bcbc92a0f855954a30119248c\
        ed37983e28a658e2b7588baacd25a1b0ef43b3c59029c88f955701a0afa7fd4fc6597377e028a658e2b7588b\
        a1027fe8c7245c21553f48b5a97828a658e2b7588baa034f3b30a28cb796677d0af6fb58affbeb1dbeaae928\
        a658e2b7588b915451128c65ce203bc3b49f8f1e6912495828a658e2b7588ba10254914ae1ef916c0db2fe9c\
        32ab8028a658e2b7588ba0ff3cd8b5cd2d9f5fa30026b5d828a658e2b7588b9fe3973fb7027915352682dbc0\
        c5e9b8555add8ddbd028a658e2b7588ba9fbf7fa5678deed4144387feb9384c7197e6eee32356828a7cd66be\
        77d402f8018aa3f4be3c2c8cf9b1facab650b667b861a2ce82686828a7d9d6a596589ee05cbefdd36a166561\
        ac1299ec5a897afaa453327a1828a81a3dc277c8459948a37dcf28fefe130c941b3b6a99af90ad337ac54c30\
        c9e328a975175a5f1af1ccde336fc53ea99ee2f8c2634115a6bdc7bc8b42c7f3f75428066d312046fa71e059\
        31bf1e1c8a54fd992f80\
    ";

    fn unhex(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    /// The frequency of a tone in the middle of `out`, from its rising zero crossings.
    fn frequency(out: &[f32]) -> f32 {
        let middle = &out[out.len() / 4..out.len() * 3 / 4];
        let crossings: Vec<f32> = middle
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0] < 0.0 && pair[1] >= 0.0)
            .map(|(i, pair)| i as f32 - pair[0] / (pair[1] - pair[0]))
            .collect();
        let periods = (crossings.len() - 1) as f32;
        periods * SAMPLE_RATE as f32 / (crossings[crossings.len() - 1] - crossings[0])
    }

    fn assert_tone(name: &str, out: &[f32], seconds: f32, hz: f32) {
        let length = out.len() as f32 / SAMPLE_RATE as f32;
        let (level, pitch) = (rms(&out[out.len() / 4..out.len() * 3 / 4]), frequency(out));
        println!("{name}: {length:.3} s, {pitch:.1} Hz, rms {level:.3}");
        assert!((length - seconds).abs() < 0.1, "{name}: {length} s");
        assert!((pitch - hz).abs() < 5.0, "{name}: {pitch} Hz");
        // Speech codecs at these bit rates do not keep the level exactly.
        assert!((level - 0.5 / 2f32.sqrt()).abs() < 0.08, "{name}: {level}");
    }

    #[test]
    fn narrow_and_mediumband_opus_voice_keeps_its_tone() {
        for (name, file) in [
            ("narrowband", NARROWBAND_VOICE),
            ("mediumband", MEDIUMBAND_VOICE),
        ] {
            let out = read_audio(unhex(file), Some("ogg")).unwrap();
            assert_tone(name, &out, 0.5, 440.0);
        }
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn reads_low_bitrate_opus_voice() {
        let dir = tempfile::tempdir().unwrap();
        // Full band input, and narrowband input as telephones record it.
        for (file, rate) in [("voice48.ogg", "48000"), ("voice8.ogg", "8000")] {
            let path = dir.path().join(file);
            let status = std::process::Command::new("ffmpeg")
                .args(["-loglevel", "error", "-f", "lavfi", "-i"])
                .arg(format!("aevalsrc=0.5*sin(880*PI*t):s={rate}:d=2"))
                .args(["-ac", "1", "-c:a", "libopus"])
                .args(["-application", "voip", "-b:a", "8k"])
                .arg(&path)
                .status()
                .expect("ffmpeg is needed");
            assert!(status.success(), "{file}");
            let out = read_audio(std::fs::read(&path).unwrap(), Some("ogg")).unwrap();
            assert_tone(file, &out, 2.0, 440.0);
        }
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn reads_every_container() {
        let dir = tempfile::tempdir().unwrap();
        for (file, codec) in [
            ("tone.mp3", "libmp3lame"),
            ("tone.m4a", "aac"),
            ("vorbis.ogg", "libvorbis"),
            ("opus.ogg", "libopus"),
        ] {
            let path = dir.path().join(file);
            let status = std::process::Command::new("ffmpeg")
                .args(["-loglevel", "error", "-f", "lavfi", "-i"])
                // Both channels written out: ffmpeg's upmix from mono changes the level.
                .args(["aevalsrc=0.5*sin(2000*PI*t)|0.5*sin(2000*PI*t):s=48000:d=2"])
                .args(["-c:a", codec])
                .arg(&path)
                .status()
                .expect("ffmpeg is needed");
            assert!(status.success(), "{file}");
            let extension = path.extension().unwrap().to_str();
            let out = read_audio(std::fs::read(&path).unwrap(), extension).unwrap();
            let seconds = out.len() as f32 / SAMPLE_RATE as f32;
            println!("{file}: {seconds:.3} s, rms {:.3}", rms(&out));
            // Lossy codecs pad the ends by a few frames.
            assert!((seconds - 2.0).abs() < 0.1, "{file}: {seconds}");
            let want = 0.5 / 2f32.sqrt();
            assert!((rms(&out) - want).abs() < 0.02, "{file}: {}", rms(&out));
        }
    }
}
