use super::ToRgb;
use hayro_syntax::object::Dict;
use hayro_syntax::object::dict::keys::RANGE;

/// Lab to RGB by formula (no embedded ICC profile).
///
/// The `/WhitePoint` of the color space is ignored: D50 is always used, so that
/// neutrals stay neutral without a separate chromatic adaptation step.
#[derive(Debug, Clone)]
pub(crate) struct Lab {
    pub(super) range: [f32; 4],
}

impl Lab {
    pub(super) fn new(dict: &Dict<'_>) -> Option<Self> {
        let range = dict
            .get::<[f32; 4]>(RANGE)
            .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
        Some(Self { range })
    }

    /// The ranges of the Lab encoding used by ICC profiles.
    pub(super) fn for_icc_profile() -> Self {
        Self {
            range: [-128.0, 127.0, -128.0, 127.0],
        }
    }
}

fn lab_finv(t: f32) -> f32 {
    let delta = 6.0 / 29.0;
    if t > delta {
        t * t * t
    } else {
        3.0 * delta * delta * (t - 4.0 / 29.0)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

impl ToRgb for Lab {
    fn convert(&self, input: &[u8], output: &mut [u8]) -> Option<()> {
        for (src, dst) in input.chunks_exact(3).zip(output.chunks_exact_mut(3)) {
            // Components are already normalized to the Lab ranges.
            let l = src[0] as f32 / 255.0 * 100.0;
            let a = src[1] as f32 - 128.0;
            let b = src[2] as f32 - 128.0;
            let fy = (l + 16.0) / 116.0;
            let fx = fy + a / 500.0;
            let fz = fy - b / 200.0;
            let x = 0.9642 * lab_finv(fx);
            let y = lab_finv(fy);
            let z = 0.8251 * lab_finv(fz);
            let rl = 3.1338561 * x - 1.6168667 * y - 0.4906146 * z;
            let gl = -0.9787684 * x + 1.9161415 * y + 0.0334540 * z;
            let bl = 0.0719453 * x - 0.2289914 * y + 1.4052427 * z;
            dst[0] = (linear_to_srgb(rl) * 255.0 + 0.5) as u8;
            dst[1] = (linear_to_srgb(gl) * 255.0 + 0.5) as u8;
            dst[2] = (linear_to_srgb(bl) * 255.0 + 0.5) as u8;
        }
        Some(())
    }
}
