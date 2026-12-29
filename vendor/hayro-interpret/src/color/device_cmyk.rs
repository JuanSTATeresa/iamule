use super::ToRgb;

/// DeviceCMYK to RGB using a simple formula (no embedded ICC profile).
#[derive(Debug, Clone)]
pub(crate) struct DeviceCmyk;

impl ToRgb for DeviceCmyk {
    fn convert(&self, input: &[u8], output: &mut [u8]) -> Option<()> {
        for (src, dst) in input.chunks_exact(4).zip(output.chunks_exact_mut(3)) {
            let r = ((255 - src[0] as u32) * (255 - src[3] as u32) + 127) / 255;
            let g = ((255 - src[1] as u32) * (255 - src[3] as u32) + 127) / 255;
            let b = ((255 - src[2] as u32) * (255 - src[3] as u32) + 127) / 255;
            dst[0] = r as u8;
            dst[1] = g as u8;
            dst[2] = b as u8;
        }
        Some(())
    }
}
