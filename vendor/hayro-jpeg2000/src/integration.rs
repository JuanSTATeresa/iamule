//! Integration with the `image` crate.
use std::{
    ffi::OsStr,
    io::{BufRead, Seek},
    sync::Once,
};

use crate::{ColorSpace, DecodeSettings, Image};
use ::image::error::{DecodingError, ImageFormatHint};
use ::image::{ColorType, ExtendedColorType, ImageDecoder, ImageError, ImageResult};
use image::hooks::{decoding_hook_registered, register_format_detection_hook};

impl ImageDecoder for Image<'_> {
    fn dimensions(&self) -> (u32, u32) {
        (self.width(), self.height())
    }

    fn color_type(&self) -> ColorType {
        let channel_count = self.color_space.num_channels();
        let has_alpha = self.has_alpha;
        match (channel_count, has_alpha) {
            (1, false) => ColorType::L8,
            (1, true) => ColorType::La8,
            (3, false) => ColorType::Rgb8,
            (3, true) => ColorType::Rgba8,
            // CMYK converted to RGB.
            (4, false) => ColorType::Rgb8,
            (4, true) => ColorType::Rgba8,
            _ => ColorType::Rgb8,
        }
    }

    fn original_color_type(&self) -> ExtendedColorType {
        let channel_count = self.color_space.num_channels();
        let has_alpha = self.has_alpha;
        let depth = self.original_bit_depth();
        match (channel_count, depth, has_alpha) {
            (1, 1, false) => ExtendedColorType::L1,
            (1, 2, false) => ExtendedColorType::L2,
            (1, 4, false) => ExtendedColorType::L4,
            (1, 8, false) => ExtendedColorType::L8,
            (1, 16, false) => ExtendedColorType::L8,
            (1, 1, true) => ExtendedColorType::La1,
            (1, 2, true) => ExtendedColorType::La2,
            (1, 4, true) => ExtendedColorType::La4,
            (1, 8, true) => ExtendedColorType::La8,
            (1, 16, true) => ExtendedColorType::La8,
            (3, 1, false) => ExtendedColorType::Rgb1,
            (3, 2, false) => ExtendedColorType::Rgb2,
            (3, 4, false) => ExtendedColorType::Rgb4,
            (3, 8, false) => ExtendedColorType::Rgb8,
            (3, 16, false) => ExtendedColorType::Rgb8,
            (3, 1, true) => ExtendedColorType::Rgba1,
            (3, 2, true) => ExtendedColorType::Rgba2,
            (3, 4, true) => ExtendedColorType::Rgba4,
            (3, 8, true) => ExtendedColorType::Rgba8,
            (3, 16, true) => ExtendedColorType::Rgba8,
            (4, 8, false) => ExtendedColorType::Cmyk8,
            (4, 16, false) => ExtendedColorType::Cmyk16,
            _ => ExtendedColorType::Unknown(orig_bits_per_pixel(self)),
        }
    }

    fn icc_profile(&mut self) -> ImageResult<Option<Vec<u8>>> {
        // Embedded ICC profiles are intentionally not shipped.
        Ok(None)
    }

    fn read_image(self, buf: &mut [u8]) -> ImageResult<()>
    where
        Self: Sized,
    {
        convert_inner(&self, buf)
    }

    fn read_image_boxed(self: Box<Self>, buf: &mut [u8]) -> ImageResult<()> {
        convert_inner(&self, buf)
    }
}

#[doc(hidden)]
/// A JPEG2000 decoder for `image`'s decoding hooks.
pub struct Jp2Decoder {
    input: Vec<u8>,
    width: u32,
    height: u32,
    color_type: ColorType,
    orig_color_type: ExtendedColorType,
}

impl Jp2Decoder {
    /// Create a new decoder that reads from `r`.
    pub fn new<R: BufRead + Seek>(r: R) -> ImageResult<Self> {
        let mut input = Vec::new();
        let mut r = r;
        r.read_to_end(&mut input)?;
        let image = Image::new(&input, &DecodeSettings::default())?;
        Ok(Self {
            width: image.width(),
            height: image.height(),
            color_type: image.color_type(),
            orig_color_type: image.original_color_type(),
            input,
        })
    }
}

impl ImageDecoder for Jp2Decoder {
    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn color_type(&self) -> ColorType {
        self.color_type
    }

    fn original_color_type(&self) -> ExtendedColorType {
        self.orig_color_type
    }

    fn icc_profile(&mut self) -> ImageResult<Option<Vec<u8>>> {
        Ok(None)
    }

    fn read_image(self, buf: &mut [u8]) -> ImageResult<()>
    where
        Self: Sized,
    {
        let decoder = Image::new(&self.input, &DecodeSettings::default()).unwrap();
        decoder.read_image(buf)
    }

    fn read_image_boxed(self: Box<Self>, buf: &mut [u8]) -> ImageResult<()> {
        let decoder = Image::new(&self.input, &DecodeSettings::default()).unwrap();
        decoder.read_image(buf)
    }
}

fn orig_bits_per_pixel(img: &Image<'_>) -> u8 {
    let mut channel_count = img.color_space().num_channels();
    if img.has_alpha {
        channel_count += 1;
    }
    channel_count * img.original_bit_depth()
}

fn unsupported_color_error(color_type: ExtendedColorType) -> ImageError {
    ImageError::Unsupported(::image::error::UnsupportedError::from_format_and_kind(
        ImageFormatHint::Name("JPEG2000".to_owned()),
        ::image::error::UnsupportedErrorKind::Color(color_type),
    ))
}

fn convert_inner(image: &Image<'_>, buf: &mut [u8]) -> ImageResult<()> {
    let mut decoder_context = crate::DecoderContext::default();
    match (image.color_space().num_channels(), image.has_alpha()) {
        (1, _) | (3, _) => {
            image.decode(&mut decoder_context)?.store_u8_into(buf)?;
            Ok(())
        }
        (4, has_alpha) => {
            let decoded = image.decode(&mut decoder_context)?.data_u8()?;
            let src_channels = 4 + usize::from(has_alpha);
            let dst_channels = 3 + usize::from(has_alpha);
            for (src, dst) in decoded
                .chunks_exact(src_channels)
                .zip(buf.chunks_exact_mut(dst_channels))
            {
                let white = 255 - u32::from(src[3]);
                for (out, &ink) in dst.iter_mut().zip(&src[..3]) {
                    *out = (((255 - u32::from(ink)) * white + 127) / 255) as u8;
                }
                if has_alpha {
                    dst[3] = src[4];
                }
            }
            Ok(())
        }
        _ => Err(unsupported_color_error(image.original_color_type())),
    }
}

impl From<crate::DecodeError> for DecodingError {
    fn from(value: crate::DecodeError) -> Self {
        let format = ImageFormatHint::Name("JPEG2000".to_owned());
        Self::new(format, value)
    }
}

impl From<crate::DecodeError> for ImageError {
    fn from(value: crate::DecodeError) -> Self {
        Self::Decoding(value.into())
    }
}

impl From<crate::Cancelled> for ImageError {
    fn from(value: crate::Cancelled) -> Self {
        crate::DecodeError::from(value).into()
    }
}

/// Register the decoder with `image`, returning `false` if it was already registered.
pub fn register_decoding_hook() -> bool {
    static REGISTERED: Once = Once::new();
    let mut registered = false;
    REGISTERED.call_once(|| {
        if decoding_hook_registered(OsStr::new("jp2")) {
            return;
        }
        for extension in ["jp2", "jpg2", "j2k", "jpf"] {
            let inserted = image::hooks::register_decoding_hook(
                extension.into(),
                Box::new(|r| Ok(Box::new(Jp2Decoder::new(r)?))),
            );
            if extension == "jp2" && !inserted {
                return;
            }
            register_format_detection_hook(extension.into(), crate::JP2_MAGIC, None);
        }
        for extension in ["j2c", "jpc"] {
            image::hooks::register_decoding_hook(
                extension.into(),
                Box::new(|r| Ok(Box::new(Jp2Decoder::new(r)?))),
            );
            register_format_detection_hook(extension.into(), crate::CODESTREAM_MAGIC, None);
        }
        registered = true;
    });
    registered
}
