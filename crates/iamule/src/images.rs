//! A picture that came from outside: untrusted bytes, so every limit is
//! checked before the memory it bounds is taken.

use std::io::Cursor;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageReader, Limits, RgbaImage};

/// The limits the protocol between nodes keeps too: images in one request
/// (those of its history included), the bytes of one and of all of them.
pub use iamule_net::{MAX_IMAGE_BYTES, MAX_IMAGES, MAX_IMAGES_BYTES};
/// The bytes of one image as a client may send it: its metadata, which is taken
/// out before the limits that count, can double a photo.
const MAX_SENT_BYTES: usize = 2 * MAX_IMAGE_BYTES;
/// Pixels of one image: 96 MB as RGB.
pub const MAX_PIXELS: u64 = 32_000_000;
/// The largest side the vision module takes.
pub const MAX_SIDE: u32 = 8192;
/// What decoding one image may allocate.
const MAX_DECODE_BYTES: u64 = 256 << 20;
/// What reading the header of one image may allocate: its colour profile is
/// inflated there.
const PROBE_ALLOC: u64 = 16 << 20;
/// Rows of one image: two chunks.
pub const MAX_IMAGE_ROWS: usize = 1024;

/// 8-bit RGB, row by row.
pub struct Pixels {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// The bytes of a `data:image/(png|jpeg|webp);base64,` URL. Anything else is
/// refused: a link is never followed.
pub fn from_data_url(url: &str) -> Result<Vec<u8>, String> {
    const LINKS: &str =
        "an image must be sent as a `data:image/...;base64,` URL: links are not fetched";
    let (kind, data) = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .ok_or_else(|| LINKS.to_string())?;
    if ![
        "image/png;base64",
        "image/jpeg;base64",
        "image/jpg;base64",
        "image/webp;base64",
    ]
    .contains(&kind)
    {
        return Err("an image must be a PNG, JPEG or WebP in base64".into());
    }
    let too_large = || format!("an image is larger than {MAX_IMAGE_BYTES} bytes");
    // Before anything of that size is allocated.
    if data.len() > MAX_SENT_BYTES.div_ceil(3) * 4 {
        return Err(too_large());
    }
    let bytes = STANDARD
        .decode(data)
        .map_err(|e| format!("an image is not valid base64: {e}"))?;
    if bytes.len() > MAX_SENT_BYTES {
        return Err(too_large());
    }
    Ok(bytes)
}

/// Reads what comes before the pixels, within `PROBE_ALLOC`: the format is one
/// of the three and the size within limits.
pub fn probe(bytes: &[u8]) -> Result<(u32, u32), String> {
    let (width, height) = reader(bytes, PROBE_ALLOC)?
        .into_dimensions()
        .map_err(unreadable)?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || width > MAX_SIDE || height > MAX_SIDE || pixels > MAX_PIXELS {
        return Err(format!(
            "a picture of {width}x{height} pixels: at most {MAX_SIDE} a side and {MAX_PIXELS} in all"
        ));
    }
    Ok((width, height))
}

/// How the picture of `bytes` is to be turned, as `decode` turns it.
pub(crate) fn orientation(bytes: &[u8]) -> Result<Orientation, String> {
    let mut decoder = reader(bytes, PROBE_ALLOC)?
        .into_decoder()
        .map_err(unreadable)?;
    // A broken orientation leaves the picture as it is stored.
    Ok(decoder.orientation().unwrap_or(Orientation::NoTransforms))
}

/// `probe`, then the whole picture, upright and over white.
pub fn decode(bytes: &[u8]) -> Result<Pixels, String> {
    probe(bytes)?;
    let mut reader = reader(bytes, MAX_DECODE_BYTES)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(unreadable)?;
    if decoder.total_bytes() > MAX_DECODE_BYTES {
        return Err("a picture of too many pixels to decode".into());
    }
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let image = DynamicImage::from_decoder(decoder).map_err(unreadable)?;
    // To 8 bits first: turning it copies it.
    let mut image = if image.color().has_alpha() {
        DynamicImage::ImageRgba8(image.into_rgba8())
    } else {
        DynamicImage::ImageRgb8(image.into_rgb8())
    };
    image.apply_orientation(orientation);
    let (width, height) = (image.width(), image.height());
    let rgb = match image {
        DynamicImage::ImageRgba8(image) => over_white(&image),
        image => image.into_rgb8().into_raw(),
    };
    Ok(Pixels { width, height, rgb })
}

/// A reader of `bytes`, whose format is told by what they hold, that allocates
/// at most `max_alloc`.
fn reader(bytes: &[u8], max_alloc: u64) -> Result<ImageReader<Cursor<&[u8]>>, String> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("a picture cannot be read: {e}"))?;
    // The default, 512 MiB, is what a header alone could make us inflate.
    let mut limits = Limits::default();
    limits.max_alloc = Some(max_alloc);
    reader.limits(limits);
    match reader.format() {
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP) => Ok(reader),
        _ => Err("a picture must be a PNG, JPEG or WebP".into()),
    }
}

fn unreadable(e: ImageError) -> String {
    format!("a picture cannot be read: {e}")
}

/// `image` as RGB, what is transparent in it seen over white.
fn over_white(image: &RgbaImage) -> Vec<u8> {
    let over = |value: u8, alpha: u8| {
        let (value, alpha) = (u32::from(value), u32::from(alpha));
        ((value * alpha + 255 * (255 - alpha) + 127) / 255) as u8
    };
    (image.pixels())
        .flat_map(|p| [over(p[0], p[3]), over(p[1], p[3]), over(p[2], p[3])])
        .collect()
}

/// The refusal of a request with more than `MAX_IMAGES`.
pub fn too_many() -> String {
    format!("at most {MAX_IMAGES} images in a request, history included")
}

/// How many and how large the images of one request may be.
pub fn check_all<'a>(images: impl Iterator<Item = &'a [u8]>) -> Result<(), String> {
    let (mut count, mut total) = (0, 0);
    for image in images {
        count += 1;
        total += image.len();
        if count > MAX_IMAGES {
            return Err(too_many());
        }
        if image.len() > MAX_IMAGE_BYTES {
            return Err(format!("an image is larger than {MAX_IMAGE_BYTES} bytes"));
        }
        if total > MAX_IMAGES_BYTES {
            return Err(format!(
                "the images of a request add up to more than {MAX_IMAGES_BYTES} bytes"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};

    use super::*;

    fn encoded(image: &RgbImage, format: ImageFormat) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    fn crc32(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(!0u32, |crc, &b| {
            (0..8).fold(crc ^ u32::from(b), |c, _| {
                (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
            })
        })
    }

    #[test]
    fn only_base64_data_urls_of_images_are_taken() {
        let png = encoded(&RgbImage::new(1, 1), ImageFormat::Png);
        let text = STANDARD.encode(&png);
        assert_eq!(
            from_data_url(&format!("data:image/png;base64,{text}")).unwrap(),
            png
        );
        for bad in [
            "http://127.0.0.1/a.png".to_string(),
            "https://example.com/a.png".into(),
            "file:///c:/a.png".into(),
            format!("data:text/html;base64,{text}"),
            format!("data:image/svg+xml;base64,{text}"),
            "data:image/png,abc".into(),
            "data:image/png;base64,@@@".into(),
        ] {
            assert!(from_data_url(&bad).is_err(), "{bad}");
        }
        let link = from_data_url("https://example.com/a.png").unwrap_err();
        assert!(link.contains("links are not fetched"), "{link}");
    }

    #[test]
    fn a_picture_decodes_to_its_pixels() {
        let image = RgbImage::from_fn(3, 2, |x, y| Rgb([x as u8 * 80, y as u8 * 200, 7]));
        for format in [ImageFormat::Png, ImageFormat::WebP] {
            let pixels = decode(&encoded(&image, format)).unwrap();
            assert_eq!((pixels.width, pixels.height), (3, 2), "{format:?}");
            assert_eq!(pixels.rgb, image.as_raw().as_slice(), "{format:?}");
        }
        let flat = RgbImage::from_pixel(16, 16, Rgb([200, 100, 40]));
        let pixels = decode(&encoded(&flat, ImageFormat::Jpeg)).unwrap();
        assert_eq!((pixels.width, pixels.height), (16, 16));
        for (got, want) in pixels.rgb.iter().zip(flat.as_raw()) {
            assert!(got.abs_diff(*want) <= 3, "{got} for {want}");
        }
    }

    #[test]
    fn a_picture_that_claims_to_be_huge_is_refused_before_decoding() {
        let mut png = encoded(&RgbImage::new(1, 1), ImageFormat::Png);
        // Signature (8), length and name (8), then width and height; the CRC
        // covers the name and the 13 bytes of the header.
        png[16..20].copy_from_slice(&60_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&60_000u32.to_be_bytes());
        let crc = crc32(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
        let err = probe(&png).unwrap_err();
        assert!(err.contains("pixels"), "{err}");
        let err = decode(&png).err().unwrap();
        assert!(err.contains("pixels"), "{err}");
    }

    #[test]
    fn transparency_reads_as_white() {
        let image = RgbaImage::from_pixel(1, 1, Rgba([10, 20, 30, 0]));
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, ImageFormat::Png).unwrap();
        assert_eq!(decode(&out.into_inner()).unwrap().rgb, [255, 255, 255]);
    }

    #[test]
    fn a_rotated_photo_comes_upright() {
        let jpeg = encoded(&RgbImage::new(16, 8), ImageFormat::Jpeg);
        // An APP1 segment after the start of image: a TIFF directory with one
        // entry, orientation (0x0112) 6.
        let mut exif = b"Exif\0\0II*\0".to_vec();
        exif.extend(8u32.to_le_bytes());
        exif.extend(1u16.to_le_bytes());
        exif.extend(0x0112u16.to_le_bytes());
        exif.extend(3u16.to_le_bytes());
        exif.extend(1u32.to_le_bytes());
        exif.extend(6u32.to_le_bytes());
        exif.extend(0u32.to_le_bytes());
        let mut rotated = jpeg[..2].to_vec();
        rotated.extend([0xFF, 0xE1]);
        rotated.extend((exif.len() as u16 + 2).to_be_bytes());
        rotated.extend(&exif);
        rotated.extend(&jpeg[2..]);
        let pixels = decode(&rotated).unwrap();
        assert_eq!((pixels.width, pixels.height), (8, 16));
        assert_eq!(probe(&rotated).unwrap(), (16, 8));
    }

    #[test]
    fn broken_bytes_are_an_error_never_a_panic() {
        assert!(decode(b"").is_err());
        assert!(decode(b"just some text").is_err());
        let image = RgbImage::from_fn(40, 30, |x, y| Rgb([x as u8, y as u8, 3]));
        for format in [ImageFormat::Png, ImageFormat::Jpeg] {
            let bytes = encoded(&image, format);
            for tenth in 0..10 {
                // Either answer will do; a panic would not.
                let _ = decode(&bytes[..bytes.len() * tenth / 10]);
            }
        }
    }

    #[test]
    fn a_request_has_limits() {
        fn check(images: &[Vec<u8>]) -> Result<(), String> {
            check_all(images.iter().map(Vec::as_slice))
        }
        assert!(check(&vec![vec![0; 10]; MAX_IMAGES]).is_ok());
        let many = check(&vec![vec![0; 10]; MAX_IMAGES + 1]).unwrap_err();
        let large = check(&[vec![0; MAX_IMAGE_BYTES + 1]]).unwrap_err();
        let total = check(&vec![vec![0; MAX_IMAGE_BYTES]; 2]).unwrap_err();
        assert!(many != large && large != total && many != total);
    }

    #[test]
    fn a_header_cannot_inflate_more_than_its_limit() {
        use image::ImageEncoder as _;
        use image::codecs::png::PngEncoder;

        let mut bytes = Vec::new();
        let mut encoder = PngEncoder::new(&mut bytes);
        encoder
            .set_icc_profile(vec![0; 2 * PROBE_ALLOC as usize])
            .unwrap();
        encoder
            .write_image(&[0; 3], 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        assert!(bytes.len() < 1 << 20, "it expands: {}", bytes.len());
        let mut decoder = reader(&bytes, PROBE_ALLOC).unwrap().into_decoder().unwrap();
        assert_eq!(decoder.icc_profile().unwrap(), None);
        assert_eq!(probe(&bytes), Ok((1, 1)));
    }

    #[test]
    fn jpg_is_taken_as_jpeg() {
        assert_eq!(from_data_url("data:image/jpg;base64,AAAA"), Ok(vec![0; 3]));
    }
}
