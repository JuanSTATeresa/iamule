//! Takes out of a picture everything that is not needed to draw it, before it
//! leaves the asker's PC: where and when a photo was taken, with what, its
//! thumbnail, comments and whatever was appended after its end.
//!
//! Nothing is recompressed: the parts that draw the picture are copied and the
//! rest is left behind (an allow list, so what nobody knows is left behind
//! too). The one datum kept from the metadata is the orientation, written anew.
//! What cannot be taken apart safely is refused.

use image::metadata::Orientation;

use crate::images::{self, MAX_IMAGE_BYTES};

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The picture of `bytes`, upright as before, with nothing else about it, and
/// no larger than one picture may be.
pub fn clean(bytes: &[u8]) -> Result<Vec<u8>, String> {
    // Also: the format is one of the three.
    let orientation = images::orientation(bytes)?;
    // The only datum written back, if the picture has to be turned.
    let exif = (orientation != Orientation::NoTransforms).then(|| exif_of(orientation));
    let cleaned = if bytes.starts_with(&[0xFF, 0xD8]) {
        jpeg(bytes, exif)
    } else if bytes.starts_with(PNG_SIGNATURE) {
        png(bytes, exif)
    } else {
        webp(bytes, exif)
    }
    .ok_or("a picture whose metadata cannot be taken out: save it again and send that")?;
    if cleaned.len() > MAX_IMAGE_BYTES {
        return Err(format!("an image is larger than {MAX_IMAGE_BYTES} bytes"));
    }
    Ok(cleaned)
}

/// A TIFF block saying the orientation and nothing else.
fn exif_of(orientation: Orientation) -> Vec<u8> {
    // Little endian, the first directory at 8, one entry: tag 0x0112, a short,
    // one value; no next directory.
    let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    tiff.extend([orientation.to_exif(), 0, 0, 0, 0, 0, 0, 0]);
    tiff
}

/// The segments that draw the picture, up to its end; `None` if `bytes` do not
/// read as a whole JPEG.
fn jpeg(bytes: &[u8], exif: Option<Vec<u8>>) -> Option<Vec<u8>> {
    fn segment(out: &mut Vec<u8>, marker: u8, data: &[u8]) {
        out.extend([0xFF, marker]);
        out.extend((data.len() as u16 + 2).to_be_bytes());
        out.extend(data);
    }
    let mut jfif = false;
    let mut drawn = Vec::new();
    let mut at = 2;
    loop {
        if *bytes.get(at)? != 0xFF {
            return None;
        }
        // Any number of fill bytes may come before a marker.
        while *bytes.get(at + 1)? == 0xFF {
            at += 1;
        }
        let marker = bytes[at + 1];
        at += 2;
        match marker {
            // The end: whatever follows it is left behind.
            0xD9 => break,
            0x00 | 0xD8 => return None,
            // Markers with no length.
            0x01 | 0xD0..=0xD7 => continue,
            _ => {}
        }
        let length = usize::from(u16::from_be_bytes([*bytes.get(at)?, *bytes.get(at + 1)?]));
        let data = bytes.get(at + 2..at + length)?;
        at += length;
        match marker {
            // Frames, tables, scans, restart interval and line count.
            0xC0..=0xC7 | 0xC9..=0xCF | 0xDA..=0xDF => segment(&mut drawn, marker, data),
            0xE0 => jfif |= data.starts_with(b"JFIF\0"),
            // How Adobe stored the colours, without what it may carry after.
            0xEE if data.starts_with(b"Adobe") => segment(&mut drawn, marker, data.get(..12)?),
            _ => {}
        }
        if marker == 0xDA {
            // The compressed data goes on to the next marker that is neither a
            // stuffed byte nor a restart.
            let mut end = at;
            while !(*bytes.get(end)? == 0xFF
                && !matches!(*bytes.get(end + 1)?, 0x00 | 0xD0..=0xD7 | 0xFF))
            {
                end += 1;
            }
            drawn.extend(&bytes[at..end]);
            at = end;
        }
    }
    let mut out = vec![0xFF, 0xD8];
    if jfif {
        // Written anew: the original may hold a thumbnail.
        segment(&mut out, 0xE0, b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0");
    }
    if let Some(tiff) = exif {
        segment(&mut out, 0xE1, &[&b"Exif\0\0"[..], &tiff].concat());
    }
    out.extend(drawn);
    out.extend([0xFF, 0xD9]);
    Some(out)
}

/// The header, palette, transparency and data chunks, up to the end one.
fn png(bytes: &[u8], exif: Option<Vec<u8>>) -> Option<Vec<u8>> {
    let mut out = PNG_SIGNATURE.to_vec();
    let mut at = PNG_SIGNATURE.len();
    loop {
        let length = u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?);
        let end = at.checked_add(12)?.checked_add(length as usize)?;
        let chunk = bytes.get(at..end)?;
        match &chunk[4..8] {
            b"IHDR" => {
                out.extend(chunk);
                if let Some(tiff) = &exif {
                    out.extend((tiff.len() as u32).to_be_bytes());
                    let start = out.len();
                    out.extend(b"eXIf");
                    out.extend(tiff);
                    let crc = crc32(&out[start..]);
                    out.extend(crc.to_be_bytes());
                }
            }
            b"PLTE" | b"tRNS" | b"IDAT" => out.extend(chunk),
            b"IEND" => {
                out.extend(chunk);
                return Some(out);
            }
            // A part the picture needs and we do not know.
            kind if kind[0].is_ascii_uppercase() => return None,
            _ => {}
        }
        at = end;
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &b| {
        (0..8).fold(crc ^ u32::from(b), |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    })
}

/// The chunks of `bytes`, each with its name.
fn riff_chunks(mut bytes: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    let mut chunks = Vec::new();
    while !bytes.is_empty() {
        let name = bytes.get(..4)?.try_into().ok()?;
        let length = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
        let data = bytes.get(8..8usize.checked_add(length)?)?;
        chunks.push((name, data));
        // Padded to an even size, which the last one may skip.
        bytes = bytes.get(8 + length + length % 2..).unwrap_or_default();
    }
    Some(chunks)
}

fn riff_chunk(out: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    out.extend(name);
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

/// The image, alpha and animation chunks of a WebP.
fn webp(bytes: &[u8], exif: Option<Vec<u8>>) -> Option<Vec<u8>> {
    const EXIF: u8 = 0x08;
    // Alpha and animation: not the colour profile, EXIF or XMP.
    const DRAWN: u8 = 0x10 | 0x02;
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WEBP" {
        return None;
    }
    let size = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let mut out = b"WEBP".to_vec();
    let mut extended = false;
    for (name, data) in riff_chunks(bytes.get(12..8usize.checked_add(size)?)?)? {
        match &name {
            b"VP8X" => {
                let mut header = [0; 10];
                header.copy_from_slice(data.get(..10)?);
                header[0] &= DRAWN;
                header[0] |= if exif.is_some() { EXIF } else { 0 };
                header[1..4].fill(0);
                riff_chunk(&mut out, &name, &header);
                extended = true;
            }
            b"VP8 " | b"VP8L" | b"ALPH" | b"ANIM" => riff_chunk(&mut out, &name, data),
            // A frame: where it goes, and chunks of its own.
            b"ANMF" => {
                let mut frame = data.get(..16)?.to_vec();
                for (name, data) in riff_chunks(&data[16..])? {
                    if matches!(&name, b"VP8 " | b"VP8L" | b"ALPH") {
                        riff_chunk(&mut frame, &name, data);
                    }
                }
                riff_chunk(&mut out, &name, &frame);
            }
            _ => {}
        }
    }
    if let Some(tiff) = exif {
        // Only the extended format can say it.
        if !extended {
            return None;
        }
        riff_chunk(&mut out, b"EXIF", &tiff);
    }
    let mut whole = b"RIFF".to_vec();
    whole.extend((out.len() as u32).to_le_bytes());
    whole.extend(out);
    Some(whole)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;

    use image::codecs::webp::WebPEncoder;
    use image::{ImageFormat, Rgb, RgbImage};

    use super::*;
    use crate::images::decode;

    /// Written into every piece of metadata of the pictures below.
    pub(crate) const SECRET: &[u8] = b"SECRET-PLACE";

    fn secret_in(bytes: &[u8]) -> bool {
        bytes.windows(SECRET.len()).any(|w| w == SECRET)
    }

    fn drawing() -> RgbImage {
        RgbImage::from_fn(16, 8, |x, y| Rgb([x as u8 * 16, y as u8 * 30, 90]))
    }

    fn encoded(format: ImageFormat) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        drawing().write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    /// EXIF of a photo: a description, orientation 6 (turn a quarter) and a
    /// GPS directory with a latitude reference and the name of the place.
    fn exif_with_gps() -> Vec<u8> {
        let entry = |tag: u16, kind: u16, count: u32, value: u32| {
            let mut e = tag.to_le_bytes().to_vec();
            e.extend(kind.to_le_bytes());
            e.extend(count.to_le_bytes());
            e.extend(value.to_le_bytes());
            e
        };
        // IFD0 at 8: three entries, so it ends at 8 + 2 + 36 + 4 = 50.
        let gps_at = 50u32;
        // The GPS directory: two entries, ending at 50 + 2 + 24 + 4 = 80.
        let text_at = 80u32;
        let len = SECRET.len() as u32 + 1;
        let mut tiff = b"II*\0".to_vec();
        tiff.extend(8u32.to_le_bytes());
        tiff.extend(3u16.to_le_bytes());
        tiff.extend(entry(0x010E, 2, len, text_at));
        tiff.extend(entry(0x0112, 3, 1, 6));
        tiff.extend(entry(0x8825, 4, 1, gps_at));
        tiff.extend(0u32.to_le_bytes());
        tiff.extend(2u16.to_le_bytes());
        tiff.extend(entry(0x0001, 2, 2, u32::from(b'N')));
        tiff.extend(entry(0x001C, 7, len, text_at));
        tiff.extend(0u32.to_le_bytes());
        tiff.extend(SECRET);
        tiff.push(0);
        tiff
    }

    fn segment(marker: u8, data: &[u8]) -> Vec<u8> {
        let mut out = vec![0xFF, marker];
        out.extend((data.len() as u16 + 2).to_be_bytes());
        out.extend(data);
        out
    }

    /// A JPEG as a phone writes it: JFIF with a thumbnail, EXIF with GPS, XMP,
    /// IPTC, a second picture's index, a comment, and another photo after its end.
    pub(crate) fn tagged_jpeg() -> Vec<u8> {
        let plain = encoded(ImageFormat::Jpeg);
        // Past its own JFIF header.
        let body = 4 + usize::from(u16::from_be_bytes([plain[4], plain[5]]));
        let with = |head: &[u8]| [head, SECRET].concat();
        let mut jfif = b"JFIF\0\x01\x02\0\0\x01\0\x01".to_vec();
        // A thumbnail of 2x2 pixels, its bytes the secret.
        jfif.extend([2, 2]);
        jfif.extend(SECRET);
        let mut out = vec![0xFF, 0xD8];
        out.extend(segment(0xE0, &jfif));
        out.extend(segment(0xE0, &with(b"JFXX\0")));
        out.extend(segment(
            0xE1,
            &[&b"Exif\0\0"[..], &exif_with_gps()].concat(),
        ));
        out.extend(segment(0xE1, &with(b"http://ns.adobe.com/xap/1.0/\0")));
        out.extend(segment(0xE2, &with(b"MPF\0")));
        out.extend(segment(0xED, &with(b"Photoshop 3.0\0")));
        out.extend(segment(0xFE, SECRET));
        out.extend(&plain[body..]);
        out.extend(&plain[..2]);
        out.extend(segment(0xFE, SECRET));
        out.extend(SECRET);
        out
    }

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend(kind);
        out.extend(data);
        let crc = crc32(&out[4..]);
        out.extend(crc.to_be_bytes());
        out
    }

    pub(crate) fn tagged_png() -> Vec<u8> {
        let plain = encoded(ImageFormat::Png);
        // Signature and header chunk; the end chunk is the last twelve bytes.
        let (head, rest) = plain.split_at(33);
        let (data, end) = rest.split_at(rest.len() - 12);
        let text = [&b"Comment\0"[..], SECRET].concat();
        let mut out = head.to_vec();
        out.extend(chunk(b"eXIf", &exif_with_gps()));
        out.extend(chunk(b"tEXt", &text));
        out.extend(chunk(b"iTXt", &text));
        out.extend(chunk(b"zTXt", &text));
        out.extend(chunk(b"tIME", SECRET));
        out.extend(chunk(b"prVt", SECRET));
        out.extend(data);
        out.extend(chunk(b"tEXt", &text));
        out.extend(end);
        out.extend(SECRET);
        out
    }

    fn riff(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = kind.to_vec();
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        if data.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn webp_of(chunks: &[u8]) -> Vec<u8> {
        let mut out = riff(b"RIFF", &[b"WEBP", chunks].concat());
        out.extend(SECRET);
        out
    }

    /// The image chunk of a lossless WebP of the drawing.
    fn vp8l() -> Vec<u8> {
        let mut out = Vec::new();
        let drawing = drawing();
        WebPEncoder::new_lossless(&mut out)
            .encode(&drawing, 16, 8, image::ExtendedColorType::Rgb8)
            .unwrap();
        out[12..].to_vec()
    }

    fn vp8x(flags: u8) -> Vec<u8> {
        riff(b"VP8X", &[flags, 0, 0, 0, 15, 0, 0, 7, 0, 0])
    }

    pub(crate) fn tagged_webp() -> Vec<u8> {
        // Flags: colour profile, EXIF and XMP.
        webp_of(
            &[
                vp8x(0x2C),
                riff(b"ICCP", SECRET),
                vp8l(),
                riff(b"EXIF", &exif_with_gps()),
                riff(b"XMP ", SECRET),
                riff(b"JUNK", SECRET),
            ]
            .concat(),
        )
    }

    fn animated_webp() -> Vec<u8> {
        // Place (0, 0), 16x8, 100 ms.
        let mut frame = vec![0, 0, 0, 0, 0, 0, 15, 0, 0, 7, 0, 0, 100, 0, 0, 0];
        frame.extend(vp8l());
        frame.extend(riff(b"JUNK", SECRET));
        webp_of(
            &[
                vp8x(0x06),
                riff(b"ANIM", &[0; 6]),
                riff(b"ANMF", &frame),
                riff(b"XMP ", SECRET),
            ]
            .concat(),
        )
    }

    #[test]
    fn nothing_but_the_picture_leaves_and_it_stays_upright() {
        for (name, photo, turned) in [
            ("jpeg", tagged_jpeg(), true),
            ("png", tagged_png(), true),
            ("webp", tagged_webp(), true),
            ("animated webp", animated_webp(), false),
        ] {
            assert!(secret_in(&photo), "{name}");
            let cleaned = clean(&photo).unwrap();
            assert!(!secret_in(&cleaned), "{name}");
            let (before, after) = (decode(&photo).unwrap(), decode(&cleaned).unwrap());
            let size = if turned { (8, 16) } else { (16, 8) };
            assert_eq!((after.width, after.height), size, "{name}");
            assert_eq!(after.rgb, before.rgb, "{name}");
            assert_eq!(clean(&cleaned).unwrap(), cleaned, "{name}: once is enough");
        }
    }

    #[test]
    fn a_picture_that_cannot_be_taken_apart_is_refused() {
        let jpeg = encoded(ImageFormat::Jpeg);
        let png = encoded(ImageFormat::Png);
        let mut unknown = png[..33].to_vec();
        unknown.extend(chunk(b"ABCD", SECRET));
        unknown.extend(&png[33..]);
        for (name, broken) in [
            ("a jpeg with no end", jpeg[..jpeg.len() - 2].to_vec()),
            ("a png with no end", png[..png.len() - 12].to_vec()),
            ("a png with a part it needs and nobody knows", unknown),
            ("text", b"not a picture".to_vec()),
        ] {
            assert!(clean(&broken).is_err(), "{name}");
        }
    }

    #[test]
    fn the_limit_of_a_picture_is_on_what_is_left_of_it() {
        let mut heavy = tagged_jpeg();
        let comment = segment(0xFE, &vec![0; 60_000]);
        let extra: Vec<u8> = comment.repeat(crate::images::MAX_IMAGE_BYTES / 60_000 + 1);
        heavy.splice(2..2, extra);
        assert!(heavy.len() > crate::images::MAX_IMAGE_BYTES);
        assert!(clean(&heavy).unwrap().len() < 10_000);
    }
}
