//! Opening a page or a drawing the model wrote, in the browser and shut in: our own page
//! holds it in a sandboxed frame, with a policy that loads nothing from the internet.
//!
//! Its scripts do not run. No policy stops WebRTC in Chrome and Edge, and taking it away from
//! the page is undone by a frame inside it: a script could always send something out.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::i18n::{fill, tr};
use crate::update::launch;

/// The policy of both pages: the wrapper and the one inside the frame.
pub const CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; media-src data:; frame-src 'none'; form-action 'none'; base-uri 'none'";
/// The folder, in the app's configuration, where the pages go.
const FOLDER: &str = "iamule-preview";

fn head() -> String {
    format!(
        "<!DOCTYPE html><meta charset=\"utf-8\">\
         <meta http-equiv=\"Content-Security-Policy\" content=\"{CSP}\">\
         <meta http-equiv=\"x-dns-prefetch-control\" content=\"off\">"
    )
}

/// A `<link>` can have the browser look up or contact a host, which no directive of the
/// policy covers, and a frame of the page's own could carry one encoded. Both become
/// `<meta`, which draws nothing and needs no closing tag.
fn without_hints(content: &str) -> String {
    // Lowercasing ASCII keeps every byte where it was.
    let lower = content.to_ascii_lowercase();
    let mut found: Vec<(usize, usize)> = ["<link", "<iframe"]
        .iter()
        .flat_map(|tag| lower.match_indices(tag).map(|(at, tag)| (at, tag.len())))
        .collect();
    found.sort_unstable();
    let mut out = content.to_owned();
    // From the end, so that the positions before stay good.
    for (at, len) in found.into_iter().rev() {
        out.replace_range(at..at + len, "<meta");
    }
    out
}

/// The page that is opened. The content goes in `srcdoc`, where only `&` and `"` need
/// escaping: nothing it holds can close the frame. An SVG is drawn inline by the same page.
pub fn wrapper(content: &str, svg: bool) -> String {
    let body = if svg {
        "<style>body{margin:0}svg{max-width:100%;height:auto}</style>"
    } else {
        ""
    };
    let content = without_hints(content);
    let inner = format!("{}{body}{content}", head())
        .replace('&', "&amp;")
        .replace('"', "&quot;");
    format!(
        "{}<title>IAMule</title>\
         <style>html,body{{margin:0;height:100%}}iframe{{border:0;width:100%;height:100%}}</style>\
         <iframe sandbox srcdoc=\"{inner}\"></iframe>",
        head()
    )
}

/// Under the user's own folder: the temporary one is shared with others on some systems.
fn folder() -> Option<PathBuf> {
    Some(iamule_control::config_dir().ok()?.join(FOLDER))
}

/// Writes the wrapper to `dir`, under a name of the app.
fn write(dir: &Path, content: &str, svg: bool) -> std::io::Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    iamule_control::private_dir(dir)?;
    let path = dir.join(format!("{}.html", NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::write(&path, wrapper(content, svg))?;
    Ok(path)
}

/// Writes the page to the app's folder and opens it in the browser.
pub fn open(content: &str, svg: bool) -> Result<(), String> {
    folder()
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
        .and_then(|folder| write(&folder, content, svg))
        .and_then(|path| launch(path.as_os_str()))
        .map_err(|e| fill(&tr("The page could not be opened: {}"), &[&e]))
}

/// Removes the pages earlier runs of the app left.
pub fn clean() {
    if let Some(folder) = folder() {
        let _ = fs::remove_dir_all(folder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wrapper without what the `srcdoc` attribute holds.
    fn outside(page: &str) -> String {
        let (before, rest) = page.split_once("srcdoc=\"").unwrap();
        let (_, after) = rest.split_once('"').unwrap();
        format!("{before}{after}")
    }

    #[test]
    fn the_wrapper_carries_the_sandbox_and_the_policy() {
        let page = wrapper("<p>hi</p>", false);
        assert!(page.contains("<iframe sandbox srcdoc="), "{page}");
        assert_eq!(page.matches(CSP).count(), 2);
        // Nothing is allowed back, scripts least of all: see the top of the file.
        assert!(!page.contains("allow-"), "{page}");
        assert!(!page.contains("script-src"), "{page}");
    }

    #[test]
    fn content_cannot_close_the_frame() {
        let content = "</iframe><script>top.location='https://example.org'</script>\
                       \"><img src=x>&quot;";
        let page = wrapper(content, false);
        let outside = outside(&page);
        assert_eq!(page.matches("srcdoc=\"").count(), 1);
        assert_eq!(outside.matches("<iframe").count(), 1, "{outside}");
        assert_eq!(outside.matches("</iframe>").count(), 1, "{outside}");
        assert!(!outside.contains("<img"), "{outside}");
        // An entity the content wrote stays as text inside the frame.
        assert!(page.contains("&amp;quot;"));
    }

    #[test]
    fn an_svg_is_framed_like_a_page() {
        let page = wrapper("<svg xmlns=\"http://www.w3.org/2000/svg\"/>", true);
        assert!(page.contains("<iframe sandbox srcdoc="));
        assert!(page.contains("<svg xmlns=&quot;http://www.w3.org/2000/svg&quot;/>"));
        assert!(!outside(&page).contains("<svg"));
    }

    #[test]
    fn the_pages_go_under_the_folder_of_the_user() {
        let folder = folder().unwrap();
        assert!(
            folder.starts_with(iamule_control::config_dir().unwrap()),
            "{folder:?}"
        );
    }

    #[test]
    fn each_page_gets_its_own_file() {
        let dir = tempfile::tempdir().unwrap();
        let first = write(dir.path(), "a", false).unwrap();
        let second = write(dir.path(), "b", false).unwrap();
        assert_ne!(first, second);
        assert_eq!(fs::read_to_string(first).unwrap(), wrapper("a", false));
    }

    /// A `<link>` can name a host to look up or connect to, which no directive of the
    /// policy covers, and a frame of the page's own could carry one encoded.
    #[test]
    fn the_page_cannot_hint_at_a_host() {
        let content = "<LINK rel=preconnect href=//a.example><iFrame srcdoc='x'></iframe><p>hi</p>";
        let page = wrapper(content, false);
        let (_, rest) = page.split_once("srcdoc=\"").unwrap();
        let inner = rest.split_once('"').unwrap().0.to_ascii_lowercase();
        assert!(!inner.contains("<link"), "{inner}");
        assert!(!inner.contains("<iframe"), "{inner}");
        assert!(inner.contains("<p>hi</p>"), "{inner}");
        assert!(inner.contains("x-dns-prefetch-control"), "{inner}");
    }
}
