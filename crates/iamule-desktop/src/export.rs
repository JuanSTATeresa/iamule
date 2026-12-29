//! Saving what the model wrote: a block of code or a whole answer. The app proposes the
//! name (from the chat's title) and the person picks the place; nothing the model wrote
//! goes into either.

use std::fs;
use std::path::Path;

use crate::attach::TEXT_EXTENSIONS;
use crate::i18n::{fill, tr};

/// The languages the model writes after the opening fence that are not the extension.
const ALIASES: [(&str, &str); 8] = [
    ("python", "py"),
    ("rust", "rs"),
    ("javascript", "js"),
    ("typescript", "ts"),
    ("markdown", "md"),
    ("bash", "sh"),
    ("shell", "sh"),
    ("c++", "cpp"),
];
/// The most characters of the chat's title in a file name.
const SLUG_CHARS: usize = 40;

/// The extension for a block of `lang`: a closed list, anything else is `txt`, so
/// nothing Windows itself runs on a double click is made from the model's word. A `py` or
/// a `sh` does run where Python or Git for Windows took the extension.
pub fn extension(lang: &str) -> &'static str {
    let lang = lang.trim().to_ascii_lowercase();
    let lang = ALIASES
        .iter()
        .find(|(alias, _)| *alias == lang)
        .map_or(lang.as_str(), |(_, ext)| ext);
    TEXT_EXTENSIONS
        .into_iter()
        // Windows runs a `.js` on a double click: attached, but never saved.
        .filter(|ext| *ext != "js")
        .chain(["svg"])
        .find(|ext| *ext == lang)
        .unwrap_or("txt")
}

/// The chat's title as part of a file name: only `[a-z0-9-]`; `chat` if nothing is left.
fn slug(title: &str) -> String {
    let words: Vec<String> = title
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect();
    let slug: String = words.join("-").chars().take(SLUG_CHARS).collect();
    match slug.trim_end_matches('-') {
        "" => "chat".to_string(),
        slug => slug.to_string(),
    }
}

/// The name proposed for the `index`-th block of an answer.
pub fn block_name(chat_title: &str, index: usize, lang: &str) -> String {
    format!("iamule-{}-{index}.{}", slug(chat_title), extension(lang))
}

/// The name proposed for a whole answer.
pub fn answer_name(chat_title: &str, ext: &str) -> String {
    format!("iamule-{}.{ext}", slug(chat_title))
}

/// Writes `content` as it is to the file the person chose.
pub fn write(path: &Path, content: impl AsRef<[u8]>) -> Result<(), String> {
    fs::write(path, content).map_err(|e| fill(&tr("The file could not be saved: {}"), &[&e]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_known_language_keeps_its_extension() {
        assert_eq!(extension("html"), "html");
        assert_eq!(extension("SVG"), "svg");
        assert_eq!(extension("Python"), "py");
        assert_eq!(extension("rust"), "rs");
    }

    #[test]
    fn an_unknown_language_is_saved_as_txt() {
        for lang in ["", "brainfuck", "../x", "exe"] {
            assert_eq!(extension(lang), "txt", "{lang:?}");
        }
    }

    #[test]
    fn scripts_windows_runs_on_a_double_click_are_saved_as_txt() {
        for lang in ["bat", "cmd", "ps1", "vbs", "batch", "powershell"] {
            assert_eq!(extension(lang), "txt", "{lang}");
        }
    }

    #[test]
    fn a_javascript_block_is_saved_as_txt() {
        for lang in ["js", "JavaScript", "javascript", "jse", "wsf"] {
            assert_eq!(extension(lang), "txt", "{lang}");
        }
        assert!(TEXT_EXTENSIONS.contains(&"js"), "it can still be attached");
    }

    #[test]
    fn the_name_never_comes_from_the_model() {
        let title = "..\\../C: Informe 🚀 año";
        assert_eq!(
            block_name(title, 2, "../../run.exe"),
            "iamule-c-informe-a-o-2.txt"
        );
        assert_eq!(answer_name(title, "md"), "iamule-c-informe-a-o.md");
        assert_eq!(answer_name("🚀 ¿?", "md"), "iamule-chat.md");
        let long = "abcd ".repeat(20);
        let name = answer_name(&long, "md");
        assert!(name.len() <= "iamule-.md".len() + SLUG_CHARS, "{name}");
        assert!(!name.contains("-.md"), "{name}");
    }

    #[test]
    fn the_file_holds_the_text_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.txt");
        write(&path, "uno\ndos").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"uno\ndos");
        assert!(write(&dir.path().join("no/such/a.txt"), "x").is_err());
    }
}
