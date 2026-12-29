//! Starting on login for the macOS bundle, which is dragged to Applications with no
//! installer to do it: the app does it itself, once. Windows and Linux (and the macOS
//! archive) are the installers' job, with the same marker.

use std::path::Path;
use std::{fs, io};

/// In the configuration folder: starting on login was turned on once, and what the
/// person removes afterwards stays removed. It holds the program it was last set for:
/// uninstalling another copy leaves it.
pub const MARKER: &str = "autostart-set";

/// Writes the LaunchAgent that starts the app in the background, the first time the
/// bundle runs from an Applications folder.
pub fn register_bundle(exe: &Path, home: &Path, config: &Path) -> io::Result<()> {
    let installed = exe
        .parent()
        .is_some_and(|folder| folder.ends_with("Contents/MacOS"))
        && (exe.starts_with("/Applications") || exe.starts_with(home.join("Applications")));
    let marker = config.join(MARKER);
    if !installed {
        return Ok(());
    }
    let agents = home.join("Library/LaunchAgents");
    let entry = agents.join("org.iamule.app.plist");
    // Once turned on, only what is still there follows the app to its new place; what the
    // person changed in it stays.
    let write = match fs::read_to_string(&entry) {
        Ok(current) => !current.contains(&program_line(exe)),
        Err(_) => !marker.exists(),
    };
    if write {
        fs::create_dir_all(&agents)?;
        fs::write(&entry, plist(exe))?;
    }
    let program = exe.display().to_string();
    if fs::read_to_string(&marker).ok().as_ref() != Some(&program) {
        fs::create_dir_all(config)?;
        fs::write(marker, program)?;
    }
    Ok(())
}

/// The program, as the entry names it.
fn program_line(exe: &Path) -> String {
    let program = exe
        .display()
        .to_string()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    format!("<string>{program}</string>")
}

/// The same entry `packaging/unix/install.sh` writes.
fn plist(exe: &Path) -> String {
    let program = program_line(exe);
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>org.iamule.app</string>
    <key>ProgramArguments</key>
    <array>
        {program}
        <string>--background</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    struct Pc {
        dir: tempfile::TempDir,
        config: PathBuf,
    }

    impl Pc {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let config = dir.path().join("config");
            Self { dir, config }
        }

        fn app(&self, folder: &str) -> PathBuf {
            self.dir
                .path()
                .join(folder)
                .join("IAMule.app/Contents/MacOS/iamule-app")
        }

        fn entry(&self) -> PathBuf {
            self.dir
                .path()
                .join("Library/LaunchAgents/org.iamule.app.plist")
        }

        fn register(&self, exe: &Path) {
            register_bundle(exe, self.dir.path(), &self.config).unwrap();
        }
    }

    #[test]
    fn the_app_in_applications_starts_on_login_in_the_background() {
        let pc = Pc::new();
        pc.register(&pc.app("Applications"));
        let plist = fs::read_to_string(pc.entry()).unwrap();
        assert!(plist.contains("iamule-app</string>"));
        assert!(plist.contains("<string>--background</string>"));
        assert!(plist.contains("<key>RunAtLoad</key>"));
    }

    #[test]
    fn what_the_person_removed_is_not_put_back() {
        let pc = Pc::new();
        pc.register(&pc.app("Applications"));
        fs::remove_file(pc.entry()).unwrap();
        pc.register(&pc.app("Applications"));
        assert!(!pc.entry().exists());
    }

    #[test]
    fn the_start_follows_an_app_that_was_moved() {
        let pc = Pc::new();
        pc.register(&pc.app("Applications/Old"));
        pc.register(&pc.app("Applications"));
        let plist = fs::read_to_string(pc.entry()).unwrap();
        assert!(!plist.contains("Old"), "{plist}");
        let marker = fs::read_to_string(pc.config.join(MARKER)).unwrap();
        assert_eq!(marker, pc.app("Applications").display().to_string());
    }

    #[test]
    fn what_the_person_changed_in_the_entry_stays() {
        let pc = Pc::new();
        pc.register(&pc.app("Applications"));
        let changed = fs::read_to_string(pc.entry())
            .unwrap()
            .replace("<true/>", "<false/>");
        fs::write(pc.entry(), &changed).unwrap();
        pc.register(&pc.app("Applications"));
        assert_eq!(fs::read_to_string(pc.entry()).unwrap(), changed);
    }

    #[test]
    fn an_app_outside_applications_is_left_alone() {
        let pc = Pc::new();
        // Run from the disk image or the downloads, or not a bundle at all.
        pc.register(&pc.app("Downloads"));
        pc.register(&pc.dir.path().join("Applications/bin/iamule-app"));
        assert!(!pc.entry().exists());
        assert!(!pc.config.join(MARKER).exists());
    }

    #[test]
    fn a_path_is_escaped_in_the_plist() {
        let pc = Pc::new();
        pc.register(&pc.app("Applications/R&D"));
        let plist = fs::read_to_string(pc.entry()).unwrap();
        assert!(plist.contains("R&amp;D"));
    }
}
