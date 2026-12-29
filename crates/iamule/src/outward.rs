//! What this node says to another when something fails. A chain of causes
//! names files, and on Windows their paths carry the user's name: outside goes
//! a number, the detail stays in this node's log.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use iamule_net::{CACHE_LOST, NO_ROOM_MEMORY, NO_ROOM_QUOTA};

/// Words written to be read by another node: they hold nothing of this PC.
#[derive(Debug)]
pub(crate) struct Plain(pub(crate) String);

impl fmt::Display for Plain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Plain {}

/// How the words for a failure told only by number begin.
pub(crate) const INTERNAL: &str = "internal error";

/// What to tell another node of `e`: its [`Plain`] words if it has them, else
/// a number that finds it in this node's log. The mark a client acts on (a
/// lost cache, no room) goes either way.
pub(crate) fn outward(e: &anyhow::Error) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    if let Some(plain) = e.downcast_ref::<Plain>() {
        return plain.0.clone();
    }
    let number = NEXT.fetch_add(1, Ordering::Relaxed);
    tracing::warn!("{INTERNAL} {number}: {e:#}");
    let said = format!("{INTERNAL} {number} (details in that node's log)");
    let mark = e.chain().find_map(|cause| {
        let cause = cause.to_string();
        // A conversation that goes back further than the caches keep (a regenerated
        // answer): the session is forgotten, so it is computed again from the start.
        if cause.contains(iamule_model::BEYOND_LAST_CALL) {
            return Some(CACHE_LOST);
        }
        [CACHE_LOST, NO_ROOM_MEMORY, NO_ROOM_QUOTA]
            .into_iter()
            .find(|mark| cause.starts_with(mark))
    });
    match mark {
        Some(mark) => format!("{mark}: {said}"),
        None => said,
    }
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, anyhow};
    use iamule_net::{CACHE_LOST, is_cache_lost};

    use super::*;

    /// A missing file under a folder with a mark: its path stays here.
    fn missing() -> anyhow::Error {
        std::fs::read("MARKER-folder/pieces/trunk-000")
            .context("reading MARKER-folder/pieces/trunk-000")
            .unwrap_err()
    }

    #[test]
    fn a_failure_goes_out_as_a_number_without_its_causes() {
        let said = outward(&missing().context("running layer 3"));
        assert!(
            !said.contains("MARKER") && !said.contains("trunk"),
            "{said}"
        );
        assert!(said.contains("error"), "{said}");
        assert_ne!(said, outward(&missing()), "each has a number of its own");
    }

    #[test]
    fn plain_words_go_out_as_they_are() {
        let said = anyhow!(Plain("this node serves layers 0..2".into()));
        assert_eq!(outward(&said), "this node serves layers 0..2");
        let wrapped = said.context("reading MARKER-folder");
        assert_eq!(outward(&wrapped), "this node serves layers 0..2");
    }

    #[test]
    fn going_back_beyond_what_the_cache_keeps_is_a_lost_cache() {
        let back = anyhow!("offset 3 is {} (4..=4)", iamule_model::BEYOND_LAST_CALL);
        assert!(is_cache_lost(&outward(&back.context("running layer 1"))));
    }

    #[test]
    fn a_lost_cache_still_says_so() {
        let lost = anyhow!("{CACHE_LOST}: {:#}", missing());
        let said = outward(&lost);
        assert!(is_cache_lost(&said) && !said.contains("MARKER"), "{said}");
    }
}
