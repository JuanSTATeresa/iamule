//! Whether this PC lost its network or its internet, told from what the node
//! already does: no service is asked for this.
//!
//! - **No network**: the system has no way out ([`has_route`]).
//! - **No internet**: it has, but no IAMule node outside the local network is
//!   left and a search of the public network gets no answer.
//!
//! Only a node that reached one of those outside nodes hears of it: one that
//! never did (a home with no internet on purpose) is told nothing.

use std::net::UdpSocket;
use std::time::Instant;

use crate::amino::SEARCH_EVERY;

/// What this PC has lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offline {
    NoNetwork,
    NoInternet,
}

/// Whether the system has a way out to addresses that are not on this network.
/// Connecting a UDP socket only picks the route: nothing is sent, and the
/// addresses, reserved for documentation, are nobody's.
pub fn has_route() -> bool {
    [("0.0.0.0:0", "192.0.2.1:9"), ("[::]:0", "[2001:db8::1]:9")]
        .iter()
        .any(|(bind, to)| UdpSocket::bind(bind).is_ok_and(|socket| socket.connect(to).is_ok()))
}

/// What the node saw of its connection so far.
#[derive(Debug, Default)]
pub(crate) struct Watch {
    had_outside: bool,
    was_outside: bool,
    /// The last outside node left, and no search started since.
    owed: bool,
    /// A search of the public network is on its way.
    searching: bool,
    /// When the last one ended.
    searched_at: Option<Instant>,
    /// Some search got an answer: only then does a lack of one mean something (a
    /// network may just block the public one).
    answered: bool,
    offline: Option<Offline>,
}

impl Watch {
    /// Whether this PC has a way out (`route`) and a node outside its network
    /// (`outside`), at `now`. `true` if the public network should be searched,
    /// to tell whether the internet is there: at once when the last outside node
    /// leaves, at every look while this PC is cut off, and otherwise as often
    /// as any search.
    pub(crate) fn look(&mut self, route: bool, outside: bool, now: Instant) -> bool {
        let left = std::mem::replace(&mut self.was_outside, outside) && !outside;
        if outside {
            self.had_outside = true;
            self.owed = false;
            self.offline = None;
        }
        self.owed |= left;
        if !self.had_outside || outside {
            return false;
        }
        if !route {
            self.offline = Some(Offline::NoNetwork);
            return false;
        }
        !self.searching
            && (self.owed
                || self.offline.is_some()
                || (self.searched_at)
                    .is_none_or(|at| now.saturating_duration_since(at) >= SEARCH_EVERY))
    }

    /// A search is about to start. `false` if one is on its way: one at a time.
    pub(crate) fn start(&mut self) -> bool {
        if self.searching {
            return false;
        }
        self.searching = true;
        self.owed = false;
        true
    }

    /// A search of the public network ended, with an answer or without.
    pub(crate) fn searched(&mut self, answered: bool, route: bool, outside: bool, now: Instant) {
        self.searching = false;
        self.searched_at = Some(now);
        if answered {
            self.answered = true;
            self.offline = None;
        } else if self.answered && self.had_outside && !outside && route {
            self.offline = Some(Offline::NoInternet);
        } else if route {
            // The network is back, and this lack of an answer says nothing of the rest.
            self.offline = None;
        }
    }

    pub(crate) fn offline(&self) -> Option<Offline> {
        self.offline
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// A watch that reached an outside node, after a first search that answered.
    fn connected(now: Instant) -> Watch {
        let mut watch = Watch::default();
        assert!(watch.start());
        watch.searched(true, true, false, now);
        assert!(!watch.look(true, true, now));
        watch
    }

    #[test]
    fn a_node_that_never_reached_outside_is_told_nothing() {
        let (mut watch, now) = (Watch::default(), Instant::now());
        assert!(!watch.look(false, false, now));
        watch.searched(false, true, false, now);
        assert_eq!(watch.offline(), None);
    }

    #[test]
    fn no_route_is_no_network_until_something_answers() {
        let now = Instant::now();
        let mut watch = connected(now);
        assert!(!watch.look(false, false, now));
        assert_eq!(watch.offline(), Some(Offline::NoNetwork));
        // The route is back: nothing is known until the network answers.
        assert!(watch.look(true, false, now));
        assert_eq!(watch.offline(), Some(Offline::NoNetwork));
        watch.start();
        watch.searched(true, true, false, now);
        assert_eq!(watch.offline(), None);
    }

    #[test]
    fn a_route_with_no_outside_node_and_no_answer_is_no_internet() {
        let now = Instant::now();
        let mut watch = connected(now);
        assert!(watch.look(true, false, now), "searched at once");
        watch.start();
        assert_eq!(watch.offline(), None);
        watch.searched(false, true, false, now);
        assert_eq!(watch.offline(), Some(Offline::NoInternet));
        // Searched again at every look until it answers, to say so soon.
        assert!(watch.look(true, false, now));
        // An outside node is back.
        assert!(!watch.look(true, true, now));
        assert_eq!(watch.offline(), None);
    }

    #[test]
    fn one_search_at_a_time_and_at_its_pace_once_it_answered() {
        let now = Instant::now();
        let mut watch = connected(now);
        assert!(watch.look(true, false, now));
        assert!(watch.start());
        assert!(!watch.start());
        assert!(!watch.look(true, false, now), "one is on its way");
        watch.searched(true, true, false, now);
        assert_eq!(watch.offline(), None);
        let soon = now + SEARCH_EVERY - Duration::from_secs(1);
        assert!(!watch.look(true, false, soon));
        assert!(watch.look(true, false, now + SEARCH_EVERY));
    }

    #[test]
    fn a_search_begun_before_the_cut_does_not_stand_for_the_one_owed() {
        let now = Instant::now();
        let mut watch = connected(now);
        assert!(watch.start());
        assert!(!watch.look(true, false, now));
        watch.searched(true, true, false, now);
        assert!(watch.look(true, false, now));
    }

    #[test]
    fn a_network_that_blocks_the_public_one_is_not_without_internet() {
        let (mut watch, now) = (Watch::default(), Instant::now());
        watch.look(true, true, now);
        assert!(watch.look(true, false, now));
        watch.start();
        watch.searched(false, true, false, now);
        assert_eq!(watch.offline(), None);
        assert!(!watch.look(true, false, now));
        // Its network goes and comes back: no longer without one.
        watch.look(false, false, now);
        assert_eq!(watch.offline(), Some(Offline::NoNetwork));
        assert!(watch.look(true, false, now));
        watch.start();
        watch.searched(false, true, false, now);
        assert_eq!(watch.offline(), None);
    }
}
