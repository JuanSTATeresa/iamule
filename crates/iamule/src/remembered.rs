//! The IAMule nodes this PC has seen, kept in a file so the next start can
//! dial them without the public DHT.
//!
//! One line per address: `<unix seconds> <multiaddr ending in /p2p/<id>>`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use iamule_net::{Multiaddr, PeerId, Protocol};

/// An address nobody has seen for this long is forgotten.
pub const FORGET_AFTER: Duration = Duration::from_secs(7 * 24 * 3600);
/// An address seen again is only rewritten once its mark is this old.
const REFRESH_AFTER: Duration = Duration::from_secs(3600);
/// Peers remembered at most, and addresses of each: identities are free, and every
/// one of them is dialed at the next start.
const MAX_PEERS: usize = 128;
const MAX_ADDRS_PER_PEER: usize = 16;

pub struct Remembered {
    file: PathBuf,
    /// Address (as text, ending in the peer's id) and when it was last seen.
    seen: BTreeMap<String, SystemTime>,
}

fn secs(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Loopback means nothing on another PC, and a link-local IPv6 address
/// (`fe80::/10`) nothing without the interface it is on, which a multiaddr
/// does not carry.
fn useless(addr: &Multiaddr) -> bool {
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => ip.is_loopback(),
        Some(Protocol::Ip6(ip)) => ip.is_loopback() || ip.is_unicast_link_local(),
        _ => false,
    }
}

impl Remembered {
    /// What `file` holds, minus what is older than `FORGET_AFTER` at `now`.
    /// A missing file or a broken line is not an error.
    pub fn load(file: &Path, now: SystemTime) -> Self {
        let mut seen = BTreeMap::new();
        for line in fs::read_to_string(file).unwrap_or_default().lines() {
            let Some((at, addr)) = line.trim().split_once(' ') else {
                continue;
            };
            let (Ok(at), Ok(addr)) = (at.parse::<u64>(), addr.trim().parse::<Multiaddr>()) else {
                continue;
            };
            let at = UNIX_EPOCH + Duration::from_secs(at);
            let ends_in_id = matches!(addr.iter().last(), Some(Protocol::P2p(_)));
            let stale = now.duration_since(at).is_ok_and(|age| age > FORGET_AFTER);
            if ends_in_id && !stale && !useless(&addr) {
                seen.insert(addr.to_string(), at);
            }
        }
        let mut remembered = Self {
            file: file.to_path_buf(),
            seen,
        };
        remembered.trim();
        remembered
    }

    /// The addresses to dial, each ending in the peer's id.
    // Handed to `NodeConfig::remembered` when the node starts.
    pub fn addrs(&self) -> Vec<Multiaddr> {
        self.seen.keys().filter_map(|a| a.parse().ok()).collect()
    }

    /// Notes that `peer` was seen listening on `addrs` at `now`. Loopback and
    /// link-local addresses are left out ([`useless`]). Whether something
    /// new was learned or an old mark needs rewriting.
    pub fn saw(&mut self, peer: PeerId, addrs: &[Multiaddr], now: SystemTime) -> bool {
        let mut changed = false;
        // The first ones: identify puts the external addresses first.
        for addr in (addrs.iter().filter(|a| !useless(a))).take(MAX_ADDRS_PER_PEER) {
            let key = match addr.iter().last() {
                Some(Protocol::P2p(_)) => addr.to_string(),
                _ => format!("{addr}/p2p/{peer}"),
            };
            match self.seen.get(&key) {
                Some(at) if now.duration_since(*at).is_ok_and(|age| age < REFRESH_AFTER) => {}
                _ => {
                    self.seen.insert(key, now);
                    changed = true;
                }
            }
        }
        if changed {
            self.trim();
        }
        changed
    }

    /// Forgets what was seen longest ago beyond [`MAX_PEERS`] peers and
    /// [`MAX_ADDRS_PER_PEER`] addresses of one.
    fn trim(&mut self) {
        let mut latest: Vec<(&String, &SystemTime)> = self.seen.iter().collect();
        latest.sort_by_key(|(_, at)| Reverse(**at));
        let mut kept: HashMap<&str, usize> = HashMap::new();
        let mut over = Vec::new();
        for (key, _) in latest {
            let peer = key.rsplit_once("/p2p/").map_or(key.as_str(), |(_, id)| id);
            if kept.len() >= MAX_PEERS && !kept.contains_key(peer) {
                over.push(key.clone());
                continue;
            }
            let addrs = kept.entry(peer).or_default();
            *addrs += 1;
            if *addrs > MAX_ADDRS_PER_PEER {
                over.push(key.clone());
            }
        }
        for key in over {
            self.seen.remove(&key);
        }
    }

    pub fn save(&self) -> Result<()> {
        let mut text = String::new();
        for (addr, at) in &self.seen {
            text.push_str(&format!("{} {addr}\n", secs(*at)));
        }
        fs::write(&self.file, text).with_context(|| format!("writing {}", self.file.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const DAY: Duration = Duration::from_secs(86_400);

    #[test]
    fn remembers_for_a_week_and_skips_loopback_and_link_local() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.nodes");
        let t0 = SystemTime::UNIX_EPOCH + 1000 * DAY;
        let p = PeerId::random();
        let mut seen = Remembered::load(&file, t0);
        let changed = seen.saw(
            p,
            &[
                "/ip4/127.0.0.1/udp/4664/quic-v1".parse().unwrap(),
                "/ip6/fe80::1/udp/4664/quic-v1".parse().unwrap(),
                "/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap(),
            ],
            t0,
        );
        assert!(changed);
        assert!(!seen.saw(p, &["/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap()], t0));
        seen.save().unwrap();

        let want: Multiaddr = format!("/ip4/81.2.3.4/udp/4664/quic-v1/p2p/{p}")
            .parse()
            .unwrap();
        assert_eq!(Remembered::load(&file, t0 + 6 * DAY).addrs(), vec![want]);
        assert!(Remembered::load(&file, t0 + 8 * DAY).addrs().is_empty());

        // A broken line is skipped without failing, and circuit addresses stay.
        let circuit = format!("/ip4/5.6.7.8/udp/1/quic-v1/p2p/{p}/p2p-circuit/p2p/{p}");
        let secs = t0.duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs();
        std::fs::write(
            &file,
            format!("garbage\n{secs} not-an-address\n{secs} {circuit}\n"),
        )
        .unwrap();
        assert_eq!(
            Remembered::load(&file, t0).addrs(),
            vec![circuit.parse::<Multiaddr>().unwrap()]
        );
    }

    #[test]
    fn what_it_remembers_is_bounded_and_the_latest_stay() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.nodes");
        let t0 = SystemTime::UNIX_EPOCH + 1000 * DAY;
        let at = |port: u16| -> Multiaddr { format!("/ip4/81.2.3.4/tcp/{port}").parse().unwrap() };
        let peers_of = |addrs: &[Multiaddr]| {
            let ids: std::collections::HashSet<String> = (addrs.iter())
                .map(|a| a.iter().last().unwrap().to_string())
                .collect();
            ids.len()
        };

        let mut seen = Remembered::load(&file, t0);
        let many: Vec<Multiaddr> = (1..=300).map(at).collect();
        seen.saw(PeerId::random(), &many, t0);
        assert_eq!(seen.addrs().len(), MAX_ADDRS_PER_PEER);
        for i in 1..1000 {
            let now = t0 + Duration::from_secs(i);
            seen.saw(PeerId::random(), &[at(1)], now);
        }
        let last = PeerId::random();
        seen.saw(last, &[at(2)], t0 + DAY);
        assert_eq!(peers_of(&seen.addrs()), MAX_PEERS);
        let kept = format!("{}/p2p/{last}", at(2)).parse().unwrap();
        assert!(seen.addrs().contains(&kept));

        // A file already grown shrinks when it is read.
        let secs = secs(t0);
        let text: String = (0..1000)
            .map(|_| format!("{secs} {}/p2p/{}\n", at(1), PeerId::random()))
            .chain([format!("{} {kept}\n", secs + 1)])
            .collect();
        std::fs::write(&file, text).unwrap();
        let loaded = Remembered::load(&file, t0 + DAY).addrs();
        assert_eq!(loaded.len(), MAX_PEERS);
        assert!(loaded.contains(&kept));
    }
}
