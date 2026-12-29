// Copyright 2023 Protocol Labs.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

//! Implementation of UPnP port mapping for libp2p.
//!
//! This crate provides a `tokio::Behaviour` which
//! implements the [`libp2p_swarm::NetworkBehaviour`] trait.
//! This struct will automatically try to map the ports externally to internal
//! addresses on the gateway.

#![cfg_attr(docsrs, feature(doc_cfg, doc_auto_cfg))]

#[cfg(feature = "tokio")]
mod behaviour;
#[cfg(feature = "tokio")]
pub mod tokio;

#[cfg(feature = "tokio")]
pub use behaviour::Event;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
#[cfg(any(feature = "tokio", test))]
use std::time::Duration;

/// IAMule patch: the client a router is asked to forward a listen address to,
/// which is the address this PC reaches the router from. A PC with virtual
/// adapters (Hyper-V, WSL) also listens on their private addresses, and a router
/// may accept one of those and then refuse the real one as a conflict.
pub fn internal_client(
    router: std::net::SocketAddr,
    listen: std::net::SocketAddr,
) -> std::net::SocketAddr {
    let reached_from = source_towards(router);
    std::net::SocketAddr::new(reached_from.unwrap_or(listen.ip()), listen.port())
}

/// The address this PC would send to `destination` from.
fn source_towards(destination: std::net::SocketAddr) -> Option<IpAddr> {
    // Connecting a UDP socket only picks the route: nothing is sent.
    std::net::UdpSocket::bind("0.0.0.0:0")
        .and_then(|socket| {
            socket.connect(destination)?;
            socket.local_addr()
        })
        .map(|local| local.ip())
        .ok()
}

/// IAMule patch: one attempt at finding the router.
#[cfg(any(feature = "tokio", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Search {
    /// The address to send the search from.
    pub(crate) bind: SocketAddr,
    /// Where to send it: a router, or the SSDP multicast group.
    pub(crate) to: SocketAddr,
    pub(crate) timeout: Duration,
}

/// A router asked directly answers at once.
#[cfg(any(feature = "tokio", test))]
pub(crate) const DIRECT_TIMEOUT: Duration = Duration::from_secs(3);
#[cfg(any(feature = "tokio", test))]
pub(crate) const MULTICAST_TIMEOUT: Duration = Duration::from_secs(10);

/// IAMule patch: the searches for the router, in order. `lans`: (this PC's
/// address, the router's) per local network. Each router is asked directly first,
/// which needs no multicast at all. A multicast search leaves by whichever
/// interface the OS picks for an unbound socket, which on a PC with virtual
/// adapters or a VPN may not be the one the router is on, so it is sent from each
/// LAN and from the address of the default route before that.
#[cfg(any(feature = "tokio", test))]
pub(crate) fn searches(
    lans: &[(Ipv4Addr, Ipv4Addr)],
    default_route: Option<IpAddr>,
) -> Vec<Search> {
    let multicast = SocketAddr::from(([239, 255, 255, 250], 1900));
    let from = |ip: Ipv4Addr, to, timeout| Search {
        bind: SocketAddr::new(ip.into(), 0),
        to,
        timeout,
    };
    let direct = lans.iter().map(|&(local, router)| {
        let router = SocketAddr::new(router.into(), 1900);
        from(local, router, DIRECT_TIMEOUT)
    });
    let route = match default_route {
        Some(IpAddr::V4(ip)) if ip.is_private() && lans.iter().all(|&(local, _)| local != ip) => {
            Some(ip)
        }
        _ => None,
    };
    let multicasts = lans
        .iter()
        .map(|&(local, _)| local)
        .chain(route)
        .chain([Ipv4Addr::UNSPECIFIED])
        .map(|ip| from(ip, multicast, MULTICAST_TIMEOUT));
    direct.chain(multicasts).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each search as "bind -> to (seconds)".
    fn plan(lans: &[(&str, &str)], route: Option<&str>) -> Vec<String> {
        let lans: Vec<_> = lans
            .iter()
            .map(|(local, router)| (local.parse().unwrap(), router.parse().unwrap()))
            .collect();
        searches(&lans, route.map(|ip| ip.parse().unwrap()))
            .iter()
            .map(|s| format!("{} -> {} ({})", s.bind, s.to, s.timeout.as_secs()))
            .collect()
    }

    #[test]
    fn the_router_is_asked_directly_before_any_multicast() {
        assert_eq!(
            plan(&[("192.168.1.53", "192.168.1.1")], Some("192.168.1.53")),
            [
                "192.168.1.53:0 -> 192.168.1.1:1900 (3)",
                "192.168.1.53:0 -> 239.255.255.250:1900 (10)",
                "0.0.0.0:0 -> 239.255.255.250:1900 (10)",
            ]
        );
    }

    #[test]
    fn a_vpn_on_the_default_route_does_not_hide_the_lan() {
        let got = plan(&[("192.168.1.53", "192.168.1.1")], Some("100.64.0.1"));
        assert_eq!(got[0], "192.168.1.53:0 -> 192.168.1.1:1900 (3)");
        assert!(!got.iter().any(|s| s.starts_with("100.")), "{got:?}");
    }

    #[test]
    fn every_router_is_asked_directly_before_the_first_multicast() {
        let got = plan(
            &[("192.168.1.53", "192.168.1.1"), ("10.0.0.7", "10.0.0.1")],
            None,
        );
        assert_eq!(
            &got[..2],
            [
                "192.168.1.53:0 -> 192.168.1.1:1900 (3)",
                "10.0.0.7:0 -> 10.0.0.1:1900 (3)"
            ]
        );
        assert_eq!(got.len(), 5);
    }

    #[test]
    fn with_no_lan_known_the_search_is_the_one_of_before() {
        assert_eq!(
            plan(&[], Some("192.168.1.53")),
            [
                "192.168.1.53:0 -> 239.255.255.250:1900 (10)",
                "0.0.0.0:0 -> 239.255.255.250:1900 (10)"
            ]
        );
        for route in [Some("100.64.0.1"), Some("8.8.4.4"), None] {
            assert_eq!(plan(&[], route), ["0.0.0.0:0 -> 239.255.255.250:1900 (10)"]);
        }
    }
}
