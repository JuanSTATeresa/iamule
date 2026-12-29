//! Keeps a node that must stay on the local network off every other address,
//! whether this node dials it or it dials this node.
//!
//! Filtering sits on the transport because every dial goes through it one
//! address at a time, wherever the address came from (a node remembered from
//! an earlier run, one a neighbour told of, identify, the peer table), and a
//! refused address does not take the others of the same peer with it.

use std::collections::HashSet;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use libp2p::Multiaddr;
use libp2p::core::transport::{DialOpts, ListenerId, Transport, TransportError, TransportEvent};
use libp2p::multiaddr::Protocol;

/// Which addresses a node may talk to. `None`: any. `Some`: the local ones and
/// these hosts, which the owner wrote.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reach(Option<Arc<HashSet<String>>>);

/// Whether `addr` names one machine: its first part, and no other before a
/// circuit. TCP connects to the last IP of an address while everything here
/// reads the first, so one with two would pass for what it is not.
pub(crate) fn one_host(addr: &Multiaddr) -> bool {
    let names_a_host = |part: Protocol| {
        matches!(
            part,
            Protocol::Ip4(_)
                | Protocol::Ip6(_)
                | Protocol::Dns(_)
                | Protocol::Dns4(_)
                | Protocol::Dns6(_)
                | Protocol::Dnsaddr(_)
        )
    };
    let mut parts = addr.iter();
    parts.next().is_some_and(names_a_host)
        && !parts
            .take_while(|part| *part != Protocol::P2pCircuit)
            .any(names_a_host)
}

/// The first part of an address, the machine it leads to: `/ip4/1.2.3.4`.
fn host(addr: &Multiaddr) -> Option<String> {
    addr.iter().next().map(|part| part.to_string())
}

/// Whether the address can only lead to this machine or one on its network.
fn is_local(addr: &Multiaddr) -> bool {
    let ip = match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => IpAddr::V4(ip),
        Some(Protocol::Ip6(ip)) => ip.to_canonical(),
        _ => return false,
    };
    match ip {
        IpAddr::V4(ip) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
        IpAddr::V6(ip) => ip.is_loopback() || ip.is_unique_local() || ip.is_unicast_link_local(),
    }
}

/// Whether the address goes through a relay, wherever the relay is.
fn is_circuit(addr: &Multiaddr) -> bool {
    addr.iter().any(|part| part == Protocol::P2pCircuit)
}

impl Reach {
    /// `lan_only`: `None` allows any address; `Some` only the local network and
    /// the hosts of these addresses, which the owner wrote. No relay either:
    /// one on the local network leads out of it.
    pub(crate) fn new(lan_only: Option<&[Multiaddr]>) -> Self {
        Self(lan_only.map(|written| Arc::new(written.iter().filter_map(host).collect())))
    }

    pub(crate) fn allows(&self, addr: &Multiaddr) -> bool {
        let Some(hosts) = &self.0 else { return true };
        !is_circuit(addr)
            && (is_local(addr) || host(addr).is_some_and(|host| hosts.contains(&host)))
    }
}

/// `inner`, but for the addresses `reach` refuses.
pub(crate) struct Guarded<T> {
    pub(crate) inner: T,
    pub(crate) reach: Reach,
}

impl<T: Transport + Unpin> Transport for Guarded<T> {
    type Output = T::Output;
    type Error = T::Error;
    type ListenerUpgrade = T::ListenerUpgrade;
    type Dial = T::Dial;

    fn listen_on(
        &mut self,
        id: ListenerId,
        addr: Multiaddr,
    ) -> Result<(), TransportError<Self::Error>> {
        // Listening through a relay is taking a place on it.
        if self.reach.0.is_some() && is_circuit(&addr) {
            return Err(TransportError::MultiaddrNotSupported(addr));
        }
        self.inner.listen_on(id, addr)
    }

    fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.inner.remove_listener(id)
    }

    fn dial(
        &mut self,
        addr: Multiaddr,
        opts: DialOpts,
    ) -> Result<Self::Dial, TransportError<Self::Error>> {
        // Whatever the mode: an address comes from whoever told it.
        if !one_host(&addr) {
            tracing::debug!(%addr, "not dialed: it does not name one machine");
            return Err(TransportError::MultiaddrNotSupported(addr));
        }
        if !self.reach.allows(&addr) {
            tracing::debug!(%addr, "not dialed: outside the local network");
            return Err(TransportError::MultiaddrNotSupported(addr));
        }
        self.inner.dial(addr, opts)
    }

    fn poll(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<TransportEvent<Self::ListenerUpgrade, Self::Error>> {
        loop {
            match Pin::new(&mut self.inner).poll(cx) {
                // Dropped before the handshake: it never gets a connection.
                Poll::Ready(TransportEvent::Incoming { send_back_addr, .. })
                    if !self.reach.allows(&send_back_addr) =>
                {
                    tracing::debug!(%send_back_addr, "refused: outside the local network");
                }
                event => return event,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io;

    use super::*;

    fn addr(text: &str) -> Multiaddr {
        text.parse().unwrap()
    }

    /// Hands out incoming connections from `from`, one per poll.
    struct Callers(VecDeque<Multiaddr>);

    impl Transport for Callers {
        type Output = ();
        type Error = io::Error;
        type ListenerUpgrade = std::future::Ready<io::Result<()>>;
        type Dial = std::future::Ready<io::Result<()>>;

        fn listen_on(
            &mut self,
            _: ListenerId,
            _: Multiaddr,
        ) -> Result<(), TransportError<io::Error>> {
            Ok(())
        }

        fn remove_listener(&mut self, _: ListenerId) -> bool {
            true
        }

        fn dial(
            &mut self,
            _: Multiaddr,
            _: DialOpts,
        ) -> Result<Self::Dial, TransportError<io::Error>> {
            Ok(std::future::ready(Ok(())))
        }

        fn poll(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
        ) -> Poll<TransportEvent<Self::ListenerUpgrade, io::Error>> {
            match self.0.pop_front() {
                Some(from) => Poll::Ready(TransportEvent::Incoming {
                    listener_id: ListenerId::next(),
                    local_addr: addr("/ip4/192.168.1.2/tcp/4664"),
                    send_back_addr: from,
                    upgrade: std::future::ready(Ok(())),
                }),
                None => Poll::Pending,
            }
        }
    }

    /// The callers `reach` lets in, among `from`.
    fn let_in(reach: Reach, from: &[&str]) -> Vec<Multiaddr> {
        let mut transport = Guarded {
            inner: Callers(from.iter().map(|a| addr(a)).collect()),
            reach,
        };
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let mut seen = Vec::new();
        while let Poll::Ready(TransportEvent::Incoming { send_back_addr, .. }) =
            Pin::new(&mut transport).poll(&mut cx)
        {
            seen.push(send_back_addr);
        }
        seen
    }

    #[test]
    fn on_the_local_network_a_call_from_outside_is_refused() {
        let from = [
            "/ip4/81.2.3.4/tcp/1",
            "/ip4/192.168.1.5/tcp/1",
            "/ip6/2001:db8::7/udp/1/quic-v1",
            "/ip6/fd12::1/udp/1/quic-v1",
            "/ip6/fe80::1/tcp/1",
            "/ip4/10.1.2.3/udp/1/quic-v1",
        ];
        let local = [from[1], from[3], from[4], from[5]].map(addr);
        assert_eq!(let_in(Reach::new(Some(&[])), &from), local);
        assert_eq!(let_in(Reach::new(None), &from).len(), from.len());
    }

    #[test]
    fn only_the_hosts_the_owner_wrote_are_let_in_from_outside() {
        let written = addr("/ip4/81.2.3.4/udp/4664/quic-v1");
        let reach = Reach::new(Some(std::slice::from_ref(&written)));
        let from = [
            "/ip4/81.2.3.4/udp/999/quic-v1",
            "/ip4/81.2.3.5/udp/999/quic-v1",
        ];
        assert_eq!(let_in(reach.clone(), &from), [from[0]].map(addr));
        assert!(reach.allows(&written));
        assert!(!reach.allows(&addr("/dns4/example.org/tcp/1")));
    }

    /// What `reach` answers to a dial of `to`.
    fn dials(reach: Reach, to: &str) -> bool {
        let opts = DialOpts {
            role: libp2p::core::Endpoint::Dialer,
            port_use: libp2p::core::transport::PortUse::Reuse,
        };
        let mut transport = Guarded {
            inner: Callers(VecDeque::new()),
            reach,
        };
        transport.dial(addr(to), opts).is_ok()
    }

    #[test]
    fn an_address_that_names_two_machines_is_never_dialed() {
        let id = libp2p::PeerId::random();
        let two = [
            "/ip4/127.0.0.1/ip4/192.0.2.1/tcp/1",
            "/ip4/127.0.0.1/dns4/example.org/tcp/1",
            "/ip4/192.168.1.1/ip4/8.8.8.8/tcp/1",
            "/ip4/192.168.1.1/dns4/example.org/tcp/1",
            // What AutoNAT makes of an observed address.
            "/ip4/192.0.2.9/ip4/192.168.1.1/tcp/80",
        ];
        let relayed = format!("/ip4/192.0.2.1/tcp/1/p2p/{id}/p2p-circuit/p2p/{id}");
        let one = [
            "/ip4/192.0.2.1/tcp/1".to_string(),
            "/ip4/192.0.2.1/udp/1/quic-v1".to_string(),
            format!("/dnsaddr/bootstrap.libp2p.io/p2p/{id}"),
            format!("/dns4/example.org/tcp/1/p2p/{id}"),
            relayed,
        ];
        for to in two {
            assert!(!dials(Reach::new(None), to), "{to}");
            assert!(!dials(Reach::new(Some(&[])), to), "{to}");
        }
        for to in one {
            assert!(dials(Reach::new(None), &to), "{to}");
        }
        assert!(dials(Reach::new(Some(&[])), "/ip4/192.168.1.5/tcp/1"));
    }
}
