//! The connection limits, with places of their own for the processes on this
//! PC: strangers filling the others never keep the owner's client out.

use std::collections::HashSet;
use std::convert::Infallible;
use std::task::{Context, Poll};

use libp2p::core::Endpoint;
use libp2p::core::transport::PortUse;
use libp2p::swarm::{
    ConnectionClosed, ConnectionDenied, ConnectionId, DialFailure, FromSwarm, ListenFailure,
    NetworkBehaviour, THandler, THandlerInEvent, THandlerOutEvent, ToSwarm, dummy,
};
use libp2p::{Multiaddr, PeerId, connection_limits};

use crate::nat;

/// Connections with this PC taken past the limits at most: behind a local
/// tunnel or proxy every caller looks local.
const MAX_LOCAL: usize = 64;

pub(crate) struct Limits {
    inner: connection_limits::Behaviour,
    /// The connections with this PC past the limits: the incoming ones, being
    /// established or open, and the outgoing ones that found no place.
    local: HashSet<ConnectionId>,
}

impl Limits {
    pub(crate) fn new(limits: connection_limits::ConnectionLimits) -> Self {
        Self {
            inner: connection_limits::Behaviour::new(limits),
            local: HashSet::new(),
        }
    }

    /// Gives this connection a place, if its other end is on this PC and one is left.
    fn take_local_place(&mut self, id: ConnectionId, local: &Multiaddr, from: &Multiaddr) -> bool {
        // Through a relay the other end is anywhere.
        !nat::is_circuit(local)
            && nat::is_loopback(from)
            && self.local.len() < MAX_LOCAL
            && self.local.insert(id)
    }
}

impl NetworkBehaviour for Limits {
    type ConnectionHandler = dummy::ConnectionHandler;
    type ToSwarm = Infallible;

    fn handle_pending_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        local_addr: &Multiaddr,
        send_back_addr: &Multiaddr,
    ) -> Result<(), ConnectionDenied> {
        if self.take_local_place(connection_id, local_addr, send_back_addr) {
            return Ok(());
        }
        self.inner
            .handle_pending_inbound_connection(connection_id, local_addr, send_back_addr)
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        send_back_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        // Only the place taken while pending: one `inner` counts as pending must
        // reach it, or it is never given back.
        if self.local.contains(&connection_id) {
            return Ok(dummy::ConnectionHandler);
        }
        self.inner.handle_established_inbound_connection(
            connection_id,
            peer,
            local_addr,
            send_back_addr,
        )
    }

    fn handle_pending_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        addresses: &[Multiaddr],
        effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        self.inner.handle_pending_outbound_connection(
            connection_id,
            maybe_peer,
            addresses,
            effective_role,
        )
    }

    fn handle_established_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        role_override: Endpoint,
        port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        // Asked first even for this PC: it gives back the pending place.
        let place = self.inner.handle_established_outbound_connection(
            connection_id,
            peer,
            addr,
            role_override,
            port_use,
        );
        // The node on this PC may have reached its client over every network the
        // PC has, but serves it as its owner only over loopback.
        if place.is_err() && self.take_local_place(connection_id, addr, addr) {
            return Ok(dummy::ConnectionHandler);
        }
        place
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        if let FromSwarm::ConnectionClosed(ConnectionClosed { connection_id, .. })
        | FromSwarm::ListenFailure(ListenFailure { connection_id, .. })
        | FromSwarm::DialFailure(DialFailure { connection_id, .. }) = &event
        {
            self.local.remove(connection_id);
        }
        self.inner.on_swarm_event(event);
    }

    fn on_connection_handler_event(
        &mut self,
        _: PeerId,
        _: ConnectionId,
        event: THandlerOutEvent<Self>,
    ) {
        match event {}
    }

    fn poll(&mut self, _: &mut Context<'_>) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use libp2p::core::ConnectedPoint;
    use libp2p::swarm::behaviour::ConnectionEstablished;

    use super::*;

    fn addr(text: &str) -> Multiaddr {
        text.parse().unwrap()
    }

    #[test]
    fn strangers_filling_the_limits_do_not_keep_this_pc_out() {
        let mut limits = Limits::new(
            connection_limits::ConnectionLimits::default()
                .with_max_pending_incoming(Some(1))
                .with_max_established_incoming(Some(1)),
        );
        let local = addr("/ip4/127.0.0.1/tcp/4664");
        let id = ConnectionId::new_unchecked;
        let pending = |limits: &mut Limits, n, local: &Multiaddr, from: &str| {
            limits
                .handle_pending_inbound_connection(id(n), local, &addr(from))
                .is_ok()
        };
        assert!(pending(&mut limits, 1, &local, "/ip4/192.0.2.1/tcp/1"));
        assert!(!pending(&mut limits, 2, &local, "/ip4/192.0.2.2/tcp/1"));
        assert!(pending(&mut limits, 3, &local, "/ip4/127.0.0.1/tcp/1"));

        let stranger = PeerId::random();
        let endpoint = ConnectedPoint::Listener {
            local_addr: local.clone(),
            send_back_addr: addr("/ip4/192.0.2.1/tcp/1"),
        };
        limits.on_swarm_event(FromSwarm::ConnectionEstablished(ConnectionEstablished {
            peer_id: stranger,
            connection_id: id(1),
            endpoint: &endpoint,
            failed_addresses: &[],
            other_established: 0,
        }));
        let established = |limits: &mut Limits, n, local: &Multiaddr, from: &str| {
            limits
                .handle_established_inbound_connection(id(n), PeerId::random(), local, &addr(from))
                .is_ok()
        };
        assert!(!established(&mut limits, 4, &local, "/ip4/192.0.2.2/tcp/1"));
        assert!(established(&mut limits, 3, &local, "/ip4/127.0.0.1/tcp/1"));
        // Through a relay, the other end is anywhere.
        let circuit = addr(&format!("/ip4/127.0.0.1/tcp/1/p2p/{stranger}/p2p-circuit"));
        assert!(!established(
            &mut limits,
            5,
            &circuit,
            &format!("/p2p/{stranger}")
        ));
    }

    /// A connection counted as a stranger's while pending stays one once
    /// established, even if a place for this PC has been freed meanwhile.
    #[test]
    fn a_local_connection_counted_while_pending_is_not_moved_later() {
        let mut limits = Limits::new(
            connection_limits::ConnectionLimits::default().with_max_pending_incoming(Some(1)),
        );
        let local = addr("/ip4/127.0.0.1/tcp/4664");
        let this_pc = addr("/ip4/127.0.0.1/tcp/1");
        let id = ConnectionId::new_unchecked;
        for n in 0..=MAX_LOCAL {
            limits
                .handle_pending_inbound_connection(id(n), &local, &this_pc)
                .unwrap();
        }
        limits.local.remove(&id(0));
        limits
            .handle_established_inbound_connection(
                id(MAX_LOCAL),
                PeerId::random(),
                &local,
                &this_pc,
            )
            .map(drop)
            .unwrap();
        let stranger = addr("/ip4/192.0.2.1/tcp/1");
        assert!(
            limits
                .handle_pending_inbound_connection(id(MAX_LOCAL + 1), &local, &stranger)
                .is_ok(),
            "its pending place was never given back"
        );
    }

    #[test]
    fn a_peer_with_all_its_connections_is_still_dialed_on_loopback() {
        let mut limits = Limits::new(
            connection_limits::ConnectionLimits::default().with_max_established_per_peer(Some(1)),
        );
        let id = ConnectionId::new_unchecked;
        let peer = PeerId::random();
        let lan = addr("/ip4/192.0.2.1/tcp/1");
        let endpoint = ConnectedPoint::Dialer {
            address: lan.clone(),
            role_override: Endpoint::Dialer,
            port_use: PortUse::Reuse,
        };
        limits.on_swarm_event(FromSwarm::ConnectionEstablished(ConnectionEstablished {
            peer_id: peer,
            connection_id: id(1),
            endpoint: &endpoint,
            failed_addresses: &[],
            other_established: 0,
        }));
        let dialed = |limits: &mut Limits, n, to: &Multiaddr| {
            limits
                .handle_established_outbound_connection(
                    id(n),
                    peer,
                    to,
                    Endpoint::Dialer,
                    PortUse::Reuse,
                )
                .is_ok()
        };
        assert!(!dialed(&mut limits, 2, &lan));
        assert!(dialed(&mut limits, 3, &addr("/ip4/127.0.0.1/tcp/1")));
        // Through a relay, the other end is anywhere.
        let circuit = addr(&format!("/ip4/127.0.0.1/tcp/1/p2p/{peer}/p2p-circuit"));
        assert!(!dialed(&mut limits, 4, &circuit));
    }
}
