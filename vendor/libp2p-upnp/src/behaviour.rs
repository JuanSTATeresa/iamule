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

#![cfg_attr(docsrs, feature(doc_cfg, doc_auto_cfg))]

use std::{
    collections::{HashMap, VecDeque, hash_map::Entry::Vacant},
    error::Error,
    hash::Hash,
    net::{self, IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use futures::{Future, StreamExt, channel::oneshot};
use futures_timer::Delay;
use igd_next::PortMappingProtocol;
use libp2p_core::{
    Endpoint, Multiaddr, multiaddr,
    transport::{ListenerId, PortUse},
};
use libp2p_swarm::{
    ConnectionDenied, ConnectionId, ExpiredListenAddr, FromSwarm, NetworkBehaviour, NewListenAddr,
    ToSwarm, derive_prelude::PeerId, dummy,
};

use crate::tokio::{Gateway, is_addr_global};

/// HashMap key for port-level mapping state: (protocol, port).
type MappingKey = (PortMappingProtocol, u16);

/// The duration in seconds of a port mapping on the gateway.
const MAPPING_DURATION: u32 = 3600;

/// Ask again this often: a mapping deleted on the router, or lost when it restarts, comes back.
const MAPPING_TIMEOUT: u64 = 300;

/// Maximum number of attempts for a mapping that has never succeeded, and for a removal.
const MAX_RETRY_ATTEMPTS: u32 = 5;

/// Base delay in seconds for exponential backoff (will be multiplied by 2^retry_count).
const BASE_RETRY_DELAY_SECS: u64 = 30;

/// Maximum delay in seconds between retry attempts.
const MAX_RETRY_DELAY_SECS: u64 = 1800;

/// Refusals in a row, with no mapping left working, after which the router is
/// looked for again: it may have a new control URL, or be another one.
const SEARCH_AFTER_REFUSALS: u32 = 3;

/// Wait before sending again a request the gateway task had no room for.
const SEND_RETRY_DELAY: Duration = Duration::from_secs(1);

/// Says the local networks, (this PC's address, the router's), before each search.
pub(crate) type Lans = Arc<dyn Fn() -> Vec<(Ipv4Addr, Ipv4Addr)> + Send + Sync>;

/// How long to wait before asking again after a refusal. A mapping that had
/// succeeded (`renewal`) is never given up, so it must not wait longer than a
/// renewal would.
fn retry_delay(retry_count: u32, renewal: bool) -> Duration {
    let max = if renewal {
        MAPPING_TIMEOUT
    } else {
        MAX_RETRY_DELAY_SECS
    };
    let delay = BASE_RETRY_DELAY_SECS.saturating_mul(2_u64.saturating_pow(retry_count));
    Duration::from_secs(delay.min(max))
}

/// A [`Gateway`] Request.
#[derive(Debug)]
pub(crate) enum GatewayRequest {
    AddMapping { mapping: Mapping, duration: u32 },
    RemoveMapping(Mapping),
}

/// State of an in-flight [`GatewayRequest::AddMapping`] request.
#[derive(Debug)]
enum AddRequestState {
    /// Request has been sent to the gateway, awaiting response.
    AwaitingResponse {
        /// Number of prior failed attempts for this port.
        retry_count: u32,
    },
    /// Previous attempt failed; waiting before retrying.
    Failed {
        /// Number of attempts so far.
        retry_count: u32,
        /// When to retry.
        next_retry: Delay,
    },
}

/// What is known of a listen address, whatever the router of the moment.
#[derive(Debug, Default)]
struct Listened {
    /// Whether it was ever mapped: if so it is never given up.
    mapped: bool,
    /// The last refusal reported.
    refused: Option<String>,
}

/// A [`Gateway`] event.
#[derive(Debug)]
pub(crate) enum GatewayEvent {
    /// Port was successfully mapped.
    Mapped(Mapping),
    /// There was a failure mapping port.
    MapFailure(Mapping, Box<dyn Error + Send + Sync + 'static>),
    /// Port was successfully removed.
    Removed(Mapping),
    /// There was a failure removing the mapped port.
    RemovalFailure(Mapping, Box<dyn Error + Send + Sync + 'static>),
    /// The router's public address changed.
    ExternalAddr(IpAddr),
}

/// Mapping of a Protocol and Port on the gateway.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Mapping {
    pub(crate) listener_id: ListenerId,
    pub(crate) protocol: PortMappingProtocol,
    pub(crate) multiaddr: Multiaddr,
    pub(crate) internal_addr: SocketAddr,
}

impl Mapping {
    /// Given the input gateway address, calculate the
    /// open external `Multiaddr`.
    fn external_addr(&self, gateway_addr: IpAddr) -> Multiaddr {
        let addr = match gateway_addr {
            net::IpAddr::V4(ip) => multiaddr::Protocol::Ip4(ip),
            net::IpAddr::V6(ip) => multiaddr::Protocol::Ip6(ip),
        };
        self.multiaddr
            .replace(0, |_| Some(addr))
            .expect("multiaddr should be valid")
    }
}

/// Current state of the UPnP [`Gateway`].
enum GatewayState {
    Searching(oneshot::Receiver<Result<Gateway, Box<dyn std::error::Error + Send + Sync>>>),
    Available(Gateway),
    /// Why the search failed, and when to search again.
    GatewayNotFound(String, Delay),
    /// When to search again.
    NonRoutableGateway(Delay),
    /// Every mapping was given up: when to search again.
    Refused(Delay),
}

/// The event produced by `Behaviour`.
#[derive(Debug)]
pub enum Event {
    /// The multiaddress is reachable externally.
    NewExternalAddr {
        /// The local listen address that was mapped.
        local_addr: Multiaddr,
        /// The external address that is reachable.
        external_addr: Multiaddr,
    },
    /// The renewal of the multiaddress on the gateway failed.
    ExpiredExternalAddr {
        /// The local listen address that failed to renew.
        local_addr: Multiaddr,
        /// The external address that is no longer reachable.
        external_addr: Multiaddr,
    },
    /// The IGD gateway was not found. It is searched for again, and this is
    /// emitted again only if the reason changes.
    GatewayNotFound,
    /// The Gateway is not exposed directly to the public network. It is searched
    /// for again.
    NonRoutableGateway,
    /// The router refused to map a listen address, for a reason not reported
    /// before. It is asked again: a few times for a new mapping, and for as long
    /// as the address is listened on for one that had succeeded.
    MappingFailed {
        local_addr: Multiaddr,
        error: String,
    },
}

/// A [`NetworkBehaviour`] for UPnP port mapping. Automatically tries to map the external port
/// to an internal address on the gateway on a [`FromSwarm::NewListenAddr`].
pub struct Behaviour {
    /// UPnP interface state.
    state: GatewayState,

    /// Active port mappings on the gateway.
    /// The [`Delay`] is the renewal timeout; when it fires, the mapping is re-registered.
    mappings: HashMap<MappingKey, (Mapping, Delay)>,

    /// In-flight AddMapping requests.
    add_requests: HashMap<Mapping, AddRequestState>,

    /// In-flight RemoveMapping requests.
    /// The value tracks the number of attempts so far.
    remove_requests: HashMap<Mapping, u32>,

    /// Pending behaviour events to be emitted.
    pending_events: VecDeque<ToSwarm<Event, libp2p_swarm::THandlerInEvent<Behaviour>>>,

    /// The local networks, read again before each search.
    lans: Lans,

    /// Every listen address that can be mapped, to ask a router found later.
    listening: HashMap<Mapping, Listened>,

    /// Waits to search again since a mapping last succeeded, for the back-off.
    failed_searches: u32,

    /// Why there was no usable router, as last reported.
    reported: Option<String>,

    /// Whether any mapping ever succeeded: if the router then refuses everything
    /// it is no longer the one to ask.
    has_mapped: bool,
}

impl Default for Behaviour {
    fn default() -> Self {
        Self::searching(Vec::new)
    }
}

impl Behaviour {
    /// Looks for the router of each of `lans`, (this PC's address, the router's)
    /// per local network, before searching by multicast alone. `lans` runs on a
    /// blocking thread before every search: asking the system may take a while.
    pub fn searching(lans: impl Fn() -> Vec<(Ipv4Addr, Ipv4Addr)> + Send + Sync + 'static) -> Self {
        let lans: Lans = Arc::new(lans);
        let search = crate::tokio::search_gateway(lans.clone());
        Self::new(lans, GatewayState::Searching(search))
    }

    fn new(lans: Lans, state: GatewayState) -> Self {
        Self {
            state,
            mappings: Default::default(),
            add_requests: Default::default(),
            remove_requests: Default::default(),
            pending_events: VecDeque::new(),
            lans,
            listening: Default::default(),
            failed_searches: 0,
            reported: None,
            has_mapped: false,
        }
    }

    /// Why no router was found, once `Event::GatewayNotFound` was emitted.
    pub fn search_error(&self) -> Option<&str> {
        match &self.state {
            GatewayState::GatewayNotFound(error, _) => Some(error),
            _ => None,
        }
    }

    fn search(&mut self) {
        self.state = GatewayState::Searching(crate::tokio::search_gateway(self.lans.clone()));
    }

    fn searched(&mut self, result: Result<Gateway, Box<dyn Error + Send + Sync>>) {
        match result {
            Ok(gateway) if is_addr_global(gateway.external_addr) => {
                self.reported = None;
                // What this router refuses is news again, after having said there was none.
                for listened in self.listening.values_mut() {
                    listened.refused = None;
                }
                self.state = GatewayState::Available(gateway);
                let listened: Vec<Mapping> = self.listening.keys().cloned().collect();
                for mapping in listened {
                    let retry_count = match self.add_requests.remove(&mapping) {
                        Some(
                            AddRequestState::AwaitingResponse { retry_count }
                            | AddRequestState::Failed { retry_count, .. },
                        ) => retry_count,
                        None => 0,
                    };
                    self.ask(mapping, retry_count);
                }
            }
            Ok(gateway) => self.off_the_internet(gateway.external_addr),
            Err(err) => {
                tracing::debug!("could not find gateway: {err}");
                let why = err.to_string();
                self.report(&why, Event::GatewayNotFound);
                let retry = self.next_search();
                self.state = GatewayState::GatewayNotFound(why, retry);
            }
        }
    }

    fn off_the_internet(&mut self, address: IpAddr) {
        tracing::debug!(gateway_address=%address, "the gateway is not routable");
        self.report(&address.to_string(), Event::NonRoutableGateway);
        let retry = self.next_search();
        self.state = GatewayState::NonRoutableGateway(retry);
    }

    /// Emits `event` unless `why` there is no usable router was already reported.
    fn report(&mut self, why: &str, event: Event) {
        if self.reported.as_deref() != Some(why) {
            self.reported = Some(why.to_owned());
            self.pending_events.push_back(ToSwarm::GenerateEvent(event));
        }
    }

    fn next_search(&mut self) -> Delay {
        let delay = retry_delay(self.failed_searches, true);
        self.failed_searches = self.failed_searches.saturating_add(1);
        Delay::new(delay)
    }

    /// Asks the router, if there is one, for `mapping`.
    fn ask(&mut self, mapping: Mapping, retry_count: u32) {
        let GatewayState::Available(gateway) = &mut self.state else {
            return;
        };
        if let Err(err) = gateway.sender.try_send(GatewayRequest::AddMapping {
            mapping: mapping.clone(),
            duration: MAPPING_DURATION,
        }) {
            tracing::debug!(
                multiaddress=%mapping.multiaddr,
                "could not request port mapping for multiaddress on the gateway: {}",
                err
            );
            // `renew_mappings` sends it later.
            self.add_requests.insert(
                mapping,
                AddRequestState::Failed {
                    retry_count,
                    next_retry: Delay::new(SEND_RETRY_DELAY),
                },
            );
        } else {
            self.add_requests
                .insert(mapping, AddRequestState::AwaitingResponse { retry_count });
        }
    }

    /// Asks the router to remove `mapping`, after `attempts` failed removals.
    fn unmap(&mut self, mapping: Mapping, attempts: u32) {
        let GatewayState::Available(gateway) = &mut self.state else {
            return;
        };
        if let Err(err) = gateway
            .sender
            .try_send(GatewayRequest::RemoveMapping(mapping.clone()))
        {
            tracing::debug!(
                multiaddress=%mapping.multiaddr,
                "could not request port removal for multiaddress on the gateway: {}",
                err
            );
        } else {
            self.remove_requests.insert(mapping, attempts);
        }
    }

    /// Tells that `mapping` no longer reaches this node at the address `gateway`.
    fn expired(&mut self, mapping: &Mapping, gateway: IpAddr) {
        let external_addr = mapping.external_addr(gateway);
        self.pending_events
            .push_back(ToSwarm::ExternalAddrExpired(external_addr.clone()));
        self.pending_events
            .push_back(ToSwarm::GenerateEvent(Event::ExpiredExternalAddr {
                local_addr: mapping.multiaddr.clone(),
                external_addr,
            }));
    }

    /// Tells that `mapping` reaches this node at the address `gateway`.
    fn confirmed(&mut self, mapping: &Mapping, gateway: IpAddr) {
        let external_addr = mapping.external_addr(gateway);
        self.pending_events
            .push_back(ToSwarm::ExternalAddrConfirmed(external_addr.clone()));
        self.pending_events
            .push_back(ToSwarm::GenerateEvent(Event::NewExternalAddr {
                local_addr: mapping.multiaddr.clone(),
                external_addr,
            }));
    }

    fn on_gateway_event(&mut self, event: GatewayEvent) {
        let GatewayState::Available(gateway) = &mut self.state else {
            return;
        };
        let external = gateway.external_addr;
        match event {
            GatewayEvent::Mapped(mapping) => {
                self.add_requests.remove(&mapping);

                let key = (mapping.protocol, mapping.internal_addr.port());
                let same_port = |m: &Mapping| (m.protocol, m.internal_addr.port()) == key;

                let Some(listened) = self.listening.get_mut(&mapping) else {
                    // It stopped being listened on while the request was in flight.
                    if !self.mappings.contains_key(&key)
                        && !self.listening.keys().any(same_port)
                        && !self.remove_requests.keys().any(same_port)
                    {
                        self.unmap(mapping, 0);
                    }
                    return;
                };
                *listened = Listened {
                    mapped: true,
                    refused: None,
                };
                self.has_mapped = true;
                self.failed_searches = 0;

                if let Vacant(e) = self.mappings.entry(key) {
                    // New mapping or retry success: insert the active entry.
                    e.insert((
                        mapping.clone(),
                        Delay::new(Duration::from_secs(MAPPING_TIMEOUT)),
                    ));
                    tracing::debug!(
                        address=%mapping.internal_addr,
                        protocol=%mapping.protocol,
                        "successfully mapped UPnP for protocol"
                    );
                    self.confirmed(&mapping, external);
                } else {
                    // Renewal: refresh the timeout in-place.
                    if let Some((_, timeout)) = self.mappings.get_mut(&key) {
                        *timeout = Delay::new(Duration::from_secs(MAPPING_TIMEOUT));
                    }
                    tracing::debug!(
                        address=%mapping.internal_addr,
                        protocol=%mapping.protocol,
                        "successfully renewed UPnP mapping for protocol"
                    );
                }
            }
            GatewayEvent::MapFailure(mapping, err) => {
                let retry_count = match self.add_requests.remove(&mapping) {
                    Some(AddRequestState::AwaitingResponse { retry_count }) => retry_count,
                    other => {
                        tracing::debug!(
                            mapping=?mapping,
                            existing_state=?other,
                            "received MapFailure for mapping not in AwaitingResponse state, ignoring"
                        );
                        return;
                    }
                };

                let key = (mapping.protocol, mapping.internal_addr.port());
                let new_retry_count = retry_count.saturating_add(1);
                // The router still holds the mapping of a renewal that failed (its lease is
                // far longer than the wait between renewals): one slow answer does not
                // close the port. Refused again and again, it is taken for gone.
                let was_active = self.mappings.contains_key(&key);
                let gone = was_active && new_retry_count >= SEARCH_AFTER_REFUSALS;
                if gone {
                    self.mappings.remove(&key);
                }

                let error = err.to_string();
                let (mut renewal, mut news) = (was_active, true);
                if let Some(listened) = self.listening.get_mut(&mapping) {
                    listened.mapped |= was_active;
                    renewal = listened.mapped;
                    news = listened.refused.as_ref() != Some(&error);
                    listened.refused = Some(error.clone());
                }

                if renewal || new_retry_count < MAX_RETRY_ATTEMPTS {
                    self.add_requests.insert(
                        mapping.clone(),
                        AddRequestState::Failed {
                            retry_count: new_retry_count,
                            next_retry: Delay::new(retry_delay(retry_count, renewal)),
                        },
                    );
                } else {
                    tracing::warn!(
                        address=%mapping.internal_addr,
                        protocol=%mapping.protocol,
                        "giving up on UPnP mapping after {new_retry_count} attempts"
                    );
                    // In-flight gateway requests entry already removed; leave it
                    // gone.
                }

                tracing::debug!(
                    address=%mapping.internal_addr,
                    protocol=%mapping.protocol,
                    retry_count=%new_retry_count,
                    "failed to map UPnP mapped for protocol: {error}"
                );
                if gone {
                    self.expired(&mapping, external);
                }
                // Nor is it news while the port is still open; it is once it is gone.
                if gone || (news && !was_active) {
                    self.pending_events
                        .push_back(ToSwarm::GenerateEvent(Event::MappingFailed {
                            local_addr: mapping.multiaddr,
                            error,
                        }));
                }
                if (renewal || self.has_mapped)
                    && new_retry_count % SEARCH_AFTER_REFUSALS == 0
                    && self.mappings.is_empty()
                {
                    self.search();
                } else if self.mappings.is_empty() && self.add_requests.is_empty() {
                    // All given up: this router, or one that replaces it, is
                    // searched for after a wait that grows each time.
                    let retry = self.next_search();
                    self.state = GatewayState::Refused(retry);
                }
            }
            GatewayEvent::Removed(mapping) => {
                tracing::debug!(
                    address=%mapping.internal_addr,
                    protocol=%mapping.protocol,
                    "successfully removed UPnP mapping for protocol"
                );
                self.remove_requests.remove(&mapping);
            }
            GatewayEvent::RemovalFailure(mapping, err) => {
                let Some(retry_count) = self.remove_requests.remove(&mapping) else {
                    tracing::warn!(
                        mapping=?mapping,
                        "received RemovalFailure for unknown mapping, ignoring"
                    );
                    return;
                };
                let key = (mapping.protocol, mapping.internal_addr.port());
                let same_port = |m: &Mapping| (m.protocol, m.internal_addr.port()) == key;
                if self.mappings.contains_key(&key) || self.listening.keys().any(same_port) {
                    // The port was asked for again meanwhile, at another address: removing
                    // it now would close it.
                    return;
                }
                let new_retry_count = retry_count + 1;
                if new_retry_count < MAX_RETRY_ATTEMPTS {
                    tracing::debug!(
                        address=%mapping.internal_addr,
                        protocol=%mapping.protocol,
                        retry_count=%new_retry_count,
                        "could not remove UPnP mapping for protocol, retrying: {err}"
                    );
                    self.unmap(mapping, new_retry_count);
                } else {
                    tracing::warn!(
                        address=%mapping.internal_addr,
                        protocol=%mapping.protocol,
                        "giving up on UPnP removal after {new_retry_count} attempts: {err}"
                    );
                    // Entry already removed; leave it gone.
                }
            }
            GatewayEvent::ExternalAddr(address) => {
                if address == external {
                    return;
                }
                let active: Vec<Mapping> = self.mappings.values().map(|(m, _)| m.clone()).collect();
                if is_addr_global(address) {
                    gateway.external_addr = address;
                    for mapping in &active {
                        self.expired(mapping, external);
                        self.confirmed(mapping, address);
                    }
                } else {
                    self.mappings.clear();
                    for mapping in &active {
                        self.expired(mapping, external);
                    }
                    self.off_the_internet(address);
                }
            }
        }
    }
}

impl NetworkBehaviour for Behaviour {
    type ConnectionHandler = dummy::ConnectionHandler;

    type ToSwarm = Event;

    fn handle_established_inbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        _peer: PeerId,
        _local_addr: &Multiaddr,
        _remote_addr: &Multiaddr,
    ) -> Result<libp2p_swarm::THandler<Self>, ConnectionDenied> {
        Ok(dummy::ConnectionHandler)
    }

    fn handle_established_outbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        _peer: PeerId,
        _addr: &Multiaddr,
        _role_override: Endpoint,
        _port_use: PortUse,
    ) -> Result<libp2p_swarm::THandler<Self>, libp2p_swarm::ConnectionDenied> {
        Ok(dummy::ConnectionHandler)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            FromSwarm::NewListenAddr(NewListenAddr {
                listener_id,
                addr: multiaddr,
            }) => {
                let Ok((addr, protocol)) = multiaddr_to_socketaddr_protocol(multiaddr.clone())
                else {
                    tracing::debug!("multiaddress not supported for UPnP {multiaddr}");
                    return;
                };

                let mapping = Mapping {
                    listener_id,
                    protocol,
                    internal_addr: addr,
                    multiaddr: multiaddr.clone(),
                };
                self.listening.entry(mapping.clone()).or_default();

                if self.mappings.contains_key(&(protocol, addr.port())) {
                    tracing::debug!(
                        multiaddress=%multiaddr,
                        "port from multiaddress is already mapped on the gateway"
                    );
                    return;
                }
                self.ask(mapping, 0);
            }
            FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
                listener_id,
                addr: multiaddr,
            }) => {
                let Ok((addr, protocol)) = multiaddr_to_socketaddr_protocol(multiaddr.clone())
                else {
                    tracing::debug!("multiaddress not supported for UPnP {multiaddr}");
                    return;
                };

                let mapping = Mapping {
                    listener_id,
                    protocol,
                    internal_addr: addr,
                    multiaddr: multiaddr.clone(),
                };
                self.listening.remove(&mapping);
                self.add_requests.remove(&mapping);
                if let GatewayState::Available(gateway) = &self.state
                    && let external = gateway.external_addr
                    && let Some((mapping, _timeout)) =
                        self.mappings.remove(&(protocol, addr.port()))
                {
                    // Mappings are one per protocol and port, so no other one
                    // provides this external address.
                    self.expired(&mapping, external);
                    let key = (mapping.protocol, mapping.internal_addr.port());
                    self.unmap(mapping, 0);
                    // The port may still be listened on at another address.
                    let other = self
                        .listening
                        .keys()
                        .find(|m| (m.protocol, m.internal_addr.port()) == key)
                        .cloned();
                    if let Some(other) = other {
                        self.ask(other, 0);
                    }
                }
            }
            _ => {}
        }
    }

    fn on_connection_handler_event(
        &mut self,
        _peer_id: PeerId,
        _connection_id: ConnectionId,
        event: libp2p_swarm::THandlerOutEvent<Self>,
    ) {
        libp2p_core::util::unreachable(event)
    }

    #[tracing::instrument(level = "trace", name = "NetworkBehaviour::poll", skip(self, cx))]
    fn poll(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<ToSwarm<Self::ToSwarm, libp2p_swarm::THandlerInEvent<Self>>> {
        // Loop through the gateway state so that if it changes from `Searching` to `Available`
        // we poll the pending mapping requests.
        loop {
            // If there are pending addresses to be emitted we emit them.
            if let Some(event) = self.pending_events.pop_front() {
                return Poll::Ready(event);
            }

            match self.state {
                GatewayState::Searching(ref mut fut) => match Pin::new(fut).poll(cx) {
                    // An error here means the sender was dropped, typically on shutdown.
                    Poll::Ready(result) => {
                        self.searched(result.unwrap_or_else(|err| Err(err.into())));
                    }
                    Poll::Pending => return Poll::Pending,
                },
                GatewayState::Available(ref mut gateway) => {
                    // Poll pending mapping requests.
                    if let Poll::Ready(Some(event)) = gateway.receiver.poll_next_unpin(cx) {
                        self.on_gateway_event(event);
                        continue;
                    }

                    // Renew expired and request inactive mappings.
                    renew_mappings(&mut self.mappings, &mut self.add_requests, gateway, cx);
                    return Poll::Pending;
                }
                GatewayState::GatewayNotFound(_, ref mut retry)
                | GatewayState::NonRoutableGateway(ref mut retry)
                | GatewayState::Refused(ref mut retry) => {
                    if Pin::new(retry).poll(cx).is_pending() {
                        return Poll::Pending;
                    }
                    self.search();
                }
            }
        }
    }
}

/// Renew expiring active mappings and retry failed ones.
fn renew_mappings(
    mappings: &mut HashMap<MappingKey, (Mapping, Delay)>,
    add_requests: &mut HashMap<Mapping, AddRequestState>,
    gateway: &mut Gateway,
    cx: &mut Context<'_>,
) {
    for (mapping, timeout) in mappings.values_mut() {
        // Skip if a request for this mapping is already in-flight.
        if add_requests.contains_key(mapping) {
            continue;
        }
        if Pin::new(timeout).poll(cx).is_ready() {
            if let Err(err) = gateway.sender.try_send(GatewayRequest::AddMapping {
                mapping: mapping.clone(),
                duration: MAPPING_DURATION,
            }) {
                tracing::debug!(
                    multiaddress=%mapping.multiaddr,
                    "could not request port mapping for multiaddress on the gateway: {}",
                    err
                );
            } else {
                add_requests.insert(
                    mapping.clone(),
                    AddRequestState::AwaitingResponse { retry_count: 0 },
                );
            }
        }
    }

    // Retry failed mappings whose back-off delay has elapsed.
    let to_retry: Vec<Mapping> = add_requests
        .iter_mut()
        .filter_map(|(mapping, state)| {
            if let AddRequestState::Failed { next_retry, .. } = state
                && Pin::new(next_retry).poll(cx).is_ready()
            {
                return Some(mapping.clone());
            }
            None
        })
        .collect();
    for mapping in to_retry {
        if let Some(AddRequestState::Failed { retry_count, .. }) = add_requests.remove(&mapping) {
            if let Err(err) = gateway.sender.try_send(GatewayRequest::AddMapping {
                mapping: mapping.clone(),
                duration: MAPPING_DURATION,
            }) {
                tracing::debug!(
                    multiaddress=%mapping.multiaddr,
                    retry_count=%retry_count,
                    "could not retry port mapping for multiaddress on the gateway: {}",
                    err
                );
                let mut next_retry = Delay::new(SEND_RETRY_DELAY);
                // Not ready yet: polled to be woken when it is.
                let _ = Pin::new(&mut next_retry).poll(cx);
                add_requests.insert(
                    mapping,
                    AddRequestState::Failed {
                        retry_count,
                        next_retry,
                    },
                );
            } else {
                add_requests.insert(mapping, AddRequestState::AwaitingResponse { retry_count });
            }
        }
    }
}

/// Extracts a [`SocketAddrV4`] and [`PortMappingProtocol`] from a given [`Multiaddr`].
///
/// Fails if the given [`Multiaddr`] does not begin with an IP
/// protocol encapsulating a TCP or UDP port.
fn multiaddr_to_socketaddr_protocol(
    addr: Multiaddr,
) -> Result<(SocketAddr, PortMappingProtocol), ()> {
    let mut iter = addr.into_iter();
    match iter.next() {
        // Idg only supports Ipv4.
        Some(multiaddr::Protocol::Ip4(ipv4)) if ipv4.is_private() => match iter.next() {
            Some(multiaddr::Protocol::Tcp(port)) => {
                return Ok((
                    SocketAddr::V4(SocketAddrV4::new(ipv4, port)),
                    PortMappingProtocol::TCP,
                ));
            }
            Some(multiaddr::Protocol::Udp(port)) => {
                return Ok((
                    SocketAddr::V4(SocketAddrV4::new(ipv4, port)),
                    PortMappingProtocol::UDP,
                ));
            }
            _ => {}
        },
        _ => {}
    }
    Err(())
}

#[cfg(test)]
mod tests {
    use std::{io::Error, net::Ipv4Addr, task::Waker};

    use futures::channel::mpsc;

    use super::*;

    /// A gateway with public address `external`, and the two ends a test holds.
    fn gateway(
        external: &str,
    ) -> (
        Gateway,
        mpsc::Sender<GatewayEvent>,
        mpsc::Receiver<GatewayRequest>,
    ) {
        let (req_tx, req_rx) = mpsc::channel(10);
        let (event_tx, event_rx) = mpsc::channel(10);
        let gateway = Gateway {
            sender: req_tx,
            receiver: event_rx,
            external_addr: external.parse().unwrap(),
        };
        (gateway, event_tx, req_rx)
    }

    fn build_behaviour_with_gateway() -> (
        Behaviour,
        mpsc::Sender<GatewayEvent>,
        mpsc::Receiver<GatewayRequest>,
    ) {
        // Any address that passes is_addr_global().
        let (gateway, event_tx, req_rx) = gateway("1.1.1.1");
        (
            Behaviour::new(Arc::new(Vec::new), GatewayState::Available(gateway)),
            event_tx,
            req_rx,
        )
    }

    fn build_mapping(listener_id: ListenerId, ip: Ipv4Addr, port: u16) -> Mapping {
        let multiaddr: Multiaddr = format!("/ip4/{ip}/tcp/{port}").parse().unwrap();
        Mapping {
            listener_id,
            protocol: PortMappingProtocol::TCP,
            internal_addr: SocketAddr::new(IpAddr::V4(ip), port),
            multiaddr,
        }
    }

    fn drain_poll(behaviour: &mut Behaviour, cx: &mut Context<'_>) {
        loop {
            if behaviour.poll(cx).is_pending() {
                break;
            }
        }
    }

    /// A new listen address is mapped on the gateway, then the listener expires and
    /// the mapping is removed.
    #[test]
    fn new_mapping_then_removed() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let listener_id = ListenerId::next();
        let ip: Ipv4Addr = "192.168.1.100".parse().unwrap();
        let port = 9000u16;

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        // NewListenAddr fires → AddMapping enqueued to the gateway.
        let addr: Multiaddr = format!("/ip4/{ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id,
            addr: &addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::AddMapping { .. }))
        ));

        // The gateway confirms the mapping → Active.
        let mapping = build_mapping(listener_id, ip, port);
        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);
        assert!(
            behaviour
                .mappings
                .contains_key(&(PortMappingProtocol::TCP, port))
        );

        // The listener expires → RemoveMapping enqueued to the gateway.
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id,
            addr: &addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::RemoveMapping(_)))
        ));

        // The gateway confirms the removal → mappings cleared.
        event_tx
            .try_send(GatewayEvent::Removed(mapping))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);
        assert!(behaviour.mappings.is_empty());
        assert!(behaviour.add_requests.is_empty());
        assert!(behaviour.remove_requests.is_empty());
    }

    /// A new listen address is requested to be mapped, but the gateway returns MapFailure.
    #[test]
    fn new_mapping_map_failure() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let listener_id = ListenerId::next();
        let ip: Ipv4Addr = "192.168.1.100".parse().unwrap();
        let port = 9000u16;

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        // NewListenAddr fires → AddMapping enqueued to the gateway.
        let addr: Multiaddr = format!("/ip4/{ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id,
            addr: &addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::AddMapping { .. }))
        ));

        // The gateway returns MapFailure → Failed state.
        let mapping = build_mapping(listener_id, ip, port);
        event_tx
            .try_send(GatewayEvent::MapFailure(
                mapping.clone(),
                Box::new(Error::other("mock failure")),
            ))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);
        assert!(behaviour.mappings.is_empty());
        assert!(matches!(
            behaviour.add_requests.get(&mapping),
            Some(AddRequestState::Failed { retry_count: 1, .. })
        ));
    }

    /// Tests that mapping state and in-flight gateway requests are managed correctly
    /// when a network interface changes (e.g. Wi-Fi → Ethernet): ExpiredListenAddr
    /// for the old address is followed by NewListenAddr for the new address on the
    /// same listener, then the gateway confirms removal of the old mapping and
    /// reports that mapping the new address failed.
    #[test]
    fn network_interface_change() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let listener_id = ListenerId::next();
        let old_ip: Ipv4Addr = "192.168.1.100".parse().unwrap();
        let new_ip: Ipv4Addr = "10.0.0.5".parse().unwrap();
        let port = 9000u16;

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        // The port is already actively mapped on the gateway for old_ip.
        let old_mapping = build_mapping(listener_id, old_ip, port);
        behaviour.mappings.insert(
            (old_mapping.protocol, old_mapping.internal_addr.port()),
            (
                old_mapping.clone(),
                Delay::new(Duration::from_secs(MAPPING_TIMEOUT)),
            ),
        );

        // The old interface goes away.
        let old_addr: Multiaddr = format!("/ip4/{old_ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id,
            addr: &old_addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::RemoveMapping(_)))
        ));

        // The new interface comes up.
        let new_addr: Multiaddr = format!("/ip4/{new_ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id,
            addr: &new_addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::AddMapping { .. }))
        ));

        // The gateway confirms the removal of old_ip's mapping.
        event_tx
            .try_send(GatewayEvent::Removed(old_mapping))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);

        // The gateway reports that mapping new_ip failed.
        let new_mapping = build_mapping(listener_id, new_ip, port);
        event_tx
            .try_send(GatewayEvent::MapFailure(
                new_mapping,
                Box::new(Error::other("mock failure")),
            ))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);

        assert!(behaviour.mappings.is_empty());
        let new_mapping = build_mapping(listener_id, new_ip, port);
        assert!(matches!(
            behaviour.add_requests.get(&new_mapping),
            Some(AddRequestState::Failed { retry_count: 1, .. })
        ));
    }

    /// Tests that mapping state and in-flight gateway requests are managed correctly
    /// when a network interface changes and the gateway successfully maps the new address:
    /// the new mapping becomes active after the old one is removed.
    #[test]
    fn network_interface_change_new_mapping_established() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let listener_id = ListenerId::next();
        let old_ip: Ipv4Addr = "192.168.1.100".parse().unwrap();
        let new_ip: Ipv4Addr = "10.0.0.5".parse().unwrap();
        let port = 9000u16;

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        // The port is already actively mapped on the gateway for old_ip.
        let old_mapping = build_mapping(listener_id, old_ip, port);
        behaviour.mappings.insert(
            (old_mapping.protocol, old_mapping.internal_addr.port()),
            (
                old_mapping.clone(),
                Delay::new(Duration::from_secs(MAPPING_TIMEOUT)),
            ),
        );

        // The old interface goes away.
        let old_addr: Multiaddr = format!("/ip4/{old_ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id,
            addr: &old_addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::RemoveMapping(_)))
        ));

        // The new interface comes up.
        let new_addr: Multiaddr = format!("/ip4/{new_ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id,
            addr: &new_addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::AddMapping { .. }))
        ));

        // The gateway confirms the removal of old_ip's mapping.
        event_tx
            .try_send(GatewayEvent::Removed(old_mapping))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);

        // The gateway successfully maps new_ip.
        let new_mapping = build_mapping(listener_id, new_ip, port);
        event_tx
            .try_send(GatewayEvent::Mapped(new_mapping.clone()))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);

        assert_eq!(
            behaviour
                .mappings
                .get(&(PortMappingProtocol::TCP, port))
                .map(|(m, _)| m),
            Some(&new_mapping)
        );
        assert!(behaviour.add_requests.is_empty());
        assert!(behaviour.remove_requests.is_empty());
    }

    /// Tests that mapping state and in-flight gateway requests are managed correctly
    /// when a listener with multiple addresses (same port, different IPs) is closed:
    /// ExpiredListenAddr fires once per address on the same listener, but only the
    /// first one triggers a RemoveMapping request since only one port mapping can be
    /// active on the gateway at a time.
    #[test]
    fn listener_with_multiple_addresses() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let listener_id = ListenerId::next();
        let first_ip: Ipv4Addr = "192.168.1.100".parse().unwrap();
        let second_ip: Ipv4Addr = "10.0.0.5".parse().unwrap();
        let port = 9000u16;

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        // The port is already actively mapped on the gateway for first_ip.
        let mapping = build_mapping(listener_id, first_ip, port);
        behaviour.mappings.insert(
            (mapping.protocol, mapping.internal_addr.port()),
            (
                mapping.clone(),
                Delay::new(Duration::from_secs(MAPPING_TIMEOUT)),
            ),
        );

        // ExpiredListenAddr fires for the first address → RemoveMapping enqueued.
        let first_addr: Multiaddr = format!("/ip4/{first_ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id,
            addr: &first_addr,
        }));
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::RemoveMapping(_)))
        ));

        // ExpiredListenAddr fires for the second address on the same listener.
        // The port is already being removed, so no additional gateway request is sent.
        let second_addr: Multiaddr = format!("/ip4/{second_ip}/tcp/{port}").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id,
            addr: &second_addr,
        }));
        assert!(matches!(req_rx.poll_next_unpin(&mut cx), Poll::Pending));

        // The gateway confirms the removal.
        event_tx
            .try_send(GatewayEvent::Removed(mapping))
            .expect("channel should have capacity");
        drain_poll(&mut behaviour, &mut cx);

        assert!(behaviour.mappings.is_empty());
        assert!(behaviour.add_requests.is_empty());
        assert!(behaviour.remove_requests.is_empty());
    }

    /// Every event the behaviour has ready.
    fn events(behaviour: &mut Behaviour, cx: &mut Context<'_>) -> Vec<Event> {
        let mut events = Vec::new();
        while let Poll::Ready(to_swarm) = behaviour.poll(cx) {
            if let ToSwarm::GenerateEvent(event) = to_swarm {
                events.push(event);
            }
        }
        events
    }

    #[test]
    fn a_refused_mapping_is_reported() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let listener_id = ListenerId::next();
        let ip: Ipv4Addr = "192.168.1.100".parse().unwrap();
        let mut cx = Context::from_waker(Waker::noop());

        let addr: Multiaddr = format!("/ip4/{ip}/tcp/9000").parse().unwrap();
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id,
            addr: &addr,
        }));
        assert!(req_rx.poll_next_unpin(&mut cx).is_ready());

        event_tx
            .try_send(GatewayEvent::MapFailure(
                build_mapping(listener_id, ip, 9000),
                Box::new(Error::other("mock failure")),
            ))
            .unwrap();
        let events = events(&mut behaviour, &mut cx);
        assert!(
            matches!(&events[..], [Event::MappingFailed { local_addr, error }]
                if *local_addr == addr && error.contains("mock failure")),
            "{events:?}"
        );
    }

    #[test]
    fn a_router_found_again_that_refuses_the_same_is_reported_again() {
        let (mut behaviour, _event_tx, _req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        behaviour.listening.insert(
            mapping.clone(),
            Listened {
                mapped: false,
                refused: Some("mock failure".into()),
            },
        );
        let mut cx = Context::from_waker(Waker::noop());
        let (found, mut event_tx, _requests) = gateway("1.1.1.1");
        behaviour.searched(Ok(found));
        event_tx
            .try_send(GatewayEvent::MapFailure(
                mapping,
                Box::new(Error::other("mock failure")),
            ))
            .unwrap();
        let events = events(&mut behaviour, &mut cx);
        assert!(
            matches!(&events[..], [Event::MappingFailed { .. }]),
            "{events:?}"
        );
    }

    #[test]
    fn a_renewal_that_fails_once_keeps_the_port_open() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = renewing(&mut behaviour, &mut req_rx);
        let mut cx = Context::from_waker(Waker::noop());
        event_tx
            .try_send(GatewayEvent::MapFailure(
                mapping.clone(),
                Box::new(Error::other("timed out")),
            ))
            .unwrap();
        assert!(events(&mut behaviour, &mut cx).is_empty());
        assert!(behaviour.mappings.contains_key(&(mapping.protocol, 9000)));
        assert!(matches!(
            behaviour.add_requests.get(&mapping),
            Some(AddRequestState::Failed { retry_count: 1, .. })
        ));
    }

    #[test]
    fn a_failed_removal_is_not_repeated_over_a_port_wanted_again() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mut cx = Context::from_waker(Waker::noop());
        let listener_id = ListenerId::next();
        let old = build_mapping(listener_id, Ipv4Addr::new(192, 168, 1, 100), 9000);
        let new = build_mapping(listener_id, Ipv4Addr::new(192, 168, 1, 101), 9000);
        behaviour
            .listening
            .insert(new.clone(), Listened::default());
        behaviour.remove_requests.insert(old.clone(), 0);
        event_tx
            .try_send(GatewayEvent::RemovalFailure(
                old.clone(),
                Box::new(Error::other("timed out")),
            ))
            .unwrap();
        events(&mut behaviour, &mut cx);
        assert!(req_rx.poll_next_unpin(&mut cx).is_pending());
        assert!(behaviour.remove_requests.is_empty());

        // Nobody listens on the port any more: the removal is repeated.
        behaviour.listening.clear();
        behaviour.remove_requests.insert(old.clone(), 0);
        event_tx
            .try_send(GatewayEvent::RemovalFailure(
                old,
                Box::new(Error::other("timed out")),
            ))
            .unwrap();
        events(&mut behaviour, &mut cx);
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::RemoveMapping(_)))
        ));
    }

    #[test]
    fn a_renewal_refused_again_and_again_is_reported_after_the_address_expires() {
        let (mut behaviour, mut event_tx, _req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        let mut cx = Context::from_waker(Waker::noop());
        behaviour.mappings.insert(
            (mapping.protocol, 9000),
            (
                mapping.clone(),
                Delay::new(Duration::from_secs(MAPPING_TIMEOUT)),
            ),
        );
        // Another mapping still works, so the router is not looked for again.
        let other = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9001);
        behaviour.mappings.insert(
            (other.protocol, 9001),
            (other, Delay::new(Duration::from_secs(MAPPING_TIMEOUT))),
        );
        behaviour.add_requests.insert(
            mapping.clone(),
            AddRequestState::AwaitingResponse {
                retry_count: SEARCH_AFTER_REFUSALS - 1,
            },
        );

        event_tx
            .try_send(GatewayEvent::MapFailure(
                mapping,
                Box::new(Error::other("mock failure")),
            ))
            .unwrap();
        let events = events(&mut behaviour, &mut cx);
        assert!(
            matches!(
                &events[..],
                [
                    Event::ExpiredExternalAddr { .. },
                    Event::MappingFailed { .. }
                ]
            ),
            "{events:?}"
        );
    }

    #[test]
    fn a_mapping_is_asked_for_again_when_its_timer_ends() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        let mut cx = Context::from_waker(Waker::noop());
        behaviour.mappings.insert(
            (mapping.protocol, 9000),
            (mapping.clone(), Delay::new(Duration::ZERO)),
        );
        behaviour
            .listening
            .insert(mapping.clone(), Listened::default());
        std::thread::sleep(Duration::from_millis(20));
        assert!(events(&mut behaviour, &mut cx).is_empty());
        assert!(matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::AddMapping { mapping: asked, duration: 3600 }))
                if asked == mapping
        ));

        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .unwrap();
        assert!(events(&mut behaviour, &mut cx).is_empty());
        assert!(behaviour.mappings.contains_key(&(mapping.protocol, 9000)));
        assert!(behaviour.add_requests.is_empty());
    }

    #[test]
    fn a_vanished_mapping_is_back_within_five_minutes() {
        assert_eq!(MAPPING_TIMEOUT, 300);
        assert_eq!(MAPPING_DURATION, 3600);
    }

    /// Refuses the request in flight for `mapping`, then lets its back-off elapse.
    /// Returns whether the mapping was asked for again.
    fn refuse_and_wait(
        behaviour: &mut Behaviour,
        event_tx: &mut mpsc::Sender<GatewayEvent>,
        req_rx: &mut mpsc::Receiver<GatewayRequest>,
        mapping: &Mapping,
    ) -> bool {
        let mut cx = Context::from_waker(Waker::noop());
        event_tx
            .try_send(GatewayEvent::MapFailure(
                mapping.clone(),
                Box::new(Error::other("mock failure")),
            ))
            .unwrap();
        events(behaviour, &mut cx);
        if let Some(AddRequestState::Failed { next_retry, .. }) =
            behaviour.add_requests.get_mut(mapping)
        {
            *next_retry = Delay::new(Duration::ZERO);
        }
        std::thread::sleep(Duration::from_millis(20));
        events(behaviour, &mut cx);
        matches!(
            req_rx.poll_next_unpin(&mut cx),
            Poll::Ready(Some(GatewayRequest::AddMapping { .. }))
        )
    }

    /// A mapping that had succeeded and whose renewal has just been asked for.
    fn renewing(behaviour: &mut Behaviour, req_rx: &mut mpsc::Receiver<GatewayRequest>) -> Mapping {
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        let mut cx = Context::from_waker(Waker::noop());
        behaviour
            .listening
            .insert(mapping.clone(), Listened::default());
        behaviour.mappings.insert(
            (mapping.protocol, 9000),
            (mapping.clone(), Delay::new(Duration::ZERO)),
        );
        std::thread::sleep(Duration::from_millis(20));
        events(behaviour, &mut cx);
        assert!(req_rx.poll_next_unpin(&mut cx).is_ready());
        mapping
    }

    #[test]
    fn a_renewal_is_never_given_up() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = renewing(&mut behaviour, &mut req_rx);
        // Another mapping still works, so the router is not looked for again.
        let other = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9001);
        behaviour.mappings.insert(
            (other.protocol, 9001),
            (other, Delay::new(Duration::from_secs(MAPPING_TIMEOUT))),
        );
        for attempt in 1..=20 {
            assert!(
                refuse_and_wait(&mut behaviour, &mut event_tx, &mut req_rx, &mapping),
                "given up after {attempt} refusals"
            );
        }

        // The router comes back: the mapping is active again.
        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .unwrap();
        events(&mut behaviour, &mut Context::from_waker(Waker::noop()));
        assert!(behaviour.mappings.contains_key(&(mapping.protocol, 9000)));
        assert!(behaviour.add_requests.is_empty());
    }

    #[test]
    fn a_mapping_that_never_succeeded_is_given_up() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id: mapping.listener_id,
            addr: &mapping.multiaddr,
        }));
        assert!(
            req_rx
                .poll_next_unpin(&mut Context::from_waker(Waker::noop()))
                .is_ready()
        );
        let asked = (1..=20)
            .take_while(|_| refuse_and_wait(&mut behaviour, &mut event_tx, &mut req_rx, &mapping))
            .count();
        assert_eq!(asked, MAX_RETRY_ATTEMPTS as usize - 1);
        assert!(behaviour.add_requests.is_empty());
    }

    #[test]
    fn an_expired_listen_address_is_not_retried() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = renewing(&mut behaviour, &mut req_rx);
        assert!(refuse_and_wait(
            &mut behaviour,
            &mut event_tx,
            &mut req_rx,
            &mapping
        ));
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id: mapping.listener_id,
            addr: &mapping.multiaddr,
        }));
        assert!(behaviour.add_requests.is_empty());
    }

    #[test]
    fn renewals_are_retried_at_least_every_five_minutes() {
        let secs = |retry_count, renewal| retry_delay(retry_count, renewal).as_secs();
        assert_eq!(
            [secs(0, true), secs(3, true), secs(4, true)],
            [30, 240, 300]
        );
        assert_eq!(secs(u32::MAX, true), 300);
        assert_eq!([secs(3, false), secs(10, false)], [240, 1800]);
    }

    fn listen(behaviour: &mut Behaviour, mapping: &Mapping) {
        behaviour.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id: mapping.listener_id,
            addr: &mapping.multiaddr,
        }));
    }

    fn expire(behaviour: &mut Behaviour, mapping: &Mapping) {
        behaviour.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id: mapping.listener_id,
            addr: &mapping.multiaddr,
        }));
    }

    /// The requests sent to the gateway and not read yet.
    fn requests(req_rx: &mut mpsc::Receiver<GatewayRequest>) -> Vec<GatewayRequest> {
        let mut cx = Context::from_waker(Waker::noop());
        let mut requests = Vec::new();
        while let Poll::Ready(Some(request)) = req_rx.poll_next_unpin(&mut cx) {
            requests.push(request);
        }
        requests
    }

    #[test]
    fn a_reply_for_an_address_that_is_gone_is_removed_from_the_router() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &mapping);
        requests(&mut req_rx);

        expire(&mut behaviour, &mapping);
        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .unwrap();
        assert!(events(&mut behaviour, &mut Context::from_waker(Waker::noop())).is_empty());
        assert!(behaviour.mappings.is_empty());
        assert!(matches!(
            &requests(&mut req_rx)[..],
            [GatewayRequest::RemoveMapping(removed)] if *removed == mapping
        ));
    }

    /// Makes the search in progress end with `result`.
    fn searched(behaviour: &mut Behaviour, result: Result<Gateway, &str>) -> Vec<Event> {
        let (sender, receiver) = oneshot::channel();
        behaviour.state = GatewayState::Searching(receiver);
        assert!(sender.send(result.map_err(Into::into)).is_ok());
        events(behaviour, &mut Context::from_waker(Waker::noop()))
    }

    /// A runtime that is never driven: a search started in it stays pending and
    /// sends nothing to any network.
    fn idle_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
    }

    /// Ends the wait before the next search, which must then start.
    fn search_again_now(behaviour: &mut Behaviour) {
        match &mut behaviour.state {
            GatewayState::GatewayNotFound(_, retry)
            | GatewayState::NonRoutableGateway(retry)
            | GatewayState::Refused(retry) => *retry = Delay::new(Duration::ZERO),
            _ => panic!("not waiting to search again"),
        }
        std::thread::sleep(Duration::from_millis(20));
        events(behaviour, &mut Context::from_waker(Waker::noop()));
        assert!(matches!(behaviour.state, GatewayState::Searching(_)));
    }

    #[test]
    fn a_router_not_found_is_searched_again_and_the_addresses_are_kept() {
        let runtime = idle_runtime();
        let _guard = runtime.enter();
        let (mut behaviour, _event_tx, _req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);

        let found = searched(&mut behaviour, Err("no network"));
        assert!(matches!(&found[..], [Event::GatewayNotFound]));
        // Listened on while there is no router.
        listen(&mut behaviour, &mapping);
        search_again_now(&mut behaviour);
        // The same reason is not reported twice.
        assert!(searched(&mut behaviour, Err("no network")).is_empty());
        search_again_now(&mut behaviour);
        let found = searched(&mut behaviour, Err("no answer"));
        assert!(matches!(&found[..], [Event::GatewayNotFound]));
        search_again_now(&mut behaviour);

        let (router, _event_tx, mut req_rx) = gateway("1.1.1.1");
        assert!(searched(&mut behaviour, Ok(router)).is_empty());
        assert!(matches!(
            &requests(&mut req_rx)[..],
            [GatewayRequest::AddMapping { mapping: asked, .. }] if *asked == mapping
        ));
    }

    #[test]
    fn a_router_off_the_internet_is_searched_again() {
        let runtime = idle_runtime();
        let _guard = runtime.enter();
        let (mut behaviour, _event_tx, _req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &mapping);

        let found = searched(&mut behaviour, Ok(gateway("10.0.0.2").0));
        assert!(matches!(&found[..], [Event::NonRoutableGateway]));
        search_again_now(&mut behaviour);
        assert!(searched(&mut behaviour, Ok(gateway("10.0.0.2").0)).is_empty());
        search_again_now(&mut behaviour);
        let (router, _event_tx, mut req_rx) = gateway("1.1.1.1");
        assert!(searched(&mut behaviour, Ok(router)).is_empty());
        assert_eq!(requests(&mut req_rx).len(), 1);
    }

    #[test]
    fn refused_renewals_make_the_router_be_searched_again() {
        let runtime = idle_runtime();
        let _guard = runtime.enter();
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = renewing(&mut behaviour, &mut req_rx);
        for _ in 1..SEARCH_AFTER_REFUSALS {
            assert!(refuse_and_wait(
                &mut behaviour,
                &mut event_tx,
                &mut req_rx,
                &mapping
            ));
        }
        refuse_and_wait(&mut behaviour, &mut event_tx, &mut req_rx, &mapping);
        assert!(matches!(behaviour.state, GatewayState::Searching(_)));

        // The router that now answers is asked for the mapping.
        let (router, mut event_tx, mut req_rx) = gateway("1.1.1.1");
        assert!(searched(&mut behaviour, Ok(router)).is_empty());
        assert_eq!(requests(&mut req_rx).len(), 1);
        // Still a mapping that had succeeded: it is not given up.
        for _ in 0..MAX_RETRY_ATTEMPTS {
            if matches!(behaviour.state, GatewayState::Searching(_)) {
                let (router, tx, rx) = gateway("1.1.1.1");
                (event_tx, req_rx) = (tx, rx);
                searched(&mut behaviour, Ok(router));
                requests(&mut req_rx);
            }
            refuse_and_wait(&mut behaviour, &mut event_tx, &mut req_rx, &mapping);
        }
        assert!(behaviour.add_requests.contains_key(&mapping));
    }

    #[test]
    fn a_refusal_is_reported_when_its_reason_changes() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &mapping);

        let mut refused = |behaviour: &mut Behaviour, why: &str| {
            behaviour.add_requests.insert(
                mapping.clone(),
                AddRequestState::AwaitingResponse { retry_count: 0 },
            );
            event_tx
                .try_send(GatewayEvent::MapFailure(
                    mapping.clone(),
                    Box::new(Error::other(why.to_owned())),
                ))
                .unwrap();
            events(behaviour, &mut Context::from_waker(Waker::noop())).len()
        };
        assert_eq!(refused(&mut behaviour, "conflict"), 1);
        assert_eq!(refused(&mut behaviour, "conflict"), 0);
        assert_eq!(refused(&mut behaviour, "not allowed"), 1);
        requests(&mut req_rx);
    }

    #[test]
    fn a_new_network_the_old_router_refuses_makes_it_be_searched_again() {
        let runtime = idle_runtime();
        let _guard = runtime.enter();
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let old = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &old);
        event_tx
            .try_send(GatewayEvent::Mapped(old.clone()))
            .unwrap();
        events(&mut behaviour, &mut Context::from_waker(Waker::noop()));

        // The laptop moves: the address on the old network goes, another comes.
        expire(&mut behaviour, &old);
        let new = build_mapping(old.listener_id, Ipv4Addr::new(10, 0, 0, 5), 9000);
        listen(&mut behaviour, &new);
        requests(&mut req_rx);
        for _ in 0..SEARCH_AFTER_REFUSALS {
            refuse_and_wait(&mut behaviour, &mut event_tx, &mut req_rx, &new);
        }
        assert!(matches!(behaviour.state, GatewayState::Searching(_)));
    }

    #[test]
    fn a_port_still_listened_on_is_mapped_again_when_one_of_its_addresses_goes() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let old = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &old);
        event_tx
            .try_send(GatewayEvent::Mapped(old.clone()))
            .unwrap();
        events(&mut behaviour, &mut Context::from_waker(Waker::noop()));
        // The new address is there before the old one goes.
        let new = build_mapping(old.listener_id, Ipv4Addr::new(10, 0, 0, 5), 9000);
        listen(&mut behaviour, &new);
        requests(&mut req_rx);

        expire(&mut behaviour, &old);
        assert!(matches!(
            &requests(&mut req_rx)[..],
            [
                GatewayRequest::RemoveMapping(removed),
                GatewayRequest::AddMapping { mapping: asked, .. }
            ] if *removed == old && *asked == new
        ));
    }

    #[test]
    fn the_public_address_goes_with_the_listen_address_that_held_it() {
        let (mut behaviour, mut event_tx, _req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &mapping);
        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .unwrap();
        told(&mut behaviour);

        expire(&mut behaviour, &mapping);
        assert_eq!(
            told(&mut behaviour),
            [
                "expired /ip4/1.1.1.1/tcp/9000",
                "gone /ip4/1.1.1.1/tcp/9000"
            ]
        );
    }

    #[test]
    fn a_router_that_never_mapped_anything_is_searched_again_ever_less_often() {
        let runtime = idle_runtime();
        let _guard = runtime.enter();
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &mapping);
        requests(&mut req_rx);

        for round in 1..=3 {
            while refuse_and_wait(&mut behaviour, &mut event_tx, &mut req_rx, &mapping) {}
            // Given up on this router: it is searched for, after a wait.
            search_again_now(&mut behaviour);
            assert_eq!(behaviour.failed_searches, round);
            let (router, tx, rx) = gateway("1.1.1.1");
            (event_tx, req_rx) = (tx, rx);
            assert!(searched(&mut behaviour, Ok(router)).is_empty());
            assert_eq!(requests(&mut req_rx).len(), 1);
        }

        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .unwrap();
        told(&mut behaviour);
        assert_eq!(behaviour.failed_searches, 0);
    }

    #[test]
    fn a_request_that_cannot_be_sent_is_kept_for_later() {
        let (mut behaviour, _event_tx, _req_rx) = build_behaviour_with_gateway();
        behaviour.state = GatewayState::Searching(oneshot::channel().1);
        for port in [9000, 9001, 9002] {
            let ip = Ipv4Addr::new(192, 168, 1, 100);
            listen(&mut behaviour, &build_mapping(ListenerId::next(), ip, port));
        }

        // A gateway with room for one request only.
        let (sender, mut req_rx) = mpsc::channel(0);
        let (mut router, _event_tx, _) = gateway("1.1.1.1");
        router.sender = sender;
        searched(&mut behaviour, Ok(router));
        assert_eq!(requests(&mut req_rx).len(), 1);
        assert_eq!(behaviour.add_requests.len(), 3);
    }

    /// Everything the behaviour hands to the swarm, one word each.
    fn told(behaviour: &mut Behaviour) -> Vec<String> {
        let mut cx = Context::from_waker(Waker::noop());
        let mut told = Vec::new();
        while let Poll::Ready(to_swarm) = behaviour.poll(&mut cx) {
            told.push(match to_swarm {
                ToSwarm::ExternalAddrConfirmed(addr) => format!("confirmed {addr}"),
                ToSwarm::ExternalAddrExpired(addr) => format!("expired {addr}"),
                ToSwarm::GenerateEvent(Event::NewExternalAddr { external_addr, .. }) => {
                    format!("new {external_addr}")
                }
                ToSwarm::GenerateEvent(Event::ExpiredExternalAddr { external_addr, .. }) => {
                    format!("gone {external_addr}")
                }
                ToSwarm::GenerateEvent(event) => format!("{event:?}"),
                _ => "other".to_owned(),
            });
        }
        told
    }

    #[test]
    fn a_changed_public_address_replaces_the_old_one() {
        let (mut behaviour, mut event_tx, mut req_rx) = build_behaviour_with_gateway();
        let mapping = build_mapping(ListenerId::next(), Ipv4Addr::new(192, 168, 1, 100), 9000);
        listen(&mut behaviour, &mapping);
        requests(&mut req_rx);
        event_tx
            .try_send(GatewayEvent::Mapped(mapping.clone()))
            .unwrap();
        told(&mut behaviour);
        let mut now = |behaviour: &mut Behaviour, address: &str| {
            event_tx
                .try_send(GatewayEvent::ExternalAddr(address.parse().unwrap()))
                .unwrap();
            told(behaviour)
        };

        assert_eq!(
            now(&mut behaviour, "1.0.0.1"),
            [
                "expired /ip4/1.1.1.1/tcp/9000",
                "gone /ip4/1.1.1.1/tcp/9000",
                "confirmed /ip4/1.0.0.1/tcp/9000",
                "new /ip4/1.0.0.1/tcp/9000",
            ]
        );
        assert!(now(&mut behaviour, "1.0.0.1").is_empty());
        assert_eq!(
            now(&mut behaviour, "10.0.0.2"),
            [
                "expired /ip4/1.0.0.1/tcp/9000",
                "gone /ip4/1.0.0.1/tcp/9000",
                "NonRoutableGateway",
            ]
        );
        assert!(behaviour.mappings.is_empty());
    }

    #[test]
    fn why_no_router_was_found_is_kept() {
        let (mut behaviour, _event_tx, _req_rx) = build_behaviour_with_gateway();
        let (sender, receiver) = oneshot::channel();
        behaviour.state = GatewayState::Searching(receiver);
        assert_eq!(behaviour.search_error(), None);
        assert!(sender.send(Err("nobody at home".into())).is_ok());

        let events = events(&mut behaviour, &mut Context::from_waker(Waker::noop()));
        assert!(
            matches!(&events[..], [Event::GatewayNotFound]),
            "{events:?}"
        );
        assert_eq!(behaviour.search_error(), Some("nobody at home"));
    }
}
