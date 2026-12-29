//! A node that stays on the local network. A real public address cannot be
//! reached from a test: a `/dns4/localhost` one stands for it, a way to this
//! very machine that does not look local.

use std::time::Duration;

mod common;

use common::{listening, local_config, no_event_for, wait_for};
use iamule_net::Protocol;
use iamule_net::{Multiaddr, NetEvent, NodeConfig, NodeHandle, spawn};
use tokio::sync::mpsc::UnboundedReceiver;

/// A node listening on loopback, and a way to it that does not look local.
async fn far_node() -> (NodeHandle, UnboundedReceiver<NetEvent>, Multiaddr) {
    let (node, mut events) = spawn(local_config("/ip4/127.0.0.1/tcp/0", vec![])).unwrap();
    let addr = listening(&mut events).await.to_string();
    let port = addr.rsplit('/').next().unwrap();
    let far = format!("/dns4/localhost/tcp/{port}/p2p/{}", node.peer_id())
        .parse()
        .unwrap();
    (node, events, far)
}

fn config(lan_only: Option<Vec<Multiaddr>>) -> NodeConfig {
    NodeConfig {
        lan_only,
        ..local_config("/ip4/127.0.0.1/tcp/0", vec![])
    }
}

const LONG_ENOUGH: Duration = Duration::from_secs(3);

fn connected(event: &NetEvent) -> bool {
    matches!(event, NetEvent::PeerConnected(_))
}

#[tokio::test]
async fn a_node_remembered_outside_the_local_network_is_not_dialed() {
    let (far, mut far_events, addr) = far_node().await;
    // Without the limit it is reached: the address works.
    let (_open, mut events) = spawn(NodeConfig {
        remembered: vec![addr.clone()],
        ..config(None)
    })
    .unwrap();
    wait_for(&mut events, connected).await;
    let (_closed, mut events) = spawn(NodeConfig {
        remembered: vec![addr],
        ..config(Some(vec![]))
    })
    .unwrap();
    assert!(no_event_for(&mut events, LONG_ENOUGH, connected).await);
    drop(far);
    while far_events.try_recv().is_ok() {}
}

/// Whatever learns an address (a neighbour, identify, the peer table) ends in
/// a dial.
#[tokio::test]
async fn an_address_learned_while_running_is_not_dialed_outside() {
    let (_far, _far_events, addr) = far_node().await;
    let (node, mut events) = spawn(config(Some(vec![]))).unwrap();
    node.dial(addr);
    assert!(no_event_for(&mut events, LONG_ENOUGH, connected).await);
}

#[tokio::test]
async fn an_address_the_owner_wrote_is_dialed() {
    let (far, _far_events, addr) = far_node().await;
    let (_node, mut events) = spawn(NodeConfig {
        bootstrap: vec![addr.clone()],
        ..config(Some(vec![addr]))
    })
    .unwrap();
    wait_for(
        &mut events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == far.peer_id()),
    )
    .await;
}

/// A relay on loopback, and a node that listens on nothing and is reached
/// only through it. Both run while the handles are kept.
async fn behind_a_relay() -> (
    [NodeHandle; 2],
    [UnboundedReceiver<NetEvent>; 2],
    Multiaddr,
    Multiaddr,
) {
    // A relay serves only on an address it knows is external, so it is given
    // one: a free port, taken again if another test binds it first.
    let (relay, relay_events, relay_addr) = (0..10)
        .find_map(|_| {
            let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
            let port = socket.local_addr().unwrap().port();
            drop(socket);
            let addr: Multiaddr = format!("/ip4/127.0.0.1/udp/{port}/quic-v1")
                .parse()
                .unwrap();
            let (node, events) = spawn(NodeConfig {
                nat: true,
                external: vec![addr.clone()],
                ..local_config(&addr.to_string(), vec![])
            })
            .ok()?;
            let addr = addr.with(Protocol::P2p(node.peer_id()));
            Some((node, events, addr))
        })
        .expect("no free port for the relay");
    let (hidden, mut hidden_events) = spawn(NodeConfig {
        nat: true,
        listen: vec![],
        ..local_config("/ip4/127.0.0.1/tcp/0", vec![relay_addr.clone()])
    })
    .unwrap();
    let id = relay.peer_id();
    wait_for(
        &mut hidden_events,
        |e| matches!(e, NetEvent::Reachability(r) if r.relays == [id]),
    )
    .await;
    let circuit = relay_addr
        .clone()
        .with(Protocol::P2pCircuit)
        .with(Protocol::P2p(hidden.peer_id()));
    (
        [relay, hidden],
        [relay_events, hidden_events],
        relay_addr,
        circuit,
    )
}

/// A relay on the local network is a way out of it, whatever its own address
/// looks like.
#[tokio::test]
async fn a_relay_on_the_local_network_is_no_way_out() {
    let ([_relay, hidden], _events, relay_addr, circuit) = behind_a_relay().await;
    // Neither goes into the relay's peer table: the hidden node would find
    // them there and dial them itself, straight.
    let client = |lan_only| NodeConfig {
        bootstrap: vec![relay_addr.clone()],
        dht_server: false,
        ..config(lan_only)
    };
    // Without the limit the circuit works.
    let (open, _open_events) = spawn(client(None)).unwrap();
    let (closed, _closed_events) = spawn(client(Some(vec![relay_addr.clone()]))).unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    open.dial(circuit.clone());
    closed.dial(circuit);
    tokio::time::sleep(LONG_ENOUGH).await;
    assert!(!open.connections(hidden.peer_id()).await.is_empty());
    assert!(closed.connections(hidden.peer_id()).await.is_empty());
}

#[tokio::test]
async fn a_node_limited_to_the_local_network_takes_no_place_on_a_relay() {
    let (_nodes, _events, relay_addr, _) = behind_a_relay().await;
    let listening = spawn(NodeConfig {
        listen: vec![relay_addr.clone().with(Protocol::P2pCircuit)],
        ..config(Some(vec![relay_addr]))
    });
    assert!(listening.is_err(), "it listens through a relay");
}
