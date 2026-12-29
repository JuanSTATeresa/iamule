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

use std::{
    error::Error,
    net::{IpAddr, Ipv4Addr},
};

use futures::{
    SinkExt, StreamExt,
    channel::{mpsc, oneshot},
};
use igd_next::{SearchOptions, aio::tokio::Tokio};

pub use crate::behaviour::Behaviour;
use crate::{
    Search,
    behaviour::{GatewayEvent, GatewayRequest, Lans},
    searches, source_towards,
};

// TODO: remove when `IpAddr::is_global` stabilizes.
pub(crate) fn is_addr_global(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(ip) => {
            !(ip.octets()[0] == 0 // "This network"
                                    || ip.is_private()
                                    // code for Ipv4::is_shared()
                                    || (ip.octets()[0] == 100 && (ip.octets()[1] & 0b1100_0000 == 0b0100_0000))
                                    || ip.is_loopback()
                                    || ip.is_link_local()
                                    // addresses reserved for future protocols (`192.0.0.0/24`)
                                    ||(ip.octets()[0] == 192 && ip.octets()[1] == 0 && ip.octets()[2] == 0)
                                    || ip.is_documentation()
                                    // code for Ipv4::is_benchmarking()
                                    || (ip.octets()[0] == 198 && (ip.octets()[1] & 0xfe) == 18)
                                    // code for Ipv4::is_reserved()
                                    || (ip.octets()[0] & 240 == 240 && !ip.is_broadcast())
                                    || ip.is_broadcast())
        }
        IpAddr::V6(ip) => {
            !(ip.is_unspecified()
                                    || ip.is_loopback()
                                    // IPv4-mapped Address (`::ffff:0:0/96`)
                                    || matches!(ip.segments(), [0, 0, 0, 0, 0, 0xffff, _, _])
                                    // IPv4-IPv6 Translat. (`64:ff9b:1::/48`)
                                    || matches!(ip.segments(), [0x64, 0xff9b, 1, _, _, _, _, _])
                                    // Discard-Only Address Block (`100::/64`)
                                    || matches!(ip.segments(), [0x100, 0, 0, 0, _, _, _, _])
                                    // IETF Protocol Assignments (`2001::/23`)
                                    || (matches!(ip.segments(), [0x2001, b, _, _, _, _, _, _] if b < 0x200)
                                    && !(
                                    // Port Control Protocol Anycast (`2001:1::1`)
                                    u128::from_be_bytes(ip.octets()) == 0x2001_0001_0000_0000_0000_0000_0000_0001
                                    // Traversal Using Relays around NAT Anycast (`2001:1::2`)
                                    || u128::from_be_bytes(ip.octets()) == 0x2001_0001_0000_0000_0000_0000_0000_0002
                                    // AMT (`2001:3::/32`)
                                    || matches!(ip.segments(), [0x2001, 3, _, _, _, _, _, _])
                                    // AS112-v6 (`2001:4:112::/48`)
                                    || matches!(ip.segments(), [0x2001, 4, 0x112, _, _, _, _, _])
                                    // ORCHIDv2 (`2001:20::/28`)
                                    || matches!(ip.segments(), [0x2001, b, _, _, _, _, _, _] if (0x20..=0x2F).contains(&b))
                                ))
                                    // code for Ipv4::is_documentation()
                                    || (ip.segments()[0] == 0x2001) && (ip.segments()[1] == 0xdb8)
                                    // code for Ipv4::is_unique_local()
                                    || (ip.segments()[0] & 0xfe00) == 0xfc00
                                    // code for Ipv4::is_unicast_link_local()
                                    || (ip.segments()[0] & 0xffc0) == 0xfe80)
        }
    }
}

/// Interface that interacts with the inner gateway by messages,
/// `GatewayRequest`s and `GatewayEvent`s.
#[derive(Debug)]
pub(crate) struct Gateway {
    pub(crate) sender: mpsc::Sender<GatewayRequest>,
    pub(crate) receiver: mpsc::Receiver<GatewayEvent>,
    pub(crate) external_addr: IpAddr,
}

/// IAMule patch: runs [`searches`] in order until a router answers.
async fn find_router(
    lans: &[(Ipv4Addr, Ipv4Addr)],
) -> Result<igd_next::aio::Gateway<Tokio>, String> {
    // Any public address does: it only asks for the default route.
    let default_route = source_towards(([192, 0, 2, 1], 9).into());
    first_answer(&searches(lans, default_route), &[]).await
}

/// The first router that answers one of `searches`, or why each one failed.
/// `trusted` is for tests: a router on loopback is distrusted otherwise.
async fn first_answer(
    searches: &[Search],
    trusted: &[IpAddr],
) -> Result<igd_next::aio::Gateway<Tokio>, String> {
    let mut failures = Vec::new();
    for &Search { bind, to, timeout } in searches {
        let mut options = SearchOptions::default();
        options.bind_addr = bind;
        options.broadcast_address = to;
        options.timeout = Some(timeout);
        options.allowed_gateway_ips = trusted.to_vec();
        let error = match igd_next::aio::tokio::search_gateway(options).await {
            // The socket takes an answer from anyone: when one router was asked,
            // another host must not be able to stand in for it.
            Ok(gateway) if !to.ip().is_multicast() && gateway.addr.ip() != to.ip() => {
                format!("answered by {} instead", gateway.addr.ip())
            }
            Ok(gateway) => return Ok(gateway),
            Err(error) => error.to_string(),
        };
        tracing::debug!(%bind, %to, %error, "no router found");
        failures.push(format!("{bind} -> {to}: {error}"));
    }
    Err(failures.join("; "))
}

pub(crate) fn search_gateway(
    lans: Lans,
) -> oneshot::Receiver<Result<Gateway, Box<dyn Error + Send + Sync>>> {
    let (search_result_sender, search_result_receiver) = oneshot::channel();

    let (events_sender, task_receiver) = mpsc::channel(10);
    let (task_sender, events_queue) = mpsc::channel(0);

    tokio::spawn(async move {
        let lans = tokio::task::spawn_blocking(move || lans())
            .await
            .unwrap_or_default();
        let gateway = match find_router(&lans).await {
            Ok(gateway) => gateway,
            Err(err) => {
                let _ = search_result_sender.send(Err(err.into()));
                return;
            }
        };

        let external_addr = match gateway.get_external_ip().await {
            Ok(addr) => addr,
            Err(err) => {
                let _ = search_result_sender.send(Err(err.into()));
                return;
            }
        };

        // Check if receiver dropped.
        if search_result_sender
            .send(Ok(Gateway {
                sender: events_sender,
                receiver: events_queue,
                external_addr,
            }))
            .is_err()
        {
            return;
        }

        serve(gateway, external_addr, task_receiver, task_sender).await;
    });

    search_result_receiver
}

/// Carries out `requests` on the router until the other end is dropped.
async fn serve(
    gateway: igd_next::aio::Gateway<Tokio>,
    mut external_addr: IpAddr,
    mut requests: mpsc::Receiver<GatewayRequest>,
    mut events: mpsc::Sender<GatewayEvent>,
) {
    loop {
        // The task sender has dropped so we can return.
        let Some(req) = requests.next().await else {
            return;
        };
        let event = match req {
            GatewayRequest::AddMapping { mapping, duration } => {
                let gateway = gateway.clone();
                match gateway
                    .add_port(
                        mapping.protocol,
                        mapping.internal_addr.port(),
                        // IAMule patch: see `internal_client`.
                        crate::internal_client(gateway.addr, mapping.internal_addr),
                        duration,
                        "IAMule",
                    )
                    .await
                {
                    Ok(()) => {
                        // IAMule patch: the public address may have changed.
                        if let Ok(addr) = gateway.get_external_ip().await
                            && addr != external_addr
                        {
                            external_addr = addr;
                            if events.send(GatewayEvent::ExternalAddr(addr)).await.is_err() {
                                return;
                            }
                        }
                        GatewayEvent::Mapped(mapping)
                    }
                    Err(err) => GatewayEvent::MapFailure(mapping, err.into()),
                }
            }
            GatewayRequest::RemoveMapping(mapping) => {
                let gateway = gateway.clone();
                match gateway
                    .remove_port(mapping.protocol, mapping.internal_addr.port())
                    .await
                {
                    Ok(()) => GatewayEvent::Removed(mapping),
                    Err(err) => GatewayEvent::RemovalFailure(mapping, err.into()),
                }
            }
        };
        // Gateway was dropped.
        if events.send(event).await.is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpListener, UdpSocket},
        sync::{Arc, Mutex},
        thread,
        time::Duration,
    };

    use super::*;

    const SERVICE: &str = "urn:schemas-upnp-org:service:WANPPPConnection:1";

    /// A router on loopback that answers a search sent straight to it. Returns
    /// where it listens for searches and where its description is.
    fn fake_router() -> (SocketAddr, SocketAddr) {
        router_answering_from("127.0.0.1", Default::default())
    }

    /// As [`fake_router`], but the answer and the description come from `ip`, and
    /// the public address it gives is the one in `external`.
    fn router_answering_from(ip: &str, external: Arc<Mutex<String>>) -> (SocketAddr, SocketAddr) {
        let http = TcpListener::bind((ip, 0)).unwrap();
        let http_addr = http.local_addr().unwrap();
        let ssdp = UdpSocket::bind("127.0.0.1:0").unwrap();
        let ssdp_addr = ssdp.local_addr().unwrap();
        let answer = UdpSocket::bind((ip, 0)).unwrap();
        thread::spawn(move || {
            let mut buf = [0; 1500];
            let reply = format!("HTTP/1.1 200 OK\r\nLOCATION: http://{http_addr}/desc.xml\r\n\r\n");
            while let Ok((_, from)) = ssdp.recv_from(&mut buf) {
                let _ = answer.send_to(reply.as_bytes(), from);
            }
        });
        thread::spawn(move || {
            for mut stream in http.incoming().flatten() {
                let mut request = Vec::new();
                let mut buf = [0; 1500];
                while !is_complete(&request) {
                    match stream.read(&mut buf) {
                        Ok(n) if n > 0 => request.extend_from_slice(&buf[..n]),
                        _ => break,
                    }
                }
                let body = if request.starts_with(b"GET /desc.xml") {
                    format!(
                        "<root><device><serviceList><service><serviceType>{SERVICE}</serviceType>\
                         <controlURL>/control</controlURL><SCPDURL>/scpd.xml</SCPDURL>\
                         </service></serviceList></device></root>"
                    )
                } else if request.starts_with(b"GET /scpd.xml") {
                    scpd()
                } else {
                    let request = String::from_utf8_lossy(&request);
                    let action = if request.contains("#AddPortMapping\"") {
                        "AddPortMapping"
                    } else {
                        "GetExternalIPAddress"
                    };
                    format!(
                        "<s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\"><s:Body>\
                         <u:{action}Response xmlns:u=\"{SERVICE}\">\
                         <NewExternalIPAddress>{}</NewExternalIPAddress>\
                         </u:{action}Response></s:Body></s:Envelope>",
                        external.lock().unwrap()
                    )
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (ssdp_addr, http_addr)
    }

    /// Whether the headers and the whole body of an HTTP request have arrived.
    fn is_complete(request: &[u8]) -> bool {
        let text = String::from_utf8_lossy(request);
        let Some((head, body)) = text.split_once("\r\n\r\n") else {
            return false;
        };
        let length = head.to_lowercase().lines().find_map(|line| {
            line.strip_prefix("content-length:")?
                .trim()
                .parse::<usize>()
                .ok()
        });
        body.len() >= length.unwrap_or(0)
    }

    /// The arguments the router says an addition takes.
    fn scpd() -> String {
        let arguments: String = [
            "NewRemoteHost",
            "NewExternalPort",
            "NewProtocol",
            "NewInternalPort",
            "NewInternalClient",
            "NewEnabled",
            "NewPortMappingDescription",
            "NewLeaseDuration",
        ]
        .iter()
        .map(|name| format!("<argument><name>{name}</name><direction>in</direction></argument>"))
        .collect();
        format!(
            "<scpd><actionList><action><name>AddPortMapping</name>\
             <argumentList>{arguments}</argumentList></action></actionList></scpd>"
        )
    }

    fn search(to: SocketAddr, timeout: Duration) -> Search {
        Search {
            bind: "127.0.0.1:0".parse().unwrap(),
            to,
            timeout,
        }
    }

    fn run<T>(future: impl std::future::Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future)
    }

    #[test]
    fn a_router_asked_directly_answers_after_a_silent_one() {
        let silent = UdpSocket::bind("127.0.0.1:0").unwrap();
        let (ssdp, http) = fake_router();
        let searches = [
            search(silent.local_addr().unwrap(), Duration::from_millis(200)),
            search(ssdp, Duration::from_secs(5)),
        ];
        // igd-next distrusts a router on loopback unless told otherwise.
        let gateway = run(first_answer(&searches, &[http.ip()])).unwrap();
        assert_eq!(gateway.addr, http);
    }

    #[test]
    fn the_public_address_is_asked_again_with_each_mapping() {
        let external = Arc::new(Mutex::new("203.0.113.7".to_owned()));
        let (ssdp, http) = router_answering_from("127.0.0.1", external.clone());
        run(async {
            let searches = [search(ssdp, Duration::from_secs(5))];
            let gateway = first_answer(&searches, &[http.ip()]).await.unwrap();
            let (mut requests, request_queue) = mpsc::channel(1);
            let (event_queue, mut events) = mpsc::channel(0);
            let first = "203.0.113.7".parse().unwrap();
            tokio::spawn(serve(gateway, first, request_queue, event_queue));
            let add = || GatewayRequest::AddMapping {
                mapping: crate::behaviour::Mapping {
                    listener_id: libp2p_core::transport::ListenerId::next(),
                    protocol: igd_next::PortMappingProtocol::TCP,
                    multiaddr: "/ip4/192.168.1.2/tcp/4664".parse().unwrap(),
                    internal_addr: "192.168.1.2:4664".parse().unwrap(),
                },
                duration: 60,
            };

            requests.send(add()).await.unwrap();
            assert!(matches!(events.next().await, Some(GatewayEvent::Mapped(_))));

            *external.lock().unwrap() = "203.0.113.8".to_owned();
            requests.send(add()).await.unwrap();
            let changed: IpAddr = "203.0.113.8".parse().unwrap();
            assert!(matches!(
                events.next().await,
                Some(GatewayEvent::ExternalAddr(addr)) if addr == changed
            ));
            assert!(matches!(events.next().await, Some(GatewayEvent::Mapped(_))));
        });
    }

    #[test]
    fn another_host_cannot_answer_for_the_router_asked() {
        let (asked, impostor) = router_answering_from("127.0.0.2", Default::default());
        let (router, http) = fake_router();
        let trusted = [impostor.ip(), http.ip()];
        let answered = search(asked, Duration::from_secs(5));

        let error = run(first_answer(&[answered], &trusted)).unwrap_err();
        assert_eq!(
            error,
            format!("127.0.0.1:0 -> {asked}: answered by 127.0.0.2 instead")
        );

        let next = search(router, Duration::from_secs(5));
        let gateway = run(first_answer(&[answered, next], &trusted)).unwrap();
        assert_eq!(gateway.addr, http);
    }

    #[test]
    fn when_no_router_answers_every_failure_is_named() {
        let first = UdpSocket::bind("127.0.0.1:0").unwrap();
        let second = UdpSocket::bind("127.0.0.1:0").unwrap();
        let (first_addr, second_addr) = (first.local_addr().unwrap(), second.local_addr().unwrap());
        let searches = [
            search(first_addr, Duration::from_millis(100)),
            search(second_addr, Duration::from_millis(100)),
        ];
        let error = run(first_answer(&searches, &[])).unwrap_err();
        assert_eq!(
            error,
            format!(
                "127.0.0.1:0 -> {first_addr}: No response within timeout; \
                 127.0.0.1:0 -> {second_addr}: No response within timeout"
            )
        );
    }
}
