//! The router of each local network, for UPnP to ask it directly.

use std::net::Ipv4Addr;

use netdev::ipnet::Ipv4Net;

/// What the system says of one network interface.
pub(crate) struct Seen {
    /// Up, and neither loopback nor a tunnel.
    pub usable: bool,
    /// Carries the default route.
    pub default: bool,
    pub ips: Vec<Ipv4Net>,
    pub gateways: Vec<Ipv4Addr>,
}

/// The local networks with a router, as (this PC's address, the router's):
/// that of the default route first, each router once.
pub(crate) fn routers(seen: &[Seen]) -> Vec<(Ipv4Addr, Ipv4Addr)> {
    let mut seen: Vec<&Seen> = seen.iter().filter(|s| s.usable).collect();
    // Stable: the others keep their order.
    seen.sort_by_key(|s| !s.default);
    let mut found: Vec<(Ipv4Addr, Ipv4Addr)> = Vec::new();
    for interface in seen {
        let Some(&router) = interface.gateways.iter().find(|ip| ip.is_private()) else {
            continue;
        };
        // A card may have several addresses: the router answers the one of its network.
        let own = || interface.ips.iter().filter(|net| net.addr().is_private());
        let local = own().find(|net| net.contains(&router)).or(own().next());
        if let Some(local) = local.map(Ipv4Net::addr)
            && !found.iter().any(|&(_, known)| known == router)
        {
            found.push((local, router));
        }
    }
    found
}

/// The routers of this PC's local networks, even when a VPN owns the default
/// route.
pub(crate) fn find() -> Vec<(Ipv4Addr, Ipv4Addr)> {
    let seen: Vec<Seen> = netdev::get_interfaces()
        .into_iter()
        .map(|interface| Seen {
            usable: interface.is_up() && !interface.is_loopback() && !interface.is_tun(),
            default: interface.default,
            ips: interface.ipv4,
            gateways: interface.gateway.map(|g| g.ipv4).unwrap_or_default(),
        })
        .collect();
    routers(&seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(default: bool, ip: &str, gateway: Option<&str>) -> Seen {
        Seen {
            usable: true,
            default,
            ips: vec![format!("{ip}/24").parse().unwrap()],
            gateways: gateway.map(|g| g.parse().unwrap()).into_iter().collect(),
        }
    }

    fn pair(local: &str, router: &str) -> (Ipv4Addr, Ipv4Addr) {
        (local.parse().unwrap(), router.parse().unwrap())
    }

    #[test]
    fn the_lan_router_is_found_when_a_vpn_owns_the_default_route() {
        let vpn = seen(true, "100.64.0.1", None);
        let wifi = seen(false, "192.168.1.53", Some("192.168.1.1"));
        // Hyper-V and WSL adapters have a private address and no router.
        let wsl = seen(false, "172.27.80.1", None);
        assert_eq!(
            routers(&[vpn, wsl, wifi]),
            [pair("192.168.1.53", "192.168.1.1")]
        );
    }

    #[test]
    fn the_network_of_the_default_route_comes_first_and_each_router_once() {
        let cable = seen(false, "10.0.0.7", Some("10.0.0.1"));
        let wifi = seen(true, "192.168.1.53", Some("192.168.1.1"));
        let again = seen(false, "192.168.1.60", Some("192.168.1.1"));
        assert_eq!(
            routers(&[cable, wifi, again]),
            [
                pair("192.168.1.53", "192.168.1.1"),
                pair("10.0.0.7", "10.0.0.1")
            ]
        );
    }

    #[test]
    fn a_card_with_two_addresses_asks_from_the_one_in_the_routers_network() {
        let mut card = seen(true, "10.0.0.5", Some("192.168.1.1"));
        card.ips.push("192.168.1.53/24".parse().unwrap());
        assert_eq!(routers(&[card]), [pair("192.168.1.53", "192.168.1.1")]);
    }

    #[test]
    fn a_pc_on_the_internet_itself_or_an_interface_that_is_down_has_no_router_to_ask() {
        assert_eq!(routers(&[seen(true, "81.2.3.4", Some("81.2.3.1"))]), []);
        let down = Seen {
            usable: false,
            ..seen(true, "192.168.1.53", Some("192.168.1.1"))
        };
        assert_eq!(routers(&[down]), []);
    }
}
