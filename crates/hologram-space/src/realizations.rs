//! # hologram-realizations
//!
//! The Hologram deployment-substrate canonical-form realizations (spec Appendix B). Each is
//! **IRI-tagged** (SPINE-2), **embeds its operand κ-labels** in a uniform layout, and exposes
//! [`references`](crate::Realization::references) as the *inverse projection*
//! recovering exactly those operands (SPINE-3). Identity is the leaf κ-label of the
//! operand-embedding canonical form (architecture §3.3 / G-A2: the witnessed-composition binding
//! is a tracked upgrade — uor-addr ships only commutative `compose_g2_product_blake3`, and the
//! ordered PrismModel lives behind the compute engine, excluded by RZ).

use crate::{
    address_bytes, Capabilities, KappaLabel, KappaLabel71, NetworkEndpointScope, RealizationError,
    References,
};
use alloc::string::String;
use alloc::vec::Vec;

// ───────────────────── uniform operand-embedding layout (SPINE-2/3) ─────────────────────

const KAPPA71: usize = 71;

/// Encode a realization's canonical form: `IRI ‖ 0x00 ‖ u32(n_refs) ‖ n_refs×κ71 ‖ u32(len) ‖ payload`.
/// The embedded κ-labels are the artifact's reachability edges; the payload carries axis-typed
/// scalar/opaque content that does not itself name κ-labels.
fn encode(iri: &str, refs: &[KappaLabel71], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(iri.len() + 1 + 8 + refs.len() * KAPPA71 + payload.len());
    out.extend_from_slice(iri.as_bytes());
    out.push(0);
    out.extend_from_slice(&(refs.len() as u32).to_le_bytes());
    for r in refs {
        out.extend_from_slice(r.as_array());
    }
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Generic inverse projection (SPINE-3): validate the leading IRI, then recover exactly the
/// embedded operand κ-labels. Used by every realization's `references()`.
fn extract_refs(iri: &str, bytes: &[u8]) -> Result<References, RealizationError> {
    let nul = bytes
        .iter()
        .position(|&b| b == 0)
        .ok_or(RealizationError::Malformed)?;
    if &bytes[..nul] != iri.as_bytes() {
        return Err(RealizationError::WrongIri);
    }
    let mut cur = nul + 1;
    let n = read_u32(bytes, &mut cur)? as usize;
    // Cap the pre-allocation to what the remaining bytes could actually hold (each ref is KAPPA71
    // bytes) — a hostile `n` (e.g. 2³²−1) must not reserve gigabytes before the bounds-checked loop
    // rejects it. The loop below still fails fast on a truncated buffer.
    let mut refs = Vec::with_capacity(n.min(bytes.len() / KAPPA71 + 1));
    for _ in 0..n {
        let end = cur
            .checked_add(KAPPA71)
            .ok_or(RealizationError::Truncated)?;
        let arr: [u8; KAPPA71] = bytes
            .get(cur..end)
            .ok_or(RealizationError::Truncated)?
            .try_into()
            .map_err(|_| RealizationError::Truncated)?;
        refs.push(KappaLabel::from_bytes(&arr).map_err(|_| RealizationError::Malformed)?);
        cur = end;
    }
    Ok(refs)
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, RealizationError> {
    let end = cur.checked_add(4).ok_or(RealizationError::Truncated)?;
    let arr: [u8; 4] = bytes
        .get(*cur..end)
        .ok_or(RealizationError::Truncated)?
        .try_into()
        .map_err(|_| RealizationError::Truncated)?;
    *cur = end;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, RealizationError> {
    let end = cur.checked_add(8).ok_or(RealizationError::Truncated)?;
    let arr: [u8; 8] = bytes
        .get(*cur..end)
        .ok_or(RealizationError::Truncated)?
        .try_into()
        .map_err(|_| RealizationError::Truncated)?;
    *cur = end;
    Ok(u64::from_le_bytes(arr))
}

/// Read a length-prefixed (`u32 LE`) UTF-8 string from a realization payload. Used by the
/// [`AppManifest`] codec for per-layer entrypoints and kind-specific tags (arch / surface).
fn read_str(bytes: &[u8], cur: &mut usize) -> Result<String, RealizationError> {
    let len = read_u32(bytes, cur)? as usize;
    let end = cur.checked_add(len).ok_or(RealizationError::Truncated)?;
    let slice = bytes.get(*cur..end).ok_or(RealizationError::Truncated)?;
    *cur = end;
    String::from_utf8(slice.to_vec()).map_err(|_| RealizationError::Malformed)
}

/// The opaque payload a realization's canonical form carries after its embedded operand κ-labels
/// (the inverse of `encode`'s payload region) — used to recover a snapshot's linear-memory digest
/// or a capability set's scalar budgets.
pub fn payload_of(iri: &str, bytes: &[u8]) -> Result<alloc::vec::Vec<u8>, RealizationError> {
    let nul = bytes
        .iter()
        .position(|&b| b == 0)
        .ok_or(RealizationError::Malformed)?;
    if &bytes[..nul] != iri.as_bytes() {
        return Err(RealizationError::WrongIri);
    }
    let mut cur = nul + 1;
    let n = read_u32(bytes, &mut cur)? as usize;
    cur = cur
        .checked_add(n * KAPPA71)
        .ok_or(RealizationError::Truncated)?;
    let len = read_u32(bytes, &mut cur)? as usize;
    let end = cur.checked_add(len).ok_or(RealizationError::Truncated)?;
    Ok(bytes
        .get(cur..end)
        .ok_or(RealizationError::Truncated)?
        .to_vec())
}

/// Macro: a realization whose `references()` is the generic inverse projection over its IRI.
macro_rules! realization {
    ($ty:ty, $iri:literal) => {
        impl crate::Realization for $ty {
            const IRI: crate::RealizationId = $iri;
            fn canonicalize(&self) -> Vec<u8> {
                let (refs, payload) = self.parts();
                encode($iri, &refs, &payload)
            }
            fn references(canonical_bytes: &[u8]) -> Result<References, RealizationError> {
                extract_refs($iri, canonical_bytes)
            }
        }
        impl $ty {
            /// The realization's leaf κ-label (content address of the operand-embedding form).
            pub fn kappa(&self) -> KappaLabel71 {
                use crate::Realization;
                address_bytes(&self.canonicalize())
            }
        }
    };
}

// ───────────────────────────── the realizations (spec Appendix B) ─────────────────────────────

/// `https://hologram.foundation/realization/container-manifest` — the Container ID *is* the
/// manifest (spec §4.1). Operands: code module, initial state, instantiation parameters.
pub struct ContainerManifest {
    pub code: KappaLabel71,
    pub initial_state: KappaLabel71,
    pub parameters: KappaLabel71,
}
impl ContainerManifest {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (
            alloc::vec![self.code, self.initial_state, self.parameters],
            Vec::new(),
        )
    }
}
realization!(
    ContainerManifest,
    "https://hologram.foundation/realization/container-manifest"
);

/// `https://hologram.foundation/realization/capability-set` — a container's authority (spec §4.5).
/// Operands are the κ-labels it grants access to (storage roots, publish/subscribe channels) —
/// the reachability roots; payload carries the scalar budgets/flags. **Delegation containment**
/// (TypeInclusion/SubtypingLattice, §3.4) is a runtime/Phase-3 concern and is *not* faked here.
pub struct CapabilitySet {
    pub caps: Capabilities,
}
impl CapabilitySet {
    const ENDPOINT_EXTENSION: &'static [u8; 4] = b"NEP1";

    pub fn new(caps: Capabilities) -> Self {
        Self { caps }
    }
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let c = &self.caps;
        let mut refs = Vec::new();
        refs.extend_from_slice(&c.storage_roots);
        refs.extend_from_slice(&c.publish_channels);
        refs.extend_from_slice(&c.subscribe_channels);
        // Payload encodes the group counts (so the refs split back into the three sets) + budgets.
        let mut p = Vec::new();
        p.extend_from_slice(&(c.storage_roots.len() as u32).to_le_bytes());
        p.extend_from_slice(&(c.publish_channels.len() as u32).to_le_bytes());
        p.extend_from_slice(&(c.subscribe_channels.len() as u32).to_le_bytes());
        p.extend_from_slice(&c.storage_quota_bytes.to_le_bytes());
        p.extend_from_slice(&c.memory_max_bytes.to_le_bytes());
        p.extend_from_slice(&c.cpu_time_per_event_ms.to_le_bytes());
        p.extend_from_slice(&c.priority_weight.to_le_bytes());
        // The legacy byte is retained at zero so all pre-scope capability sets that did not grant
        // ambient network access keep their exact canonical identity. Old readers see new endpoint
        // extensions as no network authority; new readers reject legacy nonzero ambient flags.
        p.push(0);
        let fetch = canonical_endpoint_order(&c.network_fetch_endpoints);
        let announce = canonical_endpoint_order(&c.network_announce_endpoints);
        if !fetch.is_empty() || !announce.is_empty() {
            p.extend_from_slice(Self::ENDPOINT_EXTENSION);
            encode_endpoint_scopes(&mut p, &fetch);
            encode_endpoint_scopes(&mut p, &announce);
        }
        (refs, p)
    }
    /// Decode a capability-set canonical form back to its [`Capabilities`] view — the inverse of
    /// `canonicalize`. The runtime decodes the spawn'd caps κ-label to enforce `admits` (CR).
    pub fn to_capabilities(bytes: &[u8]) -> Result<Capabilities, RealizationError> {
        let refs = <Self as crate::Realization>::references(bytes)?;
        let payload = payload_of(
            "https://hologram.foundation/realization/capability-set",
            bytes,
        )?;
        let mut cur = 0usize;
        let ns = read_u32(&payload, &mut cur)? as usize;
        let np = read_u32(&payload, &mut cur)? as usize;
        let nsub = read_u32(&payload, &mut cur)? as usize;
        if ns + np + nsub != refs.len() {
            return Err(RealizationError::Malformed);
        }
        let storage_quota_bytes = read_u64(&payload, &mut cur)?;
        let memory_max_bytes = read_u64(&payload, &mut cur)?;
        let cpu_time_per_event_ms = read_u64(&payload, &mut cur)?;
        let priority_weight = read_u32(&payload, &mut cur)?;
        let flags = *payload.get(cur).ok_or(RealizationError::Truncated)?;
        cur += 1;
        if flags != 0 {
            // Boolean network authority had no endpoint boundary. It is intentionally not mapped
            // to a wildcard because doing so would preserve unsafe ambient access.
            return Err(RealizationError::Malformed);
        }
        let (network_fetch_endpoints, network_announce_endpoints) = if cur == payload.len() {
            (Vec::new(), Vec::new())
        } else {
            let magic_end = cur
                .checked_add(Self::ENDPOINT_EXTENSION.len())
                .ok_or(RealizationError::Truncated)?;
            if payload.get(cur..magic_end) != Some(Self::ENDPOINT_EXTENSION.as_slice()) {
                return Err(RealizationError::Malformed);
            }
            cur = magic_end;
            let fetch = decode_endpoint_scopes(&payload, &mut cur)?;
            let announce = decode_endpoint_scopes(&payload, &mut cur)?;
            if cur != payload.len() {
                return Err(RealizationError::Malformed);
            }
            (fetch, announce)
        };
        Ok(Capabilities {
            storage_roots: refs[..ns].to_vec(),
            publish_channels: refs[ns..ns + np].to_vec(),
            subscribe_channels: refs[ns + np..].to_vec(),
            storage_quota_bytes,
            memory_max_bytes,
            cpu_time_per_event_ms,
            priority_weight,
            network_fetch_endpoints,
            network_announce_endpoints,
        })
    }
}

fn canonical_endpoint_order(scopes: &[NetworkEndpointScope]) -> Vec<NetworkEndpointScope> {
    let mut scopes = scopes.to_vec();
    scopes.sort();
    scopes.dedup();
    scopes
}

fn encode_endpoint_scopes(payload: &mut Vec<u8>, scopes: &[NetworkEndpointScope]) {
    payload.extend_from_slice(&(scopes.len() as u32).to_le_bytes());
    for scope in scopes {
        let bytes = scope.as_str().as_bytes();
        payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(bytes);
    }
}

fn decode_endpoint_scopes(
    payload: &[u8],
    cur: &mut usize,
) -> Result<Vec<NetworkEndpointScope>, RealizationError> {
    const MAX_ENDPOINT_SCOPES: usize = 1024;
    const MAX_ENDPOINT_SCOPE_BYTES: usize = 2048;

    let count = read_u32(payload, cur)? as usize;
    if count > MAX_ENDPOINT_SCOPES {
        return Err(RealizationError::Malformed);
    }
    let mut scopes = Vec::with_capacity(count);
    for _ in 0..count {
        let len = read_u32(payload, cur)? as usize;
        if len == 0 || len > MAX_ENDPOINT_SCOPE_BYTES {
            return Err(RealizationError::Malformed);
        }
        let end = cur.checked_add(len).ok_or(RealizationError::Truncated)?;
        let value =
            core::str::from_utf8(payload.get(*cur..end).ok_or(RealizationError::Truncated)?)
                .map_err(|_| RealizationError::Malformed)?;
        let scope = NetworkEndpointScope::parse(value).map_err(|_| RealizationError::Malformed)?;
        if scopes.last().is_some_and(|previous| previous >= &scope) {
            return Err(RealizationError::Malformed);
        }
        scopes.push(scope);
        *cur = end;
    }
    Ok(scopes)
}
realization!(
    CapabilitySet,
    "https://hologram.foundation/realization/capability-set"
);

/// `https://hologram.foundation/realization/snapshot` — suspended container state (spec §4.7,
/// arch §11.6). Operands: the Container ID and the prior snapshot (the suspend/resume chain).
/// Payload: the **storage-quota ledger** (`storage_used`, 8 bytes LE) followed by the opaque
/// linear-memory / globals / cursor digest. Carrying `storage_used` here is what keeps the
/// container's storage quota honest across suspend/resume (arch §11.6): the κ binds the ledger.
pub struct Snapshot {
    pub container_id: KappaLabel71,
    pub previous: Option<KappaLabel71>,
    pub storage_used: u64,
    pub state_payload: Vec<u8>,
}
impl Snapshot {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.container_id];
        if let Some(p) = self.previous {
            refs.push(p);
        }
        let mut payload = Vec::with_capacity(8 + self.state_payload.len());
        payload.extend_from_slice(&self.storage_used.to_le_bytes());
        payload.extend_from_slice(&self.state_payload);
        (refs, payload)
    }
}

impl Snapshot {
    /// Parse a Snapshot's payload (as returned by [`payload_of`]) into `(storage_used, mem_bytes)`.
    /// Returns `RealizationError::Truncated` if the payload is shorter than the 8-byte ledger.
    pub fn parse_payload(bytes: &[u8]) -> Result<(u64, &[u8]), RealizationError> {
        if bytes.len() < 8 {
            return Err(RealizationError::Truncated);
        }
        let arr: [u8; 8] = bytes[..8].try_into().unwrap();
        Ok((u64::from_le_bytes(arr), &bytes[8..]))
    }
}
realization!(Snapshot, "https://hologram.foundation/realization/snapshot");

/// `https://hologram.foundation/realization/runtime-state` — the runtime's durable root (spec §7.2).
/// Operands: peer keyed ID, error-log root, active container IDs. Payload: scalar counters.
pub struct RuntimeState {
    pub peer_keyed_id: KappaLabel71,
    pub error_log_root: KappaLabel71,
    pub active_containers: Vec<KappaLabel71>,
    pub counters_payload: Vec<u8>,
}
impl RuntimeState {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.peer_keyed_id, self.error_log_root];
        refs.extend_from_slice(&self.active_containers);
        (refs, self.counters_payload.clone())
    }
}
realization!(
    RuntimeState,
    "https://hologram.foundation/realization/runtime-state"
);

/// `https://hologram.foundation/realization/error-event` — an error occurrence (spec §7.5).
/// Operands: the source Container ID, the predecessor error-event (the append-only log chain),
/// and an optional payload-context κ. Payload: classification + code.
pub struct ErrorEvent {
    pub source: KappaLabel71,
    pub predecessor: Option<KappaLabel71>,
    pub context: Option<KappaLabel71>,
    /// `[classification:u8][code:u32]`.
    pub class_code_payload: Vec<u8>,
}
impl ErrorEvent {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.source];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        if let Some(c) = self.context {
            refs.push(c);
        }
        (refs, self.class_code_payload.clone())
    }
}
realization!(
    ErrorEvent,
    "https://hologram.foundation/realization/error-event"
);

/// `https://hologram.foundation/realization/channel` — a channel declaration (spec §4.4).
/// Operand: the payload type-shape κ (if any). Payload: name + retention + peer-scope.
pub struct Channel {
    pub type_shape: Option<KappaLabel71>,
    pub decl_payload: Vec<u8>,
}
impl Channel {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let refs = self.type_shape.map(|t| alloc::vec![t]).unwrap_or_default();
        (refs, self.decl_payload.clone())
    }
}
realization!(Channel, "https://hologram.foundation/realization/channel");

/// `https://hologram.foundation/realization/route` — the keyed-ID / data-bus primitive (spec §4.4):
/// publishing a payload κ to a channel κ is structurally adding a Route whose `endpoint` is the
/// channel and whose `target` is the published κ. Channels are append-only by construction — a
/// channel's message history is the set of Routes with that endpoint. Operands: [endpoint, target].
pub struct Route {
    pub endpoint: KappaLabel71,
    pub target: KappaLabel71,
}
impl Route {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (alloc::vec![self.endpoint, self.target], Vec::new())
    }
}
realization!(Route, "https://hologram.foundation/realization/route");

/// `https://hologram.foundation/realization/peer-endpoint` — a **peer's transport address**,
/// content-addressed (architecture §11.1 / NW-tcp). A peer's identity κ on the network is the
/// κ of this realization; the `transport_payload` carries the wire form `proto:u8 | port:u16
/// LE | host_bytes` so a receiver can dial back without needing PeerIds or Multiaddrs (the
/// non-uor-native naming surfaces the substrate replaced libp2p with). No operands — the
/// endpoint is a leaf identity.
///
/// **Wire format**: `proto:u8 | port:u16 LE | host_bytes`. Proto byte distinguishes:
///   - `0` = TCPv4, host is 4 bytes (total 7 bytes)
///   - `1` = TCPv6, host is 16 bytes (total 19 bytes)
///
/// Both protos are first-class — neither silently falls back to the other (SPINE-6).
pub struct PeerEndpoint {
    /// `proto:u8 | port:u16 LE | host_bytes (4 or 16 depending on proto)`.
    pub transport_payload: Vec<u8>,
}
impl PeerEndpoint {
    /// Wire byte for TCPv4.
    pub const PROTO_TCP4: u8 = 0;
    /// Wire byte for TCPv6.
    pub const PROTO_TCP6: u8 = 1;

    /// Build a TCPv4 endpoint payload from `(host, port)`.
    pub fn tcp4(host: [u8; 4], port: u16) -> Self {
        let mut payload = Vec::with_capacity(1 + 2 + 4);
        payload.push(Self::PROTO_TCP4);
        payload.extend_from_slice(&port.to_le_bytes());
        payload.extend_from_slice(&host);
        Self {
            transport_payload: payload,
        }
    }
    /// Build a TCPv6 endpoint payload from `(host, port)`.
    pub fn tcp6(host: [u8; 16], port: u16) -> Self {
        let mut payload = Vec::with_capacity(1 + 2 + 16);
        payload.push(Self::PROTO_TCP6);
        payload.extend_from_slice(&port.to_le_bytes());
        payload.extend_from_slice(&host);
        Self {
            transport_payload: payload,
        }
    }
    /// Parse a TCPv4 endpoint back to `(host, port)`. Returns `None` for other protos / malformed
    /// payloads — the caller is expected to dispatch on `[0]` first if it accepts both protos.
    pub fn parse_tcp4(bytes: &[u8]) -> Option<([u8; 4], u16)> {
        if bytes.len() != 1 + 2 + 4 || bytes[0] != Self::PROTO_TCP4 {
            return None;
        }
        let port = u16::from_le_bytes([bytes[1], bytes[2]]);
        let mut host = [0u8; 4];
        host.copy_from_slice(&bytes[3..7]);
        Some((host, port))
    }
    /// Parse a TCPv6 endpoint back to `(host, port)`.
    pub fn parse_tcp6(bytes: &[u8]) -> Option<([u8; 16], u16)> {
        if bytes.len() != 1 + 2 + 16 || bytes[0] != Self::PROTO_TCP6 {
            return None;
        }
        let port = u16::from_le_bytes([bytes[1], bytes[2]]);
        let mut host = [0u8; 16];
        host.copy_from_slice(&bytes[3..19]);
        Some((host, port))
    }
    /// Total on-the-wire payload size given the proto byte (`proto:u8 | port:u16 | host`).
    /// Returns `None` for unknown protos.
    pub fn payload_size_for_proto(proto: u8) -> Option<usize> {
        match proto {
            Self::PROTO_TCP4 => Some(1 + 2 + 4),
            Self::PROTO_TCP6 => Some(1 + 2 + 16),
            _ => None,
        }
    }
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (Vec::new(), self.transport_payload.clone())
    }
}
realization!(
    PeerEndpoint,
    "https://hologram.foundation/realization/peer-endpoint"
);

/// `https://hologram.foundation/realization/chain-compaction` — a **chain-compaction barrier**
/// (architecture §9 G-C4 → §11). Used to bound the unbounded predecessor chains of `ErrorEvent`
/// (and any other realization that chains by `predecessor`). Operands: **none** — by design,
/// a compaction barrier *breaks* the predecessor pointer chain so the older tail becomes
/// unreachable from any pinned root and the storage backend's reachability GC reclaims it
/// (SPINE-5). Payload: `fold_count:u32 LE | boundary:KappaLabel71` — a content-bound summary
/// of the folded segment; the `boundary` κ is `address_bytes(head_κ || fold_count)` so an
/// auditor can prove "exactly K events ending at this boundary were compacted here" but
/// cannot recover the individual entries.
pub struct ChainCompaction {
    pub fold_count: u32,
    pub boundary: KappaLabel71,
}
impl ChainCompaction {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        // The boundary κ is part of the *payload* (content-bound metadata), not the operand
        // set, because reachability via `references()` must stop at the compaction barrier —
        // that's the entire point of the bound.
        let mut payload = Vec::with_capacity(4 + 71);
        payload.extend_from_slice(&self.fold_count.to_le_bytes());
        payload.extend_from_slice(self.boundary.as_array());
        (Vec::new(), payload)
    }
}
realization!(
    ChainCompaction,
    "https://hologram.foundation/realization/chain-compaction"
);

/// `https://hologram.foundation/realization/delegation` — a parent → child **capability-delegation
/// edge** in the κ-graph (arch §11.8). Minted by the runtime on `spawn_child(parent, child_caps)`
/// so the parent-child relation is *expressed in the κ-graph* rather than a side-channel map. The
/// transitive-revoke walk recovers the delegation cone by the inverse projection over Delegation
/// references: `revoke(κ_p)` ⇒ revoke every `child_caps` reachable from `parent_caps == κ_p`.
/// Operands: [parent_caps, child_caps].
pub struct Delegation {
    pub parent_caps: KappaLabel71,
    pub child_caps: KappaLabel71,
}
impl Delegation {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (alloc::vec![self.parent_caps, self.child_caps], Vec::new())
    }
}
realization!(
    Delegation,
    "https://hologram.foundation/realization/delegation"
);

// ─────────────────── bare-metal sibling realizations (arch §3.3) ───────────────────
// Each adopts the same operand-embedding canonical form as the universal realizations above,
// so reachability walks, GC, and verify-on-receipt work uniformly across substrates.

/// `https://hologram.foundation/realization/bare-metal-storage-format` — the on-disk layout
/// descriptor (bare-metal §5). Operands: the boot-config κ (the substrate's measured-boot
/// anchor). Payload: format version, sector size, block count, header A/B LBAs, pinned-list
/// head LBA, free-extent head LBA. Pinned in the on-disk header so the format is **self-
/// describing** — a fresh peer can recover the substrate by reading this realization first.
pub struct BareMetalStorageFormat {
    pub boot_config: KappaLabel71,
    /// `version:u32 LE | sector_size:u32 LE | block_count:u64 LE | header_a:u64 LE |
    ///  header_b:u64 LE | pinned_head:u64 LE | free_head:u64 LE`.
    pub layout_payload: Vec<u8>,
}
impl BareMetalStorageFormat {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (alloc::vec![self.boot_config], self.layout_payload.clone())
    }
}
realization!(
    BareMetalStorageFormat,
    "https://hologram.foundation/realization/bare-metal-storage-format"
);

/// `https://hologram.foundation/realization/runtime-state-region` — a *physical region* holding
/// a [`RuntimeState`] copy on disk (bare-metal §4.5). Operand: the RuntimeState κ that this
/// region currently materializes. Payload: `region_lba:u64 LE | region_sectors:u32 LE |
/// generation:u64 LE | reboot_epoch:u64 LE`. The pair (`generation`, `reboot_epoch`) is the
/// **reboot-monotonic ordering** that resolves G-C1: two regions are compared by `reboot_epoch`
/// first (which is persisted and incremented on each boot) and `generation` within an epoch,
/// not by UorTime (which resets across reboots).
pub struct RuntimeStateRegion {
    pub state: KappaLabel71,
    /// `region_lba | region_sectors | generation | reboot_epoch` LE.
    pub region_payload: Vec<u8>,
}
impl RuntimeStateRegion {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (alloc::vec![self.state], self.region_payload.clone())
    }
    /// Decode `(region_lba, region_sectors, generation, reboot_epoch)` from the region payload.
    pub fn decode(bytes: &[u8]) -> Result<(u64, u32, u64, u64), RealizationError> {
        let p = payload_of(
            "https://hologram.foundation/realization/runtime-state-region",
            bytes,
        )?;
        let mut cur = 0usize;
        let lba = read_u64(&p, &mut cur)?;
        let sectors = read_u32(&p, &mut cur)?;
        let gen_ = read_u64(&p, &mut cur)?;
        let epoch = read_u64(&p, &mut cur)?;
        Ok((lba, sectors, gen_, epoch))
    }
}
realization!(
    RuntimeStateRegion,
    "https://hologram.foundation/realization/runtime-state-region"
);

/// `https://hologram.foundation/realization/hardware-inventory` — the set of HAL devices a
/// bare-metal node has bound, recorded as a κ-graph node at boot (TR class §10.17). Operands:
/// one κ per bound device (each device is itself a codemodule κ — its driver). Payload:
/// `n_block:u32 LE | n_nic:u32 LE` describing how to partition the operand list.
pub struct HardwareInventory {
    /// Block-device driver κs.
    pub block_devices: Vec<KappaLabel71>,
    /// NIC driver κs.
    pub nics: Vec<KappaLabel71>,
}
impl HardwareInventory {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = Vec::with_capacity(self.block_devices.len() + self.nics.len());
        refs.extend_from_slice(&self.block_devices);
        refs.extend_from_slice(&self.nics);
        let mut p = Vec::with_capacity(8);
        p.extend_from_slice(&(self.block_devices.len() as u32).to_le_bytes());
        p.extend_from_slice(&(self.nics.len() as u32).to_le_bytes());
        (refs, p)
    }
}
realization!(
    HardwareInventory,
    "https://hologram.foundation/realization/hardware-inventory"
);

/// `https://hologram.foundation/realization/crash-record` — a captured fault (bare-metal §7.5).
/// Operand: the source RuntimeState κ at crash time; an optional predecessor crash κ chains the
/// post-mortem log. Payload: `(class:u8, code:u32, reboot_epoch:u64, message_bytes)`.
pub struct CrashRecord {
    pub source_state: KappaLabel71,
    pub predecessor: Option<KappaLabel71>,
    pub crash_payload: Vec<u8>,
}
impl CrashRecord {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.source_state];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        (refs, self.crash_payload.clone())
    }
}
realization!(
    CrashRecord,
    "https://hologram.foundation/realization/crash-record"
);

/// `https://hologram.foundation/realization/diagnostic-lba-record` — one diagnostic-log line
/// written to the dedicated diagnostic LBA region (bare-metal §7.6). Operand: the source
/// RuntimeState κ that emitted it; optional predecessor κ chains the diagnostic stream.
/// Payload: `severity:u8 | code:u32 | reboot_epoch:u64 | message`. Append-only by SPINE-5.
pub struct DiagnosticLbaRecord {
    pub source_state: KappaLabel71,
    pub predecessor: Option<KappaLabel71>,
    pub diag_payload: Vec<u8>,
}
impl DiagnosticLbaRecord {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.source_state];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        (refs, self.diag_payload.clone())
    }
}
realization!(
    DiagnosticLbaRecord,
    "https://hologram.foundation/realization/diagnostic-lba-record"
);

/// `https://hologram.foundation/realization/intent-log-record` — an intent-log entry used
/// during crash recovery (bare-metal §5.5). Operands: the affected resource κs (typically the
/// content κ being put / pinned). Payload: `opcode:u8 | params...`. The intent log makes the
/// crash recovery O(1) — the recover path replays only un-committed intents.
pub struct IntentLogRecord {
    pub affected: Vec<KappaLabel71>,
    pub intent_payload: Vec<u8>,
}
impl IntentLogRecord {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (self.affected.clone(), self.intent_payload.clone())
    }
}
realization!(
    IntentLogRecord,
    "https://hologram.foundation/realization/intent-log-record"
);

/// `https://hologram.foundation/realization/gc-mark-state` — a checkpoint of an in-progress
/// reachability-GC mark phase (bare-metal §5.5). Operands: the frontier κs still to walk.
/// Payload: `phase:u8 | marked_count:u64 | evicted_count:u64` (counters). The realization
/// makes long-running GC resumable across reboots — pick up the mark phase from this κ.
pub struct GcMarkState {
    pub frontier: Vec<KappaLabel71>,
    pub gc_payload: Vec<u8>,
}
impl GcMarkState {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (self.frontier.clone(), self.gc_payload.clone())
    }
}
realization!(
    GcMarkState,
    "https://hologram.foundation/realization/gc-mark-state"
);

/// `https://hologram.foundation/realization/hardware-abstraction-traits` — a κ-addressed
/// declaration of the HAL trait surface a bare-metal substrate honors (BlockDevice,
/// NetworkInterface). Operands: codemodule κs for each trait's reference implementation (so a
/// fresh peer can locate, verify, and load the reference adapters by κ alone). Payload:
/// `n_trait_impls:u32 | trait_names...` (length-prefixed names).
pub struct HardwareAbstractionTraits {
    pub trait_impls: Vec<KappaLabel71>,
    pub traits_payload: Vec<u8>,
}
impl HardwareAbstractionTraits {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (self.trait_impls.clone(), self.traits_payload.clone())
    }
}
realization!(
    HardwareAbstractionTraits,
    "https://hologram.foundation/realization/hardware-abstraction-traits"
);

/// `https://hologram.foundation/realization/boot-config` — the **measured-boot** anchor of a
/// bare-metal node (arch §12.6 generalized). Operands: the block-device driver κ, the NIC
/// driver κ, the hardware-abstraction-traits κ, and an optional initial RuntimeState κ.
/// Payload: `policy_bits:u32 LE | initial_reboot_epoch:u64 LE`. The container substrate verifies
/// every driver κ recorded here against the σ-axis at bring-up; a tampered binary fails to boot.
pub struct BootConfig {
    pub block_driver: KappaLabel71,
    pub nic_driver: KappaLabel71,
    pub hal_traits: KappaLabel71,
    pub initial_state: Option<KappaLabel71>,
    /// `policy_bits:u32 LE | initial_reboot_epoch:u64 LE`.
    pub boot_payload: Vec<u8>,
}
impl BootConfig {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.block_driver, self.nic_driver, self.hal_traits];
        if let Some(s) = self.initial_state {
            refs.push(s);
        }
        (refs, self.boot_payload.clone())
    }
}
realization!(
    BootConfig,
    "https://hologram.foundation/realization/boot-config"
);

// ─────────────────── .holo v3 application container (P4, spec 03) ───────────────────
// One format: an application is a manifest naming an ordered list of κ-referenced layers plus
// the child apps it composes (D9). A tensor-only archive is the degenerate single-layer case.

/// A `.holo` layer's kind (spec 03 §v3 structure, §v4) — a **closed** enum, extended only by a
/// format-version bump (exhaustive matching, no catch-all; discriminants are appended, never
/// renumbered). The kind alone fixes whether a layer bears an exit code: an application is "a
/// binary with an exit code", so only the code-bearing kinds may serve as a manifest's `primary`
/// (an app's exit code cannot be undefined).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum LayerKind {
    /// A compiled wasm code module, booted via the engine seam; exit-code bearing (`_start`).
    WasmCodemodule = 0,
    /// A compiled tensor plan, run as an `InferenceSession`; no exit code. The degenerate
    /// single-layer archive (a v2-style compiled graph) is exactly one of these.
    TensorPlan = 1,
    /// A rootfs image, booted in the emulator + κ-disk; exit-code bearing; ISA fixed at provision
    /// (its `aux` tag carries the mandatory `arch`).
    RootfsImage = 2,
    /// A UI view (D10), attached when its surface is ready; no exit code. Its `aux` tag carries the
    /// `surface` (`portable`, `native(ios)`, …).
    View = 3,
    /// A packaged AI inference model, invoked as a callable service; no exit code (FORMAT_VERSION 4,
    /// spec 03 §v4). Its `aux` tag carries the mandatory **engine** identifier (e.g. `uor-r4`) and
    /// its `entry` names the callable service. Hologram is engine-agnostic: it stores and routes
    /// the layer; the named engine interprets it.
    InferenceModel = 4,
}

impl LayerKind {
    /// Whether this kind produces an exit code — a manifest's `primary` MUST be such a layer
    /// (spec 03 §Encoding decisions).
    pub fn has_exit_semantics(self) -> bool {
        matches!(self, LayerKind::WasmCodemodule | LayerKind::RootfsImage)
    }
    fn from_u8(b: u8) -> Result<Self, RealizationError> {
        match b {
            0 => Ok(LayerKind::WasmCodemodule),
            1 => Ok(LayerKind::TensorPlan),
            2 => Ok(LayerKind::RootfsImage),
            3 => Ok(LayerKind::View),
            4 => Ok(LayerKind::InferenceModel),
            _ => Err(RealizationError::Malformed),
        }
    }
}

/// Canonical guest-contract selector for the legacy core-Wasm ABI.
///
/// An empty Wasm layer `aux` remains a byte-compatible alias for this contract. New producers may
/// write this explicit identifier when they need the selector to be visible in canonical identity.
pub const WASM_CONTRACT_CORE_V1: &str = "hologram:guest/core-wasm@1";

/// Canonical guest-contract selector for the core-Wasm session world.
///
/// The guest exports `memory`, `holo_alloc` and the entry `holo_step`. One instance is one
/// session: it keeps its state between steps, and each step returns zero or more responses.
/// It is never an alias of [`WASM_CONTRACT_CORE_V1`]: a `@1` reader must refuse it.
pub const WASM_CONTRACT_CORE_V2: &str = "hologram:guest/core-wasm@2";

/// Canonical guest-contract selector for the core-Wasm checkpoint world.
///
/// The session world with its state made addressable: the guest exports `memory`, `holo_alloc`,
/// the entry `holo_step`, `holo_state` (which locates the resident state's bytes) and
/// `holo_restore` (which installs a state in a fresh instance). PrismPM builds holos for it
/// (its `CORE_WASM_CHECKPOINT`). It is never an alias of [`WASM_CONTRACT_CORE_V1`] or
/// [`WASM_CONTRACT_CORE_V2`]: a reader of either must refuse it.
pub const WASM_CONTRACT_CORE_V3: &str = "hologram:guest/core-wasm@3";

/// Canonical guest-contract selector for the import-free Component Model ABI.
pub const WASM_CONTRACT_COMPONENT_V1: &str = "hologram:guest/component@1";

/// Canonical guest-contract selector for the Component Model ABI with the
/// capability-gated Hologram object-store read interface.
pub const WASM_CONTRACT_COMPONENT_STORE_READ_V1: &str = "hologram:guest/component-store-read@1";

/// Canonical guest-contract selector for the Component Model ABI with the
/// capability-gated Hologram object-store read interface over a fully resolved,
/// bounded typed realization closure. The exact-root store-read selector
/// remains distinct so consumers cannot widen existing grants implicitly.
pub const WASM_CONTRACT_COMPONENT_STORE_GRAPH_READ_V1: &str =
    "hologram:guest/component-store-graph-read@1";

/// Canonical guest-contract selector for the Component Model ABI with the
/// capability-gated Hologram object-store write interface.
pub const WASM_CONTRACT_COMPONENT_STORE_WRITE_V1: &str = "hologram:guest/component-store-write@1";

/// Canonical guest-contract selector for the Component Model ABI with the
/// capability-gated Hologram channel publish interface.
pub const WASM_CONTRACT_COMPONENT_CHANNEL_PUBLISH_V1: &str =
    "hologram:guest/component-channel-publish@1";

/// Canonical guest-contract selector for the Component Model ABI with the
/// capability-gated Hologram channel subscribe interface.
pub const WASM_CONTRACT_COMPONENT_CHANNEL_SUBSCRIBE_V1: &str =
    "hologram:guest/component-channel-subscribe@1";

/// Canonical guest-contract selector for the Component Model ABI with the
/// capability-gated, host-mediated HTTPS fetch interface.
pub const WASM_CONTRACT_COMPONENT_NETWORK_FETCH_V1: &str =
    "hologram:guest/component-network-fetch@1";

/// One layer of a `.holo` v3 application: a κ-referenced payload plus its boot descriptor. The
/// `entry` is the layer's entrypoint (like `main`); `aux` is the kind-specific tag — the **arch**
/// for a rootfs-image (mandatory, ISA fixed at provision), the **surface** for a view, or the
/// **engine** for an inference-model (mandatory, v4), a closed guest-contract selector for Wasm,
/// and empty for tensor plans. Empty Wasm `aux` is the byte-compatible core-Wasm v1 alias.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layer {
    pub kind: LayerKind,
    /// The layer's payload κ (a codemodule, tensor plan, rootfs image, view bundle, or inference
    /// model). Dedup spans layers: a model shared by two layers is stored once (Law L3).
    pub content: KappaLabel71,
    /// Entrypoint name (e.g. `_start`, a session id, `boot`, or a callable service name for an
    /// inference-model layer).
    pub entry: String,
    /// Kind-specific tag: guest contract for Wasm, arch for rootfs-image, surface for view, engine
    /// for inference-model, and empty for tensor plans.
    pub aux: String,
}

impl Layer {
    /// A portable wasm code-module layer (exit-bearing).
    pub fn wasm(content: KappaLabel71, entry: impl Into<String>) -> Self {
        Self {
            kind: LayerKind::WasmCodemodule,
            content,
            entry: entry.into(),
            aux: String::new(),
        }
    }
    /// A wasm layer with an explicit canonical guest-contract selector.
    ///
    /// [`WASM_CONTRACT_CORE_V1`], [`WASM_CONTRACT_CORE_V2`], [`WASM_CONTRACT_CORE_V3`],
    /// [`WASM_CONTRACT_COMPONENT_V1`],
    /// [`WASM_CONTRACT_COMPONENT_STORE_READ_V1`],
    /// [`WASM_CONTRACT_COMPONENT_STORE_GRAPH_READ_V1`],
    /// [`WASM_CONTRACT_COMPONENT_STORE_WRITE_V1`],
    /// [`WASM_CONTRACT_COMPONENT_CHANNEL_PUBLISH_V1`], and
    /// [`WASM_CONTRACT_COMPONENT_CHANNEL_SUBSCRIBE_V1`], and
    /// [`WASM_CONTRACT_COMPONENT_NETWORK_FETCH_V1`] are the accepted selectors.
    /// Use [`Layer::wasm`] to retain the empty-tag compatibility encoding.
    pub fn wasm_with_contract(
        content: KappaLabel71,
        entry: impl Into<String>,
        contract: impl Into<String>,
    ) -> Self {
        Self {
            kind: LayerKind::WasmCodemodule,
            content,
            entry: entry.into(),
            aux: contract.into(),
        }
    }
    /// A tensor-plan layer (no exit code) — the degenerate single-layer archive is one of these.
    pub fn tensor(content: KappaLabel71, entry: impl Into<String>) -> Self {
        Self {
            kind: LayerKind::TensorPlan,
            content,
            entry: entry.into(),
            aux: String::new(),
        }
    }
    /// A rootfs-image layer for a fixed `arch` (exit-bearing; ISA fixed at provision).
    pub fn rootfs(
        content: KappaLabel71,
        entry: impl Into<String>,
        arch: impl Into<String>,
    ) -> Self {
        Self {
            kind: LayerKind::RootfsImage,
            content,
            entry: entry.into(),
            aux: arch.into(),
        }
    }
    /// A view layer for a `surface` (D10; no exit code — attached when the surface is ready).
    pub fn view(content: KappaLabel71, surface: impl Into<String>) -> Self {
        Self {
            kind: LayerKind::View,
            content,
            entry: String::new(),
            aux: surface.into(),
        }
    }
    /// An inference-model layer (v4; no exit code) served by `engine` under the callable service
    /// name `entry`. Hologram is engine-agnostic — `engine` is an opaque identifier (e.g.
    /// `"uor-r4"`) resolved by the host at invocation time.
    pub fn inference_model(
        content: KappaLabel71,
        entry: impl Into<String>,
        engine: impl Into<String>,
    ) -> Self {
        Self {
            kind: LayerKind::InferenceModel,
            content,
            entry: entry.into(),
            aux: engine.into(),
        }
    }
}

/// Why an [`AppManifest`] is not loadable (spec 03 §Encoding decisions — validated at load, before
/// any layer boots). Distinct from [`RealizationError`] (which is about malformed *bytes*): these
/// are well-formed manifests that violate the format's execution invariants.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ManifestError {
    /// A manifest has no layers (an application has at least one).
    NoLayers,
    /// `primary` does not index any layer.
    PrimaryOutOfRange,
    /// `primary` indexes a layer with no exit semantics (tensor-plan or view).
    PrimaryNotExitBearing,
    /// A rootfs-image layer is missing its mandatory `arch` tag (ISA fixed at provision).
    RootfsMissingArch,
    /// A tensor-plan carries an `aux` tag it must not.
    PortableLayerHasArch,
    /// A wasm-codemodule names a guest contract outside the closed supported identifier set.
    UnsupportedWasmContract,
    /// A view layer is missing its `surface` tag.
    ViewMissingSurface,
    /// An inference-model layer (v4) is missing its callable service name (`entry`).
    EmptyLayerEntry,
    /// An inference-model layer (v4) is missing its mandatory engine tag (`aux`).
    MissingEngineTag,
    /// Two layers share one non-empty `entry` name — service names are the invoke seam, so they
    /// must be unique within a manifest.
    DuplicateLayerEntry,
}

/// One layer of a PrismPM holo v6 manifest, as its manifest states it (see
/// [`AppManifest::from_prism_v6`]): the layer's `kappa`, its `entry`, and its tag, which is the
/// `contract` for the guest layer and the `surface` for the view layer.
#[derive(Clone, Copy, Debug)]
pub struct PrismV6Layer<'a> {
    pub kappa: KappaLabel71,
    pub entry: &'a str,
    pub tag: &'a str,
}

/// `https://hologram.foundation/realization/app-manifest` — a `.holo` v3 application (spec 03).
/// **One format**: the manifest embeds every layer κ, every child `(app κ, caps κ)`, and the
/// required-capabilities κ as operands, so [`references`](crate::Realization::references) yields the
/// whole application's reachability closure — migrating an app between peers is
/// `resolve_closure(app κ)`, the same operation as migrating any content. A tensor-only archive is
/// the degenerate single-layer case (one `TensorPlan` layer, `primary == None`, no children).
pub struct AppManifest {
    /// Index of the layer whose exit code IS the application's exit code — must be exit-bearing.
    /// `None` for a non-executable archive (a degenerate tensor-only / library artifact has no
    /// app exit code; "running" it is opening a session).
    pub primary: Option<u32>,
    /// The `CapabilitySet` κ the app needs; provision checks `granted ⊇ requires` and fails fast.
    /// The grant, not this request, is what the runtime enforces — `requires` is a declaration.
    pub requires: KappaLabel71,
    /// Ordered layers; boot order = index order.
    pub layers: Vec<Layer>,
    /// Composed child apps (D9): each `(app κ, delegated caps κ)`. The delegated set must be a
    /// subset of the parent's effective set (attenuation only — enforced at `spawn_child`, not
    /// here; amplification is unrepresentable).
    pub children: Vec<(KappaLabel71, KappaLabel71)>,
}

impl AppManifest {
    /// Sentinel encoding `primary == None` in the canonical payload (a manifest with 2³²−1 layers
    /// is not representable, so the top u32 is free as a "no primary" marker).
    const NO_PRIMARY: u32 = u32::MAX;

    /// The degenerate single-layer archive (spec 03 §Degenerate case): one tensor-plan layer, no
    /// primary, no children — what the compiler emits for a compile-only tensor graph by default.
    pub fn single_tensor_plan(
        content: KappaLabel71,
        entry: impl Into<String>,
        requires: KappaLabel71,
    ) -> Self {
        Self {
            primary: None,
            requires,
            layers: alloc::vec![Layer::tensor(content, entry)],
            children: Vec::new(),
        }
    }

    /// The Hologram application a PrismPM holo v6 is, from its manifest alone.
    ///
    /// A Prism holo v6 (`prism/holo/6`, PrismPM ADR-018) states its application in its manifest
    /// object: `requires` (the capability-set κ) and two layers, the guest (`kind: "wasm"`,
    /// `kappa`, `entry`, `contract`) and the view (`kind: "view"`, `kappa`, `entry`, `surface`).
    /// Its objects are stored under the same `blake3:` κ-labels Hologram uses, so the projection is
    /// these fields in this order: the wasm layer first and primary, then the view, and no
    /// children. It is a pure function of the stated fields, with no store lookup, clock or tool
    /// choice in it, so every tool gives one app one κ. For a stateless app it is byte-identical
    /// to the 356-byte application manifest of the same app's holo v4.
    ///
    /// The guest must name one of PrismPM's core-Wasm worlds ([`WASM_CONTRACT_CORE_V1`],
    /// [`WASM_CONTRACT_CORE_V2`], [`WASM_CONTRACT_CORE_V3`]); anything else is refused as
    /// [`ManifestError::UnsupportedWasmContract`]. The result is validated like any manifest.
    pub fn from_prism_v6(
        requires: KappaLabel71,
        guest: PrismV6Layer<'_>,
        view: PrismV6Layer<'_>,
    ) -> Result<Self, ManifestError> {
        if !matches!(
            guest.tag,
            WASM_CONTRACT_CORE_V1 | WASM_CONTRACT_CORE_V2 | WASM_CONTRACT_CORE_V3
        ) {
            return Err(ManifestError::UnsupportedWasmContract);
        }
        let manifest = AppManifest {
            primary: Some(0),
            requires,
            layers: alloc::vec![
                Layer {
                    kind: LayerKind::WasmCodemodule,
                    content: guest.kappa,
                    entry: guest.entry.into(),
                    aux: guest.tag.into(),
                },
                Layer {
                    kind: LayerKind::View,
                    content: view.kappa,
                    entry: view.entry.into(),
                    aux: view.tag.into(),
                },
            ],
            children: Vec::new(),
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate the manifest's execution invariants (spec 03 §Encoding decisions). Called at load,
    /// before any layer boots — see [`ManifestError`] for the rejection reasons.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.layers.is_empty() {
            return Err(ManifestError::NoLayers);
        }
        self.validate_primary()?;
        for layer in &self.layers {
            validate_layer_descriptor(layer)?;
        }
        if has_duplicate_entries(&self.layers) {
            return Err(ManifestError::DuplicateLayerEntry);
        }
        Ok(())
    }

    /// `primary`, when present, must index a layer with exit semantics (an app's exit code cannot
    /// be undefined). `None` is a non-executable / library artifact.
    fn validate_primary(&self) -> Result<(), ManifestError> {
        let Some(i) = self.primary else {
            return Ok(());
        };
        let layer = self
            .layers
            .get(i as usize)
            .ok_or(ManifestError::PrimaryOutOfRange)?;
        if !layer.kind.has_exit_semantics() {
            return Err(ManifestError::PrimaryNotExitBearing);
        }
        Ok(())
    }

    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = Vec::with_capacity(1 + self.layers.len() + 2 * self.children.len());
        refs.push(self.requires);
        for l in &self.layers {
            refs.push(l.content);
        }
        for (app, caps) in &self.children {
            refs.push(*app);
            refs.push(*caps);
        }
        let mut p = Vec::new();
        p.extend_from_slice(&self.primary.unwrap_or(Self::NO_PRIMARY).to_le_bytes());
        p.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            p.push(l.kind as u8);
            p.extend_from_slice(&(l.entry.len() as u32).to_le_bytes());
            p.extend_from_slice(l.entry.as_bytes());
            p.extend_from_slice(&(l.aux.len() as u32).to_le_bytes());
            p.extend_from_slice(l.aux.as_bytes());
        }
        p.extend_from_slice(&(self.children.len() as u32).to_le_bytes());
        (refs, p)
    }

    /// Decode a canonical app-manifest form back into its structured view — the inverse of
    /// `canonicalize`. Recovers `primary`, the ordered layers (kinds + entrypoints + tags, with
    /// each layer's κ re-bound from the operand list), and the composed children.
    pub fn decode(bytes: &[u8]) -> Result<AppManifest, RealizationError> {
        let refs = <Self as crate::Realization>::references(bytes)?;
        let payload = payload_of(
            "https://hologram.foundation/realization/app-manifest",
            bytes,
        )?;
        let mut cur = 0usize;
        let primary_raw = read_u32(&payload, &mut cur)?;
        let primary = (primary_raw != Self::NO_PRIMARY).then_some(primary_raw);
        let n_layers = read_u32(&payload, &mut cur)? as usize;
        // refs = [requires, layer κ × n_layers, (app κ, caps κ) × n_children].
        let requires = *refs.first().ok_or(RealizationError::Malformed)?;
        // Bounds use checked arithmetic: `n_layers`/`n_children` are attacker-controlled u32s and
        // `usize` is 32-bit on wasm32 / bare-metal, where `1 + n_layers` (etc.) would otherwise
        // overflow on hostile bytes (parser-hardening, spec 03). Allocation is bounded by the real
        // ref count, never the declared count — no unbounded inflation.
        let layers_end = n_layers.checked_add(1).ok_or(RealizationError::Malformed)?;
        let layer_refs = refs.get(1..layers_end).ok_or(RealizationError::Malformed)?;
        let mut layers = Vec::with_capacity(layer_refs.len());
        for content in layer_refs {
            let kind = LayerKind::from_u8(*payload.get(cur).ok_or(RealizationError::Truncated)?)?;
            cur += 1;
            let entry = read_str(&payload, &mut cur)?;
            let aux = read_str(&payload, &mut cur)?;
            layers.push(Layer {
                kind,
                content: *content,
                entry,
                aux,
            });
        }
        let n_children = read_u32(&payload, &mut cur)? as usize;
        let child_refs = refs.get(layers_end..).ok_or(RealizationError::Malformed)?;
        let expected_child_refs = n_children
            .checked_mul(2)
            .ok_or(RealizationError::Malformed)?;
        if child_refs.len() != expected_child_refs {
            return Err(RealizationError::Malformed);
        }
        let mut children = Vec::with_capacity(n_children);
        for child_index in 0..n_children {
            let offset = child_index * 2;
            children.push((child_refs[offset], child_refs[offset + 1]));
        }
        Ok(AppManifest {
            primary,
            requires,
            layers,
            children,
        })
    }
}

/// Per-layer descriptor invariants (spec 03 §Encoding decisions + §v4): which kinds require or
/// constrain the `aux` tag, and the v4 inference-model service-name / engine-tag requirements.
fn validate_layer_descriptor(layer: &Layer) -> Result<(), ManifestError> {
    match layer.kind {
        LayerKind::RootfsImage if layer.aux.is_empty() => Err(ManifestError::RootfsMissingArch),
        LayerKind::View if layer.aux.is_empty() => Err(ManifestError::ViewMissingSurface),
        LayerKind::WasmCodemodule
            if !matches!(
                layer.aux.as_str(),
                "" | WASM_CONTRACT_CORE_V1
                    | WASM_CONTRACT_CORE_V2
                    | WASM_CONTRACT_CORE_V3
                    | WASM_CONTRACT_COMPONENT_V1
                    | WASM_CONTRACT_COMPONENT_STORE_READ_V1
                    | WASM_CONTRACT_COMPONENT_STORE_GRAPH_READ_V1
                    | WASM_CONTRACT_COMPONENT_STORE_WRITE_V1
                    | WASM_CONTRACT_COMPONENT_CHANNEL_PUBLISH_V1
                    | WASM_CONTRACT_COMPONENT_CHANNEL_SUBSCRIBE_V1
                    | WASM_CONTRACT_COMPONENT_NETWORK_FETCH_V1
            ) =>
        {
            Err(ManifestError::UnsupportedWasmContract)
        }
        LayerKind::TensorPlan if !layer.aux.is_empty() => Err(ManifestError::PortableLayerHasArch),
        LayerKind::InferenceModel if layer.entry.is_empty() => Err(ManifestError::EmptyLayerEntry),
        LayerKind::InferenceModel if layer.aux.is_empty() => Err(ManifestError::MissingEngineTag),
        _ => Ok(()),
    }
}

/// Whether two layers share one non-empty `entry` name — service names are the invoke seam, so
/// they must be unique within a manifest (empty entries, e.g. view layers, are exempt).
fn has_duplicate_entries(layers: &[Layer]) -> bool {
    layers.iter().enumerate().any(|(i, layer)| {
        !layer.entry.is_empty() && layers[..i].iter().any(|l| l.entry == layer.entry)
    })
}

realization!(
    AppManifest,
    "https://hologram.foundation/realization/app-manifest"
);

// ─────────────────── networks (P5, spec 04) ───────────────────
// A Network is the VPC analogue — itself a κ-addressed realization. It is created by *publishing*
// this realization (no server, no RPC); peers resolve and apply it. Tiers gate capability at the
// protocol boundary.

/// A network's tier (spec 04 §Tiers) — the capability gate applied at the **protocol boundary**. A
/// closed enum (exhaustive matching, no catch-all).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum NetworkTier {
    /// Open policy — anyone may fetch/announce/discover.
    Public = 0,
    /// Capability-gated — fetch/announce/discover require a capability proof derived from
    /// membership; non-members are refused at the protocol boundary.
    Restricted = 1,
    /// Restricted **plus** payload encryption (ships in P6). The word "private" is reserved until
    /// encryption exists — capability-wise it gates exactly like `Restricted`.
    Private = 2,
}

impl NetworkTier {
    fn from_u8(b: u8) -> Result<Self, RealizationError> {
        match b {
            0 => Ok(NetworkTier::Public),
            1 => Ok(NetworkTier::Restricted),
            2 => Ok(NetworkTier::Private),
            _ => Err(RealizationError::Malformed),
        }
    }

    /// The **protocol-boundary** capability gate (spec 04 §Tiers / NW-2): whether a peer may
    /// perform `op`, decided *only* from the tier and whether the peer is a member — never from the
    /// payload, store state, or any business data. That the gate's inputs are exactly
    /// `(tier, is_member)` is what makes the check structurally a boundary check: it cannot live in
    /// business logic because it is given none. Public admits anyone; restricted/private require
    /// membership. (Private additionally encrypts the payload — a P6 concern, not this capability gate.)
    #[must_use]
    pub fn admits(self, _op: NetworkOp, peer_is_member: bool) -> bool {
        match self {
            NetworkTier::Public => true,
            NetworkTier::Restricted | NetworkTier::Private => peer_is_member,
        }
    }
}

/// A network operation gated at the protocol boundary (spec 04): the three verbs a peer performs
/// against a network — the surface [`NetworkTier::admits`] arbitrates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NetworkOp {
    /// Publish content into the network's shared store.
    Store,
    /// Resolve content by κ from the network.
    Fetch,
    /// Advertise possession of a κ to the network.
    Announce,
}

/// `https://hologram.foundation/realization/network` — a network (the VPC analogue, spec 04),
/// itself κ-addressed. Operands: the **membership** set (operator / peer-endpoint κs), the
/// **policy** CapabilitySet κ (admission + fetch/announce/discover rights + quotas), and an
/// optional **parent-network** κ. Payload: the membership count (so the operands split back) + the
/// tier byte. `references()` recovers exactly those operand κs — no side tables (NW-1).
///
/// **Nesting is reserved, not implemented** (spec 04 §Nesting): `parent` may be carried, but P5 is
/// flat networks only — subnet policy-composition semantics get their own design.
pub struct Network {
    /// Operator / peer-endpoint κs that constitute the network's membership.
    pub membership: Vec<KappaLabel71>,
    /// The policy CapabilitySet κ (admission + fetch/announce/discover rights + quotas).
    pub policy: KappaLabel71,
    /// Optional parent-network κ — reserved for nesting; flat networks only in P5.
    pub parent: Option<KappaLabel71>,
    /// The capability tier gating the protocol boundary.
    pub tier: NetworkTier,
    /// The network's **symmetric-key κ** for the `Private` tier (spec 04 §Private): the key material
    /// is content at this κ, so access to it is gated by the restricted-tier membership (a member's
    /// capability grants the fetch). `None` for Public/Restricted networks. Payload published on a
    /// Private network is sealed with this key ([`crate::seal_private`]).
    pub key_ref: Option<KappaLabel71>,
}

impl Network {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = Vec::with_capacity(self.membership.len() + 3);
        refs.extend_from_slice(&self.membership);
        refs.push(self.policy);
        // Two tail optionals — record presence in a flags byte (avoids positional ambiguity).
        let mut flags = 0u8;
        if let Some(kr) = self.key_ref {
            refs.push(kr);
            flags |= 0b01;
        }
        if let Some(p) = self.parent {
            refs.push(p);
            flags |= 0b10;
        }
        // Payload: membership count (so `references()` splits back), tier byte, optional-flags byte.
        let mut p = Vec::with_capacity(6);
        p.extend_from_slice(&(self.membership.len() as u32).to_le_bytes());
        p.push(self.tier as u8);
        p.push(flags);
        (refs, p)
    }

    /// Decode a canonical network form back into its structured view — the inverse of
    /// `canonicalize`. Recovers the membership set, policy κ, tier, key κ, and optional parent κ.
    pub fn decode(bytes: &[u8]) -> Result<Network, RealizationError> {
        let refs = <Self as crate::Realization>::references(bytes)?;
        let payload = payload_of("https://hologram.foundation/realization/network", bytes)?;
        let mut cur = 0usize;
        let n_membership = read_u32(&payload, &mut cur)? as usize;
        let tier = NetworkTier::from_u8(*payload.get(cur).ok_or(RealizationError::Truncated)?)?;
        cur += 1;
        let flags = *payload.get(cur).ok_or(RealizationError::Truncated)?;
        // refs = [membership × n, policy, key_ref?, parent?] — tail presence per `flags`.
        let membership = refs
            .get(..n_membership)
            .ok_or(RealizationError::Malformed)?
            .to_vec();
        let policy = *refs.get(n_membership).ok_or(RealizationError::Malformed)?;
        // Overflow-safe indexing (attacker-controlled n_membership; 32-bit usize on wasm/bare-metal).
        let mut tail = n_membership
            .checked_add(1)
            .ok_or(RealizationError::Malformed)?;
        let key_ref = if flags & 0b01 != 0 {
            let kr = *refs.get(tail).ok_or(RealizationError::Malformed)?;
            tail = tail.checked_add(1).ok_or(RealizationError::Malformed)?;
            Some(kr)
        } else {
            None
        };
        let parent = if flags & 0b10 != 0 {
            Some(*refs.get(tail).ok_or(RealizationError::Malformed)?)
        } else {
            None
        };
        Ok(Network {
            membership,
            policy,
            parent,
            tier,
            key_ref,
        })
    }

    /// Whether this network's tier ↔ key binding is well-formed (spec 04 §Private): the `Private`
    /// tier MUST bind a symmetric-key κ (`key_ref`); `Public`/`Restricted` MUST NOT — encryption is
    /// Private-only, and a key on an unencrypted tier would be a false promise of confidentiality.
    #[must_use]
    pub fn key_binding_ok(&self) -> bool {
        match self.tier {
            NetworkTier::Private => self.key_ref.is_some(),
            NetworkTier::Public | NetworkTier::Restricted => self.key_ref.is_none(),
        }
    }
}
realization!(Network, "https://hologram.foundation/realization/network");

// ─────────────────── attestation keys (P6, spec 07 R3) ───────────────────

/// `https://hologram.foundation/realization/attestation-key` — a signing key **bound to a
/// κ-addressed identity as published content** (spec 07 R3). The key's identity IS its κ (the
/// address of this realization) — self-sovereign key material published as content, exactly like
/// Operator identity, never a second identity surface smuggled in through certificates (law 2
/// applies to attestation too). Operands: **none** — a key is a leaf identity (like `PeerEndpoint`).
/// Payload: `scheme:u8 ‖ public_key_bytes`, so the key is self-describing.
///
/// **Rotation** publishes a *new* key as new content (a new κ); old attestations stay verifiable
/// against the key κ that made them. **Revocation** is an append-only event, never deletion — you
/// cannot remove a key from a κ-store, only publish its revocation and require verifiers to check
/// the chain.
pub struct AttestationKey {
    /// Signature-scheme id (e.g. ed25519), kept in the payload so the key is self-describing.
    pub scheme: u8,
    /// The public key material — published as content; its κ is the key's one identity.
    pub public_key: Vec<u8>,
}

impl AttestationKey {
    pub fn new(scheme: u8, public_key: Vec<u8>) -> Self {
        Self { scheme, public_key }
    }
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut payload = Vec::with_capacity(1 + self.public_key.len());
        payload.push(self.scheme);
        payload.extend_from_slice(&self.public_key);
        (Vec::new(), payload) // no operands — a key is a leaf identity
    }
    /// Recover `(scheme, public_key)` from a canonical attestation-key form.
    pub fn decode(bytes: &[u8]) -> Result<(u8, Vec<u8>), RealizationError> {
        let payload = payload_of(
            "https://hologram.foundation/realization/attestation-key",
            bytes,
        )?;
        let scheme = *payload.first().ok_or(RealizationError::Truncated)?;
        Ok((scheme, payload[1..].to_vec()))
    }
}
realization!(
    AttestationKey,
    "https://hologram.foundation/realization/attestation-key"
);

// ─────────────────── audit trail (P6, spec 07 R2) ───────────────────

/// A container lifecycle transition (spec 07 R2) — the events the audit seam records. A closed
/// enum (exhaustive matching, no catch-all): `boot` spawns; `suspend`/`resume`/`terminate` follow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum LifecycleTransition {
    /// `boot` — the container spawned and is running.
    Spawn = 0,
    /// `suspend` — captured to a κ snapshot.
    Suspend = 1,
    /// `resume` — restarted from a snapshot.
    Resume = 2,
    /// `terminate` — ended, not resumable.
    Terminate = 3,
}

impl LifecycleTransition {
    fn from_u8(b: u8) -> Result<Self, RealizationError> {
        match b {
            0 => Ok(LifecycleTransition::Spawn),
            1 => Ok(LifecycleTransition::Suspend),
            2 => Ok(LifecycleTransition::Resume),
            3 => Ok(LifecycleTransition::Terminate),
            _ => Err(RealizationError::Malformed),
        }
    }
}

/// `https://hologram.foundation/realization/audit-event` — one lifecycle-transition record in the
/// append-only **audit κ-chain** (spec 07 R2). Operands: the subject container κ + the predecessor
/// audit-event κ (the chain link; absent at the head). Payload: the transition byte. This is the
/// **one seam** every lifecycle transition emits through — SPINE-5 makes the chain tamper-evident
/// for free, and because it is κ-content the audit trail needs no separate access-control mechanism.
pub struct AuditEvent {
    /// The container whose lifecycle this records.
    pub subject: KappaLabel71,
    /// The prior audit-event κ (the append-only chain link); `None` at the chain head.
    pub predecessor: Option<KappaLabel71>,
    /// Which transition occurred.
    pub transition: LifecycleTransition,
}

impl AuditEvent {
    /// The audit seam: mint the event recording `transition` on `subject`, linked to the prior
    /// audit-event κ (`predecessor`). Every lifecycle transition passes through here — no bypass.
    #[must_use]
    pub fn record(
        transition: LifecycleTransition,
        subject: KappaLabel71,
        predecessor: Option<KappaLabel71>,
    ) -> Self {
        Self {
            subject,
            predecessor,
            transition,
        }
    }
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.subject];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        (refs, alloc::vec![self.transition as u8])
    }
    /// Recover the recorded transition from a canonical audit-event form.
    pub fn transition_of(bytes: &[u8]) -> Result<LifecycleTransition, RealizationError> {
        let p = payload_of("https://hologram.foundation/realization/audit-event", bytes)?;
        LifecycleTransition::from_u8(*p.first().ok_or(RealizationError::Truncated)?)
    }
}
realization!(
    AuditEvent,
    "https://hologram.foundation/realization/audit-event"
);

// ─────────────────── key revocation (P6, spec 07 R3) ───────────────────

/// `https://hologram.foundation/realization/revocation-event` — an **append-only** revocation of a
/// key (attestation / operator / network), spec 07 R3. You cannot delete a key from a κ-store; you
/// publish this event and require verifiers to check the chain. The complement of key **rotation**
/// (a new [`AttestationKey`] published as new content): rotation supersedes, revocation invalidates.
/// Operands: the revoked key κ + the predecessor revocation-event κ (the chain link; `None` at the
/// head). Payload: a `reason:u8` code. SPINE-5 makes the revocation list tamper-evident for free.
pub struct RevocationEvent {
    /// The key κ being revoked.
    pub revoked_key: KappaLabel71,
    /// The `AttestationKey` κ of the authority that signed this revocation — its public key verifies
    /// the signature (bound as content, never a second identity surface, R3/GV-3).
    pub revoker_key: KappaLabel71,
    /// The prior revocation-event κ (the append-only chain link); `None` at the head.
    pub predecessor: Option<KappaLabel71>,
    /// A revocation reason code (opaque to the format; `0` = unspecified).
    pub reason: u8,
    /// The detached signature by `revoker_key` over this revocation's facts.
    pub signature: Vec<u8>,
}

impl RevocationEvent {
    /// A new (unsigned) revocation; set [`signature`](Self::signature) after signing
    /// [`signable_bytes`](Self::signable_bytes).
    #[must_use]
    pub fn new(
        revoked_key: KappaLabel71,
        revoker_key: KappaLabel71,
        predecessor: Option<KappaLabel71>,
        reason: u8,
    ) -> Self {
        Self {
            revoked_key,
            revoker_key,
            predecessor,
            reason,
            signature: Vec::new(),
        }
    }
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        let mut refs = alloc::vec![self.revoked_key, self.revoker_key];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        let mut payload = Vec::with_capacity(1 + self.signature.len());
        payload.push(self.reason);
        payload.extend_from_slice(&self.signature);
        (refs, payload)
    }
    /// Decode a canonical revocation-event form back into its structured view.
    pub fn decode(bytes: &[u8]) -> Result<RevocationEvent, RealizationError> {
        let refs = <Self as crate::Realization>::references(bytes)?;
        let payload = payload_of(
            "https://hologram.foundation/realization/revocation-event",
            bytes,
        )?;
        let revoked_key = *refs.first().ok_or(RealizationError::Malformed)?;
        let revoker_key = *refs.get(1).ok_or(RealizationError::Malformed)?;
        let predecessor = refs.get(2).copied();
        let reason = *payload.first().ok_or(RealizationError::Truncated)?;
        Ok(RevocationEvent {
            revoked_key,
            revoker_key,
            predecessor,
            reason,
            signature: payload[1..].to_vec(),
        })
    }
    /// The bytes the signature covers — the revocation's facts (revoked key, revoker key,
    /// predecessor, reason) with an empty signature, so it commits to what is revoked and by whom
    /// but not to itself.
    pub fn signable_bytes(&self) -> Vec<u8> {
        let mut refs = alloc::vec![self.revoked_key, self.revoker_key];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        encode(
            "https://hologram.foundation/realization/revocation-event",
            &refs,
            &[self.reason],
        )
    }
    /// Verify this revocation's signature under the revoker's `public_key` through a
    /// [`SignatureVerifier`](crate::SignatureVerifier) seam.
    pub fn verify<V: crate::SignatureVerifier>(&self, verifier: &V, public_key: &[u8]) -> bool {
        verifier.verify(public_key, &self.signable_bytes(), &self.signature)
    }

    /// Walk the append-only revocation chain from `chain_head` over `store`, returning whether `key`
    /// has been revoked (spec 07 R3: "require verifiers to check the chain"). **Structural** — does
    /// not verify signatures; use it with a trusted store, or [`is_revoked_signed`](Self::is_revoked_signed)
    /// across a trust boundary. Bounded by the chain length; stops at the head or a broken/foreign
    /// link. A revoker cannot un-revoke — the chain only grows.
    pub fn is_revoked(
        key: &KappaLabel71,
        chain_head: &KappaLabel71,
        store: &dyn crate::KappaStore,
    ) -> Result<bool, crate::StoreError> {
        let mut cursor = Some(*chain_head);
        while let Some(k) = cursor {
            let Some(bytes) = store.get(&k)? else { break };
            let Ok(ev) = Self::decode(bytes.as_ref()) else {
                break;
            };
            if &ev.revoked_key == key {
                return Ok(true);
            }
            cursor = ev.predecessor;
        }
        Ok(false)
    }

    /// Like [`is_revoked`](Self::is_revoked) but **authenticated** (spec 07 R3 authorization): honor
    /// only revocations whose signature verifies under a *trusted* revoker. `trusted_revoker(revoker
    /// κ)` returns that authority's public key if it is authorized to revoke, else `None`. An
    /// unsigned, forged, or untrusted-revoker event is skipped — so a hostile party cannot revoke
    /// another's key (closing the "anyone revokes anyone" gap).
    pub fn is_revoked_signed<V, F>(
        key: &KappaLabel71,
        chain_head: &KappaLabel71,
        store: &dyn crate::KappaStore,
        verifier: &V,
        trusted_revoker: F,
    ) -> Result<bool, crate::StoreError>
    where
        V: crate::SignatureVerifier,
        F: Fn(&KappaLabel71) -> Option<Vec<u8>>,
    {
        let mut cursor = Some(*chain_head);
        while let Some(k) = cursor {
            let Some(bytes) = store.get(&k)? else { break };
            let Ok(ev) = Self::decode(bytes.as_ref()) else {
                break;
            };
            if &ev.revoked_key == key {
                if let Some(public_key) = trusted_revoker(&ev.revoker_key) {
                    if ev.verify(verifier, &public_key) {
                        return Ok(true);
                    }
                }
                // Unsigned / forged / untrusted revoker — ignore this event; a later valid
                // revocation of the same key may still count.
            }
            cursor = ev.predecessor;
        }
        Ok(false)
    }
}
realization!(
    RevocationEvent,
    "https://hologram.foundation/realization/revocation-event"
);

// ─────────────────── session attestation (P6, spec 07 R3) ───────────────────

/// `https://hologram.foundation/realization/session-attestation` — a space's signed statement of
/// **where and how** a workload ran (spec 07 R3): *"session booted app κ under capability-set κ on
/// space-impl κ at engine κ"*. Operands (the bound facts, recovered by `references()` — no side
/// tables): the app κ, the capability-set κ, the space-impl κ, the engine κ, and the **signing key**
/// κ (an [`AttestationKey`], bound as content — never a second identity surface, R3/GV-3). Payload:
/// the detached signature over the canonical attested bytes.
///
/// Because identity is the content address, the attested facts are **tamper-evident**: change any
/// bound κ and the attestation κ changes. A verifier resolves the signing-key κ (and checks it
/// against the [`RevocationEvent`] chain), then verifies the signature — the format binds the facts;
/// the signature scheme (ed25519) is the verifier's, a follow-on. This is the additive, non-breaking
/// "attestation section" R3 requires (a separate realization referencing what it attests, so
/// existing `Snapshot` κs are untouched).
pub struct SessionAttestation {
    /// The application κ that ran.
    pub app: KappaLabel71,
    /// The capability-set κ it ran under.
    pub caps: KappaLabel71,
    /// The space-impl κ it ran on (a space build is itself content).
    pub space: KappaLabel71,
    /// The engine κ that executed it.
    pub engine: KappaLabel71,
    /// The `AttestationKey` κ that signed this statement (bound as content, not a second identity).
    pub signing_key: KappaLabel71,
    /// The detached signature over the canonical attested bytes (scheme per the signing key).
    pub signature: Vec<u8>,
}

impl SessionAttestation {
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (
            alloc::vec![
                self.app,
                self.caps,
                self.space,
                self.engine,
                self.signing_key
            ],
            self.signature.clone(),
        )
    }
    /// Recover the detached signature bytes from a canonical session-attestation form.
    pub fn signature_of(bytes: &[u8]) -> Result<Vec<u8>, RealizationError> {
        payload_of(
            "https://hologram.foundation/realization/session-attestation",
            bytes,
        )
    }

    /// The bytes the signature covers — the κ-embedding of the bound facts (app / caps / space /
    /// engine / signing-key κs) with an **empty** payload, so the signature commits to *where and
    /// how it ran* and to the signing key, but not to itself. A verifier reconstructs this and
    /// checks the detached signature against the signing key's public key.
    pub fn signable_bytes(&self) -> Vec<u8> {
        let (refs, _sig) = self.parts();
        encode(
            "https://hologram.foundation/realization/session-attestation",
            &refs,
            &[],
        )
    }

    /// Verify the attestation's signature under `public_key` (the resolved [`AttestationKey`]
    /// material) through a [`SignatureVerifier`](crate::SignatureVerifier) seam (spec 07 R3). A full
    /// verifier additionally confirms the signing key's κ equals `signing_key` and is not revoked
    /// ([`RevocationEvent::is_revoked`]); this checks the signature itself.
    pub fn verify<V: crate::SignatureVerifier>(&self, verifier: &V, public_key: &[u8]) -> bool {
        verifier.verify(public_key, &self.signable_bytes(), &self.signature)
    }
}
realization!(
    SessionAttestation,
    "https://hologram.foundation/realization/session-attestation"
);

// ─────────────────── key rotation (P6, spec 07 R3) ───────────────────

/// `https://hologram.foundation/realization/key-rotation` — a **signed supersession** of a key by a
/// successor (spec 07 R3 key rotation). The old-key holder publishes this as new content, signing
/// "this key is superseded by `successor_key`" — an append-only rotation chain. Old attestations
/// stay verifiable against the key that made them (they name its κ); a verifier follows the chain to
/// find the **current** key. The complement of [`RevocationEvent`] (which *invalidates*): rotation
/// *supersedes*. Operands: the superseded key κ, the successor key κ, and the predecessor rotation κ
/// (the chain link; `None` at the head). Payload: the signature by the **superseded** key — only its
/// holder can rotate it (no one else can hijack the succession).
pub struct KeyRotation {
    /// The key κ being superseded.
    pub superseded_key: KappaLabel71,
    /// The successor key κ (the new current key after this rotation).
    pub successor_key: KappaLabel71,
    /// The prior rotation-event κ (append-only chain link); `None` at the head.
    pub predecessor: Option<KappaLabel71>,
    /// The detached signature by `superseded_key` over this rotation's facts.
    pub signature: Vec<u8>,
}

impl KeyRotation {
    /// A new (unsigned) rotation; set [`signature`](Self::signature) after signing
    /// [`signable_bytes`](Self::signable_bytes) with the superseded key.
    #[must_use]
    pub fn new(
        superseded_key: KappaLabel71,
        successor_key: KappaLabel71,
        predecessor: Option<KappaLabel71>,
    ) -> Self {
        Self {
            superseded_key,
            successor_key,
            predecessor,
            signature: Vec::new(),
        }
    }
    fn refs(&self) -> Vec<KappaLabel71> {
        let mut refs = alloc::vec![self.superseded_key, self.successor_key];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        refs
    }
    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        (self.refs(), self.signature.clone())
    }
    /// Decode a canonical key-rotation form back into its structured view.
    pub fn decode(bytes: &[u8]) -> Result<KeyRotation, RealizationError> {
        let refs = <Self as crate::Realization>::references(bytes)?;
        let signature = payload_of(
            "https://hologram.foundation/realization/key-rotation",
            bytes,
        )?;
        Ok(KeyRotation {
            superseded_key: *refs.first().ok_or(RealizationError::Malformed)?,
            successor_key: *refs.get(1).ok_or(RealizationError::Malformed)?,
            predecessor: refs.get(2).copied(),
            signature,
        })
    }
    /// The bytes the signature covers — the rotation's facts (superseded / successor / predecessor
    /// κs) with an empty signature.
    pub fn signable_bytes(&self) -> Vec<u8> {
        encode(
            "https://hologram.foundation/realization/key-rotation",
            &self.refs(),
            &[],
        )
    }
    /// Verify this rotation's signature under the **superseded** key's `public_key` — proof the old
    /// key holder authorized the succession (spec 07 R3).
    pub fn verify<V: crate::SignatureVerifier>(&self, verifier: &V, public_key: &[u8]) -> bool {
        verifier.verify(public_key, &self.signable_bytes(), &self.signature)
    }

    /// The **current** key after a rotation chain whose latest event is `chain_head`: the successor
    /// named by the head rotation (spec 07 R3). `None` if the head is absent or malformed. (The head
    /// is the most recent rotation; the chain grows by prepending a new head that supersedes it.)
    pub fn current_key(
        chain_head: &KappaLabel71,
        store: &dyn crate::KappaStore,
    ) -> Result<Option<KappaLabel71>, crate::StoreError> {
        match store.get(chain_head)? {
            Some(bytes) => Ok(Self::decode(bytes.as_ref()).ok().map(|r| r.successor_key)),
            None => Ok(None),
        }
    }
}
realization!(
    KeyRotation,
    "https://hologram.foundation/realization/key-rotation"
);

// ─────────────────── key epoch — forward secrecy on membership change (P6, spec 04 §Private) ───────────────────

/// Why a [`KeyEpoch`] exists at all (a membership change) — recorded for the audit trail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MembershipChange {
    /// The genesis epoch (the network's first key; no prior members).
    Genesis,
    /// A member was enrolled (forward-added). Past epochs' keys are *not* wrapped to them, so they
    /// cannot read pre-enrollment private content unless a member re-shares it under the new key.
    MemberAdded,
    /// A member was removed/revoked. The new epoch key is wrapped only to the *remaining* members —
    /// the removed member has no wrap, so they cannot open content sealed in this or any later epoch
    /// (**forward secrecy**).
    MemberRemoved,
}

impl MembershipChange {
    fn to_u8(self) -> u8 {
        match self {
            MembershipChange::Genesis => 0,
            MembershipChange::MemberAdded => 1,
            MembershipChange::MemberRemoved => 2,
        }
    }
    fn from_u8(b: u8) -> Result<Self, RealizationError> {
        match b {
            0 => Ok(MembershipChange::Genesis),
            1 => Ok(MembershipChange::MemberAdded),
            2 => Ok(MembershipChange::MemberRemoved),
            _ => Err(RealizationError::Malformed),
        }
    }
}

/// One member's wrapped copy of an epoch's symmetric payload-key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyWrap {
    /// The member's [`AttestationKey`] κ — bound as content, the one identity surface (R3/GV-3).
    pub member: KappaLabel71,
    /// The epoch key sealed to `member`'s enrollment public key via the [`KeyWrapper`](crate::KeyWrapper)
    /// seam. Only that member can unwrap it.
    pub wrapped: Vec<u8>,
}

/// `https://hologram.foundation/realization/key-epoch` — a Private network's payload-key at one
/// **membership epoch** (spec 04 §Private, P6 forward secrecy). Each membership change begins a new
/// epoch with a **fresh random symmetric key**, wrapped per-member to each *current* member's
/// enrollment public key (the [`KeyWrapper`](crate::KeyWrapper) seam). The chain is append-only
/// (`predecessor` links backward); the head is the current epoch.
///
/// **Forward secrecy** is structural *and* cryptographic. Structural: a removed member is simply
/// absent from the new epoch's `wraps`. Cryptographic: every wrap is sealed to *another* member's
/// public key, so the removed member's private key unwraps none of them — they cannot obtain the new
/// key, hence cannot open any payload sealed from this epoch onward. This is precisely what a
/// convergent shared-key cannot deliver (it is re-derivable, so un-rotatable to exclude a member),
/// which is why the epoch key is fresh + per-member-wrapped rather than convergent.
pub struct KeyEpoch {
    /// The [`Network`] κ this key-epoch belongs to.
    pub network: KappaLabel71,
    /// The prior epoch κ (append-only chain link); `None` at genesis.
    pub predecessor: Option<KappaLabel71>,
    /// The monotonic epoch number (0 at genesis; +1 per membership change).
    pub epoch: u32,
    /// Why this epoch was cut.
    pub change: MembershipChange,
    /// The current members and their wrapped copies of this epoch's key, in enrollment order.
    pub wraps: Vec<KeyWrap>,
}

impl KeyEpoch {
    /// The genesis epoch (epoch 0, no predecessor) with the network's first per-member wraps.
    #[must_use]
    pub fn genesis(network: KappaLabel71, wraps: Vec<KeyWrap>) -> Self {
        Self {
            network,
            predecessor: None,
            epoch: 0,
            change: MembershipChange::Genesis,
            wraps,
        }
    }

    /// The next epoch after `predecessor`, cut by `change`, re-wrapping a fresh key to `wraps`'
    /// members. `epoch` should be the predecessor's epoch + 1 (monotonic).
    #[must_use]
    pub fn next(
        network: KappaLabel71,
        predecessor: KappaLabel71,
        epoch: u32,
        change: MembershipChange,
        wraps: Vec<KeyWrap>,
    ) -> Self {
        Self {
            network,
            predecessor: Some(predecessor),
            epoch,
            change,
            wraps,
        }
    }

    /// This member's wrapped epoch-key, if they are enrolled in this epoch — else `None` (a removed
    /// member has no wrap: the structural half of forward secrecy).
    #[must_use]
    pub fn wrap_for(&self, member: &KappaLabel71) -> Option<&[u8]> {
        self.wraps
            .iter()
            .find(|w| &w.member == member)
            .map(|w| w.wrapped.as_slice())
    }

    /// Whether `member` is enrolled in this epoch.
    #[must_use]
    pub fn is_member(&self, member: &KappaLabel71) -> bool {
        self.wraps.iter().any(|w| &w.member == member)
    }

    /// The enrolled members of this epoch, in order.
    #[must_use]
    pub fn members(&self) -> Vec<KappaLabel71> {
        self.wraps.iter().map(|w| w.member).collect()
    }

    /// Seal `key` to each member `(member_κ, enrollment_public_key)` via `wrapper`, yielding the
    /// per-member wraps an epoch carries. The shared building block for [`genesis`](Self::genesis)
    /// and [`rekey`](Self::rekey) — the crypto is *injected* (`wrapper`), so the core stays dep-free.
    pub fn wrap_for_members<W: crate::KeyWrapper>(
        wrapper: &W,
        members: &[(KappaLabel71, Vec<u8>)],
        key: &[u8],
    ) -> Vec<KeyWrap> {
        members
            .iter()
            .map(|(member, enrollment_key)| KeyWrap {
                member: *member,
                wrapped: wrapper.wrap(enrollment_key, key),
            })
            .collect()
    }

    /// Cut the **next** epoch on a membership change: seal a fresh `new_key` to exactly `members`
    /// (the post-change membership, each `(member_κ, enrollment_public_key)`), tag it `change`, and
    /// link this epoch as predecessor. Any prior member absent from `members` — a removed member —
    /// receives no wrap, so **forward secrecy holds by construction**; the epoch number increments by
    /// one. This is the one correct way to rekey, so callers cannot accidentally re-wrap to a removed
    /// member (a CLI `network rekey` or a space's membership hook calls exactly this).
    #[must_use]
    pub fn rekey<W: crate::KeyWrapper>(
        &self,
        wrapper: &W,
        members: &[(KappaLabel71, Vec<u8>)],
        change: MembershipChange,
        new_key: &[u8],
    ) -> KeyEpoch {
        KeyEpoch::next(
            self.network,
            self.kappa(),
            self.epoch.saturating_add(1),
            change,
            Self::wrap_for_members(wrapper, members, new_key),
        )
    }

    fn parts(&self) -> (Vec<KappaLabel71>, Vec<u8>) {
        // refs: network, [predecessor?], then each member κ (in `wraps` order).
        let mut refs = alloc::vec![self.network];
        if let Some(p) = self.predecessor {
            refs.push(p);
        }
        for w in &self.wraps {
            refs.push(w.member);
        }
        // payload: epoch:u32 ‖ flags:u8(bit0=has_predecessor) ‖ change:u8 ‖ n_members:u32 ‖
        //          n × (wrap_len:u32 ‖ wrap_bytes). Member κs live in refs (recoverable without
        //          side tables); the payload carries only the wrapped-key blobs + framing.
        let mut p = Vec::new();
        p.extend_from_slice(&self.epoch.to_le_bytes());
        p.push(u8::from(self.predecessor.is_some()));
        p.push(self.change.to_u8());
        p.extend_from_slice(&(self.wraps.len() as u32).to_le_bytes());
        for w in &self.wraps {
            p.extend_from_slice(&(w.wrapped.len() as u32).to_le_bytes());
            p.extend_from_slice(&w.wrapped);
        }
        (refs, p)
    }

    /// Decode a canonical key-epoch form back into its structured view (the inverse of
    /// `canonicalize`). Bounds-checked throughout — hostile lengths yield `Truncated`, never a panic.
    pub fn decode(bytes: &[u8]) -> Result<KeyEpoch, RealizationError> {
        let refs = <Self as crate::Realization>::references(bytes)?;
        let payload = payload_of("https://hologram.foundation/realization/key-epoch", bytes)?;
        let mut cur = 0usize;
        let epoch = read_u32(&payload, &mut cur)?;
        let flags = *payload.get(cur).ok_or(RealizationError::Truncated)?;
        cur += 1;
        let change =
            MembershipChange::from_u8(*payload.get(cur).ok_or(RealizationError::Truncated)?)?;
        cur += 1;
        let has_pred = flags & 1 == 1;
        let n_members = read_u32(&payload, &mut cur)? as usize;

        let network = *refs.first().ok_or(RealizationError::Malformed)?;
        let member_base = 1 + usize::from(has_pred);
        let predecessor = if has_pred { refs.get(1).copied() } else { None };
        // refs must be exactly network + optional predecessor + n_members member κs.
        let expected_refs = member_base
            .checked_add(n_members)
            .ok_or(RealizationError::Truncated)?;
        if refs.len() != expected_refs {
            return Err(RealizationError::Malformed);
        }
        let mut wraps = Vec::with_capacity(n_members);
        for i in 0..n_members {
            let member = *refs
                .get(member_base + i)
                .ok_or(RealizationError::Malformed)?;
            let wrap_len = read_u32(&payload, &mut cur)? as usize;
            let end = cur
                .checked_add(wrap_len)
                .ok_or(RealizationError::Truncated)?;
            let wrapped = payload
                .get(cur..end)
                .ok_or(RealizationError::Truncated)?
                .to_vec();
            cur = end;
            wraps.push(KeyWrap { member, wrapped });
        }
        Ok(KeyEpoch {
            network,
            predecessor,
            epoch,
            change,
            wraps,
        })
    }

    /// Resolve the **current** epoch — the head of the chain (the most recent membership change).
    /// The head *is* the current epoch; sealing uses its key, so only its members can open new
    /// content. `None` if the head is absent or malformed.
    pub fn current(
        chain_head: &KappaLabel71,
        store: &dyn crate::KappaStore,
    ) -> Result<Option<KeyEpoch>, crate::StoreError> {
        match store.get(chain_head)? {
            Some(bytes) => Ok(Self::decode(bytes.as_ref()).ok()),
            None => Ok(None),
        }
    }

    /// Whether `member` can open content sealed at the current epoch (`chain_head`): true iff they
    /// are enrolled in the head epoch. A member removed at some epoch is absent from the head, so
    /// this is `false` — the forward-secrecy predicate, evaluated structurally over the chain head.
    pub fn member_can_open_current(
        member: &KappaLabel71,
        chain_head: &KappaLabel71,
        store: &dyn crate::KappaStore,
    ) -> Result<bool, crate::StoreError> {
        Ok(Self::current(chain_head, store)?
            .map(|e| e.is_member(member))
            .unwrap_or(false))
    }
}
realization!(
    KeyEpoch,
    "https://hologram.foundation/realization/key-epoch"
);

// ───────────────────────────── registry (G-D4) ─────────────────────────────

use crate::{Realization, RealizationId, RefExtractor};

/// The IRI → reference-extractor table the storage backend borrows for reachability walks
/// (spec §5.3). One row per realization above. Static (no_std-friendly).
pub static REGISTRY: &[(RealizationId, RefExtractor)] = &[
    (
        ContainerManifest::IRI,
        <ContainerManifest as Realization>::references,
    ),
    (
        CapabilitySet::IRI,
        <CapabilitySet as Realization>::references,
    ),
    (Snapshot::IRI, <Snapshot as Realization>::references),
    (RuntimeState::IRI, <RuntimeState as Realization>::references),
    (ErrorEvent::IRI, <ErrorEvent as Realization>::references),
    (Channel::IRI, <Channel as Realization>::references),
    (Route::IRI, <Route as Realization>::references),
    (Delegation::IRI, <Delegation as Realization>::references),
    (
        ChainCompaction::IRI,
        <ChainCompaction as Realization>::references,
    ),
    (PeerEndpoint::IRI, <PeerEndpoint as Realization>::references),
    // Bare-metal sibling realizations (arch §3.3, D1).
    (
        BareMetalStorageFormat::IRI,
        <BareMetalStorageFormat as Realization>::references,
    ),
    (
        RuntimeStateRegion::IRI,
        <RuntimeStateRegion as Realization>::references,
    ),
    (
        HardwareInventory::IRI,
        <HardwareInventory as Realization>::references,
    ),
    (CrashRecord::IRI, <CrashRecord as Realization>::references),
    (
        DiagnosticLbaRecord::IRI,
        <DiagnosticLbaRecord as Realization>::references,
    ),
    (
        IntentLogRecord::IRI,
        <IntentLogRecord as Realization>::references,
    ),
    (GcMarkState::IRI, <GcMarkState as Realization>::references),
    (
        HardwareAbstractionTraits::IRI,
        <HardwareAbstractionTraits as Realization>::references,
    ),
    (BootConfig::IRI, <BootConfig as Realization>::references),
    // .holo v3 application container (P4, spec 03).
    (AppManifest::IRI, <AppManifest as Realization>::references),
    // Networks (P5, spec 04).
    (Network::IRI, <Network as Realization>::references),
    // Attestation keys (P6, spec 07 R3).
    (
        AttestationKey::IRI,
        <AttestationKey as Realization>::references,
    ),
    // Audit trail (P6, spec 07 R2).
    (AuditEvent::IRI, <AuditEvent as Realization>::references),
    // Key revocation (P6, spec 07 R3).
    (
        RevocationEvent::IRI,
        <RevocationEvent as Realization>::references,
    ),
    // Session attestation (P6, spec 07 R3).
    (
        SessionAttestation::IRI,
        <SessionAttestation as Realization>::references,
    ),
    // Key rotation (P6, spec 07 R3).
    (KeyRotation::IRI, <KeyRotation as Realization>::references),
    // Key epoch — forward secrecy on membership change (P6, spec 04 §Private).
    (KeyEpoch::IRI, <KeyEpoch as Realization>::references),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{references, KappaStore, Realization};

    fn k(seed: &[u8]) -> KappaLabel71 {
        address_bytes(seed)
    }

    #[test]
    fn manifest_references_are_exactly_the_embedded_operands() {
        let m = ContainerManifest {
            code: k(b"code"),
            initial_state: k(b"state"),
            parameters: k(b"params"),
        };
        let bytes = m.canonicalize();
        let refs = ContainerManifest::references(&bytes).unwrap();
        assert_eq!(refs, alloc::vec![k(b"code"), k(b"state"), k(b"params")]);
    }

    #[test]
    fn registry_dispatch_recovers_references_without_knowing_the_type() {
        let s = Snapshot {
            container_id: k(b"cid"),
            previous: Some(k(b"prev")),
            storage_used: 0,
            state_payload: alloc::vec![1, 2, 3],
        };
        let bytes = s.canonicalize();
        // The store only sees bytes + the registry; it recovers edges via the embedded IRI.
        let refs = references(&bytes, REGISTRY).unwrap();
        assert_eq!(refs, alloc::vec![k(b"cid"), k(b"prev")]);
    }

    #[test]
    fn wrong_iri_is_rejected() {
        let c = Channel {
            type_shape: None,
            decl_payload: alloc::vec![9],
        };
        let mut bytes = c.canonicalize();
        bytes[0] = b'X';
        assert!(Channel::references(&bytes).is_err());
    }

    #[test]
    fn bare_metal_storage_format_round_trips_through_registry() {
        let f = BareMetalStorageFormat {
            boot_config: k(b"boot"),
            layout_payload: alloc::vec![1, 2, 3, 4],
        };
        let bytes = f.canonicalize();
        let refs = references(&bytes, REGISTRY).unwrap();
        assert_eq!(refs, alloc::vec![k(b"boot")]);
    }

    #[test]
    fn runtime_state_region_decodes_reboot_epoch_and_generation() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&42u64.to_le_bytes()); // region_lba
        payload.extend_from_slice(&8u32.to_le_bytes()); // sectors
        payload.extend_from_slice(&17u64.to_le_bytes()); // generation
        payload.extend_from_slice(&3u64.to_le_bytes()); // reboot_epoch
        let r = RuntimeStateRegion {
            state: k(b"state"),
            region_payload: payload,
        };
        let bytes = r.canonicalize();
        let (lba, sectors, gen_, epoch) = RuntimeStateRegion::decode(&bytes).unwrap();
        assert_eq!((lba, sectors, gen_, epoch), (42, 8, 17, 3));
    }

    #[test]
    fn hardware_inventory_partitions_operands_correctly() {
        let inv = HardwareInventory {
            block_devices: alloc::vec![k(b"blk0"), k(b"blk1")],
            nics: alloc::vec![k(b"nic0")],
        };
        let bytes = inv.canonicalize();
        let refs = HardwareInventory::references(&bytes).unwrap();
        assert_eq!(refs.len(), 3);
        assert_eq!(refs[0], k(b"blk0"));
        assert_eq!(refs[2], k(b"nic0"));
    }

    #[test]
    fn crash_diagnostic_and_intent_chain_via_references() {
        let cr = CrashRecord {
            source_state: k(b"st"),
            predecessor: Some(k(b"prev")),
            crash_payload: alloc::vec![0xff],
        };
        assert_eq!(
            CrashRecord::references(&cr.canonicalize()).unwrap(),
            alloc::vec![k(b"st"), k(b"prev")]
        );
        let dr = DiagnosticLbaRecord {
            source_state: k(b"st"),
            predecessor: None,
            diag_payload: alloc::vec![1],
        };
        assert_eq!(
            DiagnosticLbaRecord::references(&dr.canonicalize()).unwrap(),
            alloc::vec![k(b"st")]
        );
        let il = IntentLogRecord {
            affected: alloc::vec![k(b"a"), k(b"b")],
            intent_payload: alloc::vec![0x10, 0, 0, 0],
        };
        assert_eq!(
            IntentLogRecord::references(&il.canonicalize()).unwrap(),
            alloc::vec![k(b"a"), k(b"b")]
        );
    }

    #[test]
    fn boot_config_canonicalizes_with_optional_initial_state() {
        let bc = BootConfig {
            block_driver: k(b"blk-drv"),
            nic_driver: k(b"nic-drv"),
            hal_traits: k(b"hal"),
            initial_state: Some(k(b"rs0")),
            boot_payload: alloc::vec![0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        };
        let refs = BootConfig::references(&bc.canonicalize()).unwrap();
        assert_eq!(refs.len(), 4);
        assert_eq!(refs[0], k(b"blk-drv"));
        assert_eq!(refs[1], k(b"nic-drv"));
        assert_eq!(refs[2], k(b"hal"));
        assert_eq!(refs[3], k(b"rs0"));
    }

    #[test]
    fn registry_covers_all_nine_bare_metal_sibling_iris() {
        let nine = [
            BareMetalStorageFormat::IRI,
            RuntimeStateRegion::IRI,
            HardwareInventory::IRI,
            CrashRecord::IRI,
            DiagnosticLbaRecord::IRI,
            IntentLogRecord::IRI,
            GcMarkState::IRI,
            HardwareAbstractionTraits::IRI,
            BootConfig::IRI,
        ];
        for iri in &nine {
            assert!(
                REGISTRY.iter().any(|(reg_iri, _)| reg_iri == iri),
                "{iri} missing from REGISTRY"
            );
        }
    }

    #[test]
    fn identity_is_deterministic_and_binds_operands() {
        let a = ContainerManifest {
            code: k(b"c"),
            initial_state: k(b"s"),
            parameters: k(b"p"),
        };
        let b = ContainerManifest {
            code: k(b"c"),
            initial_state: k(b"s"),
            parameters: k(b"p"),
        };
        let c = ContainerManifest {
            code: k(b"c"),
            initial_state: k(b"DIFFERENT"),
            parameters: k(b"p"),
        };
        assert_eq!(a.kappa(), b.kappa());
        assert_ne!(a.kappa(), c.kappa());
    }

    // ── .holo v3 AppManifest (P4) ──

    fn full_app() -> AppManifest {
        AppManifest {
            primary: Some(0),
            requires: k(b"caps"),
            layers: alloc::vec![
                Layer::wasm(k(b"wasm"), "_start"),
                Layer::tensor(k(b"plan"), "sess"),
                Layer::rootfs(k(b"rootfs"), "boot", "riscv64"),
                Layer::view(k(b"view"), "portable"),
            ],
            children: alloc::vec![(k(b"child-app"), k(b"child-caps"))],
        }
    }

    #[test]
    fn app_manifest_references_are_the_whole_reachability_closure() {
        let m = full_app();
        // references() = [requires, 4×layer κ, child app κ, child caps κ] — the full closure a
        // `resolve_closure(app κ)` fetches to migrate the app.
        let refs = AppManifest::references(&m.canonicalize()).unwrap();
        assert_eq!(
            refs,
            alloc::vec![
                k(b"caps"),
                k(b"wasm"),
                k(b"plan"),
                k(b"rootfs"),
                k(b"view"),
                k(b"child-app"),
                k(b"child-caps"),
            ]
        );
    }

    #[test]
    fn app_manifest_round_trips_through_decode() {
        let m = full_app();
        let decoded = AppManifest::decode(&m.canonicalize()).unwrap();
        assert_eq!(decoded.primary, Some(0));
        assert_eq!(decoded.requires, k(b"caps"));
        assert_eq!(decoded.layers, m.layers);
        assert_eq!(
            decoded.children,
            alloc::vec![(k(b"child-app"), k(b"child-caps"))]
        );
    }

    #[test]
    fn legacy_wasm_constructor_keeps_the_empty_tag_identity() {
        let legacy = AppManifest {
            primary: Some(0),
            requires: k(b"caps"),
            layers: alloc::vec![Layer::wasm(k(b"wasm"), "_start")],
            children: alloc::vec![],
        };
        let pre_contract_shape = AppManifest {
            primary: Some(0),
            requires: k(b"caps"),
            layers: alloc::vec![Layer {
                kind: LayerKind::WasmCodemodule,
                content: k(b"wasm"),
                entry: "_start".into(),
                aux: String::new(),
            }],
            children: alloc::vec![],
        };

        assert_eq!(legacy.canonicalize(), pre_contract_shape.canonicalize());
        assert_eq!(legacy.kappa(), pre_contract_shape.kappa());
        legacy.validate().unwrap();
    }

    #[test]
    fn explicit_wasm_contracts_validate_and_round_trip() {
        for contract in [
            WASM_CONTRACT_CORE_V1,
            WASM_CONTRACT_CORE_V2,
            WASM_CONTRACT_CORE_V3,
            WASM_CONTRACT_COMPONENT_V1,
            WASM_CONTRACT_COMPONENT_STORE_READ_V1,
            WASM_CONTRACT_COMPONENT_STORE_GRAPH_READ_V1,
            WASM_CONTRACT_COMPONENT_STORE_WRITE_V1,
            WASM_CONTRACT_COMPONENT_CHANNEL_PUBLISH_V1,
            WASM_CONTRACT_COMPONENT_CHANNEL_SUBSCRIBE_V1,
            WASM_CONTRACT_COMPONENT_NETWORK_FETCH_V1,
        ] {
            let manifest = AppManifest {
                primary: Some(0),
                requires: k(b"caps"),
                layers: alloc::vec![Layer::wasm_with_contract(k(b"wasm"), "_start", contract,)],
                children: alloc::vec![],
            };

            manifest.validate().unwrap();
            let decoded = AppManifest::decode(&manifest.canonicalize()).unwrap();
            assert_eq!(decoded.primary, manifest.primary);
            assert_eq!(decoded.requires, manifest.requires);
            assert_eq!(decoded.layers[0].aux, contract);
            assert_eq!(decoded.layers, manifest.layers);
            assert_eq!(decoded.children, manifest.children);
        }
    }

    // PrismPM's conformance vectors (prismpm/hologram-app-manifest-vectors/1): a holo v6 and the
    // AppManifest it is, byte for byte. Calculator's equals the AppManifest section of the same
    // app's holo v4. The three κ are the v6 manifest's `requires`, `layers[0].kappa`, `layers[1].kappa`.
    const PRISM_V6_VECTORS: &[(&str, &str, &str, &str, &str, &str)] = &[
        (
            "Calculator",
            "blake3:cf46eb3028b50fde0444a1a648f5ce7cba94013f541c86537df54adf5d203e1c",
            "blake3:2adca3e7ca42d7415a5227a20002baad90047d087249cbb9ea36e557f5a4a380",
            "blake3:9860e7054e3f3a8e6ab79c26bcda06bc65778ebdda211160ea66871142b7c808",
            "68747470733a2f2f686f6c6f6772616d2e666f756e646174696f6e2f7265616c697a6174696f6e2f6170702d6d616e69666573740003000000626c616b65333a63663436656233303238623530666465303434346131613634386635636537636261393430313366353431633836353337646635346164663564323033653163626c616b65333a32616463613365376361343264373431356135323237613230303032626161643930303437643038373234396362623965613336653535376635613461333830626c616b65333a393836306537303534653366336138653661623739633236626364613036626336353737386562646461323131313630656136363837313134326237633830385200000000000000020000000008000000686f6c6f5f72756e1a000000686f6c6f6772616d3a67756573742f636f72652d7761736d4031030a000000696e6465782e68746d6c08000000706f727461626c6500000000",
            "blake3:4ed201e5a4b5f463686bcbc8d70c1512632183d54cc417778a71e9ef00a40583",
        ),
        (
            "loan (writer-built)",
            "blake3:cf46eb3028b50fde0444a1a648f5ce7cba94013f541c86537df54adf5d203e1c",
            "blake3:5381b1f616d804b50d7a01aa3a3368175d222e208588eb2f1ce357295d4a7f4e",
            "blake3:dbc72087bfefaad97da3c7ab4461b4b525fb5eee854a682a4a9332d935682250",
            "68747470733a2f2f686f6c6f6772616d2e666f756e646174696f6e2f7265616c697a6174696f6e2f6170702d6d616e69666573740003000000626c616b65333a63663436656233303238623530666465303434346131613634386635636537636261393430313366353431633836353337646635346164663564323033653163626c616b65333a35333831623166363136643830346235306437613031616133613333363831373564323232653230383538386562326631636533353732393564346137663465626c616b65333a646263373230383762666566616164393764613363376162343436316234623532356662356565653835346136383261346139333332643933353638323235305200000000000000020000000008000000686f6c6f5f72756e1a000000686f6c6f6772616d3a67756573742f636f72652d7761736d4031030a000000696e6465782e68746d6c08000000706f727461626c6500000000",
            "blake3:351f09fcc6f2830b9d308a2d771c9925f7d8026998d7267dbf63298c15bfb855",
        ),
    ];

    fn label(text: &str) -> KappaLabel71 {
        KappaLabel71::from_bytes(text.as_bytes()).expect("a 71-byte blake3 κ-label")
    }

    fn unhex(text: &str) -> Vec<u8> {
        (0..text.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
            .collect()
    }

    fn prism_v6(
        caps: &str,
        guest: &str,
        view: &str,
        contract: &str,
    ) -> Result<AppManifest, ManifestError> {
        AppManifest::from_prism_v6(
            label(caps),
            PrismV6Layer {
                kappa: label(guest),
                entry: "holo_run",
                tag: contract,
            },
            PrismV6Layer {
                kappa: label(view),
                entry: "index.html",
                tag: "portable",
            },
        )
    }

    #[test]
    fn prism_v6_projects_to_the_vectors_app_manifest_byte_for_byte() {
        for (name, caps, guest, view, hex, kappa) in PRISM_V6_VECTORS {
            let manifest = prism_v6(caps, guest, view, WASM_CONTRACT_CORE_V1).unwrap();
            let bytes = manifest.canonicalize();
            assert_eq!(
                bytes.len(),
                356,
                "{name}: a stateless Prism app is 356 bytes"
            );
            assert_eq!(bytes, unhex(hex), "{name}: canonical bytes");
            assert_eq!(manifest.kappa(), label(kappa), "{name}: κ");
            // And it decodes back to the same application.
            let decoded = AppManifest::decode(&bytes).unwrap();
            assert_eq!(decoded.layers, manifest.layers, "{name}: layers");
            assert_eq!(decoded.requires, manifest.requires, "{name}: requires");
        }
    }

    #[test]
    fn prism_v6_admits_the_three_core_wasm_worlds_and_nothing_else() {
        let (_, caps, guest, view, _, _) = PRISM_V6_VECTORS[0];
        for world in [
            WASM_CONTRACT_CORE_V1,
            WASM_CONTRACT_CORE_V2,
            WASM_CONTRACT_CORE_V3,
        ] {
            let manifest = prism_v6(caps, guest, view, world).unwrap();
            assert_eq!(manifest.layers[0].aux, world);
        }
        for other in [
            "",
            WASM_CONTRACT_COMPONENT_V1,
            "hologram:guest/core-wasm@4",
            "prism:guest/core-wasm@1",
        ] {
            assert_eq!(
                prism_v6(caps, guest, view, other).err(),
                Some(ManifestError::UnsupportedWasmContract),
                "{other:?}"
            );
        }
    }

    #[test]
    fn prism_v6_worlds_give_distinct_apps() {
        let (_, caps, guest, view, _, _) = PRISM_V6_VECTORS[0];
        let one = prism_v6(caps, guest, view, WASM_CONTRACT_CORE_V1)
            .unwrap()
            .kappa();
        let two = prism_v6(caps, guest, view, WASM_CONTRACT_CORE_V2)
            .unwrap()
            .kappa();
        let three = prism_v6(caps, guest, view, WASM_CONTRACT_CORE_V3)
            .unwrap()
            .kappa();
        assert!(
            one != two && two != three && one != three,
            "the world is part of the app's identity"
        );
    }

    #[test]
    fn app_manifest_dispatches_through_registry() {
        let m = full_app();
        let refs = references(&m.canonicalize(), REGISTRY).unwrap();
        assert_eq!(refs.len(), 7);
        assert!(REGISTRY.iter().any(|(iri, _)| *iri == AppManifest::IRI));
    }

    #[test]
    fn degenerate_tensor_only_archive_is_valid_with_no_primary() {
        // Spec §Degenerate case: a v2-style compiled graph is one tensor-plan layer, no exit code.
        let m = AppManifest::single_tensor_plan(k(b"graph"), "sess", k(b"caps"));
        assert_eq!(m.primary, None);
        m.validate().unwrap();
        let decoded = AppManifest::decode(&m.canonicalize()).unwrap();
        assert_eq!(decoded.primary, None);
        assert_eq!(decoded.layers.len(), 1);
        assert_eq!(decoded.layers[0].kind, LayerKind::TensorPlan);
    }

    #[test]
    fn primary_must_index_an_exit_bearing_layer() {
        // A wasm primary is fine; a tensor-plan / view primary is rejected (undefined exit code).
        assert!(full_app().validate().is_ok());
        let bad = AppManifest {
            primary: Some(1), // the tensor-plan layer
            ..full_app()
        };
        assert_eq!(bad.validate(), Err(ManifestError::PrimaryNotExitBearing));
        let oor = AppManifest {
            primary: Some(99),
            ..full_app()
        };
        assert_eq!(oor.validate(), Err(ManifestError::PrimaryOutOfRange));
    }

    #[test]
    fn layer_aux_tags_are_validated_by_kind() {
        let no_arch = AppManifest {
            layers: alloc::vec![
                Layer::wasm(k(b"w"), "_start"),
                Layer {
                    kind: LayerKind::RootfsImage,
                    content: k(b"r"),
                    entry: "boot".into(),
                    aux: String::new(), // missing arch
                },
            ],
            ..full_app()
        };
        assert_eq!(no_arch.validate(), Err(ManifestError::RootfsMissingArch));
        let wasm_with_unknown_contract = AppManifest {
            layers: alloc::vec![Layer {
                kind: LayerKind::WasmCodemodule,
                content: k(b"w"),
                entry: "_start".into(),
                aux: "hologram:guest/unknown@1".into(),
            }],
            ..full_app()
        };
        assert_eq!(
            wasm_with_unknown_contract.validate(),
            Err(ManifestError::UnsupportedWasmContract)
        );
        let tensor_with_aux = AppManifest {
            layers: alloc::vec![Layer {
                kind: LayerKind::TensorPlan,
                content: k(b"t"),
                entry: "session".into(),
                aux: "not-allowed".into(),
            }],
            primary: None,
            ..full_app()
        };
        assert_eq!(
            tensor_with_aux.validate(),
            Err(ManifestError::PortableLayerHasArch)
        );
    }

    // ── .holo v4 inference-model layers (spec 03 §v4) ──

    /// A v4 model-only app: inference-model layers, no primary (a library artifact — invoking it
    /// is calling a service, not running an exit-bearing binary).
    fn model_only_app() -> AppManifest {
        AppManifest {
            primary: None,
            requires: k(b"caps"),
            layers: alloc::vec![Layer::inference_model(
                k(b"model-a"),
                "ai.default",
                "uor-r4"
            )],
            children: alloc::vec![],
        }
    }

    #[test]
    fn inference_model_kind_decodes_and_has_no_exit_semantics() {
        assert_eq!(LayerKind::from_u8(4), Ok(LayerKind::InferenceModel));
        assert!(LayerKind::from_u8(5).is_err());
        assert!(!LayerKind::InferenceModel.has_exit_semantics());
    }

    #[test]
    fn model_only_manifest_validates_and_round_trips() {
        let m = model_only_app();
        m.validate().unwrap();
        let decoded = AppManifest::decode(&m.canonicalize()).unwrap();
        assert_eq!(decoded.primary, None);
        assert_eq!(decoded.layers, m.layers);
        assert_eq!(decoded.layers[0].kind, LayerKind::InferenceModel);
        assert_eq!(decoded.layers[0].entry, "ai.default");
        assert_eq!(decoded.layers[0].aux, "uor-r4");
    }

    #[test]
    fn inference_model_primary_is_rejected() {
        // An inference-model layer has no exit code, so it cannot be an app's primary.
        let bad = AppManifest {
            primary: Some(0),
            ..model_only_app()
        };
        assert_eq!(bad.validate(), Err(ManifestError::PrimaryNotExitBearing));
    }

    #[test]
    fn inference_model_requires_entry_and_engine() {
        let no_entry = AppManifest {
            layers: alloc::vec![Layer {
                kind: LayerKind::InferenceModel,
                content: k(b"m"),
                entry: String::new(), // the callable service name is mandatory
                aux: "uor-r4".into(),
            }],
            ..model_only_app()
        };
        assert_eq!(no_entry.validate(), Err(ManifestError::EmptyLayerEntry));
        let no_engine = AppManifest {
            layers: alloc::vec![Layer::inference_model(k(b"m"), "ai.default", "")],
            ..model_only_app()
        };
        assert_eq!(no_engine.validate(), Err(ManifestError::MissingEngineTag));
    }

    #[test]
    fn duplicate_service_entries_are_rejected() {
        let dup = AppManifest {
            layers: alloc::vec![
                Layer::inference_model(k(b"a"), "ai.default", "uor-r4"),
                Layer::inference_model(k(b"b"), "ai.default", "uor-r4"),
            ],
            ..model_only_app()
        };
        assert_eq!(dup.validate(), Err(ManifestError::DuplicateLayerEntry));
        // Distinct service names over shared content are fine (dedup spans layers, Law L3);
        // empty view entries never collide.
        let ok = AppManifest {
            layers: alloc::vec![
                Layer::inference_model(k(b"a"), "ai.default", "uor-r4"),
                Layer::inference_model(k(b"a"), "ai.alt", "uor-r4"),
                Layer::view(k(b"v1"), "portable"),
                Layer::view(k(b"v2"), "native(ios)"),
            ],
            ..model_only_app()
        };
        ok.validate().unwrap();
    }

    #[test]
    fn app_identity_binds_every_operand_and_the_layer_order() {
        let base = full_app();
        // Reordering layers changes identity (boot order = manifest order is part of the app).
        let reordered = AppManifest {
            layers: alloc::vec![
                Layer::tensor(k(b"plan"), "sess"),
                Layer::wasm(k(b"wasm"), "_start"),
                Layer::rootfs(k(b"rootfs"), "boot", "riscv64"),
                Layer::view(k(b"view"), "portable"),
            ],
            primary: Some(1),
            ..full_app()
        };
        assert_ne!(base.kappa(), reordered.kappa());
        // A different child caps κ changes identity (composition is bound).
        let reattenuated = AppManifest {
            children: alloc::vec![(k(b"child-app"), k(b"OTHER-caps"))],
            ..full_app()
        };
        assert_ne!(base.kappa(), reattenuated.kappa());
    }

    // ── resolve_closure — the app-loader reachability primitive (P4.3) ──

    #[test]
    fn resolve_closure_walks_the_whole_app_from_its_kappa() {
        let store = crate::MemKappaStore::new();
        let put = |b: &[u8]| store.put("blake3", b).unwrap();
        // Opaque layer contents + caps + child edges (leaves — not realizations).
        let wasm = put(b"rc-wasm-content");
        let plan = put(b"rc-plan-content");
        let caps = put(b"rc-caps-content");
        let child_app = put(b"rc-child-app");
        let child_caps = put(b"rc-child-caps");
        let manifest = AppManifest {
            primary: Some(0),
            requires: caps,
            layers: alloc::vec![Layer::wasm(wasm, "_start"), Layer::tensor(plan, "sess")],
            children: alloc::vec![(child_app, child_caps)],
        };
        let app = put(&manifest.canonicalize());
        let closure = crate::resolve_closure(app, &store, REGISTRY).unwrap();
        // A fat store resolves the whole app locally — no missing edges.
        assert!(closure.is_complete());
        for k in [app, caps, wasm, plan, child_app, child_caps] {
            assert!(
                closure.reachable.contains(&k),
                "closure must reach every operand κ"
            );
        }
        assert_eq!(
            closure.reachable.len(),
            6,
            "exactly the app + its 5 operand edges"
        );
    }

    // ── Network realization + tier gate (P5, spec 04) ──

    #[test]
    fn network_references_are_exactly_membership_and_policy() {
        let net = Network {
            membership: alloc::vec![k(b"op-a"), k(b"op-b")],
            policy: k(b"policy"),
            parent: None,
            tier: NetworkTier::Restricted,
            key_ref: None,
        };
        // NW-1: references() yields exactly [membership..., policy] — no side tables.
        let refs = Network::references(&net.canonicalize()).unwrap();
        assert_eq!(refs, alloc::vec![k(b"op-a"), k(b"op-b"), k(b"policy")]);
    }

    #[test]
    fn network_round_trips_through_decode_with_key_and_parent() {
        // A Private network binds a key κ; both tail optionals present exercise the flags encoding.
        let net = Network {
            membership: alloc::vec![k(b"m0")],
            policy: k(b"pol"),
            parent: Some(k(b"parent-net")),
            tier: NetworkTier::Private,
            key_ref: Some(k(b"net-key")),
        };
        let decoded = Network::decode(&net.canonicalize()).unwrap();
        assert_eq!(decoded.membership, alloc::vec![k(b"m0")]);
        assert_eq!(decoded.policy, k(b"pol"));
        assert_eq!(decoded.key_ref, Some(k(b"net-key")));
        assert_eq!(decoded.parent, Some(k(b"parent-net")));
        assert_eq!(decoded.tier, NetworkTier::Private);
        assert!(
            decoded.key_binding_ok(),
            "Private tier with a key is well-formed"
        );
        // Dispatches through the registry: refs = [m0, pol, net-key, parent-net].
        let refs = references(&net.canonicalize(), REGISTRY).unwrap();
        assert_eq!(refs.len(), 4);
    }

    #[test]
    fn private_tier_requires_a_bound_key_others_forbid_it() {
        // spec 04 §Private: encryption is Private-only — the Private tier MUST bind a key κ; a key on
        // Public/Restricted would be a false promise of confidentiality.
        let net = |tier, key_ref| Network {
            membership: alloc::vec![k(b"m")],
            policy: k(b"pol"),
            parent: None,
            tier,
            key_ref,
        };
        assert!(net(NetworkTier::Private, Some(k(b"key"))).key_binding_ok());
        assert!(!net(NetworkTier::Private, None).key_binding_ok());
        assert!(net(NetworkTier::Restricted, None).key_binding_ok());
        assert!(!net(NetworkTier::Restricted, Some(k(b"key"))).key_binding_ok());
        assert!(net(NetworkTier::Public, None).key_binding_ok());
        assert!(!net(NetworkTier::Public, Some(k(b"key"))).key_binding_ok());
    }

    #[test]
    fn tiers_gate_capability_at_the_boundary() {
        // NW-2: the gate is decided from (tier, is_member) alone — a boundary check, never business
        // logic. Public admits anyone; restricted/private require membership; for every op.
        for op in [NetworkOp::Store, NetworkOp::Fetch, NetworkOp::Announce] {
            assert!(
                NetworkTier::Public.admits(op, false),
                "public admits a non-member"
            );
            assert!(
                !NetworkTier::Restricted.admits(op, false),
                "restricted refuses a non-member"
            );
            assert!(
                NetworkTier::Restricted.admits(op, true),
                "restricted admits a member"
            );
            // Private gates capability exactly like restricted (encryption is the P6 add-on).
            assert_eq!(
                NetworkTier::Private.admits(op, false),
                NetworkTier::Restricted.admits(op, false)
            );
        }
    }

    // ── AttestationKey (P6 GV-3) + per-capability boundary (P6 GV-4) ──

    #[test]
    fn attestation_key_identity_is_its_kappa_single_surface() {
        // GV-3: the signing key is published as content; its identity IS its κ — never a second
        // identity surface. Same key content ⇒ same κ (one identity); a different key ⇒ different κ.
        let key = AttestationKey::new(0, alloc::vec![1, 2, 3, 4]);
        let bytes = key.canonicalize();
        let kappa = key.kappa();
        // The identity is verifiable content (SPINE-1): its canonical form re-derives to its κ.
        assert!(crate::verify_kappa(&bytes, &kappa).unwrap());
        // Deterministic single surface: republishing the same key yields the same κ.
        assert_eq!(
            AttestationKey::new(0, alloc::vec![1, 2, 3, 4]).kappa(),
            kappa
        );
        // A rotated key is new content with a new κ (old attestations still name the old κ).
        assert_ne!(
            AttestationKey::new(0, alloc::vec![9, 9, 9, 9]).kappa(),
            kappa
        );
        // A key is a leaf identity — no operands (references empty).
        assert!(AttestationKey::references(&bytes).unwrap().is_empty());
        assert_eq!(
            AttestationKey::decode(&bytes).unwrap(),
            (0, alloc::vec![1, 2, 3, 4])
        );
    }

    #[test]
    fn capability_admits_network_op_at_the_boundary_per_capability() {
        use crate::Capabilities;
        // GV-4: a capability policy with a per-capability quota; the check is decided from the
        // capability alone (boundary), and the budget is this capability's own (not global).
        let policy = Capabilities {
            storage_roots: alloc::vec![],
            storage_quota_bytes: 1000,
            network_fetch_endpoints: alloc::vec![crate::NetworkEndpointScope::parse(
                "https://example.com:443/",
            )
            .unwrap()],
            network_announce_endpoints: alloc::vec![],
            publish_channels: alloc::vec![],
            subscribe_channels: alloc::vec![],
            memory_max_bytes: 0,
            cpu_time_per_event_ms: 0,
            priority_weight: 0,
        };
        let target = crate::NetworkEndpointScope::parse("https://example.com:443/api").unwrap();
        assert!(
            policy.admits_network_op(NetworkOp::Fetch, Some(&target), 0),
            "fetch granted"
        );
        assert!(
            !policy.admits_network_op(NetworkOp::Announce, Some(&target), 0),
            "announce not granted"
        );
        assert!(
            policy.admits_network_op(NetworkOp::Store, None, 500),
            "store within quota"
        );
        assert!(
            !policy.admits_network_op(NetworkOp::Store, None, 2000),
            "store over quota refused"
        );
        // Per-capability accounting: a second capability's quota is independent, not global.
        let other = Capabilities {
            storage_quota_bytes: 5000,
            ..policy.clone()
        };
        assert!(
            other.admits_network_op(NetworkOp::Store, None, 2000),
            "the other cap has its own budget"
        );
    }

    #[test]
    fn capability_endpoint_extension_round_trips_and_legacy_ambient_flags_fail_closed() {
        use crate::Capabilities;

        let empty = Capabilities {
            storage_roots: alloc::vec![],
            storage_quota_bytes: 0,
            network_fetch_endpoints: alloc::vec![],
            network_announce_endpoints: alloc::vec![],
            publish_channels: alloc::vec![],
            subscribe_channels: alloc::vec![],
            memory_max_bytes: 0,
            cpu_time_per_event_ms: 0,
            priority_weight: 0,
        };
        let legacy_safe = CapabilitySet::new(empty.clone()).canonicalize();
        assert_eq!(
            crate::address_bytes(&legacy_safe).to_string(),
            "blake3:cf46eb3028b50fde0444a1a648f5ce7cba94013f541c86537df54adf5d203e1c",
            "legacy no-network CapabilitySet identity is frozen"
        );
        assert_eq!(CapabilitySet::to_capabilities(&legacy_safe).unwrap(), empty);

        let mut legacy_ambient = legacy_safe.clone();
        *legacy_ambient.last_mut().expect("legacy flag byte") = 1;
        assert_eq!(
            CapabilitySet::to_capabilities(&legacy_ambient),
            Err(RealizationError::Malformed),
            "unscoped legacy fetch must never become a wildcard"
        );

        let broad = crate::NetworkEndpointScope::parse("https://api.example.com:443/v1").unwrap();
        let narrow =
            crate::NetworkEndpointScope::parse("https://api.example.com:443/v1/models").unwrap();
        let scoped = Capabilities {
            network_fetch_endpoints: alloc::vec![narrow.clone(), broad.clone(), broad],
            ..empty
        };
        let canonical = CapabilitySet::new(scoped).canonicalize();
        let decoded = CapabilitySet::to_capabilities(&canonical).expect("scoped capability");
        assert_eq!(decoded.network_fetch_endpoints.len(), 2);
        assert_eq!(
            CapabilitySet::new(decoded.clone()).canonicalize(),
            canonical,
            "canonical endpoint ordering is stable"
        );
        assert!(decoded.admits(&Capabilities {
            network_fetch_endpoints: alloc::vec![narrow],
            ..decoded.clone()
        }));
    }

    #[test]
    fn session_attestation_binds_where_and_how_it_ran() {
        // R3: "session booted app κ under caps κ on space κ at engine κ", signed by a key κ. The
        // five facts are the operands — references() recovers exactly them (no side tables) — and
        // the binding is tamper-evident: change any fact and the attestation κ changes.
        let att = SessionAttestation {
            app: k(b"app"),
            caps: k(b"caps"),
            space: k(b"space-impl"),
            engine: k(b"engine"),
            signing_key: k(b"attestation-key"),
            signature: alloc::vec![0xAB; 64],
        };
        let bytes = att.canonicalize();
        assert_eq!(
            SessionAttestation::references(&bytes).unwrap(),
            alloc::vec![
                k(b"app"),
                k(b"caps"),
                k(b"space-impl"),
                k(b"engine"),
                k(b"attestation-key"),
            ]
        );
        assert_eq!(
            SessionAttestation::signature_of(&bytes).unwrap(),
            alloc::vec![0xAB; 64]
        );
        // Dispatches through the registry; the signing key is bound as an operand (single identity).
        assert_eq!(references(&bytes, REGISTRY).unwrap().len(), 5);
        // Tamper-evidence: attesting a different engine yields a different identity.
        let att_kappa = att.kappa();
        let other = SessionAttestation {
            engine: k(b"DIFFERENT-engine"),
            ..att
        };
        assert_ne!(other.kappa(), att_kappa);
    }

    #[test]
    fn key_rotation_chain_tracks_the_current_key() {
        // R3 rotation: an append-only supersession chain; the current key is the latest successor.
        let store = crate::MemKappaStore::new();
        let put = |r: &KeyRotation| store.put("blake3", &r.canonicalize()).unwrap();
        let (k0, k1, k2) = (k(b"key-v0"), k(b"key-v1"), k(b"key-v2"));

        let head0 = put(&KeyRotation::new(k0, k1, None)); // K0 → K1
        let r1 = KeyRotation::new(k1, k2, Some(head0)); // K1 → K2 (latest)
        let head1 = put(&r1);

        // The current key is the successor named by the latest rotation.
        assert_eq!(KeyRotation::current_key(&head1, &store).unwrap(), Some(k2));
        assert_eq!(KeyRotation::current_key(&head0, &store).unwrap(), Some(k1));
        // references() recovers [superseded, successor, predecessor] — no side tables.
        assert_eq!(
            KeyRotation::references(&r1.canonicalize()).unwrap(),
            alloc::vec![k1, k2, head0]
        );
        // decode round-trips the structured view.
        let decoded = KeyRotation::decode(&r1.canonicalize()).unwrap();
        assert_eq!(decoded.superseded_key, k1);
        assert_eq!(decoded.successor_key, k2);
        assert_eq!(decoded.predecessor, Some(head0));
    }

    #[test]
    fn revocation_is_append_only_and_verifiers_check_the_chain() {
        // R3: revocation is an append-only κ-chain; a verifier walks it to decide if a key is
        // revoked. Publishing a revocation (append) can invalidate a key, but nothing un-revokes it.
        let store = crate::MemKappaStore::new();
        let put = |e: &RevocationEvent| store.put("blake3", &e.canonicalize()).unwrap();

        let key_a = k(b"attestation-key-a");
        let key_b = k(b"attestation-key-b");
        let key_c = k(b"never-revoked-key");
        let revoker = k(b"operator-key");

        // Chain: revoke A (head0) ← revoke B (head1).
        let e0 = RevocationEvent::new(key_a, revoker, None, 0);
        let head0 = put(&e0);
        let e1 = RevocationEvent::new(key_b, revoker, Some(head0), 7);
        let head1 = put(&e1);

        // A verifier checking `head1` sees both A and B revoked, but not C.
        assert!(RevocationEvent::is_revoked(&key_a, &head1, &store).unwrap());
        assert!(RevocationEvent::is_revoked(&key_b, &head1, &store).unwrap());
        assert!(!RevocationEvent::is_revoked(&key_c, &head1, &store).unwrap());

        // The chain is append-only: an earlier head (head0) only knows about A, not the later B.
        assert!(RevocationEvent::is_revoked(&key_a, &head0, &store).unwrap());
        assert!(!RevocationEvent::is_revoked(&key_b, &head0, &store).unwrap());

        // references() recovers exactly [revoked_key, revoker_key, predecessor] — no side tables.
        assert_eq!(
            RevocationEvent::references(&e1.canonicalize()).unwrap(),
            alloc::vec![key_b, revoker, head0]
        );
        // decode() round-trips the structured view.
        let decoded = RevocationEvent::decode(&e1.canonicalize()).unwrap();
        assert_eq!(decoded.revoked_key, key_b);
        assert_eq!(decoded.revoker_key, revoker);
        assert_eq!(decoded.predecessor, Some(head0));
        assert_eq!(decoded.reason, 7);
    }

    #[test]
    fn audit_events_form_a_kappa_chain_over_every_transition() {
        // GV-2: every lifecycle transition emits through the one seam (AuditEvent::record), threading
        // an append-only κ-chain. All four variants map through it — no path bypasses it.
        let subject = k(b"gv2-container");
        let transitions = [
            LifecycleTransition::Spawn,
            LifecycleTransition::Suspend,
            LifecycleTransition::Resume,
            LifecycleTransition::Terminate,
        ];
        let mut head: Option<KappaLabel71> = None;
        let mut chain = alloc::vec![];
        for t in transitions {
            let event = AuditEvent::record(t, subject, head);
            let bytes = event.canonicalize();
            // Pointable at the κ-chain: references() recovers the subject (+ predecessor link).
            let refs = AuditEvent::references(&bytes).unwrap();
            assert_eq!(refs[0], subject);
            if let Some(prev) = head {
                assert_eq!(refs[1], prev, "each event links to its predecessor");
            } else {
                assert_eq!(refs.len(), 1, "the head has no predecessor");
            }
            assert_eq!(AuditEvent::transition_of(&bytes).unwrap(), t);
            let kappa = event.kappa();
            chain.push(kappa);
            head = Some(kappa);
        }
        // Four transitions ⇒ four distinct linked events (total coverage, no bypass).
        assert_eq!(chain.len(), 4);
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert_ne!(
                    chain[i], chain[j],
                    "each transition mints a distinct audit κ"
                );
            }
        }
    }

    #[test]
    fn thin_closure_reports_the_missing_layer_edge() {
        let store = crate::MemKappaStore::new();
        let put = |b: &[u8]| store.put("blake3", b).unwrap();
        let caps = put(b"rc-thin-caps");
        // The layer κ is named by the manifest but its bytes are never stored (a thin archive).
        let absent_layer = address_bytes(b"rc-absent-layer");
        let manifest = AppManifest {
            primary: None,
            requires: caps,
            layers: alloc::vec![Layer::tensor(absent_layer, "sess")],
            children: Vec::new(),
        };
        let app = put(&manifest.canonicalize());
        let closure = crate::resolve_closure(app, &store, REGISTRY).unwrap();
        assert!(
            !closure.is_complete(),
            "a thin closure has an unresolved edge"
        );
        assert_eq!(closure.missing, alloc::vec![absent_layer]);
        // The edge is still *reachable* (named in the manifest) — just not present locally.
        assert!(closure.reachable.contains(&absent_layer));
    }

    #[test]
    fn bounded_closure_stops_at_the_node_limit() {
        // P5 §Protocol hardening: a bounded walk guards against a hostile peer serving a huge graph.
        let store = crate::MemKappaStore::new();
        let put = |b: &[u8]| store.put("blake3", b).unwrap();
        // Closure size = 1 (manifest) + 1 (requires) + 4 (layers) = 6 nodes.
        let manifest = AppManifest {
            primary: Some(0),
            requires: put(b"bc-caps"),
            layers: alloc::vec![
                Layer::wasm(put(b"bc-w"), "_start"),
                Layer::tensor(put(b"bc-t"), "s"),
                Layer::rootfs(put(b"bc-r"), "boot", "riscv64"),
                Layer::view(put(b"bc-v"), "portable"),
            ],
            children: Vec::new(),
        };
        let app = put(&manifest.canonicalize());

        // Unbounded: the whole closure resolves, not truncated, complete.
        let full = crate::resolve_closure(app, &store, REGISTRY).unwrap();
        assert_eq!(full.reachable.len(), 6);
        assert!(!full.truncated && full.is_complete());

        // Bounded below the closure size: stops at the limit — truncated + not complete.
        let bounded = crate::resolve_closure_bounded(app, &store, REGISTRY, 3).unwrap();
        assert_eq!(bounded.reachable.len(), 3);
        assert!(bounded.truncated);
        assert!(
            !bounded.is_complete(),
            "a truncated closure is never complete"
        );

        // A bound at/above the closure size is not truncated.
        let exact = crate::resolve_closure_bounded(app, &store, REGISTRY, 6).unwrap();
        assert!(!exact.truncated);
        assert_eq!(exact.reachable.len(), 6);
    }
}
