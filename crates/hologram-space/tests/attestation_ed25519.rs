//! ed25519 reference `SignatureVerifier` for the R3 attestation seam (spec 07).
//!
//! `hologram-space`'s no_std core carries only the portable `SignatureVerifier` trait + the signed
//! bytes; a space supplies the concrete verifier for its platform. This is that reference impl
//! (native, via the `ed25519-dalek` dev-dependency): it proves a `SessionAttestation` signed over
//! its bound facts verifies end-to-end, that tampering any fact breaks it, and that the signing
//! key's κ-identity is exactly its published `AttestationKey` content (GV-3 single surface).

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use hologram_space::{
    address_bytes, AttestationKey, KappaLabel71, KappaStore, KeyRotation, MemKappaStore,
    Realization, RevocationEvent, SessionAttestation, SignatureVerifier,
};

/// The reference ed25519 verifier — a space's platform crypto behind the portable seam.
struct Ed25519;
impl SignatureVerifier for Ed25519 {
    fn verify(&self, public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
        let Ok(pk): Result<[u8; 32], _> = public_key.try_into() else {
            return false;
        };
        let Ok(vk) = VerifyingKey::from_bytes(&pk) else {
            return false;
        };
        let Ok(sig) = Signature::from_slice(signature) else {
            return false;
        };
        vk.verify(message, &sig).is_ok()
    }
}

fn signed_attestation(seed: &[u8; 32]) -> (SessionAttestation, Vec<u8>) {
    let signing = SigningKey::from_bytes(seed);
    let public_key = signing.verifying_key().to_bytes().to_vec();
    // The signing key's identity IS its published AttestationKey content (κ), never a second surface.
    let signing_key = AttestationKey::new(0, public_key.clone()).kappa();
    let mut att = SessionAttestation {
        app: address_bytes(b"app-kappa"),
        caps: address_bytes(b"caps-kappa"),
        space: address_bytes(b"space-impl-kappa"),
        engine: address_bytes(b"engine-kappa"),
        signing_key,
        signature: Vec::new(),
    };
    let sig: Signature = signing.sign(&att.signable_bytes());
    att.signature = sig.to_bytes().to_vec();
    (att, public_key)
}

#[test]
fn valid_session_attestation_verifies() {
    let (att, public_key) = signed_attestation(&[7u8; 32]);
    assert!(
        att.verify(&Ed25519, &public_key),
        "a session attestation signed over its bound facts must verify under the signing key"
    );
    // The signing key κ is exactly the published AttestationKey content — one identity surface.
    assert_eq!(
        att.signing_key,
        AttestationKey::new(0, public_key).kappa(),
        "the attestation names the key by its κ-identity, not a separate certificate"
    );
}

#[test]
fn tampering_any_bound_fact_breaks_verification() {
    let (att, public_key) = signed_attestation(&[7u8; 32]);
    // Re-point the engine κ: the signed message (which embeds every bound κ) changes, so the
    // detached signature no longer verifies — "where and how it ran" is tamper-evident.
    let tampered = SessionAttestation {
        app: att.app,
        caps: att.caps,
        space: att.space,
        engine: address_bytes(b"DIFFERENT-engine"),
        signing_key: att.signing_key,
        signature: att.signature.clone(),
    };
    assert!(
        !tampered.verify(&Ed25519, &public_key),
        "tampering a bound fact must break the signature"
    );
}

#[test]
fn verifying_under_the_wrong_key_fails() {
    let (att, _public_key) = signed_attestation(&[7u8; 32]);
    let other = SigningKey::from_bytes(&[9u8; 32])
        .verifying_key()
        .to_bytes()
        .to_vec();
    assert!(
        !att.verify(&Ed25519, &other),
        "an attestation must not verify under a key that did not sign it"
    );
}

#[test]
fn signed_revocation_is_honored_only_from_a_trusted_signer() {
    // R3 authorization: a revocation must be signed by an authorized revoker. Naming a trusted
    // revoker is not enough — the signature must verify under that revoker's key. This closes the
    // "anyone revokes anyone" gap the structural walk alone leaves open.
    let store = MemKappaStore::new();
    let v = Ed25519;

    let operator = SigningKey::from_bytes(&[3u8; 32]);
    let operator_pub = operator.verifying_key().to_bytes().to_vec();
    let operator_kappa = AttestationKey::new(0, operator_pub.clone()).kappa();

    let attacker = SigningKey::from_bytes(&[4u8; 32]);
    let victim = address_bytes(b"victim-attestation-key");

    // (1) The operator properly signs a revocation of the victim key.
    let mut good = RevocationEvent::new(victim, operator_kappa, None, 0);
    good.signature = operator.sign(&good.signable_bytes()).to_bytes().to_vec();
    let head_good = store.put("blake3", &good.canonicalize()).unwrap();

    // (2) The attacker forges a revocation that *names* the operator as revoker but signs it with
    //     their own key.
    let mut forged = RevocationEvent::new(victim, operator_kappa, None, 0);
    forged.signature = attacker.sign(&forged.signable_bytes()).to_bytes().to_vec();
    let head_forged = store.put("blake3", &forged.canonicalize()).unwrap();

    // Trust policy: only the operator κ is authorized to revoke (yields its public key).
    let trust = |revoker: &KappaLabel71| (*revoker == operator_kappa).then(|| operator_pub.clone());

    // The operator-signed revocation is honored; the forged one is NOT (its signature does not
    // verify under the operator's key).
    assert!(RevocationEvent::is_revoked_signed(&victim, &head_good, &store, &v, trust).unwrap());
    assert!(!RevocationEvent::is_revoked_signed(&victim, &head_forged, &store, &v, trust).unwrap());

    // The purely-structural walk would wrongly honor the forged revocation — which is exactly why
    // the authenticated variant exists.
    assert!(RevocationEvent::is_revoked(&victim, &head_forged, &store).unwrap());
}

#[test]
fn key_rotation_must_be_signed_by_the_superseded_key() {
    // R3 rotation: only the old-key holder may rotate — the succession is signed by the *superseded*
    // key, so nobody else can hijack a key's replacement.
    let old = SigningKey::from_bytes(&[5u8; 32]);
    let old_pub = old.verifying_key().to_bytes().to_vec();
    let old_kappa = AttestationKey::new(0, old_pub.clone()).kappa();
    let new_pub = SigningKey::from_bytes(&[6u8; 32])
        .verifying_key()
        .to_bytes()
        .to_vec();
    let new_kappa = AttestationKey::new(0, new_pub).kappa();

    let mut rot = KeyRotation::new(old_kappa, new_kappa, None);
    rot.signature = old.sign(&rot.signable_bytes()).to_bytes().to_vec();

    assert!(
        rot.verify(&Ed25519, &old_pub),
        "a rotation must verify under the superseded key"
    );
    // A different key cannot authorize the succession.
    let attacker_pub = SigningKey::from_bytes(&[7u8; 32])
        .verifying_key()
        .to_bytes()
        .to_vec();
    assert!(!rot.verify(&Ed25519, &attacker_pub));
}

#[test]
fn malformed_key_or_signature_is_rejected_never_panics() {
    let (att, _pk) = signed_attestation(&[7u8; 32]);
    // Short/oversized/garbage key and signature bytes must be a clean `false`, never a panic.
    assert!(!att.verify(&Ed25519, &[]));
    assert!(!att.verify(&Ed25519, &[0u8; 5]));
    assert!(!att.verify(&Ed25519, &[0u8; 64]));
    let empty_sig = SessionAttestation {
        signature: Vec::new(),
        ..signed_attestation(&[7u8; 32]).0
    };
    assert!(!empty_sig.verify(&Ed25519, &[0u8; 32]));
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn rfc8032_known_answers_pin_keys_and_signatures_byte_for_byte() {
    // RFC 8032 §7.1 TEST 1 and TEST 2. Pins the reference verifier's key derivation and signature
    // bytes across `ed25519-dalek` major versions: a published `AttestationKey` or signature never
    // changes because a dependency did.
    let vectors = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
    ];
    for (secret, public, message, signature) in vectors {
        let seed: [u8; 32] = hex(secret).try_into().unwrap();
        let signing = SigningKey::from_bytes(&seed);
        let public_key = signing.verifying_key().to_bytes();
        assert_eq!(public_key.to_vec(), hex(public));
        let sig = signing.sign(&hex(message)).to_bytes();
        assert_eq!(sig.to_vec(), hex(signature));
        assert!(Ed25519.verify(&public_key, &hex(message), &sig));
    }
}
