"""AES-256-GCM encryption-at-rest keyring for stored document bytes."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
from typing import Mapping

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

AES_GCM_NONCE_BYTES = 12
AES_GCM_TAG_BYTES = 16
AES_256_KEY_BYTES = 32


class DocumentCryptoError(RuntimeError):
    """Raised when document encryption/decryption fails or key configuration is invalid."""


def decode_aes256_key(raw_b64: str, *, name: str = "DOCUMENT_ENCRYPTION_KEY") -> bytes:
    """Decode a base64-encoded 32-byte AES-256 key."""
    text = raw_b64.strip()
    if not text:
        raise ValueError(f"{name} must not be empty.")
    try:
        key_bytes = base64.b64decode(text, validate=True)
    except Exception as exc:
        raise ValueError(f"{name} must be valid base64.") from exc
    if len(key_bytes) != AES_256_KEY_BYTES:
        raise ValueError(
            f"{name} must decode to exactly {AES_256_KEY_BYTES} bytes (got {len(key_bytes)})."
        )
    return key_bytes


def parse_encryption_keyring(
    *,
    primary_key_b64: str,
    primary_key_id: str,
    retired_keyring_raw: str = "",
) -> tuple[str, dict[str, bytes]]:
    """Build active key ID and {key_id: 32-byte key} keyring for encryption and rotation."""
    keys: dict[str, bytes] = {}
    if retired_keyring_raw.strip():
        for entry in retired_keyring_raw.split(","):
            part = entry.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError("DOCUMENT_ENCRYPTION_KEYRING entries must be '<key_id>:<base64_key>'.")
            kid, kb64 = part.split(":", 1)
            kid_clean = kid.strip()
            if not kid_clean:
                raise ValueError("DOCUMENT_ENCRYPTION_KEYRING entry missing key_id.")
            keys[kid_clean] = decode_aes256_key(kb64, name=f"DOCUMENT_ENCRYPTION_KEYRING[{kid_clean}]")

    active_id = primary_key_id.strip() or "k1"
    if primary_key_b64.strip():
        keys[active_id] = decode_aes256_key(primary_key_b64, name="DOCUMENT_ENCRYPTION_KEY")
    elif active_id not in keys and keys:
        raise ValueError("Active DOCUMENT_ENCRYPTION_KEY_ID is not present in keyring.")
    return active_id, keys


@dataclass(frozen=True)
class EncryptedBlob:
    """Ciphertext and AES-256-GCM authentication metadata."""

    ciphertext: bytes
    key_id: str
    nonce: bytes
    tag: bytes


class DocumentKeyring:
    """AES-256-GCM encryptor/decryptor supporting key rotation by key_id."""

    def __init__(self, *, active_key_id: str, keys: Mapping[str, bytes]) -> None:
        self.active_key_id = active_key_id
        self._keys: dict[str, bytes] = dict(keys)
        for kid, kbytes in self._keys.items():
            if len(kbytes) != AES_256_KEY_BYTES:
                raise ValueError(f"Key {kid!r} must be {AES_256_KEY_BYTES} bytes.")

    @property
    def enabled(self) -> bool:
        return self.active_key_id in self._keys

    def encrypt(self, plaintext: bytes, *, aad: bytes = b"") -> EncryptedBlob:
        if not self.enabled:
            raise DocumentCryptoError("No active document encryption key configured.")
        key = self._keys[self.active_key_id]
        nonce = os.urandom(AES_GCM_NONCE_BYTES)
        ct_and_tag = AESGCM(key).encrypt(nonce, plaintext, aad or None)
        ciphertext = ct_and_tag[:-AES_GCM_TAG_BYTES]
        tag = ct_and_tag[-AES_GCM_TAG_BYTES:]
        return EncryptedBlob(
            ciphertext=ciphertext,
            key_id=self.active_key_id,
            nonce=nonce,
            tag=tag,
        )

    def decrypt(
        self,
        ciphertext: bytes,
        *,
        key_id: str | None,
        nonce: bytes | None,
        tag: bytes | None,
        aad: bytes = b"",
    ) -> bytes:
        if key_id is None:
            # Legacy plaintext row (pre-migration 005 or demo mode without key)
            return ciphertext
        if key_id not in self._keys:
            raise DocumentCryptoError(f"Unknown encryption key_id {key_id!r}.")
        if not nonce or len(nonce) != AES_GCM_NONCE_BYTES:
            raise DocumentCryptoError("Invalid or missing AES-GCM nonce.")
        if not tag or len(tag) != AES_GCM_TAG_BYTES:
            raise DocumentCryptoError("Invalid or missing AES-GCM tag.")
        try:
            return AESGCM(self._keys[key_id]).decrypt(nonce, ciphertext + tag, aad or None)
        except InvalidTag as exc:
            raise DocumentCryptoError("Document decryption failed authentication tag check.") from exc
