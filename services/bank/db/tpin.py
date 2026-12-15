"""Mock T-PIN hashing. Only the hash is stored; the digits never are."""

import hashlib
import hmac
import re
import secrets

_N, _R, _P = 2**14, 8, 1
_PIN = re.compile(r"[0-9]{4}")


def hash_tpin(pin: str) -> str:
    if not _PIN.fullmatch(pin):
        raise ValueError("A T-PIN is exactly four digits.")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(pin.encode(), salt=salt, n=_N, r=_R, p=_P)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def verify_tpin(pin: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt" or not _PIN.fullmatch(pin):
        return False
    candidate = hashlib.scrypt(
        pin.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p)
    )
    return hmac.compare_digest(candidate.hex(), digest)
