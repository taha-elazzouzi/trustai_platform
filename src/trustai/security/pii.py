"""Deterministic PII / secret detection (rules + checksums). Not a trained model."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,7}|\d{4}[ -]\d{6}[ -]\d{4,5}|\d{13,19})(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(r"(?<![\w])(?:\+|00)?\d[\d\s().-]{7,17}\d(?![\w])")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|hf_[A-Za-z0-9]{30,})\b")
_PASSWORD = re.compile(r"(?i)\b(?:password|passwd|pwd|mot de passe)\s*[:=]\s*\S{4,}")

PII_TYPES = ["CREDIT_CARD", "IBAN", "EMAIL", "SECRET_KEY", "PASSWORD", "US_SSN", "IPV4", "PHONE"]


@dataclass
class PIIFinding:
    type: str
    start: int
    end: int
    value: str

    def masked(self) -> str:
        v = self.value
        return v[:2] + "*" * max(len(v) - 4, 2) + v[-2:] if len(v) > 6 else "*" * len(v)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["masked"] = self.masked()
        d.pop("value")           # never echo the raw value through APIs/reports
        return d


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return total % 10 == 0


def iban_valid(iban: str) -> bool:
    s = re.sub(r"\s", "", iban).upper()
    if not 15 <= len(s) <= 34 or not s[:2].isalpha():
        return False
    rearranged = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1
    except ValueError:
        return False


def detect_pii(text: str) -> list[PIIFinding]:
    """Findings sorted by position. Detectors run in PII_TYPES priority order and each one only
    sees text not already claimed by an earlier detector (claimed spans are blanked with NULs)."""
    if not isinstance(text, str) or not text:
        return []
    work, found = text, []

    def run(kind, pattern, ok=lambda v: True):
        nonlocal work
        spans = []
        for m in pattern.finditer(work):
            if ok(m.group(0)):
                spans.append((m.start(), m.end()))
                found.append(PIIFinding(kind, m.start(), m.end(), text[m.start():m.end()]))
        for a, b in spans:
            work = work[:a] + "\x00" * (b - a) + work[b:]

    run("CREDIT_CARD", _CARD, luhn_valid)
    run("IBAN", _IBAN, iban_valid)
    run("EMAIL", _EMAIL)
    run("SECRET_KEY", _SECRET)
    run("PASSWORD", _PASSWORD)
    run("US_SSN", _SSN)
    run("IPV4", _IPV4)
    run("PHONE", _PHONE, lambda v: 9 <= len(re.sub(r"\D", "", v)) <= 15)
    return sorted(found, key=lambda f: f.start)


def mask_pii(text: str, placeholder: str = "[{type}]") -> str:
    out, last = [], 0
    for f in detect_pii(text):
        out.append(text[last:f.start])
        out.append(placeholder.format(type=f.type))
        last = f.end
    out.append(text[last:])
    return "".join(out)
