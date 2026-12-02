from __future__ import annotations

import re
from dataclasses import dataclass

# ISA-5.1 First-Letter Measured Variables (Table 1)
ISA_MEASURED_VARS = set("ABCDEFGHJKLMNPQRSTUVWY")

# Matches e.g. "PICSA 4712.02", "TICSA-4750.03", "PI 4712.01", "FV4712.02"
_ISA_TAG_RE = re.compile(
    r"^(?P<func>[A-Z]{2,5})[\s\-_]?(?P<loop>\d{3,5}(?:[.\-]\d{1,3})?[A-Z]?)$"
)

# Matches DEXPI line labels e.g. "MNb 47121 75HB13 80", "MNc 47127 75HB13 50 Q 80", or "73KH12-50"
_LINE_TAG_RE = re.compile(
    r"^(?:(?P<fluid>[A-Za-z]{2,4})\s+)?"
    r"(?:(?P<line>\d{3,6})\s+)?"
    r"(?P<pclass>\d{2}[A-Z]{2}\d{2})"
    r"[\s\-]+(?P<dn>\d{2,4})"
    r"(?:\s+(?P<insul>[A-Z]\s*\d+))?$"
)


@dataclass(slots=True)
class ParsedInstrumentTag:
    full_tag: str
    function_category: str       # e.g. "PICSA"
    function_number: str         # e.g. "4712.02"
    measured_variable: str       # e.g. "P" (ISA-5.1 first letter)
    is_valid_isa51: bool


@dataclass(slots=True)
class ParsedLineTag:
    full_tag: str
    fluid_code: str              # e.g. "MNb"
    line_number: str             # e.g. "47121"
    piping_class: str            # e.g. "75HB13"
    nominal_diameter: str        # e.g. "80"


def parse_isa51_tag(raw_text: str) -> ParsedInstrumentTag:
    """Parse an OCR instrument string per ANSI/ISA-5.1 & DEXPI naming rules."""
    cleaned = " ".join(raw_text.strip().upper().split())
    m = _ISA_TAG_RE.match(cleaned)
    if not m:
        return ParsedInstrumentTag(
            full_tag=cleaned,
            function_category=cleaned,
            function_number="",
            measured_variable="",
            is_valid_isa51=False,
        )
    func = m.group("func")
    loop = m.group("loop")
    first_letter = func[0]
    return ParsedInstrumentTag(
        full_tag=f"{func} {loop}",
        function_category=func,
        function_number=loop,
        measured_variable=first_letter,
        is_valid_isa51=first_letter in ISA_MEASURED_VARS,
    )


def parse_dexpi_line_tag(raw_text: str) -> ParsedLineTag:
    """Parse a piping line callout into DEXPI PipingNetworkSystem attributes."""
    cleaned = " ".join(raw_text.strip().split())
    m = _LINE_TAG_RE.match(cleaned)
    if not m:
        return ParsedLineTag(
            full_tag=cleaned,
            fluid_code="",
            line_number=cleaned,
            piping_class="",
            nominal_diameter="",
        )
    return ParsedLineTag(
        full_tag=cleaned,
        fluid_code=m.group("fluid") or "",
        line_number=m.group("line") or "",
        piping_class=m.group("pclass") or "",
        nominal_diameter=m.group("dn") or "",
    )