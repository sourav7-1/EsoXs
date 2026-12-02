"""Text clean-up that never changes what was read: Unicode NFC (Bangla vowel signs have
several encodings) and whitespace. No spelling or dictionary correction happens in Esoxs;
that belongs to the application, which can show it as a suggestion beside the reading."""

import re
import unicodedata

_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    return _SPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()
