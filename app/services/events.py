from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChatEvent:
    name: str
    data: dict[str, Any]
