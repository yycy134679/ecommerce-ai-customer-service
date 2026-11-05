from collections.abc import Iterable


def decode_sse_event(lines: Iterable[str]) -> tuple[str | None, str]:
    name = None
    data = []
    for line in lines:
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    return name, "\n".join(data)
