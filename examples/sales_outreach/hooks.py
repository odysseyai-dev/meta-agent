from typing import Any, List


def append_non_empty(existing: Any, new: Any) -> List[Any]:
    """Custom reducer that appends non-empty items or lists."""
    acc = list(existing) if existing else []
    if new is None:
        return acc
    if isinstance(new, list):
        acc.extend(item for item in new if item is not None)
    else:
        acc.append(new)
    return acc
