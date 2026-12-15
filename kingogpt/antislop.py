"""Data-driven detection with Python character offsets.

Literals use an Aho-Corasick automaton: one scan, including overlapping hits.
Regexes are compiled once. Instances are immutable after construction and safe
for concurrent readers. The index is weighted hits per 1,000 Unicode words.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import json
import math
import re

try:
    from kingogpt._antislop_native import LiteralMatcher as _NativeLiteralMatcher
except ImportError:
    _NativeLiteralMatcher = None


DEFAULT_DATA_DIR = Path(__file__).with_name("antislop_data")
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class SlopHit:
    kind: str
    pattern: str
    start: int
    end: int
    weight: float


@dataclass(frozen=True)
class SlopResult:
    hits: tuple[SlopHit, ...]
    word_count: int
    weighted_hits: float
    slop_index: float

    def summary(self) -> dict:
        """Log numeric summaries only, never response fragments or regex captures."""
        return {
            "word_count": self.word_count,
            "weighted_hits": self.weighted_hits,
            "slop_index": self.slop_index,
            "hit_counts": dict(Counter(hit.kind for hit in self.hits)),
        }


class SlopDetector:
    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR):
        data_dir = Path(data_dir)
        config = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
        weights = config["weights"]
        for kind in ("word", "phrase", "regex"):
            if not math.isfinite(weights[kind]) or weights[kind] < 0:
                raise ValueError("Slop weights must be finite and nonnegative")
        self._edges: list[dict[str, int]] = [{}]
        self._fail = [0]
        self._outputs: list[list[tuple[int, int]]] = [[]]
        self._literals: list[tuple[str, str, float]] = []
        folded_patterns = []
        seen = set()
        for source in config["literal_files"]:
            rows = json.loads((data_dir / source["path"]).read_text(encoding="utf-8"))
            # Accept upstream [literal, statistic] rows or simple string arrays.
            for row in rows:
                literal = row if isinstance(row, str) else row[0]
                folded = literal.casefold()
                kind = source["kind"]
                if kind == "auto":
                    kind = "phrase" if len(_WORD.findall(literal)) > 1 else "word"
                if not folded or folded in seen:
                    continue
                seen.add(folded)
                state = 0
                for char in folded:
                    if char not in self._edges[state]:
                        self._edges[state][char] = len(self._edges)
                        self._edges.append({})
                        self._fail.append(0)
                        self._outputs.append([])
                    state = self._edges[state][char]
                self._outputs[state].append((len(self._literals), len(folded)))
                self._literals.append((kind, literal, weights[kind]))
                folded_patterns.append(folded)
        queue = deque(self._edges[0].values())
        while queue:
            state = queue.popleft()
            for char, child in self._edges[state].items():
                queue.append(child)
                fallback = self._fail[state]
                while fallback and char not in self._edges[fallback]:
                    fallback = self._fail[fallback]
                self._fail[child] = self._edges[fallback].get(char, 0)
                self._outputs[child].extend(self._outputs[self._fail[child]])
        self._native_matcher = None
        if _NativeLiteralMatcher is not None and folded_patterns:
            try:
                self._native_matcher = _NativeLiteralMatcher(folded_patterns)
            except ValueError:
                # A custom pack can contain strings the UTF-8 matcher cannot represent.
                pass
        self._regexes = []
        for line in (data_dir / config["regex_file"]).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Upstream is quoted regex source, NOT JSON (backslashes are raw).
            pattern = line.rstrip(",").strip().strip('"')
            body = pattern.removeprefix("(?i)")
            compiled = re.compile(r"(?<!\w)(?:" + body + r")(?!\w)", re.IGNORECASE)
            self._regexes.append((pattern, compiled, weights["regex"]))

    def _python_literal_matches(self, folded):
        state = 0
        for end, char in enumerate(folded, 1):
            while state and char not in self._edges[state]:
                state = self._fail[state]
            state = self._edges[state].get(char, 0)
            for pattern, length in self._outputs[state]:
                yield end - length, end, pattern

    def _literal_matches(self, folded):
        if self._native_matcher is not None:
            try:
                matches = self._native_matcher.find(folded)
            except UnicodeEncodeError:
                matches = None
            if matches is not None:
                return matches
        return self._python_literal_matches(folded)

    def detect(self, text: str) -> SlopResult:
        folded = text.casefold()
        # Casefold can expand a character (ß -> ss); preserve original offsets.
        offsets = None
        if len(folded) != len(text):
            offsets = [i for i, char in enumerate(text) for _ in char.casefold()]
        hits = []
        for first, last, pattern_id in self._literal_matches(folded):
            start = offsets[first] if offsets is not None else first
            end = offsets[last - 1] + 1 if offsets is not None else last
            if offsets is not None and (
                (first and offsets[first - 1] == start)
                or (last < len(offsets) and offsets[last] == end - 1)
            ):
                continue
            if ((start and _WORD.fullmatch(text[start - 1]))
                    or (end < len(text) and _WORD.fullmatch(text[end]))):
                continue
            kind, pattern, weight = self._literals[pattern_id]
            hits.append(SlopHit(kind, pattern, start, end, weight))
        for pattern, compiled, weight in self._regexes:
            for match in compiled.finditer(text):
                hits.append(SlopHit("regex", pattern, match.start(), match.end(), weight))
        hits.sort(key=lambda hit: (hit.start, hit.end, hit.kind))
        word_count = sum(1 for _ in _WORD.finditer(text))
        total = sum(hit.weight for hit in hits)
        return SlopResult(tuple(hits), word_count, total,
                          total * 1000 / word_count if word_count else 0.0)
