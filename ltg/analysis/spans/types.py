from dataclasses import dataclass, field
from typing import List, Optional, Iterator


@dataclass(frozen=True)
class TokenSpan:
    start: int
    end: int

    def __post_init__(self):
        object.__setattr__(self, "start", int(self.start))
        object.__setattr__(self, "end", int(self.end))

    def length(self) -> int:
        return max(0, self.end - self.start)

    def is_empty(self) -> bool:
        return self.end <= self.start

    def is_valid(self, max_length: int) -> bool:
        return 0 <= self.start < self.end <= max_length

    def clamp(self, max_length: int) -> "TokenSpan":
        s = max(0, min(self.start, max_length))
        e = max(s, min(self.end, max_length))
        return TokenSpan(s, e)

    def overlaps(self, other: "TokenSpan") -> bool:
        return self.start < other.end and other.start < self.end

    def contains(self, index: int) -> bool:
        return self.start <= index < self.end


@dataclass
class SpanSet:
    spans: List[TokenSpan] = field(default_factory=list)

    def __iter__(self) -> Iterator[TokenSpan]:
        return iter(self.spans)

    def __len__(self) -> int:
        return len(self.spans)

    def is_empty(self) -> bool:
        return len(self.spans) == 0 or all(s.is_empty() for s in self.spans)

    def total_length(self) -> int:
        return sum(s.length() for s in self.spans)

    def normalize(self, max_length: int, merge: bool = True) -> "SpanSet":
        clamped = [s.clamp(max_length) for s in self.spans]
        valid = [s for s in clamped if not s.is_empty()]

        if not valid:
            return SpanSet([])

        if not merge:
            return SpanSet(valid)

        sorted_spans = sorted(valid, key=lambda s: (s.start, s.end))
        merged = []
        current = sorted_spans[0]

        for s in sorted_spans[1:]:
            if s.start <= current.end:
                current = TokenSpan(current.start, max(current.end, s.end))
            else:
                merged.append(current)
                current = s

        merged.append(current)
        return SpanSet(merged)

    def union(self, other: "SpanSet") -> "SpanSet":
        all_spans = self.spans + other.spans
        if not all_spans:
            return SpanSet([])

        sorted_spans = sorted(all_spans, key=lambda s: (s.start, s.end))
        merged = []
        current = sorted_spans[0]

        for s in sorted_spans[1:]:
            if s.start <= current.end:
                current = TokenSpan(current.start, max(current.end, s.end))
            else:
                merged.append(current)
                current = s

        merged.append(current)
        return SpanSet(merged)

    def complement(self, max_length: int) -> "SpanSet":
        if not self.spans:
            return SpanSet([TokenSpan(0, max_length)])

        normalized = self.normalize(max_length, merge=True)
        if normalized.is_empty():
            return SpanSet([TokenSpan(0, max_length)])

        result = []
        prev_end = 0

        for s in normalized.spans:
            if s.start > prev_end:
                result.append(TokenSpan(prev_end, s.start))
            prev_end = max(prev_end, s.end)

        if prev_end < max_length:
            result.append(TokenSpan(prev_end, max_length))

        return SpanSet(result)

    def intersect(self, other: "SpanSet") -> "SpanSet":
        if self.is_empty() or other.is_empty():
            return SpanSet([])

        result = []
        for s1 in self.spans:
            for s2 in other.spans:
                start = max(s1.start, s2.start)
                end = min(s1.end, s2.end)
                if start < end:
                    result.append(TokenSpan(start, end))

        if not result:
            return SpanSet([])

        return SpanSet(result).normalize(max(s.end for s in result), merge=True)

    def subtract(self, other: "SpanSet") -> "SpanSet":
        if self.is_empty():
            return SpanSet([])

        if other.is_empty():
            return SpanSet(list(self.spans))

        max_len = max(s.end for s in self.spans)
        other_complement = other.complement(max_len)
        return self.intersect(other_complement)

    def before(self, point: int) -> "SpanSet":
        if point <= 0:
            return SpanSet([])

        result = []
        for s in self.spans:
            if s.start < point:
                result.append(TokenSpan(s.start, min(s.end, point)))

        return SpanSet(result)

    def after(self, point: int) -> "SpanSet":
        result = []
        for s in self.spans:
            if s.end > point:
                result.append(TokenSpan(max(s.start, point), s.end))

        return SpanSet(result)

    def first_k(self, k: int) -> "SpanSet":
        if k <= 0 or self.is_empty():
            return SpanSet([])

        result = []
        remaining = k

        for s in sorted(self.spans, key=lambda x: x.start):
            if remaining <= 0:
                break
            take = min(s.length(), remaining)
            result.append(TokenSpan(s.start, s.start + take))
            remaining -= take

        return SpanSet(result)

    def last_k(self, k: int) -> "SpanSet":
        if k <= 0 or self.is_empty():
            return SpanSet([])

        result = []
        remaining = k

        for s in sorted(self.spans, key=lambda x: -x.end):
            if remaining <= 0:
                break
            take = min(s.length(), remaining)
            result.append(TokenSpan(s.end - take, s.end))
            remaining -= take

        return SpanSet(sorted(result, key=lambda x: x.start))

    @staticmethod
    def full(length: int) -> "SpanSet":
        if length <= 0:
            return SpanSet([])
        return SpanSet([TokenSpan(0, length)])

    @staticmethod
    def empty() -> "SpanSet":
        return SpanSet([])