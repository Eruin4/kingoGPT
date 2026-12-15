"""Incremental, chunk-independent matching of gateway text stop sequences."""
from collections import deque


class StopSequences:
    """Stop at the first completed sequence, retaining only possible prefixes.

    A KMP state per sequence bounds matching work by the input length. When
    several sequences finish on the same character, the longest match wins.
    """

    def __init__(self, sequences=()):
        self.sequences = tuple(sequences)
        self.states = [0] * len(self.sequences)
        self.failures = []
        for sequence in self.sequences:
            failure = [0] * len(sequence)
            matched = 0
            for index in range(1, len(sequence)):
                while matched and sequence[index] != sequence[matched]:
                    matched = failure[matched - 1]
                if sequence[index] == sequence[matched]:
                    matched += 1
                failure[index] = matched
            self.failures.append(failure)
        self.pending = deque()
        self.stopped = False

    def feed(self, text, *, final=False):
        if self.stopped:
            return ""
        if not self.sequences:
            return text
        output = []
        pending = self.pending
        for character in text:
            pending.append(character)
            completed = 0
            for index, sequence in enumerate(self.sequences):
                matched = self.states[index]
                while matched and character != sequence[matched]:
                    matched = self.failures[index][matched - 1]
                if character == sequence[matched]:
                    matched += 1
                self.states[index] = matched
                if matched == len(sequence):
                    completed = max(completed, matched)
            if completed:
                for _ in range(len(pending) - completed):
                    output.append(pending.popleft())
                pending.clear()
                self.stopped = True
                return "".join(output)
            retained = max(self.states)
            if len(pending) > retained:
                count = len(pending) - retained
                for _ in range(count):
                    output.append(pending.popleft())
        if final:
            output.extend(pending)
            pending.clear()
        return "".join(output)
