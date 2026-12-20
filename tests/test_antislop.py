import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kingogpt.antislop as antislop
from kingogpt.antislop import SlopDetector


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = SlopDetector()

    def test_known_slop_scores_and_positions(self):
        text = 'A tapestry of ideas, a testament to progress. Delve into this.'
        result = self.detector.detect(text)
        self.assertGreater(result.slop_index, 100)
        hits = {hit.pattern: hit for hit in result.hits}
        for pattern in ('tapestry', 'testament to', 'delve'):
            self.assertIn(pattern, hits)
            hit = hits[pattern]
            self.assertEqual(text[hit.start:hit.end].casefold(), pattern)
        self.assertEqual(result.word_count, 11)
        self.assertAlmostEqual(result.slop_index, result.weighted_hits * 1000 / 11)
        self.assertEqual(hits['testament to'].kind, 'phrase')
        # Contained word and phrase hits both count, by documented policy.
        self.assertIn('testament', hits)

    def test_clean_technical_text(self):
        result = self.detector.detect('The HTTP server binds port 8080. Set timeout_ms to 250.')
        self.assertEqual(result.hits, ())
        self.assertEqual(result.slop_index, 0)

    def test_empty_and_short(self):
        for text in ('', ' ', '.', '42'):
            self.assertEqual(self.detector.detect(text).slop_index, 0)
        self.assertEqual(self.detector.detect('delve').slop_index, 1000)

    def test_korean(self):
        self.assertEqual(self.detector.detect('한국어 문장은 안전하게 처리됩니다.').slop_index, 0)
        text = '한국어 DELVE 처리'
        hit = next(h for h in self.detector.detect(text).hits if h.pattern == 'delve')
        self.assertEqual(text[hit.start:hit.end], 'DELVE')

    def test_boundaries_case_repetition(self):
        text = 'DELVE delvex _delve delve_ xdelve 한delve delve한; delve.'
        hits = [h for h in self.detector.detect(text).hits if h.pattern == 'delve']
        self.assertEqual(len(hits), 2)
        self.assertEqual([text[h.start:h.end] for h in hits], ['DELVE', 'delve'])

    def test_regex_positions_and_boundaries(self):
        text = 'Not only correct but fast. each item a unit. knot only right but wrong.'
        hits = [h for h in self.detector.detect(text).hits if h.kind == 'regex']
        self.assertEqual([text[h.start:h.end] for h in hits], ['Not only correct but', 'each item a'])

    def test_custom_data_unicode_and_overlapping_phrases(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / 'config.json').write_text(json.dumps({
                'literal_files': [{'path': 'words.json', 'kind': 'auto'}],
                'regex_file': 'regex.txt', 'weights': {'word': 2, 'phrase': 4, 'regex': 5},
            }))
            (directory / 'words.json').write_text(json.dumps([
                '진정으로', '가 나', '나 다', '가 나 다', 'straße', 'strasse', 'delve',
            ]))
            (directory / 'regex.txt').write_text('"(?i)정말\\s+좋다"\n')
            detector = SlopDetector(directory)
            text = 'İ 진정으로 가 나 다 STRASSE ß delve 정말 좋다'
            result = detector.detect(text)
            hits = {h.pattern: h for h in result.hits}
            for phrase in ('진정으로', '가 나', '나 다', '가 나 다', 'straße', 'delve'):
                self.assertIn(phrase, hits)
                h = hits[phrase]
                self.assertEqual(text[h.start:h.end].casefold(), phrase.casefold())
            self.assertNotIn('strasse', hits)  # Casefold duplicates count once.
            self.assertEqual(len([h for h in result.hits if h.kind == 'regex']), 1)
            self.assertEqual(result.weighted_hits, 23)
            self.assertNotIn('진정으로', json.dumps(result.summary(), ensure_ascii=False))

    def test_no_partial_casefold_character_matches(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / 'config.json').write_text(json.dumps({
                'literal_files': [{'path': 'words.json', 'kind': 'word'}],
                'regex_file': 'regex.txt', 'weights': {'word': 1, 'phrase': 3, 'regex': 3},
            }))
            (directory / 'words.json').write_text('["s"]')
            (directory / 'regex.txt').write_text('')
            self.assertEqual(SlopDetector(directory).detect('ß').hits, ())

    def test_native_lookup_preserves_python_detector_results(self):
        if self.detector._native_matcher is None:
            self.skipTest('The optional Rust detector is absent')
        with patch.object(antislop, '_NativeLiteralMatcher', None):
            python = SlopDetector()
        cases = (
            'A tapestry of ideas, a testament to progress. Delve into this.',
            '😀 İ 한국어 DELVE σ _delve delve한 ß Not only correct but fast.',
            'Delve \ud800 into this.',
            'delve ' * 17_000,
        )
        for text in cases:
            with self.subTest(length=len(text)):
                self.assertEqual(self.detector.detect(text), python.detect(text))
