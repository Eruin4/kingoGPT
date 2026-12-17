use aho_corasick::AhoCorasick;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type LiteralMatch = (usize, usize, usize);

// Dense inputs use the streaming Python matcher rather than materializing an unbounded list.
const MAX_BUFFERED_MATCHES: usize = 16_384;

#[pyclass(frozen)]
struct LiteralMatcher {
    automaton: AhoCorasick,
    lengths: Vec<usize>,
}

#[pymethods]
impl LiteralMatcher {
    #[new]
    fn new(patterns: Vec<String>) -> PyResult<Self> {
        if patterns.iter().any(String::is_empty) {
            return Err(PyValueError::new_err("Literal patterns must be nonempty"));
        }
        let automaton = AhoCorasick::new(&patterns)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let lengths = patterns.iter().map(|pattern| pattern.chars().count()).collect();
        Ok(Self { automaton, lengths })
    }

    fn find(&self, text: &str) -> Option<Vec<LiteralMatch>> {
        let ascii = text.is_ascii();
        let mut matches = Vec::new();
        let (mut previous_byte, mut end) = (0, 0);
        // Standard overlapping matches are emitted in end-offset order.
        for matched in self.automaton.find_overlapping_iter(text) {
            if matches.len() == MAX_BUFFERED_MATCHES {
                return None;
            }
            let pattern = matched.pattern().as_usize();
            let end_byte = matched.end();
            end = if ascii {
                end_byte
            } else {
                end + text[previous_byte..end_byte].chars().count()
            };
            previous_byte = end_byte;
            matches.push((end - self.lengths[pattern], end, pattern));
        }
        Some(matches)
    }
}

#[pymodule]
fn _antislop_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LiteralMatcher>()?;
    Ok(())
}
