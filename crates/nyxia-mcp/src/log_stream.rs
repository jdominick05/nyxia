//! Streaming lossy-UTF-8 line reader and wildcard/substring matcher for large logs.
//!
//! Reads files line-by-line with a bounded buffer so logs with hundreds of
//! thousands of lines, non-UTF-8 bytes, truncated trailing lines, or concurrent
//! appends never panic or load the entire file into RAM.

use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind};
use std::path::Path;

/// Buffer size for streaming log reads (64 KiB).
const STREAM_BUF_BYTES: usize = 64 * 1024;

/// Maximum bytes retained for any single line before truncation (64 KiB).
/// Prevents a single pathological multi-megabyte line without newlines from
/// exhausting memory.
const MAX_LINE_BYTES: usize = 64 * 1024;

/// Statistics returned after streaming a log file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// Total lines visited (1-based).
    pub lines_read: u64,
    /// Lines that contained invalid UTF-8 bytes and were decoded lossily.
    pub non_utf8_lines: u64,
    /// Lines longer than the per-line byte safety cap whose tail was skipped.
    pub overlong_lines: u64,
    /// True if the final line did not end with `\n` (cut-off or growing file).
    pub trailing_partial_line: bool,
}

/// Stream a file line-by-line, invoking `on_line(line_number_1based, text)`.
///
/// Return `true` from `on_line` to continue scanning, or `false` to stop early.
/// Invalid UTF-8 sequences are replaced with `U+FFFD` rather than failing.
/// Truncated trailing lines (without `\n`) are delivered cleanly.
pub fn stream_lines<F>(path: &Path, mut on_line: F) -> std::io::Result<StreamStats>
where
    F: FnMut(u64, &str) -> bool,
{
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
    let mut raw = Vec::with_capacity(512);
    let mut stats = StreamStats::default();
    let mut line_no: u64 = 0;

    loop {
        raw.clear();
        let mut had_newline = false;
        let mut truncated_line = false;

        // Read up to `\n` while bounding single-line memory usage.
        loop {
            let chunk = match reader.fill_buf() {
                Ok(buf) => buf,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            };
            if chunk.is_empty() {
                break;
            }
            if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
                let take = pos;
                if raw.len() < MAX_LINE_BYTES {
                    let room = MAX_LINE_BYTES - raw.len();
                    let copy_len = take.min(room);
                    raw.extend_from_slice(&chunk[..copy_len]);
                    if copy_len < take {
                        truncated_line = true;
                    }
                } else {
                    truncated_line = true;
                }
                reader.consume(pos + 1);
                had_newline = true;
                break;
            }
            let len = chunk.len();
            if raw.len() < MAX_LINE_BYTES {
                let room = MAX_LINE_BYTES - raw.len();
                let copy_len = len.min(room);
                raw.extend_from_slice(&chunk[..copy_len]);
                if copy_len < len {
                    truncated_line = true;
                }
            } else {
                truncated_line = true;
            }
            reader.consume(len);
        }

        if raw.is_empty() && !had_newline {
            break;
        }
        if raw.last() == Some(&b'\r') {
            raw.pop();
        }
        line_no = line_no.saturating_add(1);
        stats.lines_read = line_no;
        if truncated_line {
            stats.overlong_lines = stats.overlong_lines.saturating_add(1);
        }
        if !had_newline {
            stats.trailing_partial_line = true;
        }

        let keep_going = match std::str::from_utf8(&raw) {
            Ok(s) => on_line(line_no, s),
            Err(_) => {
                stats.non_utf8_lines = stats.non_utf8_lines.saturating_add(1);
                let lossy = String::from_utf8_lossy(&raw);
                on_line(line_no, &lossy)
            }
        };
        if !keep_going {
            break;
        }
    }

    Ok(stats)
}

/// Truncate a single output line safely on a UTF-8 char boundary.
#[must_use]
pub fn clip_line(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...[truncated]");
            return out;
        }
        out.push(ch);
    }
    out
}

/// Simple non-backtracking wildcard pattern (`*` = any sequence of chars,
/// `?` = any single char) or plain substring matcher.
#[derive(Debug, Clone)]
pub struct TextMatcher {
    query: String,
    wildcard: bool,
    case_sensitive: bool,
}

impl TextMatcher {
    /// Build a matcher. When `wildcard` is `true`, `*` matches any number of
    /// characters and `?` matches any single character (substring match unless
    /// anchored; implicitly wrapped as `*pattern*` if not starting/ending with `*`
    /// so `fault*rva` finds lines containing that pattern anywhere).
    #[must_use]
    pub fn new(query: &str, wildcard: bool, case_sensitive: bool) -> Self {
        let normalized = if case_sensitive {
            query.to_owned()
        } else {
            query.to_ascii_lowercase()
        };
        Self {
            query: normalized,
            wildcard,
            case_sensitive,
        }
    }

    /// Test whether `haystack` matches the configured query.
    #[must_use]
    pub fn is_match(&self, haystack: &str) -> bool {
        if self.query.is_empty() {
            return true;
        }
        if !self.wildcard {
            if self.case_sensitive {
                return haystack.contains(&self.query);
            }
            return contains_ascii_case_insensitive(haystack, &self.query);
        }
        if self.case_sensitive {
            wildcard_substring_match(&self.query, haystack)
        } else {
            let lower = haystack.to_ascii_lowercase();
            wildcard_substring_match(&self.query, &lower)
        }
    }
}

/// Fast ASCII case-insensitive substring search (when `needle_lower` is already
/// ASCII-lowercased), avoiding allocation per line on large logs.
#[must_use]
pub(crate) fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let first = n[0];
    let limit = h.len() - n.len();
    let mut i = 0;
    while i <= limit {
        if h[i].to_ascii_lowercase() == first {
            let mut j = 1;
            while j < n.len() && h[i + j].to_ascii_lowercase() == n[j] {
                j += 1;
            }
            if j == n.len() {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Linear-time two-pointer wildcard matcher (`*` and `?`) applied as a
/// substring search across `text` (equivalent to `*{pattern}*`).
fn wildcard_substring_match(pattern: &str, text: &str) -> bool {
    let mut pat_chars: Vec<char> = Vec::with_capacity(pattern.len() + 2);
    if !pattern.starts_with('*') {
        pat_chars.push('*');
    }
    pat_chars.extend(pattern.chars());
    if !pattern.ends_with('*') {
        pat_chars.push('*');
    }
    let txt_chars: Vec<char> = text.chars().collect();
    let (mut p, mut t) = (0usize, 0usize);
    let mut star_p: Option<usize> = None;
    let mut star_t: usize = 0;

    while t < txt_chars.len() {
        if p < pat_chars.len() && (pat_chars[p] == '?' || pat_chars[p] == txt_chars[t]) {
            p += 1;
            t += 1;
        } else if p < pat_chars.len() && pat_chars[p] == '*' {
            star_p = Some(p);
            p += 1;
            star_t = t;
        } else if let Some(sp) = star_p {
            p = sp + 1;
            star_t += 1;
            t = star_t;
        } else {
            return false;
        }
    }
    while p < pat_chars.len() && pat_chars[p] == '*' {
        p += 1;
    }
    p == pat_chars.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_and_plain_matchers() {
        let plain = TextMatcher::new("DeviceLost", false, false);
        assert!(plain.is_match("error=devicelost (device lost)"));
        assert!(!plain.is_match("error=timeout"));

        let sens = TextMatcher::new("DeviceLost", false, true);
        assert!(sens.is_match("error=DeviceLost"));
        assert!(!sens.is_match("error=devicelost"));

        let wild = TextMatcher::new("frame=4?*ms=3*", true, false);
        assert!(wild.is_match("[nyxia-frame] frame=42 ms=312.5 thread:"));
        assert!(!wild.is_match("[nyxia-frame] frame=42 ms=12.5 thread:"));
    }
}
