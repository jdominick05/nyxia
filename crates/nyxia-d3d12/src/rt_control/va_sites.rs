//! The `va_sites` lines that say which access of a shader a miss sample's site number means.
//!
//! Logging only: nothing here reaches emitted SPIR-V.

use super::bvh_telemetry::FvaSamplePath;

/// Sites listed on one `va_sites` line.
const VA_SITES_PER_LINE: usize = 64;
/// Sites listed across all of a module's lines.
pub(crate) const MAX_LOGGED_VA_SITES: usize = 1024;

/// The `va_sites` lines of one module: `entries[n]` describes site `n + 1`, and `count` includes
/// any sites past the logged ones.
pub(crate) fn va_site_lines(
    path: FvaSamplePath,
    shader_tag: u32,
    count: usize,
    entries: &[String],
) -> Vec<String> {
    let truncated = if count > entries.len() {
        " truncated=true"
    } else {
        ""
    };
    entries
        .chunks(VA_SITES_PER_LINE)
        .enumerate()
        .map(|(line, chunk)| {
            format!(
                "[nyxia-rt-validate] va_sites path={} shader_tag={shader_tag:08x} count={count} first={}{truncated} {}",
                path.name(),
                line * VA_SITES_PER_LINE + 1,
                chunk.join(" ")
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_logged_site_is_listed_and_the_rest_are_marked() {
        assert!(va_site_lines(FvaSamplePath::Dxil, 1, 0, &[]).is_empty());
        let entries: Vec<String> = (1..=130).map(|n| format!("{n}:r4@bb0")).collect();
        let lines = va_site_lines(FvaSamplePath::Fssm, 0xAB, 130, &entries);
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains(" path=fssm shader_tag=000000ab count=130 first=1 1:r4@bb0 "));
        assert!(
            lines[2].ends_with(" first=129 129:r4@bb0 130:r4@bb0"),
            "{}",
            lines[2]
        );
        let cut = va_site_lines(FvaSamplePath::Dxil, 0xAB, MAX_LOGGED_VA_SITES + 1, &entries);
        assert!(cut[0].contains(" path=dxil "));
        assert!(cut[0].contains(" first=1 truncated=true 1:r4@bb0 "));
    }
}
