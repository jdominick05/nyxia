//! The separate report section of `--pipeline-shaders`: what translating the shaders of captured
//! pipelines gave. It enters neither the totals, the baseline comparison nor the written cache.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use nyxia_d3d12::shader_capture::{PipelineReplayReport, PipelineRequest, RebuildStatus};
use serde::{Deserialize, Serialize};

use super::{CountsJson, TOP_LIMIT, counts_line, hex, list, short};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct DeviceJson {
    pub(super) f32_denorm_mode: String,
    pub(super) bvh_float_mode: String,
    pub(super) bvh_telemetry: bool,
    pub(super) force_bvh_stub: bool,
    pub(super) max_words: u64,
    pub(super) observed_inputs: u64,
    pub(super) dissenting_inputs: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct RequestJson {
    pub(super) cache_key: String,
    pub(super) stage: String,
    pub(super) shader: String,
    pub(super) bucket: String,
    pub(super) requested: bool,
    pub(super) new_shader: bool,
    pub(super) approximate: bool,
    pub(super) status: String,
    pub(super) words: u64,
    pub(super) reason: Option<String>,
    pub(super) invalid: Option<String>,
    pub(super) micros: u64,
}

/// One refusal reason, with the code offsets taken out so that equal causes fall together.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct ReasonJson {
    pub(super) reason: String,
    pub(super) shaders: u64,
    pub(super) new_shaders: u64,
    pub(super) requests: u64,
    /// Shaders refused only with options that rest on a refused sibling.
    pub(super) approximate_shaders: u64,
    pub(super) example: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct RefusedPairJson {
    pub(super) producer: String,
    pub(super) pixel: String,
    pub(super) reason: String,
    pub(super) pipelines: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct PipelineShadersJson {
    pub(super) pipelines: u64,
    pub(super) range_start: u64,
    pub(super) range_end: u64,
    pub(super) replayed: u64,
    pub(super) unreadable: u64,
    pub(super) panicked: u64,
    pub(super) env_mismatch: u64,
    pub(super) shader_references: u64,
    pub(super) unique_shaders: u64,
    pub(super) new_shaders: u64,
    pub(super) launch_keys: u64,
    pub(super) launch_keys_reproduced: u64,
    pub(super) options: DeviceJson,
    /// Shaders no launch asked for, each at the worst outcome of its requests.
    pub(super) new_shader_totals: CountsJson,
    /// Of those, the ones all of whose requests are approximate.
    pub(super) approximate_new_shaders: u64,
    /// Distinct keys no launch asked for.
    pub(super) new_key_totals: CountsJson,
    /// Of those, keys of shaders a launch asked for with other options.
    pub(super) other_options_totals: CountsJson,
    pub(super) reasons: Vec<ReasonJson>,
    pub(super) largest: Vec<RequestJson>,
    pub(super) requests: Vec<RequestJson>,
    /// Stage pairs that translate but that pipeline creation refuses.
    #[serde(default)]
    pub(super) refused_pairs: Vec<RefusedPairJson>,
}

/// The reason without the numbers of its `0x..` offsets and words.
fn cause(reason: &str) -> String {
    let mut out = String::with_capacity(reason.len());
    let mut rest = reason;
    while let Some(at) = rest.find("0x") {
        out.push_str(&rest[..at + 2]);
        rest = rest[at + 2..].trim_start_matches(|c: char| c.is_ascii_hexdigit());
        out.push('_');
    }
    out.push_str(rest);
    out
}

/// Higher is worse.
const fn severity(status: RebuildStatus) -> u8 {
    match status {
        RebuildStatus::Compiled => 0,
        RebuildStatus::OverBudget => 1,
        RebuildStatus::Failed => 2,
        RebuildStatus::Panicked => 3,
    }
}

#[derive(Default)]
struct Group<'a> {
    shaders: BTreeSet<[u8; 32]>,
    new_shaders: BTreeSet<[u8; 32]>,
    exact_shaders: BTreeSet<[u8; 32]>,
    requests: u64,
    example: Option<&'a PipelineRequest>,
}

fn request_json(r: &PipelineRequest) -> RequestJson {
    RequestJson {
        cache_key: hex(&r.cache_digest),
        stage: format!("{:?}", r.stage).to_ascii_lowercase(),
        shader: hex(&r.shader_digest),
        bucket: r.bucket.as_str().to_owned(),
        requested: r.requested,
        new_shader: r.new_shader,
        approximate: r.approximate,
        status: r.status.as_str().to_owned(),
        words: r.words,
        reason: r.reason.clone(),
        invalid: r.invalid.map(str::to_owned),
        micros: r.micros,
    }
}

pub(super) fn to_json(report: &PipelineReplayReport) -> PipelineShadersJson {
    let mut new_keys = CountsJson::default();
    let mut other_options = CountsJson::default();
    // Per new shader: worst status, rejected by the validator, approximate throughout.
    let mut shaders: BTreeMap<[u8; 32], (RebuildStatus, bool, bool)> = BTreeMap::new();
    let mut groups: BTreeMap<String, Group<'_>> = BTreeMap::new();
    for r in &report.requests {
        if !r.requested {
            new_keys.add_outcome(r.status, r.invalid.is_some());
            if !r.new_shader {
                other_options.add_outcome(r.status, r.invalid.is_some());
            }
        }
        if r.new_shader {
            let shader =
                shaders
                    .entry(r.shader_digest)
                    .or_insert((RebuildStatus::Compiled, false, true));
            if severity(r.status) > severity(shader.0) {
                shader.0 = r.status;
            }
            shader.1 |= r.invalid.is_some();
            shader.2 &= r.approximate;
        }
        let what = match (&r.reason, r.invalid) {
            (Some(reason), _) if !r.requested => cause(reason),
            (None, Some(category)) if !r.requested => format!("spirv-val: {category}"),
            _ => continue,
        };
        let group = groups.entry(what).or_default();
        group.requests += 1;
        group.shaders.insert(r.shader_digest);
        if r.new_shader {
            group.new_shaders.insert(r.shader_digest);
        }
        if !r.approximate {
            group.exact_shaders.insert(r.shader_digest);
        }
        // An exact request is the better example.
        if group
            .example
            .is_none_or(|e| e.approximate && !r.approximate)
        {
            group.example = Some(r);
        }
    }
    let mut new_shader_totals = CountsJson::default();
    let mut approximate_new_shaders = 0;
    for &(status, invalid, approximate) in shaders.values() {
        new_shader_totals.add_outcome(status, invalid);
        approximate_new_shaders += u64::from(approximate);
    }
    let mut reasons: Vec<ReasonJson> = groups
        .into_iter()
        .map(|(reason, g)| ReasonJson {
            reason,
            shaders: g.shaders.len() as u64,
            new_shaders: g.new_shaders.len() as u64,
            requests: g.requests,
            approximate_shaders: g.shaders.difference(&g.exact_shaders).count() as u64,
            example: g
                .example
                .map_or_else(String::new, |r| hex(&r.shader_digest)),
        })
        .collect();
    reasons.sort_by(|a, b| {
        b.shaders
            .cmp(&a.shaders)
            .then_with(|| a.reason.cmp(&b.reason))
    });
    let requests: Vec<RequestJson> = report.requests.iter().map(request_json).collect();
    let mut largest: Vec<&RequestJson> = requests
        .iter()
        .filter(|r| !r.requested && r.words > 0)
        .collect();
    largest.sort_by(|a, b| {
        b.words
            .cmp(&a.words)
            .then_with(|| a.cache_key.cmp(&b.cache_key))
    });
    let device = report.device;
    PipelineShadersJson {
        pipelines: report.pipelines,
        range_start: report.range.0,
        range_end: report.range.1,
        replayed: report.replayed,
        unreadable: report.unreadable,
        panicked: report.panicked,
        env_mismatch: report.env_mismatch,
        shader_references: report.shader_references,
        unique_shaders: report.unique_shaders,
        new_shaders: report.new_shaders,
        launch_keys: report.launch_keys,
        launch_keys_reproduced: report.launch_keys_reproduced,
        options: DeviceJson {
            f32_denorm_mode: format!("{:?}", device.f32_denorm_mode),
            bvh_float_mode: format!("{:?}", device.bvh_float_mode),
            bvh_telemetry: device.bvh_telemetry,
            force_bvh_stub: device.force_bvh_stub,
            max_words: device.max_words,
            observed_inputs: device.observed_inputs,
            dissenting_inputs: device.dissenting_inputs,
        },
        new_shader_totals,
        approximate_new_shaders,
        new_key_totals: new_keys,
        other_options_totals: other_options,
        reasons,
        largest: largest.into_iter().take(TOP_LIMIT).cloned().collect(),
        requests,
        refused_pairs: report
            .refused_pairs
            .iter()
            .map(|p| RefusedPairJson {
                producer: hex(&p.producer_digest),
                pixel: hex(&p.pixel_digest),
                reason: p.reason.to_owned(),
                pipelines: p.pipelines,
            })
            .collect(),
    }
}

pub(super) fn render(out: &mut String, p: &PipelineShadersJson) {
    out.push_str("Pipeline shaders (apart from the totals, the baseline and the cache):\n");
    let _ = writeln!(
        out,
        "  pipelines: replayed={} of {} (range {}..{}) unreadable={} panicked={} \
         env_mismatch={}",
        p.replayed,
        p.pipelines,
        p.range_start,
        p.range_end,
        p.unreadable,
        p.panicked,
        p.env_mismatch
    );
    let _ = writeln!(
        out,
        "  shaders: references={} unique={} repeats={} never_requested={}",
        p.shader_references,
        p.unique_shaders,
        p.shader_references.saturating_sub(p.unique_shaders),
        p.new_shaders
    );
    let _ = writeln!(
        out,
        "  replay check: {} of the {} keys the launch asked for were asked for again",
        p.launch_keys_reproduced, p.launch_keys
    );
    let o = &p.options;
    let _ = writeln!(
        out,
        "  options from {} captured inputs{}: denorm={} bvh_float={} telemetry={} bvh_stub={} \
         budget={} dissenting_inputs={}",
        o.observed_inputs,
        if o.observed_inputs == 0 {
            " (defaults)"
        } else {
            ""
        },
        o.f32_denorm_mode,
        o.bvh_float_mode,
        o.bvh_telemetry,
        o.force_bvh_stub,
        o.max_words,
        o.dissenting_inputs
    );
    let _ = writeln!(
        out,
        "  never-requested shaders: {} approximate={}",
        counts_line(&p.new_shader_totals),
        p.approximate_new_shaders
    );
    let _ = writeln!(
        out,
        "  keys not in the capture: {}",
        counts_line(&p.new_key_totals)
    );
    let _ = writeln!(
        out,
        "  of them for requested shaders: {}",
        counts_line(&p.other_options_totals)
    );
    if !p.reasons.is_empty() {
        out.push_str("  Refusals (shaders new_shaders requests approximate example reason):\n");
        list(out, &p.reasons, |r| {
            format!(
                "{} {} {} {} {}: {}",
                r.shaders,
                r.new_shaders,
                r.requests,
                r.approximate_shaders,
                short(&r.example),
                r.reason
            )
        });
    }
    if !p.refused_pairs.is_empty() {
        out.push_str("  Refused stage pairs (producer pixel pipelines reason):\n");
        list(out, &p.refused_pairs, |r| {
            format!(
                "{} {} {}: {}",
                short(&r.producer),
                short(&r.pixel),
                r.pipelines,
                r.reason
            )
        });
    }
    let line = |r: &RequestJson| {
        format!(
            "{} {} {} {} words={}{}",
            short(&r.shader),
            r.bucket,
            r.stage,
            r.status,
            r.words,
            if r.approximate { " approximate" } else { "" }
        )
    };
    let over: Vec<&RequestJson> = p
        .requests
        .iter()
        .filter(|r| !r.requested && r.status == RebuildStatus::OverBudget.as_str())
        .collect();
    if !over.is_empty() {
        out.push_str("  Over budget:\n");
        list(out, &over, |r| line(r));
    }
    out.push_str("  Largest:\n");
    list(out, &p.largest, line);
}

/// The requests of the shaders selected with `--only`.
pub(super) fn render_selected(out: &mut String, report: &PipelineReplayReport) {
    out.push_str("Selected pipeline requests:\n");
    for r in &report.requests {
        let _ = writeln!(
            out,
            "shader={} key={} bucket={} stage={:?} requested={} approximate={}",
            hex(&r.shader_digest),
            hex(&r.cache_digest),
            r.bucket.as_str(),
            r.stage,
            r.requested,
            r.approximate,
        );
        let _ = writeln!(out, "  status={} words={}", r.status.as_str(), r.words);
        if let Some(reason) = &r.reason {
            let _ = writeln!(out, "  reason: {reason}");
        }
        if let Some(category) = r.invalid {
            let _ = writeln!(out, "  spirv-val: {category}");
        }
        for line in &r.window {
            let _ = writeln!(out, "    {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use nyxia_d3d12::shader::TranslatorBucket;
    use nyxia_d3d12::shader_capture::{
        PipelineRefusedPair, PipelineReplayDevice, PipelineReplayReport, PipelineRequest,
        RebuildStatus,
    };

    use super::{cause, render, to_json};

    fn request(shader: u8, stage_new: bool, approximate: bool, reason: &str) -> PipelineRequest {
        PipelineRequest {
            cache_digest: [shader; 32],
            stage: gantry_host_api::pipeline::ShaderStage::Compute,
            shader_digest: [shader; 32],
            bucket: TranslatorBucket::Raw,
            requested: !stage_new,
            new_shader: stage_new,
            approximate,
            status: if reason.is_empty() {
                RebuildStatus::Compiled
            } else {
                RebuildStatus::Failed
            },
            words: u64::from(shader),
            reason: (!reason.is_empty()).then(|| reason.to_owned()),
            invalid: None,
            micros: 1,
            window: Vec::new(),
        }
    }

    #[test]
    fn refusals_are_grouped_by_cause_and_count_shaders() {
        let report = PipelineReplayReport {
            device: PipelineReplayDevice::default(),
            requests: vec![
                request(1, true, false, "refused at 0x10"),
                request(2, true, true, "refused at 0x2c"),
                request(3, true, false, ""),
                // Asked for by the launch, so the main report has it.
                request(4, false, false, "refused at 0x10"),
            ],
            ..PipelineReplayReport::default()
        };
        let section = to_json(&report);
        assert_eq!(section.reasons.len(), 1);
        let reason = &section.reasons[0];
        assert_eq!(reason.reason, "refused at 0x_");
        assert_eq!(
            (reason.shaders, reason.requests, reason.approximate_shaders),
            (2, 2, 1)
        );
        assert_eq!(
            (
                section.new_shader_totals.total,
                section.new_shader_totals.failed,
                section.approximate_new_shaders
            ),
            (3, 2, 1)
        );
        assert_eq!(section.new_key_totals.total, 3);
        assert_eq!(section.requests.len(), 4);
        let mut text = String::new();
        render(&mut text, &section);
        assert!(text.contains("refused at 0x_"), "{text}");
        assert!(text.contains("Largest:"), "{text}");
        assert!(!text.contains("Refused stage pairs"), "{text}");

        let report = PipelineReplayReport {
            refused_pairs: vec![PipelineRefusedPair {
                producer_digest: [1; 32],
                pixel_digest: [2; 32],
                reason: "pair refused",
                pipelines: 3,
            }],
            ..PipelineReplayReport::default()
        };
        let section = to_json(&report);
        assert_eq!(section.refused_pairs[0].pipelines, 3);
        let mut text = String::new();
        render(&mut text, &section);
        assert!(text.contains("3: pair refused"), "{text}");
    }

    #[test]
    fn a_cause_drops_the_hex_numbers() {
        assert_eq!(
            cause("bad operand at 0x1a4f in block 0x0: 7 left"),
            "bad operand at 0x_ in block 0x_: 7 left"
        );
        assert_eq!(cause("no numbers"), "no numbers");
    }
}
