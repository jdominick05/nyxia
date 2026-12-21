//! 3-tier `F3` performance HUD (`Minimal`, `Detailed`, `Developer`) for the pop-out game window.

use std::collections::VecDeque;

use egui::{
    Align2, Area, Color32, CornerRadius, Margin, Order, Pos2, Rect, RichText, Stroke, Vec2,
};
use nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot;
use nyxia_d3d12::{FssmEmitCounters, SessionHostResourceStats, ShaderCacheStats};
use serde::{Deserialize, Serialize};

use crate::theme::ThemePalette;

/// Capacity of the rolling frametime ring buffer used for sparklines and 1% lows.
pub const FRAME_HISTORY_CAPACITY: usize = 180;

/// Selectable verbosity tier for the in-game `F3` performance overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PerfOverlayLevel {
    #[default]
    Off,
    Minimal,
    Detailed,
    Developer,
}

impl PerfOverlayLevel {
    /// All overlay tiers in `F3` cycle order.
    pub const ALL: [Self; 4] = [Self::Off, Self::Minimal, Self::Detailed, Self::Developer];

    /// Advance to the next overlay tier (`Off -> Minimal -> Detailed -> Developer -> Off`).
    #[must_use]
    pub const fn cycle(self) -> Self {
        match self {
            Self::Off => Self::Minimal,
            Self::Minimal => Self::Detailed,
            Self::Detailed => Self::Developer,
            Self::Developer => Self::Off,
        }
    }

    /// Short human-readable label for UI selectors.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Minimal => "Minimal",
            Self::Detailed => "Detailed",
            Self::Developer => "Developer",
        }
    }
}

/// Rolling ring buffer of frame times in milliseconds for FPS, 1% lows, and sparklines.
#[derive(Debug, Clone)]
pub struct FrameTimeHistory {
    samples_ms: VecDeque<f32>,
    capacity: usize,
}

impl Default for FrameTimeHistory {
    fn default() -> Self {
        Self::new(FRAME_HISTORY_CAPACITY)
    }
}

impl FrameTimeHistory {
    /// Create a new bounded frametime ring buffer.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            samples_ms: VecDeque::with_capacity(cap),
            capacity: cap,
        }
    }

    /// Record one frame delta in milliseconds, ignoring non-finite or non-positive values.
    pub fn push_frame_ms(&mut self, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let clamped = ms.clamp(0.01, 5000.0);
        if self.samples_ms.len() >= self.capacity {
            let _ = self.samples_ms.pop_front();
        }
        self.samples_ms.push_back(clamped);
    }

    /// Number of recorded samples currently in the ring buffer.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples_ms.len()
    }

    /// Return whether no samples have been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples_ms.is_empty()
    }

    /// Most recent frame time in milliseconds, or `0.0` when empty.
    #[must_use]
    pub fn latest_ms(&self) -> f32 {
        self.samples_ms.back().copied().unwrap_or(0.0)
    }

    /// Mean frame time in milliseconds over the rolling window, or `0.0` when empty.
    #[must_use]
    pub fn mean_ms(&self) -> f32 {
        if self.samples_ms.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples_ms.iter().copied().sum();
        sum / (self.samples_ms.len() as f32)
    }

    /// Average FPS derived from the rolling mean frame time.
    #[must_use]
    pub fn fps(&self) -> f32 {
        let mean = self.mean_ms();
        if mean > 0.0 { 1000.0 / mean } else { 0.0 }
    }

    /// 1% low FPS computed from the slowest 1% (at least 1 sample) of recorded frame times.
    #[must_use]
    pub fn one_percent_low_fps(&self) -> f32 {
        if self.samples_ms.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f32> = self.samples_ms.iter().copied().collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let slow_count = (sorted.len() / 100).max(1);
        let slow_mean = sorted[..slow_count].iter().copied().sum::<f32>() / (slow_count as f32);
        if slow_mean > 0.0 {
            1000.0 / slow_mean
        } else {
            0.0
        }
    }

    /// Borrow samples in chronological order (oldest to newest) as a contiguous slice or copy.
    #[must_use]
    pub fn samples_vec(&self) -> Vec<f32> {
        self.samples_ms.iter().copied().collect()
    }
}

/// Best-effort cross-platform system and process RAM snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemMemorySnapshot {
    /// Process resident set size in bytes when queryable without extra dependencies.
    pub process_ram_bytes: Option<u64>,
    /// System physical RAM currently in use in bytes.
    pub system_ram_used_bytes: Option<u64>,
    /// Total system physical RAM in bytes.
    pub system_ram_total_bytes: Option<u64>,
}

/// Query host system and process RAM usage without adding new crates.
#[must_use]
pub fn query_memory_snapshot() -> SystemMemorySnapshot {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }

        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        // SAFETY: `status.dwLength` is initialized to the exact struct size as required by Win32.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
        let (used, total) = if ok && status.ullTotalPhys > 0 {
            (
                Some(status.ullTotalPhys.saturating_sub(status.ullAvailPhys)),
                Some(status.ullTotalPhys),
            )
        } else {
            (None, None)
        };

        let mut pmc = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        // SAFETY: `pmc.cb` is initialized to the exact size of `PROCESS_MEMORY_COUNTERS`.
        let proc_ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) } != 0;
        let process_ram_bytes = proc_ok.then_some(pmc.working_set_size as u64);

        SystemMemorySnapshot {
            process_ram_bytes,
            system_ram_used_bytes: used,
            system_ram_total_bytes: total,
        }
    }
    #[cfg(target_os = "linux")]
    {
        let mut total = None;
        let mut avail = None;
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total = parse_proc_kib_to_bytes(rest);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail = parse_proc_kib_to_bytes(rest);
                }
            }
        }
        let used = match (total, avail) {
            (Some(t), Some(a)) => Some(t.saturating_sub(a)),
            _ => None,
        };
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the kernel page size.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_bytes = if page_size > 0 {
            page_size as u64
        } else {
            4096
        };
        let rss = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| parse_proc_statm_rss_bytes(&s, page_bytes));
        SystemMemorySnapshot {
            process_ram_bytes: rss,
            system_ram_used_bytes: used,
            system_ram_total_bytes: total,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        SystemMemorySnapshot::default()
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_kib_to_bytes(rest: &str) -> Option<u64> {
    rest.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()
        .and_then(|kib| kib.checked_mul(1024))
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_statm_rss_bytes(statm: &str, page_size: u64) -> Option<u64> {
    statm
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .and_then(|pages| pages.checked_mul(page_size))
}

/// Complete telemetry snapshot consumed by [`render_perf_hud`].
#[derive(Debug, Clone)]
pub struct PerfHudSnapshot {
    pub fps: f32,
    pub frame_time_ms: f32,
    pub one_percent_low_fps: f32,
    pub cpu_frame_ms: Option<f32>,
    pub gpu_frame_ms: Option<f32>,
    pub gpu_util_pct: Option<f32>,
    pub system_mem: SystemMemorySnapshot,
    pub milestones: GpuExecutionMilestonesSnapshot,
    pub resources: Option<SessionHostResourceStats>,
    pub shader_cache: Option<ShaderCacheStats>,
    pub fssm_fallbacks: FssmEmitCounters,
    pub validation_errors: usize,
    pub present_mode_label: &'static str,
    pub nyxia_sha: &'static str,
    pub gantry_sha: &'static str,
}

/// Format bytes cleanly as GiB/MiB/KiB with one decimal place.
#[must_use]
pub fn format_bytes_short(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Compute delta between two [`FssmEmitCounters`] snapshots.
#[must_use]
pub fn fssm_counters_delta(
    current: FssmEmitCounters,
    baseline: FssmEmitCounters,
) -> FssmEmitCounters {
    FssmEmitCounters {
        strict_ok: current.strict_ok.saturating_sub(baseline.strict_ok),
        approx_fallback_ok: current
            .approx_fallback_ok
            .saturating_sub(baseline.approx_fallback_ok),
        bvh_stub_fallback_ok: current
            .bvh_stub_fallback_ok
            .saturating_sub(baseline.bvh_stub_fallback_ok),
        approx_and_bvh_stub_ok: current
            .approx_and_bvh_stub_ok
            .saturating_sub(baseline.approx_and_bvh_stub_ok),
    }
}

/// Render the non-interactive corner performance overlay for the active viewport.
pub fn render_perf_hud(
    ctx: &egui::Context,
    session_id: u64,
    level: PerfOverlayLevel,
    palette: &ThemePalette,
    history: &FrameTimeHistory,
    snap: &PerfHudSnapshot,
) {
    if level == PerfOverlayLevel::Off {
        return;
    }

    let bg = Color32::from_rgba_unmultiplied(8, 11, 16, 205);
    let border = Color32::from_rgba_unmultiplied(
        palette.border_subtle.r(),
        palette.border_subtle.g(),
        palette.border_subtle.b(),
        180,
    );
    let label_color = Color32::from_rgb(165, 178, 196);
    let value_color = Color32::from_rgb(238, 243, 248);
    let accent = palette.accent_bright;
    let warn = Color32::from_rgb(245, 184, 65);

    Area::new(egui::Id::unique(("nyxia_perf_hud", session_id)))
        .order(Order::Foreground)
        .interactable(false)
        .anchor(Align2::LEFT_TOP, Vec2::new(12.0, 12.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(bg)
                .stroke(Stroke::new(1.0, border))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_min_width(match level {
                        PerfOverlayLevel::Minimal => 136.0,
                        PerfOverlayLevel::Detailed => 260.0,
                        PerfOverlayLevel::Developer => 320.0,
                        PerfOverlayLevel::Off => 0.0,
                    });

                    // Minimal header (shared across all active tiers)
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("{:5.1} FPS", snap.fps))
                                .size(13.0)
                                .strong()
                                .monospace()
                                .color(accent),
                        );
                        ui.label(
                            RichText::new(format!("{:5.2} ms", snap.frame_time_ms))
                                .size(12.0)
                                .monospace()
                                .color(value_color),
                        );
                    });

                    if level == PerfOverlayLevel::Minimal {
                        return;
                    }

                    // Detailed tier
                    ui.add_space(2.0);
                    hud_kv(
                        ui,
                        "1% low",
                        &format!("{:.1} FPS", snap.one_percent_low_fps),
                        label_color,
                        value_color,
                    );
                    draw_frametime_sparkline(ui, history, accent, warn);

                    let cpu_txt = snap
                        .cpu_frame_ms
                        .map_or_else(|| "N/A".to_string(), |ms| format!("{ms:.2} ms"));
                    let gpu_txt = snap
                        .gpu_frame_ms
                        .map_or_else(|| "N/A".to_string(), |ms| format!("{ms:.2} ms"));
                    hud_kv(
                        ui,
                        "CPU / GPU",
                        &format!("{cpu_txt} / {gpu_txt}"),
                        label_color,
                        value_color,
                    );

                    let gpu_util_txt = snap
                        .gpu_util_pct
                        .map_or_else(|| "N/A".to_string(), |p| format!("{p:.0}%"));
                    let host_mem_txt = snap.resources.map_or_else(
                        || "N/A".to_string(),
                        |r| {
                            let total = r
                                .live_buffer_bytes
                                .saturating_add(r.live_texture_estimated_bytes)
                                .saturating_add(r.live_heap_bytes);
                            format_bytes_short(total)
                        },
                    );
                    hud_kv(
                        ui,
                        "GPU Util / Host Mem",
                        &format!("{gpu_util_txt} / {host_mem_txt}"),
                        label_color,
                        value_color,
                    );
                    hud_kv(ui, "Dedicated VRAM", "N/A", label_color, label_color);

                    let proc_ram_txt = snap
                        .system_mem
                        .process_ram_bytes
                        .map_or_else(|| "N/A".to_string(), format_bytes_short);
                    let sys_ram_txt = match (
                        snap.system_mem.system_ram_used_bytes,
                        snap.system_mem.system_ram_total_bytes,
                    ) {
                        (Some(used), Some(total)) => {
                            format!(
                                "{} / {}",
                                format_bytes_short(used),
                                format_bytes_short(total)
                            )
                        }
                        _ => "N/A".to_string(),
                    };
                    hud_kv(ui, "RAM (proc)", &proc_ram_txt, label_color, value_color);
                    hud_kv(ui, "RAM (sys)", &sys_ram_txt, label_color, value_color);

                    if level == PerfOverlayLevel::Detailed {
                        return;
                    }

                    // Developer tier
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("DEVELOPER")
                            .size(10.0)
                            .strong()
                            .color(label_color),
                    );

                    let m = &snap.milestones;
                    hud_kv(
                        ui,
                        "Draws / Dispatches",
                        &format!("{} / {}", m.draw_calls, m.compute_dispatches),
                        label_color,
                        value_color,
                    );

                    let (live_gfx, live_comp) = snap.resources.map_or((0, 0), |r| {
                        (r.graphics_pipelines.live, r.compute_pipelines.live)
                    });
                    hud_kv(
                        ui,
                        "Pipelines (live)",
                        &format!("{live_gfx} gfx · {live_comp} comp"),
                        label_color,
                        value_color,
                    );

                    let cache_txt = match snap.shader_cache {
                        Some(c) => {
                            let mut s = format!("{} hit / {} miss", c.hits, c.misses);
                            if c.negative_hits > 0 || c.budget_hits > 0 {
                                s.push_str(&format!(
                                    " ({} neg, {} bgt)",
                                    c.negative_hits, c.budget_hits
                                ));
                            }
                            s
                        }
                        None => "N/A".to_string(),
                    };
                    hud_kv(ui, "Shader cache", &cache_txt, label_color, value_color);

                    if let Some(r) = snap.resources {
                        hud_kv(
                            ui,
                            "Buf / Tex / Views",
                            &format!(
                                "{} / {} / {}",
                                r.buffers.live, r.textures.live, r.texture_views.live
                            ),
                            label_color,
                            value_color,
                        );
                        hud_kv(
                            ui,
                            "DescHeaps / Heaps",
                            &format!("{} / {}", r.descriptor_heaps.live, r.heaps.live),
                            label_color,
                            value_color,
                        );
                    }

                    let rejected = m
                        .draw_calls_rejected
                        .saturating_add(m.compute_dispatches_rejected);
                    let cmd_errs = m
                        .cmdlist_close_errors
                        .saturating_add(m.cmdlist_reset_errors);
                    hud_kv(
                        ui,
                        "Rejected / CmdErr",
                        &format!("{rejected} / {cmd_errs}"),
                        label_color,
                        if rejected > 0 || cmd_errs > 0 {
                            warn
                        } else {
                            value_color
                        },
                    );
                    hud_kv(
                        ui,
                        "ValErr / Faults",
                        &format!("{} / N/A", snap.validation_errors),
                        label_color,
                        if snap.validation_errors > 0 {
                            warn
                        } else {
                            value_color
                        },
                    );

                    let f = snap.fssm_fallbacks;
                    let approx_total = f
                        .approx_fallback_ok
                        .saturating_add(f.approx_and_bvh_stub_ok);
                    let bvh_total = f
                        .bvh_stub_fallback_ok
                        .saturating_add(f.approx_and_bvh_stub_ok);
                    hud_kv(
                        ui,
                        "Fallbacks",
                        &format!("approx: {approx_total} · bvh_stub: {bvh_total}"),
                        label_color,
                        if approx_total > 0 || bvh_total > 0 {
                            warn
                        } else {
                            value_color
                        },
                    );

                    hud_kv(
                        ui,
                        "Presentation",
                        snap.present_mode_label,
                        label_color,
                        value_color,
                    );

                    hud_kv(
                        ui,
                        "Build",
                        &format!("nyxia {} · gantry {}", snap.nyxia_sha, snap.gantry_sha),
                        label_color,
                        label_color,
                    );
                });
        });
}

fn hud_kv(ui: &mut egui::Ui, key: &str, value: &str, key_color: Color32, val_color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(key).size(10.5).color(key_color));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value).size(10.5).monospace().color(val_color));
        });
    });
}

fn draw_frametime_sparkline(
    ui: &mut egui::Ui,
    history: &FrameTimeHistory,
    accent: Color32,
    warn: Color32,
) {
    let size = Vec2::new(ui.available_width().max(180.0), 42.0);
    let (rect, _resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(
        rect,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(16, 20, 28, 220),
    );

    let max_ms = history
        .samples_vec()
        .into_iter()
        .fold(33.33_f32, f32::max)
        .clamp(20.0, 120.0);

    // 16.67 ms (60 FPS) and 33.33 ms (30 FPS) guide lines
    for target_ms in [16.67_f32, 33.33_f32] {
        let t = (target_ms / max_ms).clamp(0.0, 1.0);
        let y = rect.bottom() - t * (rect.height() - 4.0) - 2.0;
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(0.75, Color32::from_rgba_unmultiplied(120, 132, 150, 70)),
        );
    }

    let samples = history.samples_vec();
    if samples.len() >= 2 {
        let step_x = rect.width() / ((samples.len() - 1) as f32);
        let points: Vec<Pos2> = samples
            .iter()
            .enumerate()
            .map(|(i, &ms)| {
                let norm = (ms / max_ms).clamp(0.0, 1.0);
                Pos2::new(
                    rect.left() + (i as f32) * step_x,
                    rect.bottom() - norm * (rect.height() - 4.0) - 2.0,
                )
            })
            .collect();
        let stroke_color = if history.latest_ms() > 33.33 {
            warn
        } else {
            accent
        };
        painter.add(egui::Shape::line(points, Stroke::new(1.5, stroke_color)));
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(0.75, Color32::from_rgba_unmultiplied(90, 100, 120, 90)),
        egui::StrokeKind::Inside,
    );
    let _ = Rect::NOTHING;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_overlay_level_cycles_through_all_tiers() {
        assert_eq!(PerfOverlayLevel::Off.cycle(), PerfOverlayLevel::Minimal);
        assert_eq!(
            PerfOverlayLevel::Minimal.cycle(),
            PerfOverlayLevel::Detailed
        );
        assert_eq!(
            PerfOverlayLevel::Detailed.cycle(),
            PerfOverlayLevel::Developer
        );
        assert_eq!(PerfOverlayLevel::Developer.cycle(), PerfOverlayLevel::Off);
    }

    #[test]
    fn frame_time_history_tracks_fps_and_one_percent_lows() {
        let mut hist = FrameTimeHistory::new(120);
        assert!(hist.is_empty());
        assert_eq!(hist.fps(), 0.0);
        assert_eq!(hist.one_percent_low_fps(), 0.0);

        // Ignore invalid samples
        hist.push_frame_ms(f32::NAN);
        hist.push_frame_ms(-5.0);
        hist.push_frame_ms(0.0);
        assert!(hist.is_empty());

        // 99 frames at 10ms (100 FPS), 1 frame spike at 50ms (20 FPS)
        for _ in 0..99 {
            hist.push_frame_ms(10.0);
        }
        hist.push_frame_ms(50.0);
        assert_eq!(hist.len(), 100);
        assert!((hist.one_percent_low_fps() - 20.0).abs() < 0.01);
        assert!((hist.mean_ms() - 10.4).abs() < 0.01);
        assert!((hist.fps() - (1000.0 / 10.4)).abs() < 0.1);
    }

    #[test]
    fn frame_time_history_evicts_oldest_samples_when_full() {
        let mut hist = FrameTimeHistory::new(3);
        hist.push_frame_ms(10.0);
        hist.push_frame_ms(20.0);
        hist.push_frame_ms(30.0);
        hist.push_frame_ms(40.0);
        assert_eq!(hist.len(), 3);
        assert_eq!(hist.samples_vec(), vec![20.0, 30.0, 40.0]);
        assert_eq!(hist.latest_ms(), 40.0);
    }

    #[test]
    fn format_bytes_short_and_proc_parsers_work() {
        assert_eq!(format_bytes_short(512), "512 B");
        assert_eq!(format_bytes_short(2048), "2 KiB");
        assert_eq!(format_bytes_short(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes_short(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(parse_proc_kib_to_bytes("16384 kB"), Some(16_777_216));
        assert_eq!(parse_proc_statm_rss_bytes("100 25 10", 4096), Some(102_400));
        assert_eq!(
            parse_proc_statm_rss_bytes("100 25 10", 16_384),
            Some(409_600)
        );
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn query_memory_snapshot_reports_live_process_and_system_ram() {
        let snap = query_memory_snapshot();
        assert!(snap.process_ram_bytes.unwrap_or(0) > 0);
        assert!(snap.system_ram_total_bytes.unwrap_or(0) > 0);
    }

    #[test]
    fn fssm_counters_delta_saturates() {
        let base = FssmEmitCounters {
            strict_ok: 10,
            approx_fallback_ok: 5,
            bvh_stub_fallback_ok: 3,
            approx_and_bvh_stub_ok: 1,
        };
        let cur = FssmEmitCounters {
            strict_ok: 14,
            approx_fallback_ok: 4, // lower than base -> saturate to 0
            bvh_stub_fallback_ok: 5,
            approx_and_bvh_stub_ok: 3,
        };
        let d = fssm_counters_delta(cur, base);
        assert_eq!(d.strict_ok, 4);
        assert_eq!(d.approx_fallback_ok, 0);
        assert_eq!(d.bvh_stub_fallback_ok, 2);
        assert_eq!(d.approx_and_bvh_stub_ok, 2);
    }
}
