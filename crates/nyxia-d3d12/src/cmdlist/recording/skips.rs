//! Recording-state side of [`crate::skip_ledger`].

use gantry_host_api::descriptor::{Descriptor, DescriptorKind};

use super::Recording;
use crate::cmdlist::CommandListState;
use crate::heap::CpuDescriptorSlot;
use crate::pipeline::{PipelineKind, PipelineState, UnavailablePsoInfo};
use crate::root_sig::{RootParamMeta, coalesce_host_table_ranges};
use crate::skip_ledger::{self, ListPosition, MAX_WRITES_PER_ROW};
use crate::trace::{PsoTraceStage, opaque_buffer_id};

/// Descriptor slots inspected per skipped dispatch.
const MAX_SCANNED_SLOTS: usize = 256;

impl Recording {
    /// Remember which pipeline the guest is binding, whether or not the bind succeeds.
    pub(in crate::cmdlist) fn note_bound_identity(&mut self, pso: &PipelineState) {
        let compute = match &pso.kind {
            PipelineKind::Compute(_) => true,
            PipelineKind::Unavailable(info) => info.stage == PsoTraceStage::Compute,
            PipelineKind::Graphics(_) | PipelineKind::Mesh(_) => false,
        };
        let slot = if compute {
            &mut self.skips.compute
        } else {
            &mut self.skips.graphics
        };
        *slot = pso.identity().cloned();
    }

    /// Attribute one draw or dispatch skipped because its pipeline is unavailable.
    pub(in crate::cmdlist) fn note_skip(&mut self, dispatch: bool, info: UnavailablePsoInfo) {
        let at = ListPosition {
            pass: self.current_local_pass_index(),
            op: self.segments.iter().map(|s| s.replay_ops.len()).sum(),
        };
        let identity = if dispatch {
            self.skips.compute.as_ref()
        } else {
            self.skips.graphics.as_ref()
        };
        let Some((row, wants_writes)) =
            skip_ledger::record(identity, info.stage.as_str(), info.reason)
        else {
            return;
        };
        self.skips.add(row, at);
        if dispatch && wants_writes {
            skip_ledger::add_writes(row, self.bound_compute_writes());
        }
    }

    /// Resources bound for writing by the compute root signature.
    fn bound_compute_writes(&self) -> Vec<String> {
        let root = &self.compute_root;
        let mut out = Vec::new();
        let mut budget = MAX_SCANNED_SLOTS;
        for (index, param) in root.params.iter().enumerate() {
            if out.len() >= MAX_WRITES_PER_ROW {
                break;
            }
            let Ok(index) = u32::try_from(index) else {
                break;
            };
            match param {
                RootParamMeta::Uav {
                    shader_register,
                    register_space,
                } => {
                    if let Some(&(_, size, buffer, _)) = root.descriptors.get(&index) {
                        let buffer = buffer.map_or_else(
                            || "unknown".to_owned(),
                            |id| opaque_buffer_id(id).to_string(),
                        );
                        out.push(format!(
                            "root u{shader_register},space{register_space}: \
                             buffer#{buffer} bytes={size}"
                        ));
                    }
                }
                RootParamMeta::Table { ranges, .. } => {
                    let Some(table) = root.tables.get(&index) else {
                        continue;
                    };
                    let slots = table.heap.slots.read().unwrap_or_else(|p| p.into_inner());
                    let kinds = coalesce_host_table_ranges(ranges);
                    for (host, bound) in kinds.iter().zip(&table.ranges) {
                        if host.kind != DescriptorKind::UnorderedAccessView {
                            continue;
                        }
                        let first = bound.first as usize;
                        let want = (bound.count as usize).min(budget);
                        let end = first.saturating_add(want).min(slots.len());
                        budget -= end.saturating_sub(first).min(budget);
                        for (offset, slot) in slots.iter().take(end).skip(first).enumerate() {
                            let CpuDescriptorSlot::Shader(descriptor) = slot else {
                                continue;
                            };
                            let what = match descriptor {
                                Descriptor::StorageTexture(view) => {
                                    format!("texture-view#{}.{}", view.index(), view.generation())
                                }
                                Descriptor::Buffer(view) => {
                                    format!("buffer bytes={} stride={}", view.size, view.stride)
                                }
                                _ => "other view".to_owned(),
                            };
                            if out.len() < MAX_WRITES_PER_ROW {
                                out.push(format!("table param{index}+{offset}: {what}"));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }
}

impl CommandListState {
    /// Stamp this list's skips with the submission that runs them.
    pub(crate) fn stamp_skips(&self, frame: u64, submission: u64) {
        let rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !rec.skips.pending.is_empty() {
            skip_ledger::submitted(&rec.skips.pending, frame, submission);
        }
    }
}
