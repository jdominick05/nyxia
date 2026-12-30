//! Recording-state side of [`crate::skip_ledger`].
//!
//! Lines go to the local log only. They carry GPU addresses and root values, which are needed to
//! work out what a skipped dispatch would have written, so they do not belong in public reports.

use std::sync::{Arc, Weak};

use gantry_host_api::descriptor::{Descriptor, DescriptorKind};
use gantry_host_api::pipeline::TableRange;
use gantry_host_api::{BufferId, HostGpu, TextureViewId};

use super::{PhaseRootState, Recording};
use crate::cmdlist::CommandListState;
use crate::device::TextureAddressRegistry;
use crate::heap::{CpuDescriptorSlot, HeapEntry};
use crate::pipeline::{PipelineKind, PipelineState, UnavailablePsoInfo};
use crate::resource::DeferredTextureReaper;
use crate::root_sig::RootParamMeta;
use crate::skip_ledger::{self, ListPosition, MAX_ROOTS_PER_ROW, MAX_WRITES_PER_ROW};
use crate::trace::{PsoTraceStage, opaque_buffer_id, opaque_texture_id};

/// Descriptor slots inspected per bound table, over all its UAV ranges.
const MAX_SCANNED_SLOTS: usize = 1024;
/// Written slots listed per declared UAV range, so that one bindless range cannot hide the rest.
const MAX_SLOTS_PER_RANGE: usize = 16;
/// Dwords shown of one root-constant block or indirect command.
const MAX_SHOWN_DWORDS: usize = 32;

/// The call that was skipped.
#[derive(Clone, Copy)]
pub(in crate::cmdlist) enum SkippedCall {
    Draw {
        vertices: u32,
        instances: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
    },
    /// `thread_flags` is set for `DispatchX`, whose counts may be in threads.
    Dispatch {
        groups: [u32; 3],
        flags: Option<u32>,
    },
    DispatchMesh {
        groups: [u32; 3],
    },
    Indirect {
        max_commands: u32,
        byte_stride: u32,
        buffer: BufferId,
        offset: u64,
        cpu_visible: bool,
        count_buffer: bool,
    },
}

impl SkippedCall {
    pub(in crate::cmdlist) fn indirect(&self) -> bool {
        matches!(self, Self::Indirect { .. })
    }

    /// The call with every count the CPU knows.
    fn describe(&self, host: &dyn HostGpu) -> String {
        match *self {
            Self::Draw {
                vertices,
                instances,
            } => format!("direct draw vertices={vertices} instances={instances}"),
            Self::DrawIndexed { indices, instances } => {
                format!("direct indexed-draw indices={indices} instances={instances}")
            }
            Self::Dispatch {
                groups: [x, y, z],
                flags,
            } => {
                let flags = flags.map_or_else(String::new, |f| format!(" dispatch-x-flags={f:#x}"));
                format!("direct dispatch groups={x}x{y}x{z}{flags}")
            }
            Self::DispatchMesh { groups: [x, y, z] } => {
                format!("direct mesh dispatch groups={x}x{y}x{z}")
            }
            Self::Indirect {
                max_commands,
                byte_stride,
                buffer,
                offset,
                cpu_visible,
                count_buffer,
            } => {
                let mut out = format!(
                    "indirect max_commands={max_commands}{} args=buffer#{}+{offset:#x}",
                    if count_buffer {
                        " (count in a buffer)"
                    } else {
                        ""
                    },
                    opaque_buffer_id(buffer),
                );
                let words = (byte_stride as usize / 4).clamp(1, MAX_SHOWN_DWORDS);
                match cpu_visible
                    .then(|| read_dwords(host, buffer, offset, words))
                    .flatten()
                {
                    Some(values) => {
                        out.push_str(&format!(
                            " first-command-when-recorded={}",
                            hex_words(&values)
                        ));
                    }
                    None => out.push_str(" first-command=unknown (GPU memory)"),
                }
                out
            }
        }
    }
}

fn read_dwords(
    host: &dyn HostGpu,
    buffer: BufferId,
    offset: u64,
    words: usize,
) -> Option<Vec<u32>> {
    let len = words.checked_mul(4)?;
    let mut mapped = host.map_buffer(buffer, offset, len as u64).ok()?;
    let mut bytes = vec![0u8; len];
    let read = mapped.read(0, &mut bytes);
    host.unmap_buffer(mapped);
    read.ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn hex_words(words: &[u32]) -> String {
    let shown: Vec<String> = words
        .iter()
        .take(MAX_SHOWN_DWORDS)
        .map(|w| format!("{w:#x}"))
        .collect();
    let cut = if words.len() > MAX_SHOWN_DWORDS {
        ",..."
    } else {
        ""
    };
    format!("[{}{cut}]", shown.join(","))
}

/// The device's record of which texture each view was created over, and where textures are.
pub(crate) struct SkipTextures {
    /// Weak, so that a command list does not keep the device's retired textures alive.
    pub(crate) views: Weak<DeferredTextureReaper>,
    pub(crate) addresses: Arc<TextureAddressRegistry>,
}

impl SkipTextures {
    fn describe(&self, view: TextureViewId) -> Option<String> {
        let texture = self.views.upgrade()?.texture_of_view(view)?;
        let id = opaque_texture_id(texture);
        Some(match self.addresses.find(texture) {
            Some((guest_va, entry)) => format!(
                "texture#{id} guest-address={guest_va:#x} size={}x{}x{} mips={} format={:?}",
                entry.width, entry.height, entry.depth_or_array, entry.mip_levels, entry.format
            ),
            None => format!("texture#{id} address=unknown"),
        })
    }
}

/// A descriptor table a skipped dispatch had bound, kept until the list is submitted.
#[derive(Clone)]
pub(crate) struct PendingTable {
    param: u32,
    heap: Arc<HeapEntry>,
    /// The slot the table starts at.
    first: u32,
    /// The ranges the guest declared: the host ranges have lost their view kinds.
    ranges: Vec<TableRange>,
    /// False for a table the host could not bind. Nothing synchronises its slots, and a log line
    /// must not write host descriptors, so they are shown as they are.
    bound: bool,
}

impl std::fmt::Debug for PendingTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingTable")
            .field("param", &self.param)
            .field("first", &self.first)
            .field("bound", &self.bound)
            .finish_non_exhaustive()
    }
}

impl PendingTable {
    /// Whether two entries would read the same slots the same way.
    pub(crate) fn same_binding(&self, other: &Self) -> bool {
        self.param == other.param
            && self.first == other.first
            && self.bound == other.bound
            && self.ranges == other.ranges
            && Arc::ptr_eq(&self.heap, &other.heap)
    }

    /// One header per declared UAV range and one line per written slot.
    fn uav_lines(&self, list: &CommandListState) -> Vec<String> {
        let mut lines = Vec::new();
        let mut budget = MAX_SCANNED_SLOTS;
        let slots = self.heap.desc.num_descriptors as usize;
        let mut offset = 0usize;
        for (number, range) in self.ranges.iter().enumerate() {
            let declared = range.count as usize;
            if range.kind == DescriptorKind::UnorderedAccessView {
                let start = (self.first as usize).saturating_add(offset).min(slots);
                let present = declared.min(slots - start);
                let scan = present.min(budget);
                budget -= scan;
                let written = read_slots(&self.heap, start, scan);
                let listed = written.len().min(MAX_SLOTS_PER_RANGE);
                let cut = if scan < present || listed < written.len() {
                    " (cut)"
                } else {
                    ""
                };
                // Guest tokens written after the descriptors were last synchronised are missed.
                let synced = if !self.bound && list.is_xbox {
                    " unsynced"
                } else {
                    ""
                };
                let declared = if range.count == u32::MAX {
                    "unbounded".to_owned()
                } else {
                    declared.to_string()
                };
                lines.push(format!(
                    "param{} table range{number} from heap slot {start}: declared={declared} \
                     scanned={scan} written={} listed={listed}{cut}{synced}",
                    self.param,
                    written.len()
                ));
                for (slot, descriptor) in written.iter().take(listed) {
                    lines.push(format!(
                        "param{} table range{number} uav slot {}: {}",
                        self.param,
                        offset + slot,
                        describe_descriptor(list, descriptor)
                    ));
                }
            }
            offset = offset.saturating_add(declared);
        }
        lines
    }
}

/// What a skipped dispatch had bound.
#[derive(Default)]
pub(crate) struct Bindings {
    /// Root UAVs. Table UAVs are read at submission.
    pub(crate) writes: Vec<String>,
    /// Descriptor tables to read at submission.
    tables: Vec<PendingTable>,
    /// Some root parameters were not listed.
    pub(crate) cut: bool,
    /// Every bound root parameter: a shader may also write through an address it reads there.
    pub(crate) roots: Vec<String>,
    /// Guest addresses of the root views.
    addresses: Vec<u64>,
}

impl Bindings {
    pub(crate) fn has_tables(&self) -> bool {
        !self.tables.is_empty()
    }

    fn root(&mut self, line: String) {
        if self.roots.len() < MAX_ROOTS_PER_ROW {
            self.roots.push(line);
        } else {
            self.cut = true;
        }
    }

    fn write(&mut self, line: String) {
        if self.writes.len() < MAX_WRITES_PER_ROW {
            self.writes.push(line);
        } else {
            self.cut = true;
        }
    }
}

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

    /// Attribute one draw or dispatch skipped because its pipeline is unavailable. `compute`
    /// selects the phase.
    pub(in crate::cmdlist) fn note_skip(
        &mut self,
        list: &CommandListState,
        compute: bool,
        call: SkippedCall,
        info: UnavailablePsoInfo,
    ) {
        if info.reason.starts_with("compiling") {
            self.skips.gap = true;
            crate::pipeline_wait::mark_any_gap();
        }
        self.note_row(list, compute, call, info, false);
    }

    /// Attribute one dispatch that the PSB bitcast gate refused. The row says for every root view
    /// what backs it, and whether the bound shader writes through it.
    pub(in crate::cmdlist) fn note_psb_skip(
        &mut self,
        list: &CommandListState,
        call: SkippedCall,
        reason: &'static str,
    ) {
        let info = UnavailablePsoInfo {
            stage: PsoTraceStage::Compute,
            ordinal: None,
            reason,
        };
        self.note_row(list, true, call, info, true);
    }

    fn note_row(
        &mut self,
        list: &CommandListState,
        compute: bool,
        call: SkippedCall,
        info: UnavailablePsoInfo,
        mark_written: bool,
    ) {
        let identity = if compute {
            self.skips.compute.as_ref()
        } else {
            self.skips.graphics.as_ref()
        };
        let Some(recorded) =
            skip_ledger::record(identity, info.stage.as_str(), info.reason, call.indirect())
        else {
            return;
        };
        let (segments, in_pass) = (&self.segments, self.in_pass);
        self.skips.add(recorded.row, || {
            let ops = || segments.iter().flat_map(|s| s.replay_ops.iter());
            ListPosition {
                passes: ops()
                    .filter(|op| matches!(op, super::ReplayOp::BeginRenderPass { .. }))
                    .count() as u32,
                in_pass,
                op: ops().count(),
            }
        });
        if recorded.wants_details {
            let call = call.describe(&*list.host);
            let mut bindings = if compute {
                self.bound_compute_bindings(mark_written)
            } else {
                Bindings::default()
            };
            let has_tables = bindings.has_tables();
            let mut dropped = false;
            for guest_va in std::mem::take(&mut bindings.addresses) {
                dropped |= !self.skips.add_address(recorded.row, guest_va);
            }
            let tables = std::mem::take(&mut bindings.tables);
            skip_ledger::add_details(recorded.row, call, bindings, has_tables);
            for table in tables {
                dropped |= !self.skips.add_table(recorded.row, table);
            }
            if dropped {
                skip_ledger::mark_cut(recorded.row);
            }
        }
        if recorded.first {
            skip_ledger::announce(recorded.row);
        }
    }

    /// Where the compute root signature's bindings point.
    fn bound_compute_bindings(&self, mark_written: bool) -> Bindings {
        let root = &self.compute_root;
        let mut out = Bindings::default();
        for (index, param) in root.params.iter().enumerate() {
            let Ok(index) = u32::try_from(index) else {
                break;
            };
            let line = match param {
                RootParamMeta::Constants {
                    shader_register,
                    register_space,
                    ..
                } => root.constants.get(&index).map(|words| {
                    format!(
                        "param{index} root-constants b{shader_register},space{register_space} \
                         values={}",
                        hex_words(words)
                    )
                }),
                RootParamMeta::Cbv {
                    shader_register,
                    register_space,
                } => self.root_view(
                    index,
                    format!("root-cbv b{shader_register},space{register_space}"),
                ),
                RootParamMeta::Srv {
                    shader_register,
                    register_space,
                } => self.root_view(
                    index,
                    format!("root-srv t{shader_register},space{register_space}"),
                ),
                RootParamMeta::Uav {
                    shader_register,
                    register_space,
                } => {
                    let line = self.root_view(
                        index,
                        format!("root-uav u{shader_register},space{register_space}"),
                    );
                    if let Some(line) = &line {
                        out.write(line.clone());
                    }
                    line
                }
                RootParamMeta::Table {
                    shader_register,
                    register_space,
                    ranges,
                } => {
                    let bound = root.tables.get(&index).and_then(|table| {
                        let first = table.ranges.first()?.first;
                        Some((&table.heap, first, true))
                    });
                    let unbound = root
                        .unbound_tables
                        .get(&index)
                        .map(|(heap, first)| (heap, *first, false));
                    let Some((heap, first, is_bound)) = unbound.or(bound) else {
                        out.root(format!("param{index} table: nothing bound"));
                        continue;
                    };
                    out.tables.push(PendingTable {
                        param: index,
                        heap: Arc::clone(heap),
                        first,
                        ranges: ranges.clone(),
                        bound: is_bound,
                    });
                    let note = if is_bound {
                        ""
                    } else {
                        ", not bound on the host"
                    };
                    Some(format!(
                        "param{index} table from register {shader_register},space\
                         {register_space}, heap slot {first}{note}"
                    ))
                }
                RootParamMeta::ResourceHeap => Some(format!(
                    "param{index} resource-heap indexed by the shader: written slots are not \
                     known on the CPU"
                )),
                RootParamMeta::SamplerHeap => None,
            };
            if matches!(
                param,
                RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. }
            ) && line.is_some()
                && let Some(guest_va) = root_guest_va(root, index)
            {
                out.addresses.push(guest_va);
            }
            if let Some(mut line) = line {
                if mark_written && self.compute_shader_writes_root(index) {
                    line.push_str(" written-by-shader");
                }
                out.root(line);
            }
        }
        if mark_written && self.compute_pso_mutating_unknown_root {
            out.root("the shader also writes through an address of unknown origin".to_owned());
        }
        if mark_written && self.compute_pso_mutating_va_translated {
            out.root("the shader also writes through translated addresses".to_owned());
        }
        out
    }

    /// Whether the bound compute shader may write through root parameter `index`.
    fn compute_shader_writes_root(&self, index: u32) -> bool {
        1u64.checked_shl(index)
            .is_some_and(|bit| self.compute_pso_mutating_root_param_mask & bit != 0)
    }

    /// One bound root CBV, SRV or UAV: address, size and what backs it.
    fn root_view(&self, index: u32, what: String) -> Option<String> {
        let root = &self.compute_root;
        let &(host_address, size, buffer, meta) = root.descriptors.get(&index)?;
        let guest = root_guest_va(root, index);
        // How the binding was resolved; the kind of guest memory is added at submission.
        let binding = if meta.is_some_and(|m| m.placed_rem_src.is_some()) {
            "placed"
        } else if root.verified_bounded_descriptors.contains(&index) {
            "uma-verified-extent"
        } else if root.unclamped_uma_descriptors.contains(&index) {
            "uma-unclamped"
        } else if root.rebar_coherent_descriptors.contains(&index) {
            "rebar-coherent"
        } else if root.uma_slab_descriptors.contains(&index) {
            "uma-slab"
        } else {
            "buffer"
        };
        let guest = guest.map_or_else(|| "unknown".to_owned(), |va| format!("{va:#x}"));
        let buffer = buffer.map_or_else(
            || "unknown".to_owned(),
            |id| opaque_buffer_id(id).to_string(),
        );
        Some(format!(
            "param{index} {what} guest-address={guest} address={host_address:#x} size={size} \
             buffer#{buffer} binding={binding}"
        ))
    }
}

/// The written slots among `count` from `start`, numbered from `start`. Copied out so that they
/// are described without the slot lock.
pub(super) fn read_slots(heap: &HeapEntry, start: usize, count: usize) -> Vec<(usize, Descriptor)> {
    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
    let start = start.min(slots.len());
    let count = count.min(slots.len() - start);
    slots[start..start + count]
        .iter()
        .enumerate()
        .filter_map(|(slot, stored)| match stored {
            CpuDescriptorSlot::Shader(descriptor) => Some((slot, *descriptor)),
            _ => None,
        })
        .collect()
}

pub(super) fn root_guest_va(root: &PhaseRootState, index: u32) -> Option<u64> {
    let &(.., meta) = root.descriptors.get(&index)?;
    meta.map(|m| m.guest_va)
        .filter(|&va| va != 0)
        .or_else(|| root.descriptor_guest_vas.get(&index).copied())
}

/// What kind of guest memory an address points into, with the classes and precedence frame
/// inspect uses. Calls into the guest's allocator, so never under the recording lock.
fn guest_origin(list: &CommandListState, guest_va: u64) -> (&'static str, Option<u64>) {
    if let Some(remaining) = list.buffer_addrs.resolve_sparse_alias_remaining(guest_va) {
        return ("sparse_alias", Some(remaining));
    }
    let Ok(address) = usize::try_from(guest_va) else {
        return ("unknown", None);
    };
    if let Some(extent) = list.guest_logical_extent_query().and_then(|q| q(address)) {
        return (extent.source.as_str(), Some(extent.remaining_bytes));
    }
    let Some(allocation) = list.virtual_allocation_query().and_then(|q| q(address)) else {
        return ("unknown", None);
    };
    for (class, base, size) in [
        (
            "virtual_region",
            allocation.region_base,
            allocation.region_size,
        ),
        (
            "virtual_alloc",
            allocation.allocation_base,
            allocation.allocation_size,
        ),
    ] {
        if size > 0
            && let Some(end) = base.checked_add(size)
            && (base..end).contains(&address)
        {
            return (class, Some((end - address) as u64));
        }
    }
    ("unknown", None)
}

fn describe_descriptor(list: &CommandListState, descriptor: &Descriptor) -> String {
    match descriptor {
        Descriptor::Buffer(view) => {
            let buffer = list
                .buffer_addrs
                .resolve_covering(view.address, 1)
                .map_or_else(
                    || "unknown".to_owned(),
                    |(id, offset, _)| format!("{}+{offset:#x}", opaque_buffer_id(id)),
                );
            format!(
                "buffer address={:#x} size={} stride={} buffer#{buffer}",
                view.address, view.size, view.stride
            )
        }
        Descriptor::StorageTexture(view) | Descriptor::Texture(view) => list
            .skip_textures
            .get()
            .and_then(|textures| textures.describe(*view))
            .unwrap_or_else(|| format!("texture view#{}.{}", view.index(), view.generation())),
        Descriptor::Sampler(_) | Descriptor::SamplerEx(_) => "sampler".to_owned(),
        _ => "other view".to_owned(),
    }
}

impl CommandListState {
    /// Let the skipped-work log name the textures behind views.
    pub(crate) fn set_skip_textures(&self, textures: SkipTextures) {
        let _ = self.skip_textures.set(textures);
    }

    /// Stamp this list's skips with the submission that runs them.
    pub(crate) fn stamp_skips(&self, frame: u64, submission: u64) {
        let (pending, addresses, tables) = {
            let mut rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            if rec.skips.gap {
                crate::pipeline_wait::note_submitted_gap(rec.skips.submissions);
            }
            rec.skips.submissions = rec.skips.submissions.saturating_add(1);
            if rec.skips.pending.is_empty() {
                return;
            }
            let tables: Vec<(usize, PendingTable)> = rec
                .skips
                .tables
                .iter()
                .map(|(row, table)| (*row, table.clone()))
                .collect();
            (
                rec.skips.pending.clone(),
                rec.skips.addresses.clone(),
                tables,
            )
        };
        // Outside the recording lock: this describes descriptors and calls the guest.
        for (row, table) in tables {
            skip_ledger::add_table_writes(row, table.uav_lines(self));
        }
        for (row, guest_va) in addresses {
            let (class, remaining) = guest_origin(self, guest_va);
            let remaining = remaining.map_or_else(|| "unknown".to_owned(), |n| n.to_string());
            skip_ledger::add_origin(
                row,
                format!("guest-address={guest_va:#x} class={class} remaining={remaining}"),
            );
        }
        skip_ledger::submitted(&pending, frame, submission);
    }
}
