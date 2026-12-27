//! Resource-creation failure diagnostics and pure formatters.

use std::fmt::Write as _;
use std::sync::atomic::AtomicU32;

use gantry_host_api::GpuError;
use gantry_host_api::resource::MemoryClass;

use crate::com::HRESULT;
use crate::types::{D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_RESOURCE_DESC};

use super::pso::sanitize_root_sig_error_detail;
use super::{d3d12_trace_enabled, format_hr, take_saturating_trace_budget};

/// Process-wide cap for `create_resource_error` trace lines (separate from success trace caps).
pub const CREATE_RESOURCE_ERROR_TRACE_CAP: u32 = 256;

/// Initial resource state or enhanced-barrier layout recorded for a failed resource creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceInitialSpecDiag {
    /// Legacy `D3D12_RESOURCE_STATES` bitfield.
    State(u32),
    /// Enhanced-barrier `D3D12_BARRIER_LAYOUT` discriminant.
    Layout(u32),
}

/// Pointer- and address-free heap context recorded for a failed resource creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceHeapDiag {
    /// Committed-resource heap properties and flags.
    Committed {
        /// Copied `D3D12_HEAP_PROPERTIES`.
        props: D3D12_HEAP_PROPERTIES,
        /// Caller-supplied `D3D12_HEAP_FLAGS`.
        flags: D3D12_HEAP_FLAGS,
    },
    /// Placed-resource backing heap scalar metadata (no heap pointer or virtual address).
    Placed {
        /// Heap's `D3D12_HEAP_TYPE`.
        heap_type: D3D12_HEAP_TYPE,
        /// Heap's `D3D12_HEAP_FLAGS`.
        heap_flags: D3D12_HEAP_FLAGS,
        /// Heap's total byte size.
        heap_size: u64,
        /// Caller-supplied byte offset within the heap.
        heap_offset: u64,
        /// Classified gantry memory class for the heap.
        memory_class: MemoryClass,
    },
    /// Console-origin `CreatePlacedResourceX` placement metadata (raw address never recorded).
    XboxPlacedX {
        /// Effective gantry memory class at the point of failure.
        memory_class: MemoryClass,
        /// Whether the caller passed a non-zero `ResourceLocation`.
        location_present: bool,
    },
}

/// Structured, pointer- and address-free failure context for D3D12 resource-creation calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateResourceFailureDiag {
    /// Static COM method name (e.g. `CreateCommittedResource3`).
    pub method: &'static str,
    /// Vtable slot index of `method`.
    pub slot: u32,
    /// Static failure reason label describing the exact failing branch.
    pub stage: &'static str,
    /// Returned failing `HRESULT` (`< 0`).
    pub hr: HRESULT,
    /// Copied resource descriptor prefix, when read before failing.
    pub desc: Option<D3D12_RESOURCE_DESC>,
    /// Legacy initial resource state or enhanced-barrier initial layout, when known.
    pub initial: Option<ResourceInitialSpecDiag>,
    /// Whether `pOptimizedClearValue` was non-null.
    pub clear_present: bool,
    /// Whether `pProtectedSession` was non-null.
    pub protected_present: bool,
    /// Caller-supplied `NumCastableFormats` count.
    pub castable_formats: u32,
    /// Pointer-free heap context, when available.
    pub heap: Option<ResourceHeapDiag>,
    /// Computed footprint or host memory requirement size in bytes, when available.
    pub footprint_bytes: Option<u64>,
    /// Host memory requirement alignment in bytes, when available.
    pub alloc_align: Option<u64>,
    /// Effective gantry memory class, when classified.
    pub memory_class: Option<MemoryClass>,
    /// Underlying gantry host error, when a host call failed.
    pub host_error: Option<GpuError>,
}

impl CreateResourceFailureDiag {
    /// Build a minimal failure diagnostic record with all optional fields unset.
    #[must_use]
    pub const fn new(method: &'static str, slot: u32, stage: &'static str, hr: HRESULT) -> Self {
        Self {
            method,
            slot,
            stage,
            hr,
            desc: None,
            initial: None,
            clear_present: false,
            protected_present: false,
            castable_formats: 0,
            heap: None,
            footprint_bytes: None,
            alloc_align: None,
            memory_class: None,
            host_error: None,
        }
    }
}

const fn memory_class_label(class: MemoryClass) -> &'static str {
    match class {
        MemoryClass::Device => "Device",
        MemoryClass::Upload => "Upload",
        MemoryClass::Readback => "Readback",
        MemoryClass::DeviceHostCoherent => "DeviceHostCoherent",
    }
}

pub(super) fn format_gpu_error_summary(err: GpuError) -> String {
    match err {
        GpuError::OutOfMemory => "OutOfMemory".to_string(),
        GpuError::DeviceLost => "DeviceLost".to_string(),
        GpuError::InvalidHandle => "InvalidHandle".to_string(),
        GpuError::OutOfRange => "OutOfRange".to_string(),
        GpuError::Timeout => "Timeout".to_string(),
        GpuError::SurfaceLost => "SurfaceLost".to_string(),
        GpuError::OutOfDate => "OutOfDate".to_string(),
        GpuError::InvalidArgument(msg) => {
            let clean = sanitize_root_sig_error_detail(msg).replace('"', "'");
            format!("InvalidArgument(\"{clean}\")")
        }
        GpuError::Unsupported(msg) => {
            let clean = sanitize_root_sig_error_detail(msg).replace('"', "'");
            format!("Unsupported(\"{clean}\")")
        }
        other => {
            let clean = sanitize_root_sig_error_detail(other.message()).replace('"', "'");
            format!("Other(\"{clean}\")")
        }
    }
}

/// Pure single-line formatter for failed D3D12 resource-creation diagnostics.
///
/// Emits only method name, slot, static stage label, formatted `HRESULT`, scalar descriptor /
/// heap / allocation metadata, and sanitized `GpuError` variant + static message. Never emits
/// raw pointers, guest addresses, or `this` values.
#[must_use]
pub fn format_create_resource_failure(diag: &CreateResourceFailureDiag) -> String {
    let mut out = format!(
        "[nyxia-d3d12] create_resource_error method={} slot={} stage={} hr={}",
        diag.method,
        diag.slot,
        diag.stage,
        format_hr(diag.hr),
    );
    if let Some(rd) = diag.desc {
        let _ = write!(
            &mut out,
            " desc={{dim={}, width={}, height={}, depthOrArray={}, mips={}, format={}, sampleCount={}, sampleQuality={}, layout={}, flags={:#x}, align={:#x}}}",
            rd.dimension,
            rd.width,
            rd.height,
            rd.depth_or_array_size,
            rd.mip_levels,
            rd.format,
            rd.sample_desc.count,
            rd.sample_desc.quality,
            rd.layout,
            rd.flags,
            rd.alignment,
        );
    }
    match diag.initial {
        Some(ResourceInitialSpecDiag::State(state)) => {
            let _ = write!(&mut out, " initialState={state:#x}");
        }
        Some(ResourceInitialSpecDiag::Layout(layout)) => {
            let _ = write!(&mut out, " initialLayout={layout}");
        }
        None => {}
    }
    let _ = write!(
        &mut out,
        " clear={} protected={} castableFormats={}",
        if diag.clear_present {
            "present"
        } else {
            "null"
        },
        if diag.protected_present {
            "present"
        } else {
            "null"
        },
        diag.castable_formats,
    );
    match diag.heap {
        Some(ResourceHeapDiag::Committed { props, flags }) => {
            let _ = write!(
                &mut out,
                " heap={{type={}, cpuPage={}, pool={}, creationMask={:#x}, visibleMask={:#x}, heapFlags={flags:#x}}}",
                props.ty,
                props.cpu_page_property,
                props.memory_pool_preference,
                props.creation_node_mask,
                props.visible_node_mask,
            );
        }
        Some(ResourceHeapDiag::Placed {
            heap_type,
            heap_flags,
            heap_size,
            heap_offset,
            memory_class,
        }) => {
            let _ = write!(
                &mut out,
                " heap={{heapType={heap_type}, heapFlags={heap_flags:#x}, heapSize={heap_size:#x}, heapOffset={heap_offset:#x}, memoryClass={}}}",
                memory_class_label(memory_class),
            );
        }
        Some(ResourceHeapDiag::XboxPlacedX {
            memory_class,
            location_present,
        }) => {
            let _ = write!(
                &mut out,
                " heap={{memoryClass={}, locationPresent={location_present}}}",
                memory_class_label(memory_class),
            );
        }
        None => {}
    }
    if let Some(footprint) = diag.footprint_bytes {
        let _ = write!(&mut out, " footprintBytes={footprint}");
    }
    if let Some(align) = diag.alloc_align {
        let _ = write!(&mut out, " allocAlign={align}");
    }
    if let Some(class) = diag.memory_class {
        let _ = write!(&mut out, " memoryClass={}", memory_class_label(class));
    }
    if let Some(err) = diag.host_error {
        let _ = write!(&mut out, " hostError={}", format_gpu_error_summary(err));
    }
    out
}

#[cfg(test)]
thread_local! {
    static CAPTURED_CREATE_RESOURCE_FAILURES: std::cell::RefCell<Option<Vec<CreateResourceFailureDiag>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_captured_create_resource_failures<R>(
    f: impl FnOnce() -> R,
) -> (R, Vec<CreateResourceFailureDiag>) {
    let prev = CAPTURED_CREATE_RESOURCE_FAILURES.with(|slot| slot.borrow_mut().replace(Vec::new()));
    let result = f();
    let captured = CAPTURED_CREATE_RESOURCE_FAILURES.with(|slot| {
        let mut guard = slot.borrow_mut();
        let out = guard.take().unwrap_or_default();
        *guard = prev;
        out
    });
    (result, captured)
}

/// Emit one rate-limited `create_resource_error` line when `NYXIA_TRACE_D3D12` is enabled
/// and `diag.hr < 0`.
///
/// Uses a dedicated saturating budget ([`CREATE_RESOURCE_ERROR_TRACE_CAP`]) independent of
/// all 64-call success-path trace caps. When disabled or `hr >= 0`, returns immediately with
/// zero allocations and zero atomic writes.
pub fn trace_create_resource_failure(diag: &CreateResourceFailureDiag) {
    #[cfg(test)]
    if diag.hr < 0 {
        CAPTURED_CREATE_RESOURCE_FAILURES.with(|slot| {
            if let Some(buf) = slot.borrow_mut().as_mut() {
                buf.push(*diag);
            }
        });
    }
    if !d3d12_trace_enabled() || diag.hr >= 0 {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, CREATE_RESOURCE_ERROR_TRACE_CAP) {
        return;
    }
    eprintln!("{}", format_create_resource_failure(diag));
}
