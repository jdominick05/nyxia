mod clear_state_tests;
mod copy_clear_binding_tests;
mod direct_mesh_tests;
pub(crate) mod indirect_tests;
mod null_root_view_tests;
mod pipeline_wait_tests;
mod placed_evict_tests;
mod pointer_validation_tests;
mod psb_skip_log_tests;
mod quiet_exit_tests;
mod rebar_tests;
mod replay_log_tests;
mod root_bounds_tests;
mod root_constant_tests;
mod root_keep_tests;
mod root_replay_tests;
pub(crate) mod shadow_arena_tests;
mod uma_release_tests;
mod uma_sparse_tests;
mod uma_window_tests;
mod xbox_slots_tests;

use super::barriers::{
    cmd_resource_barrier, decode_d3d12_plane, decode_d3d12_subresource, single_texture_subresource,
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_146,
};
use super::copy::{
    cmd_clear_render_target_view, cmd_copy_buffer_region, cmd_copy_resource,
    cmd_copy_texture_region, f32_to_f16_bits, f32_to_ufloat_bits, pack_uav_clear_texel_float,
    pack_uav_clear_texel_uint,
};
use super::draws::{
    cmd_draw_instanced, cmd_om_set_blend_factor, cmd_om_set_render_targets, cmd_om_set_stencil_ref,
    cmd_rs_set_scissor_rects, cmd_rs_set_viewports, cmd_set_pipeline_state,
    expand_rectlist_vertex_data, f16_to_f32, f32_to_f16,
};
use super::recording::BoundGraphicsPso;
use super::recording::{BoundTable, PhaseRootState, Recording};
use super::roots::{
    MAX_VIEWPORTS_PER_PIPELINE, RootDescriptorKind, checked_ffi_slice_len,
    cmd_set_compute_root_descriptor_table, cmd_set_compute_root_signature,
    cmd_set_graphics_root_descriptor_table, cmd_set_graphics_root_signature, ffi_array,
};
use super::uma::{
    MAX_UMA_NO_IMPORT_FALLBACK_COUNT, MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES,
    MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES, MAX_UMA_OVERLAP_FALLBACK_COUNT,
    MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES, MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES,
    OverlapFallbackBuffer, effective_uma_max_window, uma_fallback_caps,
};
use super::vtable::CMDLIST_VTBL;
use super::xbox_slots::{
    XboxCmdlistExtThisClass, XboxCmdlistExtTraceArgs, claim_xbox_cmdlist_ext_slot_once,
    format_xbox_cmdlist_ext_handler_trace, trace_xbox_cmdlist_ext_handler_with,
    trace_xbox_cmdlist_ext_slot_with,
};
use super::*;

#[test]
fn xbox_cmdlist_discovery_trace_disabled_path_is_pure() {
    let mask = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    let out = trace_xbox_cmdlist_ext_slot_with(
        60,
        0xDEAD_BEEFusize as *mut c_void,
        0x11,
        0x22,
        0x33,
        false,
        &mask,
    );
    assert!(out.is_none());
    assert_eq!(mask[0].load(Ordering::Relaxed), 0);
    assert_eq!(mask[1].load(Ordering::Relaxed), 0);
    assert_eq!(mask[2].load(Ordering::Relaxed), 0);
    assert_eq!(mask[3].load(Ordering::Relaxed), 0);
}

#[test]
fn xbox_cmdlist_discovery_trace_claims_first_hit_per_slot() {
    let mask = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    let this = 0xDEAD_BEEFusize as *mut c_void;
    let first =
        trace_xbox_cmdlist_ext_slot_with(60, this, 1, 2, 3, true, &mask).expect("first hit");
    assert!(first.contains("ID3D12GraphicsCommandList.ext_slot[60]"));
    assert!(first.contains("(this=0xdeadbeef, a1=0x1, a2=0x2, a3=0x3)"));
    assert!(first.contains("hr=0x80004001 (E_NOTIMPL)"));
    assert_eq!(mask[0].load(Ordering::Relaxed), 1u64 << 0);
    assert!(trace_xbox_cmdlist_ext_slot_with(60, this, 1, 2, 3, true, &mask).is_none());
    assert_eq!(mask[0].load(Ordering::Relaxed), 1);

    let other =
        trace_xbox_cmdlist_ext_slot_with(61, this, 9, 8, 7, true, &mask).expect("next slot");
    assert!(other.contains("ID3D12GraphicsCommandList.ext_slot[61]"));
    assert_eq!(mask[0].load(Ordering::Relaxed), (1u64 << 0) | (1u64 << 1));

    let mid = trace_xbox_cmdlist_ext_slot_with(139, this, 0, 0, 0, true, &mask).expect("slot 139");
    assert!(mid.contains("ID3D12GraphicsCommandList.ext_slot[139]"));
    assert_eq!(mask[0].load(Ordering::Relaxed), (1u64 << 0) | (1u64 << 1));
    assert_eq!(mask[1].load(Ordering::Relaxed), 1u64 << 15);
    assert!(trace_xbox_cmdlist_ext_slot_with(139, this, 0, 0, 0, true, &mask).is_none());

    let last = trace_xbox_cmdlist_ext_slot_with(255, this, 0, 0, 0, true, &mask).expect("slot 255");
    assert!(last.contains("ID3D12GraphicsCommandList.ext_slot[255]"));
    assert_eq!(mask[2].load(Ordering::Relaxed), 0);
    assert_eq!(mask[3].load(Ordering::Relaxed), 1u64 << 3);
    assert!(trace_xbox_cmdlist_ext_slot_with(255, this, 0, 0, 0, true, &mask).is_none());
}

#[test]
fn xbox_cmdlist_discovery_trace_rejects_out_of_range_slots() {
    let mask = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    let this = 0x1000usize as *mut c_void;
    for slot in [0u32, 59, 256, u32::MAX] {
        assert!(trace_xbox_cmdlist_ext_slot_with(slot, this, 1, 2, 3, true, &mask).is_none());
        assert!(!claim_xbox_cmdlist_ext_slot_once(&mask, slot));
        assert!(format_xbox_cmdlist_ext_slot_trace(slot, this, 1, 2, 3).is_none());
    }
    assert_eq!(mask[0].load(Ordering::Relaxed), 0);
    assert_eq!(mask[1].load(Ordering::Relaxed), 0);
    assert_eq!(mask[2].load(Ordering::Relaxed), 0);
    assert_eq!(mask[3].load(Ordering::Relaxed), 0);
    for slot in 60..256u32 {
        assert!(
            claim_xbox_cmdlist_ext_slot_once(&mask, slot),
            "slot {slot} must claim once"
        );
    }
    assert_eq!(mask[0].load(Ordering::Relaxed), u64::MAX);
    assert_eq!(mask[1].load(Ordering::Relaxed), u64::MAX);
    assert_eq!(mask[2].load(Ordering::Relaxed), u64::MAX);
    assert_eq!(mask[3].load(Ordering::Relaxed), 0xF);
    for slot in 60..256u32 {
        assert!(
            !claim_xbox_cmdlist_ext_slot_once(&mask, slot),
            "slot {slot} must stay claimed"
        );
        assert!(trace_xbox_cmdlist_ext_slot_with(slot, this, 0, 0, 0, true, &mask).is_none());
    }
    assert!(!claim_xbox_cmdlist_ext_slot_once(&mask, 59));
    assert!(!claim_xbox_cmdlist_ext_slot_once(&mask, 256));
    assert_eq!(mask[0].load(Ordering::Relaxed), u64::MAX);
    assert_eq!(mask[1].load(Ordering::Relaxed), u64::MAX);
    assert_eq!(mask[2].load(Ordering::Relaxed), u64::MAX);
    assert_eq!(mask[3].load(Ordering::Relaxed), 0xF);
}

#[test]
fn xbox_cmdlist_ext_slot_formatter_is_bounded_and_pure() {
    let this = 0xDEAD_BEEFusize as *mut c_void;
    for slot in 60..256u32 {
        let first = format_xbox_cmdlist_ext_slot_trace(slot, this, 1, 2, 3)
            .unwrap_or_else(|| panic!("slot {slot} must format"));
        let second = format_xbox_cmdlist_ext_slot_trace(slot, this, 1, 2, 3)
            .unwrap_or_else(|| panic!("slot {slot} must format"));
        assert_eq!(first, second);
        assert!(first.contains(&format!("ID3D12GraphicsCommandList.ext_slot[{slot}]")));
        assert!(first.contains("(this=0xdeadbeef, a1=0x1, a2=0x2, a3=0x3)"));
        assert!(first.contains("hr=0x80004001 (E_NOTIMPL)"));
    }
}

#[test]
fn xbox_cmdlist_ext_handler_formatter_is_parsed_and_address_free() {
    let slot131 = format_xbox_cmdlist_ext_handler_trace(
        131,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot131 {
            a1: Some(0x12),
            a2: Some(0x34),
        },
        S_OK,
    )
    .expect("slot 131 accepted line");
    assert_eq!(
        slot131,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[131] (this=live, a1=0x00000012, a2=0x00000034) -> hr=0x00000000 (S_OK)"
    );

    let slot132 = format_xbox_cmdlist_ext_handler_trace(
        132,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot132 { a1: Some(0x56) },
        S_OK,
    )
    .expect("slot 132 accepted line");
    assert_eq!(
        slot132,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[132] (this=live, a1=0x00000056) -> hr=0x00000000 (S_OK)"
    );

    let null_line = format_xbox_cmdlist_ext_handler_trace(
        131,
        XboxCmdlistExtThisClass::Null,
        XboxCmdlistExtTraceArgs::NotDecoded,
        E_INVALIDARG,
    )
    .expect("null refusal line");
    assert_eq!(
        null_line,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[131] (this=null) -> hr=0x80070057 (E_INVALIDARG)"
    );
    let unregistered_line = format_xbox_cmdlist_ext_handler_trace(
        132,
        XboxCmdlistExtThisClass::Unregistered,
        XboxCmdlistExtTraceArgs::NotDecoded,
        E_INVALIDARG,
    )
    .expect("unregistered refusal line");
    assert_eq!(
        unregistered_line,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[132] (this=unregistered) -> hr=0x80070057 (E_INVALIDARG)"
    );
    assert_ne!(null_line, unregistered_line);

    let invalid_131 = format_xbox_cmdlist_ext_handler_trace(
        131,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot131 {
            a1: None,
            a2: Some(0x34),
        },
        E_INVALIDARG,
    )
    .expect("invalid arg line");
    assert_eq!(
        invalid_131,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[131] (this=live, a1=invalid, a2=0x00000034) -> hr=0x80070057 (E_INVALIDARG)"
    );
    let invalid_132 = format_xbox_cmdlist_ext_handler_trace(
        132,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot132 { a1: None },
        E_INVALIDARG,
    )
    .expect("invalid flag line");
    assert_eq!(
        invalid_132,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[132] (this=live, a1=invalid) -> hr=0x80070057 (E_INVALIDARG)"
    );
    let slot139 = format_xbox_cmdlist_ext_handler_trace(
        139,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present: true,
            initial_state_present: true,
            flags: 0x0000_0001,
        },
        S_OK,
    )
    .expect("slot 139 accepted line");
    assert_eq!(
        slot139,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[139] (this=live, allocator=present, initial_state=present, flags=0x00000001) -> hr=0x00000000 (S_OK)"
    );

    let slot139_null_alloc = format_xbox_cmdlist_ext_handler_trace(
        139,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present: false,
            initial_state_present: false,
            flags: 0,
        },
        E_INVALIDARG,
    )
    .expect("slot 139 null allocator line");
    assert_eq!(
        slot139_null_alloc,
        "[nyxia-d3d12] ID3D12GraphicsCommandListX.ext_slot[139] (this=live, allocator=null, initial_state=null, flags=0x00000000) -> hr=0x80070057 (E_INVALIDARG)"
    );

    for line in [
        &slot131,
        &slot132,
        &slot139,
        &slot139_null_alloc,
        &null_line,
        &unregistered_line,
        &invalid_131,
        &invalid_132,
    ] {
        assert!(!line.contains("0xdeadbeef"));
        assert!(!line.contains("0x00007fff"));
        assert!(!line.contains("1_0000"));
        assert!(!line.contains("pointer"));
    }

    for slot in [0u32, 59, 60, 130, 133, 138, 140, u32::MAX] {
        assert!(
            format_xbox_cmdlist_ext_handler_trace(
                slot,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::NotDecoded,
                S_OK,
            )
            .is_none()
        );
    }
    assert!(
        format_xbox_cmdlist_ext_handler_trace(
            131,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: Some(1) },
            S_OK,
        )
        .is_none()
    );
    assert!(
        format_xbox_cmdlist_ext_handler_trace(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot131 {
                a1: Some(1),
                a2: Some(2),
            },
            S_OK,
        )
        .is_none()
    );
    assert!(
        format_xbox_cmdlist_ext_handler_trace(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: Some(1) },
            S_OK,
        )
        .is_none()
    );
    assert!(
        format_xbox_cmdlist_ext_handler_trace(
            131,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: true,
                initial_state_present: false,
                flags: 0,
            },
            S_OK,
        )
        .is_none()
    );
}

#[test]
fn xbox_cmdlist_ext_handler_trace_gating_first_hit_and_error_cap() {
    let mask = AtomicU64::new(0);
    let counts = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let ok131 = XboxCmdlistExtTraceArgs::Slot131 {
        a1: Some(0x12),
        a2: Some(0x34),
    };

    // Disabled path returns before touching the mask or counters.
    assert!(
        trace_xbox_cmdlist_ext_handler_with(
            131,
            XboxCmdlistExtThisClass::Live,
            ok131,
            S_OK,
            false,
            &mask,
            &counts,
        )
        .is_none()
    );
    assert_eq!(mask.load(Ordering::Relaxed), 0);
    assert_eq!(counts[0].load(Ordering::Relaxed), 0);
    assert_eq!(counts[1].load(Ordering::Relaxed), 0);
    assert_eq!(counts[2].load(Ordering::Relaxed), 0);

    // Out-of-range slots do not touch the mask or counters.
    for slot in [0u32, 59, 60, 130, 133, 138, 140, u32::MAX] {
        assert!(
            trace_xbox_cmdlist_ext_handler_with(
                slot,
                XboxCmdlistExtThisClass::Live,
                XboxCmdlistExtTraceArgs::NotDecoded,
                S_OK,
                true,
                &mask,
                &counts,
            )
            .is_none()
        );
    }
    assert_eq!(mask.load(Ordering::Relaxed), 0);
    assert_eq!(counts[0].load(Ordering::Relaxed), 0);
    assert_eq!(counts[1].load(Ordering::Relaxed), 0);
    assert_eq!(counts[2].load(Ordering::Relaxed), 0);

    // First hit emits once; repeated successful calls are suppressed.
    let first = trace_xbox_cmdlist_ext_handler_with(
        131,
        XboxCmdlistExtThisClass::Live,
        ok131,
        S_OK,
        true,
        &mask,
        &counts,
    )
    .expect("first slot 131 hit");
    assert!(first.contains("ID3D12GraphicsCommandListX.ext_slot[131]"));
    assert!(first.contains("a1=0x00000012"));
    assert_eq!(mask.load(Ordering::Relaxed), 1);
    for _ in 0..3 {
        assert!(
            trace_xbox_cmdlist_ext_handler_with(
                131,
                XboxCmdlistExtThisClass::Live,
                ok131,
                S_OK,
                true,
                &mask,
                &counts,
            )
            .is_none()
        );
    }

    // Refusal/error lines are capped at 16 per slot.
    let mut emitted_131 = 0usize;
    for _ in 0..20 {
        if trace_xbox_cmdlist_ext_handler_with(
            131,
            XboxCmdlistExtThisClass::Unregistered,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
            true,
            &mask,
            &counts,
        )
        .is_some()
        {
            emitted_131 += 1;
        }
    }
    assert_eq!(emitted_131, 16);
    assert_eq!(counts[0].load(Ordering::Relaxed), 20);
    assert_eq!(counts[1].load(Ordering::Relaxed), 0);
    assert_eq!(counts[2].load(Ordering::Relaxed), 0);

    // Slot 132 has its own first-hit bit and refusal counter, unaffected by slot 131.
    let first_132 = trace_xbox_cmdlist_ext_handler_with(
        132,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot132 { a1: Some(0x56) },
        S_OK,
        true,
        &mask,
        &counts,
    )
    .expect("first slot 132 hit");
    assert!(first_132.contains("ID3D12GraphicsCommandListX.ext_slot[132]"));
    assert_eq!(mask.load(Ordering::Relaxed), 0b11);
    assert_eq!(counts[1].load(Ordering::Relaxed), 0);
    assert!(
        trace_xbox_cmdlist_ext_handler_with(
            132,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot132 { a1: Some(0x56) },
            S_OK,
            true,
            &mask,
            &counts,
        )
        .is_none()
    );
    let mut emitted_132 = 0usize;
    for _ in 0..20 {
        if trace_xbox_cmdlist_ext_handler_with(
            132,
            XboxCmdlistExtThisClass::Null,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
            true,
            &mask,
            &counts,
        )
        .is_some()
        {
            emitted_132 += 1;
        }
    }
    assert_eq!(emitted_132, 16);
    assert_eq!(counts[1].load(Ordering::Relaxed), 20);
    assert_eq!(counts[2].load(Ordering::Relaxed), 0);
    assert_eq!(mask.load(Ordering::Relaxed), 0b11);

    // Slot 139 has its own first-hit bit and refusal counter, unaffected by slots 131/132.
    let first_139 = trace_xbox_cmdlist_ext_handler_with(
        139,
        XboxCmdlistExtThisClass::Live,
        XboxCmdlistExtTraceArgs::Slot139 {
            allocator_present: true,
            initial_state_present: false,
            flags: 1,
        },
        S_OK,
        true,
        &mask,
        &counts,
    )
    .expect("first slot 139 hit");
    assert!(first_139.contains("ID3D12GraphicsCommandListX.ext_slot[139]"));
    assert_eq!(mask.load(Ordering::Relaxed), 0b111);
    assert_eq!(counts[2].load(Ordering::Relaxed), 0);
    assert!(
        trace_xbox_cmdlist_ext_handler_with(
            139,
            XboxCmdlistExtThisClass::Live,
            XboxCmdlistExtTraceArgs::Slot139 {
                allocator_present: true,
                initial_state_present: false,
                flags: 1,
            },
            S_OK,
            true,
            &mask,
            &counts,
        )
        .is_none()
    );
    let mut emitted_139 = 0usize;
    for _ in 0..20 {
        if trace_xbox_cmdlist_ext_handler_with(
            139,
            XboxCmdlistExtThisClass::Null,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
            true,
            &mask,
            &counts,
        )
        .is_some()
        {
            emitted_139 += 1;
        }
    }
    assert_eq!(emitted_139, 16);
    assert_eq!(counts[2].load(Ordering::Relaxed), 20);
    assert_eq!(mask.load(Ordering::Relaxed), 0b111);

    // A first hit that is itself a refusal is still visible and counts toward the cap.
    let fresh_mask = AtomicU64::new(0);
    let fresh_counts = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    assert!(
        trace_xbox_cmdlist_ext_handler_with(
            132,
            XboxCmdlistExtThisClass::Null,
            XboxCmdlistExtTraceArgs::NotDecoded,
            E_INVALIDARG,
            true,
            &fresh_mask,
            &fresh_counts,
        )
        .is_some()
    );
    assert_eq!(fresh_counts[1].load(Ordering::Relaxed), 1);
    assert_eq!(fresh_counts[0].load(Ordering::Relaxed), 0);
    assert_eq!(fresh_counts[2].load(Ordering::Relaxed), 0);
}

#[test]
fn ffi_array_validates_pointer_count_and_layout_without_dereference() {
    let viewports = [
        D3D12_VIEWPORT {
            top_left_x: 1.0,
            top_left_y: 2.0,
            width: 3.0,
            height: 4.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        D3D12_VIEWPORT {
            top_left_x: 5.0,
            top_left_y: 6.0,
            width: 7.0,
            height: 8.0,
            min_depth: 0.25,
            max_depth: 0.75,
        },
    ];
    // SAFETY: `viewports` is a live aligned array of two initialized elements.
    let slice = unsafe { ffi_array(viewports.as_ptr(), 2, MAX_VIEWPORTS_PER_PIPELINE) }
        .expect("aligned in-bound array accepted");
    assert_eq!(slice.len(), 2);
    assert_eq!(slice[0].top_left_x, 1.0);
    assert_eq!(slice[1].height, 8.0);

    // Zero count rejects even with a valid aligned non-null pointer.
    // SAFETY: The pointer is valid; the helper must reject without reading.
    assert!(unsafe { ffi_array(viewports.as_ptr(), 0, MAX_VIEWPORTS_PER_PIPELINE) }.is_none());
    // Null positive-count pointer rejects before any read.
    // SAFETY: The null pointer is never read by the helper.
    assert!(
        unsafe {
            ffi_array(
                std::ptr::null::<D3D12_VIEWPORT>(),
                1,
                MAX_VIEWPORTS_PER_PIPELINE,
            )
        }
        .is_none()
    );
    // Counts above the public bound reject before reading the small valid-pointer buffer.
    // SAFETY: The helper validates the count before constructing a slice.
    assert!(
        unsafe {
            ffi_array(
                viewports.as_ptr(),
                MAX_VIEWPORTS_PER_PIPELINE + 1,
                MAX_VIEWPORTS_PER_PIPELINE,
            )
        }
        .is_none()
    );
    // SAFETY: The helper validates the count before constructing a slice.
    assert!(
        unsafe { ffi_array(viewports.as_ptr(), u32::MAX, MAX_VIEWPORTS_PER_PIPELINE) }.is_none()
    );

    // Misaligned non-null pointer at byte offset 1 holding valid-looking viewport bytes
    // rejects without dereferencing the typed pointer.
    let mut guard = [0u64; 8];
    let misaligned = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *const D3D12_VIEWPORT;
    // SAFETY: The unaligned destination has enough bytes for one viewport.
    unsafe { std::ptr::write_unaligned(misaligned as *mut D3D12_VIEWPORT, viewports[0]) };
    assert_ne!((misaligned as usize) % align_of::<D3D12_VIEWPORT>(), 0);
    // SAFETY: The helper must reject on alignment before constructing a slice.
    assert!(
        unsafe { ffi_array(misaligned, 1, MAX_VIEWPORTS_PER_PIPELINE) }.is_none(),
        "misaligned pointer must reject"
    );
    // SAFETY: The helper must reject on alignment before constructing a slice.
    assert!(
        unsafe { ffi_array(misaligned, 16, MAX_VIEWPORTS_PER_PIPELINE) }.is_none(),
        "misaligned pointer must reject before count/layout validation"
    );

    // Checked layout arithmetic rejects zero, multiplication overflow, and byte lengths
    // above `isize::MAX`, while accepting representative normal counts.
    assert!(checked_ffi_slice_len::<D3D12_VIEWPORT>(0).is_none());
    assert_eq!(
        checked_ffi_slice_len::<D3D12_VIEWPORT>(MAX_VIEWPORTS_PER_PIPELINE as usize),
        Some(MAX_VIEWPORTS_PER_PIPELINE as usize)
    );
    assert_eq!(checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(1), Some(1));
    assert!(checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(usize::MAX).is_none());
    let over_isize = (isize::MAX as usize) / size_of::<D3D12_RESOURCE_BARRIER>() + 1;
    assert!(checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(over_isize).is_none());
}

#[test]
fn root_descriptor_kind_matches_only_matching_root_parameter_variants() {
    let constants = RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    };
    let table = RootParamMeta::Table {
        shader_register: 0,
        register_space: 0,
        ranges: Vec::new(),
    };
    let cbv = RootParamMeta::Cbv {
        shader_register: 0,
        register_space: 0,
    };
    let srv = RootParamMeta::Srv {
        shader_register: 0,
        register_space: 0,
    };
    let uav = RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    };
    let resource_heap = RootParamMeta::ResourceHeap;
    let sampler_heap = RootParamMeta::SamplerHeap;

    assert!(RootDescriptorKind::Cbv.matches(&cbv));
    assert!(RootDescriptorKind::Srv.matches(&srv));
    assert!(RootDescriptorKind::Uav.matches(&uav));

    let kinds = [
        RootDescriptorKind::Cbv,
        RootDescriptorKind::Srv,
        RootDescriptorKind::Uav,
    ];
    for kind in kinds {
        for meta in [
            &constants,
            &table,
            &resource_heap,
            &sampler_heap,
            &cbv,
            &srv,
            &uav,
        ] {
            let expected = matches!(
                (kind, meta),
                (RootDescriptorKind::Cbv, RootParamMeta::Cbv { .. })
                    | (RootDescriptorKind::Srv, RootParamMeta::Srv { .. })
                    | (RootDescriptorKind::Uav, RootParamMeta::Uav { .. })
            );
            assert_eq!(kind.matches(meta), expected);
        }
    }
}

#[test]
fn f32_to_f16_bits_handles_special_normal_and_subnormal_values() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
    assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
    assert_eq!(f32_to_f16_bits(0.5), 0x3800);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    let nan_bits = f32_to_f16_bits(f32::NAN);
    assert_eq!(nan_bits & 0x7C00, 0x7C00);
    assert_ne!(nan_bits & 0x03FF, 0);
    // Overflow to +Inf.
    assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
    // Smallest positive f16 subnormal (2^-24).
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
    // Underflow to signed zero.
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-30)), 0x0000);
    assert_eq!(f32_to_f16_bits(-(2.0f32.powi(-30))), 0x8000);
    // Round-to-nearest-even tie: 1.0 + 2^-11 ties between 0x3C00 (even) and 0x3C01 (odd).
    assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3C00);
    // 1.0 + 3 * 2^-11 ties between 0x3C01 (odd) and 0x3C02 (even).
    assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);
}

#[test]
fn f32_to_ufloat_bits_clamps_and_rounds() {
    assert_eq!(f32_to_ufloat_bits(0.0, 6), 0);
    assert_eq!(f32_to_ufloat_bits(-1.0, 6), 0);
    assert_eq!(f32_to_ufloat_bits(1.0, 6), 15 << 6);
    assert_eq!(f32_to_ufloat_bits(1.0, 5), 15 << 5);
    assert_eq!(f32_to_ufloat_bits(f32::INFINITY, 6), 0x1F << 6);
    assert_eq!(f32_to_ufloat_bits(f32::NAN, 5), (0x1F << 5) | 1);
}

#[test]
fn pack_uav_clear_texel_uint_preserves_full_precision_and_masks_channels() {
    // Values > 2^24 must be preserved bit-for-bit in R32G32B32A32Uint.
    let big = [0x0102_0304, 0xFEDC_BA98, 0xDEAD_BEEF, 0x1234_5678];
    let (bytes, len) = pack_uav_clear_texel_uint(Format::R32G32B32A32Uint, big).unwrap();
    assert_eq!(len, 16);
    assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), big[0]);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), big[1]);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), big[2]);
    assert_eq!(
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        big[3]
    );

    let (bytes, len) =
        pack_uav_clear_texel_uint(Format::R16G16Uint, [0x1_00AB, 0x2_CDEF, 0, 0]).unwrap();
    assert_eq!(len, 4);
    assert_eq!(&bytes[..4], &[0xAB, 0x00, 0xEF, 0xCD]);

    let (bytes, len) =
        pack_uav_clear_texel_uint(Format::B8G8R8A8Unorm, [0x11, 0x22, 0x33, 0x44]).unwrap();
    assert_eq!(len, 4);
    assert_eq!(&bytes[..4], &[0x33, 0x22, 0x11, 0x44]);

    let (bytes, len) = pack_uav_clear_texel_uint(Format::A8Unorm, [1, 2, 3, 0x7A]).unwrap();
    assert_eq!(len, 1);
    assert_eq!(bytes[0], 0x7A);

    let (bytes, len) =
        pack_uav_clear_texel_uint(Format::R10G10B10A2Uint, [0x3FF, 1, 2, 3]).unwrap();
    assert_eq!(len, 4);
    let packed = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(packed, 0x3FF | (1 << 10) | (2 << 20) | (3 << 30));

    // Depth, BCn, and shared-exponent formats return None.
    assert!(pack_uav_clear_texel_uint(Format::D32Float, [0; 4]).is_none());
    assert!(pack_uav_clear_texel_uint(Format::Bc1Unorm, [0; 4]).is_none());
    assert!(pack_uav_clear_texel_uint(Format::R9G9B9E5Ufloat, [0; 4]).is_none());
}

#[test]
fn pack_uav_clear_texel_float_handles_float_unorm_snorm_and_refuses_int() {
    let (bytes, len) =
        pack_uav_clear_texel_float(Format::R16G16B16A16Float, [1.0, 0.5, -2.0, 0.0]).unwrap();
    assert_eq!(len, 8);
    assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 0x3C00);
    assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 0x3800);
    assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 0xC000);
    assert_eq!(u16::from_le_bytes([bytes[6], bytes[7]]), 0x0000);

    let (bytes, len) =
        pack_uav_clear_texel_float(Format::R8G8B8A8Unorm, [0.0, 1.0, 2.0, -0.5]).unwrap();
    assert_eq!(len, 4);
    assert_eq!(&bytes[..4], &[0, 255, 255, 0]);

    let (bytes, len) =
        pack_uav_clear_texel_float(Format::B8G8R8A8Unorm, [1.0, 0.0, 0.5, 1.0]).unwrap();
    assert_eq!(len, 4);
    assert_eq!(&bytes[..4], &[128, 0, 255, 255]);

    let (bytes, len) = pack_uav_clear_texel_float(Format::R8Snorm, [-1.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(len, 1);
    assert_eq!(bytes[0] as i8, -127);

    let (bytes, len) =
        pack_uav_clear_texel_float(Format::R11G11B10Float, [1.0, 1.0, 1.0, 0.0]).unwrap();
    assert_eq!(len, 4);
    let packed = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(packed, (15 << 6) | ((15 << 6) << 11) | ((15 << 5) << 22));

    // Integer, depth, and BCn formats return None.
    assert!(pack_uav_clear_texel_float(Format::R32Uint, [0.0; 4]).is_none());
    assert!(pack_uav_clear_texel_float(Format::D24UnormS8Uint, [0.0; 4]).is_none());
    assert!(pack_uav_clear_texel_float(Format::Bc7Unorm, [0.0; 4]).is_none());
}

#[test]
fn recording_draw_diag_info_snapshots_bound_state() {
    let mut rec = Recording {
        list_type: 0,
        is_xbox: false,
        segments: Vec::new(),
        replay_log: ReplayLog::default(),
        pass_colors_scratch: Vec::new(),
        has_split_compute_segments: false,
        seal_segment_before_next_work: false,
        has_value_sync: false,
        scratch_buffers: Vec::new(),
        inline_upload_blocks: Vec::new(),
        scratch_retire_tickets: Vec::new(),
        reset_gen: 0,
        deferred_in_flight: 0,
        deferred_reset_scratch: Vec::new(),
        deferred_reset_inline: Vec::new(),
        deferred_reset_tickets: Vec::new(),
        pending_b4g4r4a4_readbacks: Vec::new(),
        pending_xbox_texture_transitions: Vec::new(),
        pending_texture_state_transitions: Vec::new(),
        pending_bop_writes: Vec::new(),
        pending_uma_copies: Vec::new(),
        pending_query_resolves: Vec::new(),
        bound_table_ranges: Vec::new(),
        closed: false,
        submitted_since_reset: false,
        in_pass: false,
        device_timeline: None,
        recording_epoch: None,
        has_recording_epoch: Arc::new(AtomicBool::new(false)),
        bound_rtvs: Vec::new(),
        bound_rtv0_dims: None,
        bound_common_area: None,
        bound_rtv0_tex_id: None,
        last_drawn_rtv0: None,
        bound_dsv: None,
        compute_root: PhaseRootState::default(),
        graphics_root: PhaseRootState::default(),
        compute_pso: None,
        compute_pso_template_id: None,
        host_active_phase: None,
        host_bound_compute_pso: None,
        compute_workgroup_size: [1, 1, 1],
        compute_pso_uses_unrooted_bda: false,
        compute_pso_uses_directly_indexed_heap: true,
        compute_pso_uses_va_translated_bda: false,
        binds_va_pipeline: false,
        compute_pso_uses_bvh_software_traversal: false,
        compute_pso_shader_digest: None,
        compute_pso_va_table_root_param: None,
        compute_pso_bvh_telemetry_root_param: None,
        recorded_rt_timestamps: Vec::new(),
        recorded_traversal_roots: Vec::new(),
        telemetry_shaders: Vec::new(),
        pending_va_table_uploads: Vec::new(),
        loop3_scans: Default::default(),
        oldest_va_table_shadow_generation: None,
        last_va_table_binding: None,
        last_shadow_safe_va_table_binding: None,
        bound_va_table_state: None,
        segment_bound_descriptor_params: HashSet::new(),
        compute_pso_uses_unguarded_psb_bitcast: false,
        compute_pso_uses_guarded_mutating_psb_bitcast: false,
        compute_pso_uses_unbounded_psb_bitcast: false,
        compute_pso_mutating_root_param_mask: 0,
        compute_pso_mutating_unknown_root: true,
        compute_pso_mutating_va_translated: false,
        compute_pso_mutating_root_const_va_pairs: Arc::from([]),
        compute_pso_mutating_root_const_shifted_vas: Arc::from([]),
        compute_pso_mutating_indirect_va_descs: Arc::from([]),
        graphics_pso: None,
        graphics_pso_uses_unrooted_bda: false,
        graphics_pso_uses_directly_indexed_heap: true,
        graphics_pso_uses_va_translated_bda: false,
        graphics_pso_va_table_root_param: None,
        graphics_pso_uses_unguarded_psb_bitcast: false,
        graphics_pso_uses_guarded_mutating_psb_bitcast: false,
        graphics_pso_uses_unbounded_psb_bitcast: false,
        graphics_pso_mutating_root_param_mask: 0,
        graphics_pso_mutating_unknown_root: true,
        graphics_pso_mutating_va_translated: false,
        diag_psb_uma_admitted_in_list: false,
        recorded_mutating_shadow_subranges: Vec::new(),
        last_shadow_generation: 0,
        last_graphics_shadow_generation: 0,
        last_ia_shadow_generation: 0,
        ia_shadow_redirected: false,
        shadow_chunks_in_indirect_state: Vec::new(),
        bound_cbv_srv_uav_heap: None,
        retained_cbv_srv_uav_heaps: Vec::new(),
        unavailable_compute_pso: None,
        unavailable_graphics_pso: None,
        skips: Default::default(),
        bound_graphics_variant: None,
        topology: None,
        raw_topology: 0,
        descriptor_heaps: Vec::new(),
        retained_compute_pipelines: Vec::new(),
        retained_graphics_pipelines: Vec::new(),
        retained_mesh_pipelines: Vec::new(),
        retained_descriptor_heaps: Vec::new(),
        uses_directly_indexed_heap: false,
        retained_root_signatures: Vec::new(),
        viewports: Vec::new(),
        scissors: Vec::new(),
        stencil_ref: None,
        blend_factor: None,
        depth_bounds: None,
        vertex_buffers: Vec::new(),
        guest_vertex_buffers: BTreeMap::new(),
        index_buffer: None,
        guest_index_buffer: None,
        last_error: None,
        last_error_op: None,
        ext_slot_131: None,
        ext_slot_132: None,
        ext_slot_131_accepted: 0,
        ext_slot_132_accepted: 0,
        local_skip_events: Vec::new(),
        local_indirect_captures: Vec::new(),
    };

    // Initially empty.
    let empty = rec.draw_diag_info("instanced", 1, 3, 1, 0, 0);
    assert_eq!(empty.kind, "instanced");
    assert_eq!(empty.ordinal, 1);
    assert_eq!(empty.count, 3);
    assert_eq!(empty.instance_count, 1);
    assert_eq!(empty.first, 0);
    assert_eq!(empty.base_vertex, 0);
    assert!(!empty.has_pipeline);
    assert!(!empty.has_root_sig);
    assert_eq!(empty.rtv_count, 0);
    assert!(!empty.has_dsv);
    assert_eq!(empty.vb_slot_mask, 0);
    assert!(!empty.has_ib);
    assert_eq!(empty.viewport_count, 0);
    assert_eq!(empty.scissor_count, 0);
    assert_eq!(empty.root_constants_count, 0);
    assert_eq!(empty.root_descriptors_count, 0);
    assert_eq!(empty.root_tables_count, 0);
    assert_eq!(empty.first_rtv_dims, None);
    assert_eq!(empty.cull, "none");
    assert!(!empty.front_ccw);
    assert!(!empty.depth_test);
    assert!(!empty.stencil_test);
    assert_eq!(empty.stencil_ref, 0);
    assert!(!empty.blend0);
    assert_eq!(empty.wmask0, 0);
    assert!(!empty.int_vfmt);
    assert_eq!(empty.vp0, None);
    assert_eq!(empty.sc0, None);
    assert_eq!(empty.rtv0_tex_id, None);

    // Populate bound state: root sig with zero params still reports has_root_sig = true.
    rec.graphics_root.bound = true;
    rec.graphics_root.constants.insert(0, vec![1, 2]);
    rec.graphics_root
        .descriptors
        .insert(1, (0x1000, 64, None, None));
    rec.graphics_root
        .descriptors
        .insert(2, (0x2000, 128, None, None));
    rec.graphics_root.tables.insert(
        3,
        BoundTable {
            heap: Arc::new(HeapEntry::empty_for_test()),
            ranges: Vec::new(),
        },
    );
    rec.bound_rtvs.push(TextureViewId::new(1, 0));
    rec.bound_rtvs.push(TextureViewId::new(2, 0));
    rec.bound_rtv0_dims = Some((3840, 2160));
    rec.bound_rtv0_tex_id = Some(TextureId::new(11, 1));
    rec.stencil_ref = Some(0x5a);
    rec.graphics_pso = Some(BoundGraphicsPso::Vertex(Arc::new(
        GraphicsPipelineTemplate::new(
            gantry_host_api::RootSignatureId::new(1, 0),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            vec![gantry_host_api::pipeline::VertexElement {
                location: 0,
                buffer_slot: 0,
                offset: 0,
                format: gantry_host_api::pipeline::VertexFormat::Uint32x2,
            }],
            Vec::new(),
            vec![gantry_host_api::pipeline::RenderTargetState {
                format: Format::R8G8B8A8Unorm,
                blend: gantry_host_api::pipeline::BlendState::alpha(),
                write_mask: gantry_host_api::pipeline::ColorWriteMask::from_bits(0x7).unwrap(),
            }],
            Some(Format::D24UnormS8Uint),
            gantry_host_api::pipeline::DepthState::default()
                .with_stencil(gantry_host_api::pipeline::StencilState::default()),
            gantry_host_api::pipeline::RasterState {
                cull: gantry_host_api::pipeline::CullMode::Back,
                front_face: gantry_host_api::pipeline::FrontFace::CounterClockwise,
                ..Default::default()
            },
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            None,
        ),
    )));
    rec.bound_dsv = Some(TextureViewId::new(3, 0));
    rec.viewports.push(Viewport {
        x: 0.0,
        y: 0.0,
        width: 3840.0,
        height: 2160.0,
        min_depth: 0.0,
        max_depth: 1.0,
    });
    rec.scissors.push(ScissorRect {
        x: 0,
        y: 0,
        width: 3840,
        height: 2160,
    });
    rec.scissors.push(ScissorRect {
        x: 0,
        y: 0,
        width: 1920,
        height: 1080,
    });
    let dummy_vb = VertexBufferView {
        buffer: BufferId::new(1, 0),
        offset: 0,
        stride: 16,
        size: 64,
    };
    rec.vertex_buffers.push((0, vec![dummy_vb, dummy_vb]));
    rec.vertex_buffers.push((5, vec![dummy_vb]));
    rec.vertex_buffers.push((32, vec![dummy_vb])); // out-of-range slot ignored
    rec.index_buffer = Some(IndexBufferView {
        buffer: BufferId::new(2, 0),
        offset: 0,
        size: 128,
        format: gantry_host_api::command::IndexFormat::Uint32,
    });

    let indexed = rec.draw_diag_info("indexed", 7, 36, 4, 12, -3);
    assert_eq!(indexed.kind, "indexed");
    assert_eq!(indexed.ordinal, 7);
    assert_eq!(indexed.count, 36);
    assert_eq!(indexed.instance_count, 4);
    assert_eq!(indexed.first, 12);
    assert_eq!(indexed.base_vertex, -3);
    assert_eq!(indexed.has_pipeline, true);
    assert!(indexed.has_root_sig);
    assert_eq!(indexed.rtv_count, 2);
    assert!(indexed.has_dsv);
    assert_eq!(indexed.vb_slot_mask, 0b10_0011);
    assert!(indexed.has_ib);
    assert_eq!(indexed.viewport_count, 1);
    assert_eq!(indexed.scissor_count, 2);
    assert_eq!(indexed.root_constants_count, 1);
    assert_eq!(indexed.root_descriptors_count, 2);
    assert_eq!(indexed.root_tables_count, 1);
    assert_eq!(indexed.first_rtv_dims, Some((3840, 2160)));
    assert_eq!(indexed.cull, "back");
    assert!(indexed.front_ccw);
    assert!(indexed.depth_test);
    assert!(indexed.stencil_test);
    assert_eq!(indexed.stencil_ref, 0x5a);
    assert!(indexed.blend0);
    assert_eq!(indexed.wmask0, 0x7);
    assert!(indexed.int_vfmt);
    assert_eq!(indexed.vp0, Some((0, 0, 3840, 2160)));
    assert_eq!(indexed.sc0, Some((0, 0, 3840, 2160)));
    assert_eq!(indexed.rtv0_tex_id, Some((1u64 << 32) | 11u64));

    let formatted = crate::trace::format_cmdlist_draw_diag(&indexed);
    assert_eq!(
        formatted,
        "[nyxia-d3d12] cmdlist_draw ordinal=7 kind=indexed count=36 instances=4 first=12 base_vertex=-3 pso=true root_sig=true rtvs=2 dsv=true vbs=0x23 ib=true vp=1 sc=2 roots={const=1,desc=2,tbl=1} cull=back front_ccw=true depth_test=true stencil_test=true stencil_ref=90 blend0=true wmask0=0x7 int_vfmt=true raw_topo=0 rtv0=3840x2160 vp0=0,0,3840x2160 sc0=0,0,3840x2160 rtv0_tex=4294967307"
    );
}

struct ReplayTestHost {
    inner: gantry_host_api::mock::MockHost,
    ops: Mutex<HashMap<CommandListId, Vec<&'static str>>>,
    live_lists: Mutex<HashSet<CommandListId>>,
    fail_draw_after_create: AtomicUsize,
    fail_next_draw: AtomicBool,
    fail_graphics_pipeline: AtomicBool,
    fail_compute_pipeline: AtomicBool,
    fail_mesh_pipeline: AtomicBool,
    /// When set, injected pipeline failures are the transient `OutOfMemory`; otherwise they are
    /// the deterministic `Unsupported` (which the single-flight cache latches).
    pipeline_failure_transient: AtomicBool,
    graphics_create_calls: AtomicUsize,
    compute_create_calls: AtomicUsize,
    mesh_create_calls: AtomicUsize,
    wait_idle_calls: AtomicUsize,
    created_count: AtomicUsize,
    destroyed_count: AtomicUsize,
    table_calls: Mutex<Vec<(CommandListId, u32, Vec<DescriptorRange>)>>,
    descriptor_heap_calls: Mutex<Vec<(CommandListId, Vec<DescriptorHeapId>)>>,
    captured_copies: Mutex<Vec<(BufferTextureCopy, Vec<u8>)>>,
    captured_readbacks: Mutex<Vec<BufferTextureCopy>>,
    captured_texture_copies: Mutex<Vec<TextureCopy>>,
    captured_depth_bounds: Mutex<Vec<(CommandListId, f32, f32)>>,
    captured_dispatches: Mutex<Vec<(CommandListId, DispatchArgs)>>,
    allow_deferred_waits: AtomicBool,
    deferred_waits: Mutex<Vec<(FenceId, u64)>>,
    import_align: Mutex<Option<u64>>,
    import_unsupported: AtomicBool,
    import_attempts: AtomicUsize,
    created_buffers: AtomicUsize,
    destroyed_buffers: AtomicUsize,
    imported_descs: Mutex<Vec<(BufferId, BufferDesc)>>,
    imported_ptrs: Mutex<Vec<(usize, u64)>>,
    captured_buffer_copies: Mutex<Vec<BufferCopy>>,
    on_copy_buffer: Mutex<Option<Box<dyn FnMut(&BufferCopy) + Send>>>,
    captured_barriers: Mutex<Vec<Barrier>>,
    fail_wait_idle: AtomicBool,
    fail_create_buffer: AtomicBool,
    lifecycle_events: Mutex<Vec<&'static str>>,
    root_descriptor_calls: Mutex<Vec<RootDescriptor>>,
    root_constant_calls: Mutex<Vec<(u32, Vec<u32>)>>,
    write_descriptor_calls: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    captured_mesh_draws: Mutex<Vec<(CommandListId, DispatchArgs)>>,
    /// Refuse direct mesh draws as a device with lower group limits does.
    refuse_mesh_groups: AtomicBool,
    features: gantry_host_api::device::Features,
}

impl ReplayTestHost {
    fn new() -> Self {
        let inner = gantry_host_api::mock::MockHost::new();
        let features = inner.features().clone();
        Self {
            inner,
            ops: Mutex::new(HashMap::new()),
            live_lists: Mutex::new(HashSet::new()),
            fail_draw_after_create: AtomicUsize::new(0),
            fail_next_draw: AtomicBool::new(false),
            fail_graphics_pipeline: AtomicBool::new(false),
            fail_compute_pipeline: AtomicBool::new(false),
            fail_mesh_pipeline: AtomicBool::new(false),
            pipeline_failure_transient: AtomicBool::new(false),
            graphics_create_calls: AtomicUsize::new(0),
            compute_create_calls: AtomicUsize::new(0),
            mesh_create_calls: AtomicUsize::new(0),
            wait_idle_calls: AtomicUsize::new(0),
            created_count: AtomicUsize::new(0),
            destroyed_count: AtomicUsize::new(0),
            table_calls: Mutex::new(Vec::new()),
            descriptor_heap_calls: Mutex::new(Vec::new()),
            captured_copies: Mutex::new(Vec::new()),
            captured_readbacks: Mutex::new(Vec::new()),
            captured_texture_copies: Mutex::new(Vec::new()),
            captured_depth_bounds: Mutex::new(Vec::new()),
            captured_dispatches: Mutex::new(Vec::new()),
            allow_deferred_waits: AtomicBool::new(false),
            deferred_waits: Mutex::new(Vec::new()),
            import_align: Mutex::new(None),
            import_unsupported: AtomicBool::new(false),
            import_attempts: AtomicUsize::new(0),
            created_buffers: AtomicUsize::new(0),
            destroyed_buffers: AtomicUsize::new(0),
            imported_descs: Mutex::new(Vec::new()),
            imported_ptrs: Mutex::new(Vec::new()),
            captured_buffer_copies: Mutex::new(Vec::new()),
            on_copy_buffer: Mutex::new(None),
            captured_barriers: Mutex::new(Vec::new()),
            fail_wait_idle: AtomicBool::new(false),
            fail_create_buffer: AtomicBool::new(false),
            lifecycle_events: Mutex::new(Vec::new()),
            root_descriptor_calls: Mutex::new(Vec::new()),
            root_constant_calls: Mutex::new(Vec::new()),
            write_descriptor_calls: Mutex::new(Vec::new()),
            captured_mesh_draws: Mutex::new(Vec::new()),
            refuse_mesh_groups: AtomicBool::new(false),
            features,
        }
    }

    /// The injected pipeline-create failure: transient `OutOfMemory` or deterministic
    /// `Unsupported(what)`.
    fn pipeline_failure(&self, what: &'static str) -> GpuError {
        if self.pipeline_failure_transient.load(Ordering::Relaxed) {
            GpuError::OutOfMemory
        } else {
            GpuError::Unsupported(what)
        }
    }

    fn with_dynamic_om_features(mut self) -> Self {
        self.features.blend_factor = true;
        self.features.stencil_reference = true;
        self.features.depth_bounds = true;
        self
    }

    fn with_depth_bounds_feature(mut self, enabled: bool) -> Self {
        self.features.depth_bounds = enabled;
        self
    }

    fn with_max_buffer_bytes(mut self, max_buffer_bytes: u64) -> Self {
        self.features.max_buffer_bytes = max_buffer_bytes;
        self
    }

    fn record(&self, list: CommandListId, op: &'static str) {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(list)
            .or_default()
            .push(op);
    }

    fn ops_for(&self, list: CommandListId) -> Vec<&'static str> {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&list)
            .cloned()
            .unwrap_or_default()
    }

    fn live_count(&self) -> usize {
        self.live_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }
}

impl HostGpu for ReplayTestHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.created_buffers.fetch_add(1, Ordering::Relaxed);
        if self.fail_create_buffer.load(Ordering::Acquire) {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroyed_buffers.fetch_add(1, Ordering::Relaxed);
        self.lifecycle_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push("destroy_buffer");
        self.inner.destroy_buffer(buffer);
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        *self.import_align.lock().unwrap_or_else(|p| p.into_inner())
    }
    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        self.import_attempts.fetch_add(1, Ordering::Relaxed);
        if self.import_unsupported.load(Ordering::Relaxed) {
            return Err(GpuError::Unsupported("external host memory unsupported"));
        }
        let id = if self
            .import_align
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
        {
            self.inner.create_buffer(desc)?
        } else {
            // SAFETY: Forwarded to `MockHost` which validates and tracks buffers for tests.
            unsafe { self.inner.import_host_buffer(desc, host_ptr) }?
        };
        self.imported_descs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((id, *desc));
        self.imported_ptrs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((host_ptr, desc.size));
        Ok(id)
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: TextureId,
    ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)?;
        self.write_descriptor_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((heap, first, descriptors.to_vec()));
        Ok(())
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.graphics_create_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_graphics_pipeline.load(Ordering::Relaxed) {
            return Err(self.pipeline_failure("synthetic graphics pipeline failure"));
        }
        self.inner.create_graphics_pipeline(desc)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.graphics_create_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_graphics_pipeline.load(Ordering::Relaxed) {
            return Err(self.pipeline_failure("synthetic graphics pipeline failure"));
        }
        self.inner.create_graphics_pipeline_ex(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.compute_create_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_compute_pipeline.load(Ordering::Relaxed) {
            return Err(self.pipeline_failure("synthetic compute pipeline failure"));
        }
        self.inner.create_compute_pipeline(desc)
    }
    fn create_mesh_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::MeshPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.mesh_create_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_mesh_pipeline.load(Ordering::Relaxed) {
            return Err(self.pipeline_failure("synthetic mesh pipeline failure"));
        }
        // The mock has no mesh pipelines: back the handle with an equivalent plain pipeline.
        self.inner
            .create_graphics_pipeline(&gantry_host_api::pipeline::GraphicsPipelineDesc {
                root_signature: desc.root_signature,
                vertex: gantry_host_api::pipeline::ShaderDesc::new(
                    gantry_host_api::pipeline::ShaderStage::Vertex,
                    desc.mesh.code,
                    "main",
                ),
                fragment: desc.fragment,
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: desc.render_targets,
                depth_format: desc.depth_format,
                depth: desc.depth,
                raster: desc.raster,
                sample_count: desc.sample_count,
            })
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = self.inner.create_command_list(kind)?;
        self.created_count.fetch_add(1, Ordering::Relaxed);
        self.live_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id);
        Ok(id)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        if self
            .live_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list)
        {
            self.destroyed_count.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.ops
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)?;
        self.captured_barriers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(barriers);
        self.record(list, "barriers");
        Ok(())
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)?;
        self.captured_buffer_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(*copy);
        let mut hook = self
            .on_copy_buffer
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(cb) = hook.as_mut() {
            cb(copy);
        }
        drop(hook);
        self.record(list, "copy_buffer");
        Ok(())
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)?;
        self.captured_texture_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(*copy);
        self.record(list, "copy_texture");
        Ok(())
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        let sz = self.inner.buffer_desc(copy.buffer)?.size;
        let mut data = vec![0u8; sz as usize];
        let mut mapped = self.inner.map_buffer(copy.buffer, 0, sz)?;
        mapped.read(0, &mut data)?;
        self.inner.unmap_buffer(mapped);
        self.inner.copy_buffer_to_texture(list, copy)?;
        self.captured_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((*copy, data));
        self.record(list, "copy_buffer_to_texture");
        Ok(())
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)?;
        self.captured_readbacks
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(*copy);
        self.record(list, "copy_texture_to_buffer");
        Ok(())
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)?;
        self.record(list, "clear_render_target");
        Ok(())
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)?;
        self.record(list, "clear_depth_stencil");
        Ok(())
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)?;
        self.record(list, "begin_render_pass");
        Ok(())
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)?;
        self.record(list, "end_render_pass");
        Ok(())
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)?;
        self.record(list, "set_viewports");
        Ok(())
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)?;
        self.record(list, "set_scissors");
        Ok(())
    }
    fn set_blend_factor(&self, list: CommandListId, _factor: [f32; 4]) -> GpuResult<()> {
        if !self.features.blend_factor {
            return Err(GpuError::Unsupported("blend factor"));
        }
        self.record(list, "set_blend_factor");
        Ok(())
    }
    fn set_stencil_reference(&self, list: CommandListId, _reference: u32) -> GpuResult<()> {
        if !self.features.stencil_reference {
            return Err(GpuError::Unsupported("stencil reference"));
        }
        self.record(list, "set_stencil_reference");
        Ok(())
    }
    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        if !self.features.depth_bounds {
            return Err(GpuError::Unsupported("depth bounds"));
        }
        gantry_host_api::pipeline::check_depth_bounds_range(min_depth, max_depth)?;
        self.captured_depth_bounds
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((list, min_depth, max_depth));
        self.record(list, "set_depth_bounds");
        Ok(())
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        if !self.features.descriptor_heap_roots {
            return Err(GpuError::Unsupported("descriptor heap roots"));
        }
        self.descriptor_heap_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((list, heaps.to_vec()));
        Ok(())
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)?;
        self.record(list, "bind_graphics_pipeline");
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)?;
        self.record(list, "bind_compute_pipeline");
        Ok(())
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)?;
        self.root_constant_calls
            .lock()
            .unwrap()
            .push((constants.parameter, constants.data.to_vec()));
        self.record(list, "set_root_constants");
        Ok(())
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)?;
        self.root_descriptor_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(descriptor);
        self.record(list, "set_root_descriptor");
        Ok(())
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)?;
        self.table_calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((list, table.parameter, table.ranges.to_vec()));
        self.record(list, "set_descriptor_table");
        Ok(())
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)?;
        self.record(list, "set_vertex_buffers");
        Ok(())
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)?;
        self.record(list, "set_index_buffer");
        Ok(())
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        let _ = self.fail_draw_after_create.load(Ordering::Relaxed);
        if self.fail_next_draw.swap(false, Ordering::Relaxed) {
            return Err(GpuError::InvalidArgument("injected replay draw failure"));
        }
        self.inner.draw(list, args)?;
        self.record(list, "draw");
        Ok(())
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)?;
        self.record(list, "draw_indexed");
        Ok(())
    }
    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        if self.refuse_mesh_groups.load(Ordering::Relaxed) {
            return Err(GpuError::Unsupported("mesh group count"));
        }
        self.captured_mesh_draws.lock().unwrap().push((list, args));
        self.record(list, "draw_mesh_tasks");
        Ok(())
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)?;
        self.captured_dispatches.lock().unwrap().push((list, args));
        self.record(list, "dispatch");
        Ok(())
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn signal_fence(&self, fence: gantry_host_api::FenceId, value: u64) -> GpuResult<()> {
        self.inner.signal_fence(fence, value)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        if self.allow_deferred_waits.load(Ordering::Acquire)
            && let Some(wait) = desc.wait
            && self.inner.fence_value(wait.fence).unwrap_or(0) < wait.value
        {
            self.deferred_waits
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((wait.fence, wait.value));
            return Ok(());
        }
        let r = self.inner.submit(desc);
        if r.is_ok()
            && let Some(sig) = desc.signal
        {
            self.deferred_waits
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .retain(|&(f, v)| !(f == sig.fence && sig.value >= v));
        }
        r
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        assert!(
            self.deferred_waits
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "deadlock: wait_idle called with unsatisfied cross-queue wait"
        );
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        self.lifecycle_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push("wait_idle");
        if self.fail_wait_idle.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

#[test]
fn materialize_replay_empty_and_unclosed_command_list() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cl = new_command_list(
        host_dyn,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create command list");
    assert_eq!(host.created_count.load(Ordering::Relaxed), 1);

    // Unclosed list fails replay cleanly without allocating a new handle.
    assert!(matches!(
        cl.state.materialize_replay_segments(),
        Err(GpuError::InvalidArgument("command list is not closed"))
    ));
    assert_eq!(host.created_count.load(Ordering::Relaxed), 1);

    // Closed empty list materializes a fresh empty one-shot command list (never aliases orig).
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
    let orig = cl.state.collect_closed_segments().expect("closed")[0];
    let replay = cl
        .state
        .materialize_replay_segments()
        .expect("empty replay succeeds");
    assert_eq!(replay.len(), 1);
    assert_ne!(replay[0], orig);
    assert!(host.ops_for(replay[0]).is_empty());
    assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
    for id in replay {
        host.destroy_command_list(id);
    }
    assert_eq!(host.live_count(), 1);

    drop(cl);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn materialize_replay_copies_ops_and_cleans_up_on_error_and_reset() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create command list");

    // Record a draw via a real pipeline + RTV so host validates every op.
    let rt_tex = host
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rt tex");
    let rt_view = host
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            rt_tex,
            Format::R8G8B8A8Unorm,
        ))
        .expect("rt view");
    let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
    let rtv_heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(rtv_storage)),
        vec![CpuDescriptorSlot::Rtv {
            view: rt_view,
            texture: rt_tex,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let vs_words = Arc::new(vec![0u32; 1]);
    let ps_words = Arc::new(vec![0u32; 1]);
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        vs_words,
        ps_words,
        Vec::new(),
        Vec::new(),
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            Format::R8G8B8A8Unorm,
        )],
        None,
        gantry_host_api::pipeline::DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    );
    let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);

    let clear = [0.25f32, 0.5, 0.75, 1.0];
    let vp = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let sc = D3D12_RECT {
        left: 0,
        top: 0,
        right: 16,
        bottom: 16,
    };
    unsafe {
        cmd_clear_render_target_view(cl.as_void_ptr(), rtv_cpu, &clear, 0, std::ptr::null());
        cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
        cmd_rs_set_viewports(cl.as_void_ptr(), 1, &vp);
        cmd_rs_set_scissor_rects(cl.as_void_ptr(), 1, &sc);
        cmd_om_set_render_targets(cl.as_void_ptr(), 1, &rtv_cpu, 0, std::ptr::null());
        cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
        assert_eq!(cmd_close(cl.as_void_ptr()), S_OK);
    }

    let orig = cl.state.collect_closed_segments().expect("closed")[0];
    let orig_ops = host.ops_for(orig);
    assert!(orig_ops.contains(&"clear_render_target"));
    assert!(orig_ops.contains(&"bind_graphics_pipeline"));
    assert!(orig_ops.contains(&"begin_render_pass"));
    assert!(orig_ops.contains(&"draw"));
    assert!(orig_ops.contains(&"end_render_pass"));

    // Replay failure destroys the freshly created replay handle cleanly.
    host.fail_next_draw.store(true, Ordering::Relaxed);
    let err = cl
        .state
        .materialize_replay_segments()
        .expect_err("injected draw failure must abort replay");
    assert!(matches!(err, GpuError::InvalidArgument(_)));
    assert_eq!(host.live_count(), 1, "failed replay must not leak handles");

    // Successful replay creates a distinct handle with the exact same op sequence.
    let replay = cl
        .state
        .materialize_replay_segments()
        .expect("replay succeeds");
    assert_eq!(replay.len(), 1);
    assert_ne!(replay[0], orig);
    assert_eq!(host.ops_for(replay[0]), orig_ops);
    assert_eq!(host.live_count(), 2);

    for id in replay {
        host.destroy_command_list(id);
    }
    assert_eq!(host.live_count(), 1);

    // Reset clears replay_ops without forcing wait_idle when no scratch buffers exist.
    let wait_before = host.wait_idle_calls.load(Ordering::Relaxed);
    assert_eq!(
        unsafe { cmd_reset(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), wait_before);
    assert_eq!(host.live_count(), 1);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
    let orig_after_reset = cl.state.collect_closed_segments().expect("closed")[0];
    let post_reset_replay = cl
        .state
        .materialize_replay_segments()
        .expect("post-reset empty replay");
    assert_eq!(post_reset_replay.len(), 1);
    assert_ne!(post_reset_replay[0], orig_after_reset);
    assert!(host.ops_for(post_reset_replay[0]).is_empty());
    for id in post_reset_replay {
        host.destroy_command_list(id);
    }
    assert_eq!(host.live_count(), 1);

    drop(cl);
    assert_eq!(host.live_count(), 0);
}

#[test]
fn set_root_descriptor_table_coalesces_multi_range_graphics_and_compute() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());

    let srv_ranges = vec![
        gantry_host_api::pipeline::TableRange::new(DescriptorKind::ConstantBufferView, 2),
        gantry_host_api::pipeline::TableRange::new(DescriptorKind::ShaderResourceView, 3),
        gantry_host_api::pipeline::TableRange::new(DescriptorKind::UnorderedAccessView, 1),
    ];
    let rs_meta = crate::root_sig::NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: srv_ranges,
        }],
        static_samplers: Vec::new(),
    };
    let rs_id =
        crate::root_sig_host::create_on_host(&rs_meta, &*host_dyn).expect("create root sig");
    let rs_obj = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        rs_meta.parameters,
        rs_meta.static_samplers,
    );

    let host_heap = host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("host heap");
    let (storage, _) = crate::heap::try_alloc_descriptor_heap_storage(16).expect("storage");
    let srv_heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Empty; 16],
    )
    .expect("srv heap");
    let start_slot = 3u32;
    let gpu_handle = crate::heap::encode_gpu_handle(srv_heap.state.heap_id, start_slot);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("new command list");

    // Graphics table binding records 1 contiguous DescriptorRange(start_slot, 6).
    unsafe {
        cmd_set_graphics_root_signature(cl.as_void_ptr(), rs_obj.as_void_ptr());
        cmd_set_graphics_root_descriptor_table(cl.as_void_ptr(), 0, gpu_handle);
        cmd_set_compute_root_signature(cl.as_void_ptr(), rs_obj.as_void_ptr());
        cmd_set_compute_root_descriptor_table(cl.as_void_ptr(), 0, gpu_handle);
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        let g_bound = rec.graphics_root.tables.get(&0).expect("graphics table 0");
        assert_eq!(g_bound.ranges, vec![DescriptorRange::new(host_heap, 3, 6)]);
        let c_bound = rec.compute_root.tables.get(&0).expect("compute table 0");
        assert_eq!(c_bound.ranges, vec![DescriptorRange::new(host_heap, 3, 6)]);

        // Flushing graphics and compute root state submits the single coalesced range.
        let cmd = rec.segments[0].id.expect("segment id");
        rec.graphics_root
            .replay(&*host_dyn, cmd, "graphics", None)
            .expect("flush graphics root");
        rec.compute_root
            .replay(&*host_dyn, cmd, "compute", None)
            .expect("flush compute root");
    }
    let calls = host.table_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].1, 0);
    assert_eq!(calls[0].2, vec![DescriptorRange::new(host_heap, 3, 6)]);
    assert_eq!(calls[1].1, 0);
    assert_eq!(calls[1].2, vec![DescriptorRange::new(host_heap, 3, 6)]);

    drop(cl);
    drop(rs_obj);
    drop(srv_heap);
}

#[test]
fn decode_subresource_multi_plane_and_buffer_copy_aspect() {
    // 2 mips * 4 layers = 8 subresources per plane.
    for layer in 0..4u32 {
        for mip in 0..2u32 {
            let p0 = mip + layer * 2;
            let p1 = p0 + 8;
            assert_eq!(decode_d3d12_subresource(p0, 2, 4), (mip, layer));
            assert_eq!(decode_d3d12_subresource(p1, 2, 4), (mip, layer));
            assert_eq!(decode_d3d12_plane(p0, 2, 4), 0);
            assert_eq!(decode_d3d12_plane(p1, 2, 4), 1);
        }
    }
    let rd = crate::types::D3D12_RESOURCE_DESC {
        dimension: crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 4,
        mip_levels: 2,
        format: crate::types::DXGI_FORMAT_R32G8X24_TYPELESS,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: crate::types::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    let tex_id = TextureId::new(7, 0);
    for fmt in [Format::D32FloatS8Uint, Format::D24UnormS8Uint] {
        let p0_buf = single_texture_subresource(tex_id, fmt, &rd, 5, true);
        assert_eq!(p0_buf.subresource.aspect, TextureAspect::Depth);
        assert_eq!(
            (p0_buf.subresource.base_mip, p0_buf.subresource.base_layer),
            (1, 2)
        );
        let p1_buf = single_texture_subresource(tex_id, fmt, &rd, 11, true);
        assert_eq!(p1_buf.subresource.aspect, TextureAspect::Stencil);
        assert_eq!(
            (p1_buf.subresource.base_mip, p1_buf.subresource.base_layer),
            (1, 1)
        );
        let p1_tex = single_texture_subresource(tex_id, fmt, &rd, 11, false);
        assert_eq!(p1_tex.subresource.aspect, TextureAspect::DepthStencil);
        assert_eq!(
            (p1_tex.subresource.base_mip, p1_tex.subresource.base_layer),
            (1, 1)
        );
    }
    // Single-aspect depth keeps Depth even for buffer copies.
    let d32_buf = single_texture_subresource(tex_id, Format::D32Float, &rd, 3, true);
    assert_eq!(d32_buf.subresource.aspect, TextureAspect::Depth);
    assert_eq!(
        (d32_buf.subresource.base_mip, d32_buf.subresource.base_layer),
        (1, 1)
    );
}

#[test]
fn copy_texture_region_b4g4r4a4_unpacks_to_b8g8r8a8() {
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_COPY_LOCATION_UNION,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };
    use gantry_host_api::resource::{TextureDesc, TextureUsage};

    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let tracker = UploadTracker::default();

    // Create 2x2 B4G4R4A4_UNORM destination texture backed by B8G8R8A8Unorm.
    let tex_id = dyn_host
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::B8G8R8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let tex_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 2,
        height: 2,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: 0,
    };
    let dst_res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::B8G8R8A8Unorm,
        },
        tex_rd,
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );

    // Create upload buffer with 2 rows (row_pitch = 256):
    // row 0: [0x0000, 0xFFFF], row 1: [0x0F00, 0xF841]
    let buf_size = 512u64;
    let buf_id = dyn_host
        .create_buffer(
            &BufferDesc::new(
                buf_size,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    {
        let mut m = dyn_host.map_buffer(buf_id, 0, buf_size).unwrap();
        let mut row0 = Vec::new();
        row0.extend_from_slice(&0x0000u16.to_le_bytes());
        row0.extend_from_slice(&0xFFFFu16.to_le_bytes());
        let mut row1 = Vec::new();
        row1.extend_from_slice(&0x0F00u16.to_le_bytes());
        row1.extend_from_slice(&0xF841u16.to_le_bytes());
        m.write(0, &row0).unwrap();
        m.write(256, &row1).unwrap();
        dyn_host.unmap_buffer(m);
    }
    let buf_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: buf_size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let src_res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Buffer(buf_id),
        buf_rd,
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        0,
        MemoryClass::Upload,
        0x1000,
        &tracker,
    );

    let desc_reg = Arc::new(DescriptorRegistry::default());
    let buf_reg = Arc::new(BufferAddressRegistry::default());
    let list = new_command_list(
        Arc::clone(&dyn_host),
        desc_reg,
        buf_reg,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();

    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: dst_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: src_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_B4G4R4A4_UNORM,
                width: 2,
                height: 2,
                depth: 1,
                row_pitch: 256,
            },
        },
    };
    unsafe {
        cmd_copy_texture_region(
            list.as_void_ptr(),
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
        );
    }

    let captured = host.captured_copies.lock().unwrap();
    assert_eq!(captured.len(), 1);
    let (copy, data) = &captured[0];
    assert_ne!(copy.buffer, buf_id);
    assert_eq!(copy.row_pitch, 256);
    assert_eq!(copy.extent, Extent3::texture_2d(2, 2));
    // Row 0: 0x0000 -> [0,0,0,0], 0xFFFF -> [255,255,255,255]
    assert_eq!(&data[0..8], &[0, 0, 0, 0, 255, 255, 255, 255]);
    // Row 1: 0x0F00 -> [0,0,255,0], 0xF841 -> [17,68,136,255]
    assert_eq!(&data[256..264], &[0, 0, 255, 0, 17, 68, 136, 255]);
}

#[test]
fn copy_texture_region_b4g4r4a4_readback_repacks_with_wide_pitch_and_box() {
    use crate::queue::new_command_queue;
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_TEXTURE_COPY_LOCATION_UNION, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };
    use gantry_host_api::resource::{TextureDesc, TextureUsage};

    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let tracker = UploadTracker::default();

    // 4x2 B4G4R4A4_UNORM texture backed by B8G8R8A8Unorm.
    let tex_id = dyn_host
        .create_texture(&TextureDesc::texture_2d(
            4,
            2,
            Format::B8G8R8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let tex_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 4,
        height: 2,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: 0,
    };
    let tex_res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::B8G8R8A8Unorm,
        },
        tex_rd,
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );

    // Upload 2x2 sub-rect into texture at (1, 0, 0).
    let expected_texels: [u16; 4] = [0x000F, 0x00F0, 0x0F00, 0xF841];
    let upload_size = 512u64;
    let upload_id = dyn_host
        .create_buffer(
            &BufferDesc::new(
                upload_size,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    {
        let mut m = dyn_host.map_buffer(upload_id, 0, upload_size).unwrap();
        let mut r0 = Vec::new();
        r0.extend_from_slice(&expected_texels[0].to_le_bytes());
        r0.extend_from_slice(&expected_texels[1].to_le_bytes());
        let mut r1 = Vec::new();
        r1.extend_from_slice(&expected_texels[2].to_le_bytes());
        r1.extend_from_slice(&expected_texels[3].to_le_bytes());
        m.write(0, &r0).unwrap();
        m.write(256, &r1).unwrap();
        dyn_host.unmap_buffer(m);
    }
    let buf_rd = |sz: u64| D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: sz,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let upload_res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Buffer(upload_id),
        buf_rd(upload_size),
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        0,
        MemoryClass::Upload,
        0x2000,
        &tracker,
    );

    // Readback buffer with non-zero offset (256) and wide row_pitch (512).
    let readback_size = 1024u64;
    let readback_id = dyn_host
        .create_buffer(
            &BufferDesc::new(
                readback_size,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let sentinel = vec![0xAAu8; readback_size as usize];
    {
        let mut m = dyn_host.map_buffer(readback_id, 0, readback_size).unwrap();
        m.write(0, &sentinel).unwrap();
        dyn_host.unmap_buffer(m);
    }
    let readback_res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Buffer(readback_id),
        buf_rd(readback_size),
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        },
        0,
        MemoryClass::Readback,
        0x4000,
        &tracker,
    );

    let desc_reg = Arc::new(DescriptorRegistry::default());
    let buf_reg = Arc::new(BufferAddressRegistry::default());
    let list = new_command_list(
        Arc::clone(&dyn_host),
        desc_reg,
        buf_reg,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();

    // 1. Upload 2x2 B4G4R4A4 -> texture at (1, 0, 0).
    let tex_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: tex_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    let upload_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: upload_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_B4G4R4A4_UNORM,
                width: 2,
                height: 2,
                depth: 1,
                row_pitch: 256,
            },
        },
    };
    unsafe {
        cmd_copy_texture_region(
            list.as_void_ptr(),
            &tex_loc,
            1,
            0,
            0,
            &upload_loc,
            std::ptr::null(),
        );
    }

    // 2. Readback src_box=(1,0,0)..(3,2,1) -> readback buffer (offset=256, row_pitch=512).
    let readback_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: readback_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 256,
                format: DXGI_FORMAT_B4G4R4A4_UNORM,
                width: 2,
                height: 2,
                depth: 1,
                row_pitch: 512,
            },
        },
    };
    let src_box = D3D12_BOX {
        left: 1,
        top: 0,
        front: 0,
        right: 3,
        bottom: 2,
        back: 1,
    };
    unsafe {
        cmd_copy_texture_region(
            list.as_void_ptr(),
            &readback_loc,
            0,
            0,
            0,
            &tex_loc,
            &src_box,
        );
    }

    // Simulate GPU transferring the unpacked BGRA8 rows into the staging readback buffer.
    let unpacked_rows = host.captured_copies.lock().unwrap()[0].1.clone();
    let rb_copy = host.captured_readbacks.lock().unwrap()[0];
    assert_ne!(rb_copy.buffer, readback_id);
    assert_eq!(rb_copy.row_pitch, 256);
    assert_eq!(rb_copy.extent, Extent3::texture_2d(2, 2));
    assert_eq!(rb_copy.texture.offset, Offset3::new(1, 0, 0));
    {
        let mut m = dyn_host
            .map_buffer(rb_copy.buffer, 0, unpacked_rows.len() as u64)
            .unwrap();
        m.write(0, &unpacked_rows).unwrap();
        dyn_host.unmap_buffer(m);
    }

    // Close and execute through ID3D12CommandQueue::ExecuteCommandLists WITHOUT blocking
    // on `wait_idle()`, even with a pre-enqueued cross-queue `Wait(fence, 1)` on queue B.
    use crate::fence::new_fence;
    let fence_id = dyn_host.create_fence(0).unwrap();
    let fence = new_fence(Arc::clone(&dyn_host), fence_id, 0, None);
    let queue_a = new_command_queue(
        Arc::clone(&dyn_host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        },
    );
    let queue_b = new_command_queue(
        Arc::clone(&dyn_host),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        },
    );

    // Persistently map readback buffer BEFORE ExecuteCommandLists.
    let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*readback_res.vtbl).map)(
                readback_res.as_void_ptr(),
                0,
                std::ptr::null(),
                &mut mapped_ptr,
            )
        },
        S_OK
    );
    assert!(!mapped_ptr.is_null());

    // Pre-enqueue cross-queue Wait(fence, 1) on queue B (modeling real VkHost timeline
    // semantics where Wait may be submitted before the producer Signal). If ExecuteCommandLists
    // calls wait_idle() while this wait is unsatisfied, ReplayTestHost::wait_idle panics.
    host.allow_deferred_waits.store(true, Ordering::Release);
    assert_eq!(
        unsafe { ((*queue_b.vtbl).wait)(queue_b.as_void_ptr(), fence.as_void_ptr(), 1) },
        S_OK
    );
    assert_eq!(host.deferred_waits.lock().unwrap().len(), 1);

    // Execute producer command list on queue A: must NOT call wait_idle().
    assert_eq!(unsafe { ((*list.vtbl).close)(list.as_void_ptr()) }, S_OK);
    let lists = [list.as_void_ptr()];
    unsafe {
        ((*queue_a.vtbl).execute_command_lists)(queue_a.as_void_ptr(), 1, lists.as_ptr());
    }
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);

    // Signal fence on queue A, then observe completion through GetCompletedValue. As on a GPU
    // the value does not appear with the call: it follows the repacked rows.
    assert_eq!(
        unsafe { ((*queue_a.vtbl).signal)(queue_a.as_void_ptr(), fence.as_void_ptr(), 1) },
        S_OK
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while unsafe { ((*fence.vtbl).get_completed_value)(fence.as_void_ptr()) } < 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "fence value never appeared"
        );
        std::thread::yield_now();
    }
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);

    // Verify repacked 2 B/texel output is visible through BOTH the persistently mapped
    // shadow pointer and the underlying host readback buffer.
    let mapped_slice =
        unsafe { std::slice::from_raw_parts(mapped_ptr as *const u8, readback_size as usize) };
    assert_eq!(
        u16::from_le_bytes([mapped_slice[256], mapped_slice[257]]),
        expected_texels[0]
    );
    assert_eq!(
        u16::from_le_bytes([mapped_slice[258], mapped_slice[259]]),
        expected_texels[1]
    );
    assert_eq!(
        u16::from_le_bytes([mapped_slice[768], mapped_slice[769]]),
        expected_texels[2]
    );
    assert_eq!(
        u16::from_le_bytes([mapped_slice[770], mapped_slice[771]]),
        expected_texels[3]
    );
    unsafe {
        ((*readback_res.vtbl).unmap)(readback_res.as_void_ptr(), 0, std::ptr::null());
    }

    let mut out = vec![0u8; readback_size as usize];
    {
        let mut m = dyn_host.map_buffer(readback_id, 0, readback_size).unwrap();
        m.read(0, &mut out).unwrap();
        dyn_host.unmap_buffer(m);
    }
    assert_eq!(u16::from_le_bytes([out[256], out[257]]), expected_texels[0]);
    assert_eq!(u16::from_le_bytes([out[258], out[259]]), expected_texels[1]);
    assert_eq!(u16::from_le_bytes([out[768], out[769]]), expected_texels[2]);
    assert_eq!(u16::from_le_bytes([out[770], out[771]]), expected_texels[3]);
    assert!(out[..256].iter().all(|&b| b == 0xAA));
    assert!(out[260..768].iter().all(|&b| b == 0xAA));
    assert!(out[772..].iter().all(|&b| b == 0xAA));
}

#[test]
fn xbox_cmdlist_uma_auto_imports_ib_vb_and_root_descriptors() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT,
    };

    const PAGE: usize = 4096;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;

    struct TrackingPin {
        events: Arc<Mutex<Vec<&'static str>>>,
        drop_count: Arc<AtomicUsize>,
    }
    impl GuestMemoryPin for TrackingPin {}
    impl Drop for TrackingPin {
        fn drop(&mut self) {
            self.drop_count.fetch_add(1, Ordering::Relaxed);
            self.events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push("pin_drop");
        }
    }
    struct TrackingPinner {
        events: Arc<Mutex<Vec<&'static str>>>,
        drop_count: Arc<AtomicUsize>,
        pin_count: AtomicUsize,
    }
    impl GuestMemoryPinner for TrackingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_count.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(TrackingPin {
                events: Arc::clone(&self.events),
                drop_count: Arc::clone(&self.drop_count),
            }))
        }
    }

    // Back the synthetic guest VA with real aligned readable memory so any host backend
    // checking readability works cleanly.
    let backing = vec![0u8; PAGE * 2];
    let base_va = (backing.as_ptr() as usize + PAGE - 1) & !(PAGE - 1);
    let base_va_u64 = base_va as u64;
    let unmapped_va = 0x0000_07FF_0000_0000u64;
    let uncommitted_va = base_va_u64 + 0x10_0000;
    let unreadable_va = base_va_u64 + 0x20_0000;

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        if (base_va_u64..base_va_u64 + PAGE as u64).contains(&va) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: PAGE,
                region_base: base_va,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if va == uncommitted_va {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE,
                region_base: addr,
                region_size: PAGE,
                committed: false,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if va == unreadable_va {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE,
                region_base: addr,
                region_size: PAGE,
                committed: true,
                protection: PAGE_NOACCESS,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(PAGE as u64);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let events = Arc::new(Mutex::new(Vec::new()));
    let pin_drops = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(TrackingPinner {
        events: Arc::clone(&events),
        drop_count: Arc::clone(&pin_drops),
        pin_count: AtomicUsize::new(0),
    });
    let pinner_dyn: Arc<dyn GuestMemoryPinner> = pinner.clone();

    let uma = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Some(Arc::clone(&query)),
        Some(Arc::clone(&pinner_dyn)),
        true,
    ));

    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");

    // Set up a minimal graphics pipeline + root signature so DrawIndexedInstanced executes.
    let rt_tex = host_dyn
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rt tex");
    let rt_view = host_dyn
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            rt_tex,
            Format::R8G8B8A8Unorm,
        ))
        .expect("rt view");
    let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
    let rtv_heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(rtv_storage)),
        vec![CpuDescriptorSlot::Rtv {
            view: rt_view,
            texture: rt_tex,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };
    let rs_id = host_dyn
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
        ]))
        .expect("rs");
    let rs = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
        ],
        Vec::new(),
    );
    let vs_words = Arc::new(vec![0u32; 1]);
    let ps_words = Arc::new(vec![0u32; 1]);
    let cs_words = vec![0u32; 1];
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        vs_words,
        ps_words,
        Vec::new(),
        Vec::new(),
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            Format::R8G8B8A8Unorm,
        )],
        None,
        gantry_host_api::pipeline::DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    );
    let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);
    let cs_pipe = host_dyn
        .create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
            rs_id,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&cs_words),
                "main",
            ),
        ))
        .expect("cs pipe");
    let cs_pso = crate::pipeline::new_compute_pipeline(Arc::clone(&host_dyn), cs_pipe);

    // Bind a raw committed Xbox UMA guest VA as index buffer, vertex buffer, and root views.
    let vp = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let sc = D3D12_RECT {
        left: 0,
        top: 0,
        right: 16,
        bottom: 16,
    };
    let ib_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + 64,
        size_in_bytes: 12,
        format: DXGI_FORMAT_R16_UINT,
    };
    let vb_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + 128,
        size_in_bytes: 48,
        stride_in_bytes: 16,
    };
    let cl_ptr = cl.as_void_ptr();
    let xvt = unsafe { &*(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    let xvt = unsafe { &**xvt };
    unsafe {
        (xvt.set_pipeline_state)(cl_ptr, pso.as_void_ptr());
        (xvt.rs_set_viewports)(cl_ptr, 1, &vp);
        (xvt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.set_compute_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
        (xvt.ia_set_primitive_topology)(cl_ptr, 4); // TRIANGLELIST
        (xvt.ia_set_index_buffer)(cl_ptr, &ib_view);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb_view);
        (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, base_va_u64 + 256);
        (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, base_va_u64 + 512);
        (xvt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
        (xvt.set_pipeline_state)(cl_ptr, cs_pso.as_void_ptr());
        (xvt.dispatch)(cl_ptr, 1, 1, 1);
    }

    // Verify the region was imported once with all required buffer usages and Upload memory.
    assert_eq!(pinner.pin_count.load(Ordering::Relaxed), 1);
    let imported = host.imported_descs.lock().unwrap().clone();
    assert_eq!(imported.len(), 1);
    let (imported_id, imported_desc) = imported[0];
    assert_eq!(imported_desc.size, PAGE as u64);
    assert_eq!(imported_desc.memory, MemoryClass::Upload);
    assert!(imported_desc.usage.copy_source);
    assert!(imported_desc.usage.copy_dest);
    assert!(imported_desc.usage.vertex);
    assert!(imported_desc.usage.index);
    assert!(imported_desc.usage.constant);
    assert!(imported_desc.usage.shader_read);
    assert!(imported_desc.usage.unordered_access);
    assert!(imported_desc.usage.indirect);

    // Verify IB, VB, and both root descriptors resolved to the imported buffer.
    let expected_bda = host_dyn.buffer_address(imported_id).expect("bda");
    {
        let rec = cl.state.recording.lock().unwrap();
        let bound_ib = rec.index_buffer.expect("index buffer bound");
        assert_eq!(bound_ib.buffer, imported_id);
        assert_eq!(bound_ib.offset, 64);
        assert_eq!(bound_ib.size, 12);
        let (_, vbs) = rec
            .vertex_buffers
            .iter()
            .find(|(s, _)| *s == 0)
            .expect("vb slot 0 bound");
        assert_eq!(vbs[0].buffer, imported_id);
        assert_eq!(vbs[0].offset, 128);
        assert_eq!(rec.last_error, None);
    }
    let root_calls = host.root_descriptor_calls.lock().unwrap().clone();
    assert_eq!(root_calls.len(), 2);
    assert_eq!(root_calls[0].parameter, 0);
    assert_eq!(root_calls[0].address, expected_bda + 256);
    assert_eq!(root_calls[1].parameter, 1);
    assert_eq!(root_calls[1].address, expected_bda + 512);

    // Close succeeds (DrawIndexedInstanced was NOT rejected with "no index buffer bound").
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);

    // Failed resolutions (bad format, zero, uncommitted, unreadable, unmapped) fail closed
    // without mutating existing bindings or triggering additional pins/imports. A zero root view
    // is not a failed resolution and is checked after them.
    unsafe {
        let bad_fmt_ib = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: base_va_u64 + 64,
            size_in_bytes: 12,
            format: 0, // unsupported format
        };
        (xvt.ia_set_index_buffer)(cl_ptr, &bad_fmt_ib);
        for bad_va in [0, uncommitted_va, unreadable_va, unmapped_va] {
            let bad_ib = D3D12_INDEX_BUFFER_VIEW {
                buffer_location: bad_va,
                size_in_bytes: 12,
                format: DXGI_FORMAT_R32_UINT,
            };
            let bad_vb = D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: bad_va,
                size_in_bytes: 16,
                stride_in_bytes: 16,
            };
            (xvt.ia_set_index_buffer)(cl_ptr, &bad_ib);
            (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &bad_vb);
            if bad_va != 0 {
                (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, bad_va);
                (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, bad_va);
            }
        }
    }
    assert_eq!(pinner.pin_count.load(Ordering::Relaxed), 1);
    {
        let rec = cl.state.recording.lock().unwrap();
        let bound_ib = rec.index_buffer.expect("ib preserved after failed calls");
        assert_eq!(bound_ib.buffer, imported_id);
        assert_eq!(bound_ib.offset, 64);
        let (_, vbs) = rec
            .vertex_buffers
            .iter()
            .find(|(s, _)| *s == 0)
            .expect("vb preserved after failed calls");
        assert_eq!(vbs[0].buffer, imported_id);
        assert_eq!(vbs[0].offset, 128);
        assert_eq!(
            rec.graphics_root
                .descriptors
                .get(&0)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((expected_bda + 256, PAGE as u64 - 256, Some(imported_id)))
        );
        assert_eq!(
            rec.compute_root
                .descriptors
                .get(&1)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((expected_bda + 512, PAGE as u64 - 512, Some(imported_id)))
        );
    }

    // A zero root view is a null view: it replaces the binding without a pin or an import.
    unsafe {
        (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, 0);
        (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, 0);
    }
    assert_eq!(pinner.pin_count.load(Ordering::Relaxed), 1);
    {
        let rec = cl.state.recording.lock().unwrap();
        for bound in [
            rec.graphics_root.descriptors.get(&0),
            rec.compute_root.descriptors.get(&1),
        ] {
            let (address, size, id, _) = *bound.expect("null view bound");
            assert_ne!(address, 0);
            assert_eq!((size, id), (1, None));
        }
    }

    // IASetIndexBuffer(NULL) clears rec.index_buffer.
    unsafe {
        (xvt.ia_set_index_buffer)(cl_ptr, std::ptr::null());
    }
    assert!(cl.state.recording.lock().unwrap().index_buffer.is_none());

    // Pin stays alive after dropping the device-side `Arc<UmaAutoImporter>` while the command
    // list still holds its clone, and drops only after `wait_idle()` + `destroy_buffer()`.
    host.lifecycle_events.lock().unwrap().clear();
    drop(uma);
    assert_eq!(pin_drops.load(Ordering::Relaxed), 0);
    drop(cl);
    assert_eq!(pin_drops.load(Ordering::Relaxed), 1);
    let lifecycle = host.lifecycle_events.lock().unwrap().clone();
    let wait_pos = lifecycle
        .iter()
        .position(|&e| e == "wait_idle")
        .expect("wait_idle called");
    let destroy_pos = lifecycle
        .iter()
        .position(|&e| e == "destroy_buffer")
        .expect("destroy_buffer called");
    assert!(wait_pos < destroy_pos);
    assert_eq!(*events.lock().unwrap(), vec!["pin_drop"]);

    // Ensure guest backing lives until after teardown.
    drop(backing);
}

#[test]
fn windows_cmdlist_does_not_auto_import_uma_and_wait_idle_failure_leaks_pin() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT};

    const PAGE: usize = 4096;
    const PAGE_READWRITE: u32 = 0x04;

    struct CountPin(Arc<AtomicUsize>);
    impl GuestMemoryPin for CountPin {}
    impl Drop for CountPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    struct CountPinner {
        pins: AtomicUsize,
        drops: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for CountPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pins.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(CountPin(Arc::clone(&self.drops))))
        }
    }

    let backing = vec![0u8; PAGE * 2];
    let base_va = (backing.as_ptr() as usize + PAGE - 1) & !(PAGE - 1);
    let base_va_u64 = base_va as u64;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        (base_va_u64..base_va_u64 + PAGE as u64)
            .contains(&va)
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: PAGE,
                region_base: base_va,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(PAGE as u64);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(CountPinner {
        pins: AtomicUsize::new(0),
        drops: Arc::clone(&drops),
    });
    let pinner_dyn: Arc<dyn GuestMemoryPinner> = pinner.clone();

    // Windows-origin command list never auto-imports IB/VB/root descriptors.
    let win_cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("windows cmdlist");
    let wvt = unsafe { &*win_cl.vtbl };
    let ib_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: base_va_u64,
        size_in_bytes: 12,
        format: DXGI_FORMAT_R16_UINT,
    };
    let vb_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: base_va_u64,
        size_in_bytes: 16,
        stride_in_bytes: 16,
    };
    unsafe {
        (wvt.ia_set_index_buffer)(win_cl.as_void_ptr(), &ib_view);
        (wvt.ia_set_vertex_buffers)(win_cl.as_void_ptr(), 0, 1, &vb_view);
    }
    assert!(
        win_cl
            .state
            .recording
            .lock()
            .unwrap()
            .index_buffer
            .is_none()
    );
    assert!(
        win_cl
            .state
            .recording
            .lock()
            .unwrap()
            .vertex_buffers
            .is_empty()
    );
    assert_eq!(pinner.pins.load(Ordering::Relaxed), 0);

    // Windows-origin UmaAutoImporter also refuses auto-import.
    let win_uma = UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Some(Arc::clone(&query)),
        Some(Arc::clone(&pinner_dyn)),
        false,
    );
    assert_eq!(
        win_uma.resolve_or_auto_import_buffer(base_va_u64, 16),
        Err("unmapped_va")
    );
    assert_eq!(pinner.pins.load(Ordering::Relaxed), 0);

    // Wait-idle failure leaks pins rather than unpinning potentially in-flight memory.
    let xbox_uma = UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(pinner_dyn),
        true,
    );
    assert!(
        xbox_uma
            .resolve_or_auto_import_buffer(base_va_u64, 16)
            .is_ok()
    );
    assert_eq!(pinner.pins.load(Ordering::Relaxed), 1);
    host.fail_wait_idle.store(true, Ordering::Release);
    drop(xbox_uma);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    drop(backing);
}

#[test]
fn xbox_cmdlist_uma_straddling_capped_window_and_span_enforcement() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT};

    const PAGE: usize = 4096;
    const CAP: u64 = 64 * 1024;
    const REGION_SIZE: usize = 256 * 1024;
    const PAGE_READWRITE: u32 = 0x04;

    struct NoopPin;
    impl GuestMemoryPin for NoopPin {}
    struct CountPinner(AtomicUsize);
    impl GuestMemoryPinner for CountPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(NoopPin))
        }
    }

    let backing = vec![0u8; REGION_SIZE + CAP as usize];
    let base_va = (backing.as_ptr() as usize + CAP as usize - 1) & !(CAP as usize - 1);
    let base_va_u64 = base_va as u64;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        (base_va_u64..base_va_u64 + REGION_SIZE as u64)
            .contains(&va)
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: REGION_SIZE,
                region_base: base_va,
                region_size: REGION_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
    });

    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(PAGE as u64);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let pinner = Arc::new(CountPinner(AtomicUsize::new(0)));
    let uma = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(query.clone()),
            Some(pinner.clone()),
            true,
        )
        .with_max_window_for_test(CAP),
    );

    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");

    let rs_id = host_dyn
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Cbv {
                shader_register: 0,
                register_space: 0,
            },
        ]))
        .expect("rs");
    let rs = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );

    let cl_ptr = cl.as_void_ptr();
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    // 1. First bind imports a capped 64 KiB window at the start of the 256 KiB region.
    let ib1 = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + 64,
        size_in_bytes: 32,
        format: DXGI_FORMAT_R16_UINT,
    };
    unsafe {
        (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.ia_set_index_buffer)(cl_ptr, &ib1);
    }
    assert_eq!(pinner.0.load(Ordering::Relaxed), 1);
    let first_ib = cl
        .state
        .recording
        .lock()
        .unwrap()
        .index_buffer
        .expect("ib1 bound");
    let first_desc = host_dyn.buffer_desc(first_ib.buffer).expect("desc1");
    assert_eq!(first_desc.size, CAP);
    let first_end = base_va_u64 + first_desc.size;

    // 2a. While the capped 64 KiB window is live, a straddling bind at `first_end - 32` would
    //     require an overlapping import [base, base + 68 KiB); `ActiveHostImportRegistry`
    //     rejects the overlapping reservation and `ensure_imported` fails closed instead of
    //     issuing a second overlapping `import_host_buffer`.
    let straddle_va = first_end - 32;
    let ib2 = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: straddle_va,
        size_in_bytes: 128,
        format: DXGI_FORMAT_R16_UINT,
    };
    let vb2 = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: straddle_va,
        size_in_bytes: 128,
        stride_in_bytes: 16,
    };
    assert!(
        uma.active_host_imports
            .try_reserve(base_va, CAP as usize)
            .is_none(),
        "live capped window must remain reserved in ActiveHostImportRegistry"
    );
    assert_eq!(
        uma.resolve_or_auto_import_buffer(straddle_va, 128),
        Err("span_exceeds_buffer")
    );
    unsafe {
        (xvt.ia_set_index_buffer)(cl_ptr, &ib2);
    }
    assert_eq!(
        pinner.0.load(Ordering::Relaxed),
        1,
        "overlapping straddle bind must not issue a second import_host_buffer"
    );
    assert_eq!(
        cl.state.recording.lock().unwrap().index_buffer,
        Some(first_ib)
    );

    // 2b. After releasing the first importer (freeing its reservation), a fresh importer
    //     binding at `straddle_va` imports the extended covering window and enforces bounds.
    drop(cl);
    drop(uma);
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(query.clone()),
            Some(pinner.clone()),
            true,
        )
        .with_max_window_for_test(CAP),
    );
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist 2");
    let cl_ptr = cl.as_void_ptr();
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    unsafe {
        (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.ia_set_index_buffer)(cl_ptr, &ib2);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb2);
        (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, straddle_va);
    }
    assert_eq!(
        pinner.0.load(Ordering::Relaxed),
        2,
        "fresh straddling bind must import a covering extended window"
    );
    let (ib2_bound, vb2_bound, root_bound) = {
        let rec = cl.state.recording.lock().unwrap();
        let ib = rec.index_buffer.expect("ib2 bound");
        let vb = rec.vertex_buffers[0].1[0];
        let root = *rec.graphics_root.descriptors.get(&0).expect("root0 bound");
        assert_eq!(rec.last_error, None);
        (ib, vb, root)
    };
    let ib2_desc = host_dyn.buffer_desc(ib2_bound.buffer).expect("ib2 desc");
    assert!(ib2_desc.size > CAP, "extended window must exceed cap");
    assert!(ib2_bound.offset + ib2_bound.size <= ib2_desc.size);
    let vb2_desc = host_dyn.buffer_desc(vb2_bound.buffer).expect("vb2 desc");
    assert!(vb2_bound.offset + vb2_bound.size <= vb2_desc.size);
    assert!(root_bound.1 >= 256, "root descriptor must expand past cap");

    // 3. Binding back at the start of the extended window still succeeds without re-importing.
    let pins_before_back = pinner.0.load(Ordering::Relaxed);
    unsafe {
        (xvt.ia_set_index_buffer)(cl_ptr, &ib1);
    }
    assert_eq!(pinner.0.load(Ordering::Relaxed), pins_before_back);
    let ib1_again = cl
        .state
        .recording
        .lock()
        .unwrap()
        .index_buffer
        .expect("ib1 rebound");
    assert_eq!(ib1_again.size, 32);

    // 4. Binding past the end of the committed guest region fails closed without importing.
    let pins_before_oob = pinner.0.load(Ordering::Relaxed);
    let oob_ib = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + REGION_SIZE as u64 - 32,
        size_in_bytes: 128,
        format: DXGI_FORMAT_R16_UINT,
    };
    let oob_vb = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + REGION_SIZE as u64 - 32,
        size_in_bytes: 128,
        stride_in_bytes: 16,
    };
    unsafe {
        (xvt.ia_set_index_buffer)(cl_ptr, &oob_ib);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &oob_vb);
    }
    assert_eq!(pinner.0.load(Ordering::Relaxed), pins_before_oob);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.index_buffer.expect("ib preserved"), ib1_again);
        assert_eq!(rec.vertex_buffers[0].1[0], vb2_bound);
    }

    // 5. Explicit small placed/committed buffer (64 bytes outside the UMA region):
    //    - IB/VB requesting 128 bytes fails closed (`span_exceeds_buffer`).
    //    - Root CBV at its base keeps its true 64-byte remaining size (never 256).
    let explicit_va = 0x0000_0500_0000_0000u64;
    let explicit_buf = host_dyn
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                vertex: true,
                index: true,
                constant: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("explicit 64B buffer");
    buffer_addrs.insert(explicit_va, 64, explicit_buf);
    let explicit_bda = host_dyn.buffer_address(explicit_buf).expect("explicit bda");
    let too_wide_ib = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: explicit_va,
        size_in_bytes: 128,
        format: DXGI_FORMAT_R16_UINT,
    };
    unsafe {
        (xvt.ia_set_index_buffer)(cl_ptr, &too_wide_ib);
        (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, explicit_va);
    }
    assert_eq!(pinner.0.load(Ordering::Relaxed), pins_before_oob);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.index_buffer.expect("ib preserved"), ib1_again);
        assert_eq!(
            rec.graphics_root
                .descriptors
                .get(&0)
                .map(|&(a, s, id, _)| (a, s, id)),
            Some((explicit_bda, 64, Some(explicit_buf)))
        );
    }

    drop(cl);
    drop(uma);
    host_dyn.destroy_buffer(explicit_buf);
    drop(backing);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cmdlist) enum CapturedBarrierEvent {
    Resource(Barrier),
    Global(gantry_host_api::execution::GlobalBarrier),
}

pub(in crate::cmdlist) struct CaptureBarriersHost {
    inner: gantry_host_api::mock::MockHost,
    features: gantry_host_api::device::Features,
    list_kinds: Mutex<HashMap<CommandListId, CommandListKind>>,
    recorded: Mutex<Vec<Barrier>>,
    recorded_globals: Mutex<Vec<gantry_host_api::execution::GlobalBarrier>>,
    recorded_globals_by_list:
        Mutex<Vec<(CommandListId, gantry_host_api::execution::GlobalBarrier)>>,
    pub(in crate::cmdlist) recorded_events: Mutex<Vec<CapturedBarrierEvent>>,
    fail_global_barriers: AtomicBool,
}

impl CaptureBarriersHost {
    pub(in crate::cmdlist) fn new() -> Self {
        let inner = gantry_host_api::mock::MockHost::new();
        let mut features = inner.features().clone();
        features.global_barriers = true;
        Self {
            inner,
            features,
            list_kinds: Mutex::new(HashMap::new()),
            recorded: Mutex::new(Vec::new()),
            recorded_globals: Mutex::new(Vec::new()),
            recorded_globals_by_list: Mutex::new(Vec::new()),
            recorded_events: Mutex::new(Vec::new()),
            fail_global_barriers: AtomicBool::new(false),
        }
    }

    fn clear_captured(&self) {
        self.recorded.lock().unwrap().clear();
        self.recorded_globals.lock().unwrap().clear();
        self.recorded_globals_by_list.lock().unwrap().clear();
        self.recorded_events.lock().unwrap().clear();
    }
}

impl HostGpu for CaptureBarriersHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(
        &self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id);
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = self.inner.create_command_list(kind)?;
        self.list_kinds.lock().unwrap().insert(id, kind);
        Ok(id)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.list_kinds.lock().unwrap().remove(&list);
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.recorded.lock().unwrap().extend_from_slice(barriers);
        self.recorded_events
            .lock()
            .unwrap()
            .extend(barriers.iter().copied().map(CapturedBarrierEvent::Resource));
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(
        &self,
        list: CommandListId,
        barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> GpuResult<()> {
        if self.fail_global_barriers.load(Ordering::Relaxed) {
            return Err(GpuError::Unsupported("global barriers"));
        }
        let kind = *self
            .list_kinds
            .lock()
            .unwrap()
            .get(&list)
            .ok_or(GpuError::InvalidHandle)?;
        for barrier in barriers {
            barrier.check(kind)?;
        }
        self.recorded_globals
            .lock()
            .unwrap()
            .extend_from_slice(barriers);
        self.recorded_globals_by_list
            .lock()
            .unwrap()
            .extend(barriers.iter().copied().map(|b| (list, b)));
        self.recorded_events
            .lock()
            .unwrap()
            .extend(barriers.iter().copied().map(CapturedBarrierEvent::Global));
        Ok(())
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, vps)
    }
    fn set_scissors(&self, list: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scs)
    }
    fn bind_graphics_pipeline(&self, list: CommandListId, p: GraphicsPipelineId) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, p)
    }
    fn bind_compute_pipeline(&self, list: CommandListId, p: ComputePipelineId) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, p)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(
        &self,
        id: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn resize_swapchain(
        &self,
        id: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
    fn acquire_next_image(
        &self,
        id: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(
        &self,
        id: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(id, image)
    }
}

#[test]
fn enhanced_barriers_lower_texture_buffer_global_dual_and_xbox_backing() {
    use crate::enhanced_barriers::{
        D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_UNION,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SUBRESOURCE_RANGE,
        D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
        D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER,
        D3D12_TEXTURE_BARRIER,
    };
    use crate::resource::{
        ResourceHandle, UploadTracker, XboxTextureGuestBacking, compute_xbox_texture_layout,
        new_resource, new_resource_with_dual_depth_uav, new_resource_with_xbox_texture_backing,
    };
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };
    use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};

    let host_impl = Arc::new(CaptureBarriersHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();

    let tex_desc = gantry_host_api::resource::TextureDesc {
        dimension: gantry_host_api::resource::TextureDimension::D2,
        format: Format::R8G8B8A8Unorm,
        width: 8,
        height: 8,
        depth: 1,
        mip_levels: 2,
        array_layers: 2,
        sample_count: 1,
        usage: gantry_host_api::resource::TextureUsage {
            sampled: true,
            unordered_access: true,
            render_target: true,
            copy_source: true,
            copy_dest: true,
            ..gantry_host_api::resource::TextureUsage::NONE
        },
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let tex_id = host.create_texture(&tex_desc).expect("tex");
    let buf_id = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("buf");
    let dummy_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(|_| None);
    let tex_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 2,
        mip_levels: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let layout = compute_xbox_texture_layout(&tex_rd).expect("layout");
    let backing = Arc::new(XboxTextureGuestBacking::new(
        0,
        layout,
        dummy_query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        ResourceState::Common,
    ));
    let upload_tracker = UploadTracker::default();
    let tex_res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        tex_rd,
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &upload_tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    let buf_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        ..tex_rd
    };
    let buf_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        buf_rd,
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &upload_tracker,
    );

    // Dual depth+UAV texture with companion storage image.
    let depth_desc = gantry_host_api::resource::TextureDesc {
        format: Format::D32Float,
        array_layers: 1,
        mip_levels: 1,
        usage: gantry_host_api::resource::TextureUsage {
            depth_stencil: true,
            sampled: true,
            copy_source: true,
            copy_dest: true,
            ..gantry_host_api::resource::TextureUsage::NONE
        },
        initial_state: ResourceState::DepthStencilWrite,
        ..tex_desc
    };
    let depth_id = host.create_texture(&depth_desc).expect("depth");
    let dual_state = Arc::new(DualDepthUavState::new(
        depth_id,
        DXGI_FORMAT_D32_FLOAT,
        Format::D32Float,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        1,
        ResourceState::DepthStencilWrite,
    ));
    let (storage_id, _) = dual_state
        .ensure_storage(host.as_ref(), Format::R32Float)
        .expect("companion storage");
    let depth_rd = D3D12_RESOURCE_DESC {
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_D32_FLOAT,
        flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..tex_rd
    };
    let depth_res = new_resource_with_dual_depth_uav(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: depth_id,
            format: Format::D32Float,
        },
        depth_rd,
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &upload_tracker,
        Arc::clone(&dual_state),
        Box::new(|| {}),
    );

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Invalid this and invalid group pointers return E_INVALIDARG without panicking.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_146(std::ptr::null_mut(), 1, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 1, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 0, 0, 0) }, S_OK);

    let globals = [D3D12_GLOBAL_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_ALL,
        sync_after: D3D12_BARRIER_SYNC_ALL,
        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    }];
    let textures = [
        // UNDEFINED -> RenderTarget on explicit clamped window (mip 1..2, layer 1..2 -> idx 3).
        D3D12_TEXTURE_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: 0,
            access_after: 0,
            layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED,
            layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            p_resource: tex_res.as_void_ptr(),
            subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                index_or_first_mip_level: 1,
                num_mip_levels: 99,
                first_array_slice: 1,
                num_array_slices: 99,
                first_plane: 0,
                num_planes: 1,
            },
            flags: 0,
        },
        // No-op SHADER_RESOURCE -> SHADER_RESOURCE must be skipped.
        D3D12_TEXTURE_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: 0,
            access_after: 0,
            layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            p_resource: tex_res.as_void_ptr(),
            subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                num_mip_levels: 0,
                ..Default::default()
            },
            flags: 0,
        },
        // UAV -> UAV barrier on all subresources must be emitted.
        D3D12_TEXTURE_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            p_resource: tex_res.as_void_ptr(),
            subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                num_mip_levels: 0,
                ..Default::default()
            },
            flags: 0,
        },
    ];
    let buffers = [
        D3D12_BUFFER_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            p_resource: buf_res.as_void_ptr(),
            offset: 0,
            size: 256,
        },
        D3D12_BUFFER_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            p_resource: buf_res.as_void_ptr(),
            offset: 0,
            size: 256,
        },
    ];
    let groups = [
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_GLOBAL,
            num_barriers: globals.len() as u32,
            u: D3D12_BARRIER_GROUP_UNION {
                p_global_barriers: globals.as_ptr(),
            },
        },
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_TEXTURE,
            num_barriers: textures.len() as u32,
            u: D3D12_BARRIER_GROUP_UNION {
                p_texture_barriers: textures.as_ptr(),
            },
        },
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_BUFFER,
            num_barriers: buffers.len() as u32,
            u: D3D12_BARRIER_GROUP_UNION {
                p_buffer_barriers: buffers.as_ptr(),
            },
        },
    ];

    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, groups.len(), groups.as_ptr() as usize, 0) },
        S_OK
    );

    let recorded = host_impl.recorded.lock().unwrap().clone();
    let recorded_globals = host_impl.recorded_globals.lock().unwrap().clone();
    let recorded_events = host_impl.recorded_events.lock().unwrap().clone();
    let expected_global = GlobalBarrier::new(
        SyncStages::ALL,
        MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
        SyncStages::ALL,
        MemoryAccess::SHADER_READ,
    );
    assert_eq!(recorded_globals, vec![expected_global]);
    assert_eq!(recorded.len(), 4);
    assert_eq!(recorded_events.len(), 5);
    assert_eq!(
        recorded_events[0],
        CapturedBarrierEvent::Global(expected_global)
    );
    assert_eq!(recorded[0].before, ResourceState::Undefined);
    assert_eq!(recorded[0].after, ResourceState::RenderTarget);
    assert_eq!(
        recorded[0].target,
        gantry_host_api::command::BarrierTarget::Texture {
            texture: tex_id,
            subresource: SubresourceRange {
                aspect: TextureAspect::Color,
                base_mip: 1,
                mip_count: 1,
                base_layer: 1,
                layer_count: 1,
            },
        }
    );
    assert_eq!(recorded[1].before, ResourceState::UnorderedAccess);
    assert_eq!(recorded[1].after, ResourceState::UnorderedAccess);
    assert_eq!(
        recorded[2],
        Barrier::buffer(
            buf_id,
            ResourceState::CopyDest,
            ResourceState::ShaderResource
        )
    );
    assert_eq!(
        recorded[3],
        Barrier::buffer(
            buf_id,
            ResourceState::UnorderedAccess,
            ResourceState::UnorderedAccess
        )
    );

    // XboxTextureGuestBacking transition is queued on Recording and applied only on submit.
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.pending_xbox_texture_transitions.len(), 1);
        assert_eq!(rec.pending_xbox_texture_transitions[0].1, Some(3));
        assert_eq!(
            rec.pending_xbox_texture_transitions[0].2,
            ResourceState::RenderTarget
        );
    }
    cl.state.apply_xbox_texture_state_transitions();

    // Dual depth+UAV companion sync via Enhanced Barriers.
    host_impl.recorded.lock().unwrap().clear();
    let dual_barriers = [
        D3D12_TEXTURE_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: 0,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            layout_before: D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            p_resource: depth_res.as_void_ptr(),
            subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                num_mip_levels: 0,
                ..Default::default()
            },
            flags: 0,
        },
        D3D12_TEXTURE_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_ALL,
            sync_after: D3D12_BARRIER_SYNC_ALL,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            p_resource: depth_res.as_void_ptr(),
            subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                num_mip_levels: 0,
                ..Default::default()
            },
            flags: 0,
        },
    ];
    let dual_group = [D3D12_BARRIER_GROUP {
        ty: D3D12_BARRIER_TYPE_TEXTURE,
        num_barriers: dual_barriers.len() as u32,
        u: D3D12_BARRIER_GROUP_UNION {
            p_texture_barriers: dual_barriers.as_ptr(),
        },
    }];
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 1, dual_group.as_ptr() as usize, 0) },
        S_OK
    );
    let dual_recorded = host_impl.recorded.lock().unwrap().clone();
    assert!(dual_recorded.iter().any(|b| matches!(
        b.target,
        gantry_host_api::command::BarrierTarget::Texture { texture, .. } if texture == storage_id
    )));

    // Reset clears recorded bottom-of-pipe writes.
    let mut slot = 0u32;
    let slot_addr = (&mut slot as *mut u32) as usize;
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_71(cl_ptr, slot_addr, 0xCAFE_BABE, 0) },
        S_OK
    );
    assert_eq!(cl.state.snapshot_pending_bop_writes().len(), 1);
    assert_eq!(
        unsafe { cmd_reset(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(cl.state.snapshot_pending_bop_writes().is_empty());

    drop(cl);
    drop(depth_res);
    drop(buf_res);
    drop(tex_res);
}

#[test]
fn global_barriers_lower_null_uav_aliasing_enhanced_dual_and_replay() {
    use crate::enhanced_barriers::{
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_UNION, D3D12_BARRIER_SYNC_ALL_SHADING,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_SYNC_SPLIT, D3D12_BARRIER_SYNC_VIDEO_DECODE, D3D12_BARRIER_TYPE_BUFFER,
        D3D12_BARRIER_TYPE_GLOBAL, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER,
    };
    use crate::resource::{
        ResourceHandle, UploadTracker, new_resource, new_resource_with_dual_depth_uav,
    };
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES,
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC,
    };
    use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};

    let host_impl = Arc::new(CaptureBarriersHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let upload_tracker = UploadTracker::default();

    let buf_id = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("buf");
    let buf_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let buf_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        buf_rd,
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &upload_tracker,
    );

    let depth_desc = gantry_host_api::resource::TextureDesc {
        dimension: gantry_host_api::resource::TextureDimension::D2,
        format: Format::D32Float,
        width: 8,
        height: 8,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        usage: gantry_host_api::resource::TextureUsage {
            depth_stencil: true,
            sampled: true,
            copy_source: true,
            copy_dest: true,
            ..gantry_host_api::resource::TextureUsage::NONE
        },
        memory: MemoryClass::Device,
        initial_state: ResourceState::DepthStencilWrite,
    };
    let depth_id = host.create_texture(&depth_desc).expect("depth");
    let dual_state = Arc::new(DualDepthUavState::new(
        depth_id,
        DXGI_FORMAT_D32_FLOAT,
        Format::D32Float,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        1,
        ResourceState::DepthStencilWrite,
    ));
    let (storage_id, _) = dual_state
        .ensure_storage(host.as_ref(), Format::R32Float)
        .expect("companion storage");
    let depth_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_D32_FLOAT,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let depth_res = new_resource_with_dual_depth_uav(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: depth_id,
            format: Format::D32Float,
        },
        depth_rd,
        D3D12_HEAP_PROPERTIES::default(),
        0,
        MemoryClass::Device,
        0,
        &upload_tracker,
        Arc::clone(&dual_state),
        Box::new(|| {}),
    );

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // 1. NULL-resource UAV barrier alone (bypasses empty `translated` early-return).
    let null_uav = [D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut())];
    unsafe { cmd_resource_barrier(cl_ptr, 1, null_uav.as_ptr()) };
    assert_eq!(
        *host_impl.recorded_globals.lock().unwrap(),
        vec![GlobalBarrier::FULL]
    );
    assert!(host_impl.recorded.lock().unwrap().is_empty());

    // 2. ALIASING barrier alone with unmapped/dummy pointers (never dereferenced).
    host_impl.clear_captured();
    let alias_only = [D3D12_RESOURCE_BARRIER::aliasing(
        0xDEAD_BEEFusize as *mut c_void,
        0xCAFE_BABEusize as *mut c_void,
    )];
    unsafe { cmd_resource_barrier(cl_ptr, 1, alias_only.as_ptr()) };
    assert_eq!(
        *host_impl.recorded_globals.lock().unwrap(),
        vec![GlobalBarrier::FULL]
    );
    assert!(host_impl.recorded.lock().unwrap().is_empty());

    // 3. Interleaved slice order in non-dual path: transition -> NULL UAV -> RT transition.
    host_impl.clear_captured();
    let interleaved = [
        D3D12_RESOURCE_BARRIER::transition(
            buf_res.as_void_ptr(),
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut()),
        D3D12_RESOURCE_BARRIER::transition(
            buf_res.as_void_ptr(),
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        ),
    ];
    unsafe { cmd_resource_barrier(cl_ptr, interleaved.len() as u32, interleaved.as_ptr()) };
    assert_eq!(
        *host_impl.recorded_events.lock().unwrap(),
        vec![
            CapturedBarrierEvent::Resource(Barrier::buffer(
                buf_id,
                ResourceState::Common,
                ResourceState::CopyDest,
            )),
            CapturedBarrierEvent::Global(GlobalBarrier::FULL),
            CapturedBarrierEvent::Resource(Barrier::buffer(
                buf_id,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            )),
        ]
    );

    // 4. Dual-depth path with NULL UAV and ALIASING preserves slice order.
    host_impl.clear_captured();
    let dual_and_globals = [
        D3D12_RESOURCE_BARRIER::transition(
            depth_res.as_void_ptr(),
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut()),
        D3D12_RESOURCE_BARRIER::aliasing(std::ptr::null_mut(), buf_res.as_void_ptr()),
        D3D12_RESOURCE_BARRIER::transition(
            buf_res.as_void_ptr(),
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
    ];
    unsafe {
        cmd_resource_barrier(
            cl_ptr,
            dual_and_globals.len() as u32,
            dual_and_globals.as_ptr(),
        )
    };
    let events = host_impl.recorded_events.lock().unwrap().clone();
    let last_dual_idx = events
        .iter()
        .rposition(|e| {
            matches!(
                e,
                CapturedBarrierEvent::Resource(Barrier {
                    target: gantry_host_api::command::BarrierTarget::Texture { texture, .. },
                    ..
                }) if *texture == storage_id
            )
        })
        .expect("dual companion barrier recorded");
    let first_global_idx = events
        .iter()
        .position(|e| *e == CapturedBarrierEvent::Global(GlobalBarrier::FULL))
        .expect("global barrier recorded");
    let trailing_buf_idx = events
        .iter()
        .rposition(|e| {
            *e == CapturedBarrierEvent::Resource(Barrier::buffer(
                buf_id,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ))
        })
        .expect("trailing buffer transition recorded");
    assert!(last_dual_idx < first_global_idx);
    assert!(first_global_idx < trailing_buf_idx);
    // Consecutive identical `GlobalBarrier::FULL` entries (NULL UAV + ALIASING) with zero work
    // between them coalesce to a single global barrier.
    assert_eq!(
        *host_impl.recorded_globals.lock().unwrap(),
        vec![GlobalBarrier::FULL]
    );

    // 5. Enhanced GLOBAL-only call: compute->compute UAV, RT write->read, unmapped sync widening.
    host_impl.clear_captured();
    let enhanced_globals = [
        D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        },
        D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            sync_after: D3D12_BARRIER_SYNC_ALL_SHADING,
            access_before: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            access_after: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        },
        D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
                | D3D12_BARRIER_SYNC_VIDEO_DECODE,
            sync_after: D3D12_BARRIER_SYNC_SPLIT,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        },
    ];
    let global_only_group = [D3D12_BARRIER_GROUP {
        ty: D3D12_BARRIER_TYPE_GLOBAL,
        num_barriers: enhanced_globals.len() as u32,
        u: D3D12_BARRIER_GROUP_UNION {
            p_global_barriers: enhanced_globals.as_ptr(),
        },
    }];
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_146(cl_ptr, 1, global_only_group.as_ptr() as usize, 0) },
        S_OK
    );
    let expected_enhanced = vec![
        GlobalBarrier::new(
            SyncStages::COMPUTE_SHADING,
            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            SyncStages::COMPUTE_SHADING,
            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
        ),
        GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::SHADER_WRITE,
            SyncStages::VERTEX_SHADING | SyncStages::PIXEL_SHADING | SyncStages::COMPUTE_SHADING,
            MemoryAccess::SHADER_READ,
        ),
        GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            SyncStages::ALL,
            MemoryAccess::SHADER_READ,
        ),
    ];
    assert_eq!(
        *host_impl.recorded_globals.lock().unwrap(),
        expected_enhanced
    );
    assert!(host_impl.recorded.lock().unwrap().is_empty());

    // 6. Enhanced mixed group ordering: BUFFER -> GLOBAL -> BUFFER emits GLOBAL in between.
    host_impl.clear_captured();
    let buf_before = [D3D12_BUFFER_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
        access_after: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        p_resource: buf_res.as_void_ptr(),
        offset: 0,
        size: 256,
    }];
    let mid_global = [D3D12_GLOBAL_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    }];
    let buf_after = [D3D12_BUFFER_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        access_before: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        access_after: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        p_resource: buf_res.as_void_ptr(),
        offset: 0,
        size: 256,
    }];
    let ordered_groups = [
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_BUFFER,
            num_barriers: 1,
            u: D3D12_BARRIER_GROUP_UNION {
                p_buffer_barriers: buf_before.as_ptr(),
            },
        },
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_GLOBAL,
            num_barriers: 1,
            u: D3D12_BARRIER_GROUP_UNION {
                p_global_barriers: mid_global.as_ptr(),
            },
        },
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_BUFFER,
            num_barriers: 1,
            u: D3D12_BARRIER_GROUP_UNION {
                p_buffer_barriers: buf_after.as_ptr(),
            },
        },
    ];
    assert_eq!(
        unsafe {
            xbox_cmdlist_ext_slot_146(
                cl_ptr,
                ordered_groups.len(),
                ordered_groups.as_ptr() as usize,
                0,
            )
        },
        S_OK
    );
    assert_eq!(
        *host_impl.recorded_events.lock().unwrap(),
        vec![
            CapturedBarrierEvent::Resource(Barrier::buffer(
                buf_id,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            )),
            CapturedBarrierEvent::Global(GlobalBarrier::new(
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            )),
            CapturedBarrierEvent::Resource(Barrier::buffer(
                buf_id,
                ResourceState::UnorderedAccess,
                ResourceState::ShaderResource,
            )),
        ]
    );

    // 7. Replay of resubmitted closed command list preserves every GlobalBarrier in order.
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    let expected_all_globals: Vec<GlobalBarrier> = {
        let rec = cl.state.recording.lock().unwrap();
        rec.replay_log
            .iter()
            .flat_map(|op| match op {
                ReplayOpRef::GlobalBarriers(bs) => bs.to_vec(),
                _ => Vec::new(),
            })
            .collect()
    };
    // 8 total after step 4's consecutive duplicate `GlobalBarrier::FULL` coalesces to 1.
    assert_eq!(expected_all_globals.len(), 8);
    host_impl.clear_captured();
    let (replayed_ids, _) = cl
        .state
        .materialize_replay_segments_for_submit()
        .expect("replay materialize");
    assert_eq!(replayed_ids.len(), 1);
    let replayed_id = replayed_ids[0];
    let replayed_globals = host_impl.recorded_globals_by_list.lock().unwrap().clone();
    assert_eq!(replayed_globals.len(), expected_all_globals.len());
    assert!(replayed_globals.iter().all(|(id, _)| *id == replayed_id));
    let replayed_only: Vec<GlobalBarrier> = replayed_globals.into_iter().map(|(_, b)| b).collect();
    assert_eq!(replayed_only, expected_all_globals);
    host.destroy_command_list(replayed_id);

    // 8. Compute command list widens graphics stages in Enhanced GLOBAL barriers to ALL,
    //    and host errors fail closed at Close instead of silently dropping.
    let compute_cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("compute cmdlist");
    let compute_ptr = compute_cl.as_void_ptr();
    host_impl.clear_captured();
    let gfx_stage_global = [D3D12_GLOBAL_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        sync_after: D3D12_BARRIER_SYNC_ALL_SHADING,
        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    }];
    let compute_group = [D3D12_BARRIER_GROUP {
        ty: D3D12_BARRIER_TYPE_GLOBAL,
        num_barriers: 1,
        u: D3D12_BARRIER_GROUP_UNION {
            p_global_barriers: gfx_stage_global.as_ptr(),
        },
    }];
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_146(compute_ptr, 1, compute_group.as_ptr() as usize, 0) },
        S_OK
    );
    assert_eq!(
        *host_impl.recorded_globals.lock().unwrap(),
        vec![GlobalBarrier::new(
            SyncStages::COMPUTE_SHADING,
            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            SyncStages::ALL,
            MemoryAccess::SHADER_READ,
        )]
    );

    host_impl
        .fail_global_barriers
        .store(true, Ordering::Relaxed);
    unsafe { cmd_resource_barrier(compute_ptr, 1, null_uav.as_ptr()) };
    assert_eq!(unsafe { cmd_close(compute_ptr) }, E_FAIL);

    drop(compute_cl);
    drop(cl);
    drop(depth_res);
    drop(buf_res);
}

#[test]
fn uma_auto_importer_clamps_windows_and_isolates_slab_ownership() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::ActiveHostImportRegistry;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    const ALIGN: usize = 4096;
    const REGION_SIZE: usize = ALIGN * 8;
    const PAGE_READWRITE: u32 = 0x04;

    struct NoopPin;
    impl GuestMemoryPin for NoopPin {}
    struct OkPinner;
    impl GuestMemoryPinner for OkPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(NoopPin))
        }
    }

    let layout = Layout::from_size_align(REGION_SIZE, ALIGN).unwrap();
    let raw = unsafe { alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let base = raw as usize;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (addr >= base && addr < base + REGION_SIZE).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: REGION_SIZE,
            region_base: base,
            region_size: REGION_SIZE,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    });
    let host_impl = Arc::new(ReplayTestHost::new());
    *host_impl.import_align.lock().unwrap() = Some(ALIGN as u64);
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let uma = UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(Arc::new(OkPinner)),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports))
    .with_max_window_for_test(REGION_SIZE as u64);

    // Hold lower [base, base + 4096) and upper [base + 24576, base + 32768) reservations.
    let _lower = active_imports.try_reserve(base, ALIGN).expect("lower");
    let _upper = active_imports
        .try_reserve(base + ALIGN * 6, ALIGN * 2)
        .expect("upper");

    // An auto-import inside the middle gap clamps to [base + 4096, base + 24576) with no
    // import_overlap error.
    let (slab_id, off, rem) = uma
        .resolve_or_auto_import_buffer((base + ALIGN + 0x200) as u64, 128)
        .expect("clamped auto import");
    assert_eq!(off, 0x200);
    assert_eq!(rem, (ALIGN * 5 - 0x200) as u64);
    assert_eq!(
        *host_impl.imported_ptrs.lock().unwrap(),
        vec![(base + ALIGN, (ALIGN * 5) as u64)]
    );

    // Oversized request (> max_window) returns None so caller falls back to standalone import.
    assert!(
        uma.resolve_or_import_slab((base + ALIGN) as u64, REGION_SIZE as u64 + 1)
            .is_none()
    );

    // Register an unrelated standalone buffer in buffer_addrs inside the lower reservation.
    let foreign_buf = host
        .create_buffer(&BufferDesc::new(
            ALIGN as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("foreign");
    buffer_addrs.insert(base as u64, ALIGN as u64, foreign_buf);

    // `resolve_or_import_slab` must NEVER alias `foreign_buf` (not owned by `uma`), and
    // cannot reserve [base, base + ALIGN) because `_lower` owns it -> returns None.
    assert!(uma.resolve_or_import_slab(base as u64, 256).is_none());
    // Inside the owned slab it succeeds with exact offset.
    assert_eq!(
        uma.resolve_or_import_slab((base + ALIGN + 0x980) as u64, 208),
        Some((slab_id, 0x980))
    );

    host.destroy_buffer(foreign_buf);
    drop(uma);
    unsafe { dealloc(raw, layout) };
}

#[test]
fn copy_buffer_and_copy_resource_honor_host_buffer_offset() {
    use crate::resource::new_resource_with_aliased_host_import;
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };

    let host_impl = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let slab_id = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab");
    let tracker = crate::resource::UploadTracker::default();
    let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
    let make_desc = |width: u64| D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let src = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_id),
        0x100,
        make_desc(256),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        0x5000_0100,
        &tracker,
        0x5000_0100,
        Arc::clone(&owner),
    );
    let dst = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_id),
        0x500,
        make_desc(128),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        0x5000_0500,
        &tracker,
        0x5000_0500,
        Arc::clone(&owner),
    );
    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    let cl_ptr = cl.as_void_ptr();
    unsafe {
        cmd_copy_buffer_region(cl_ptr, dst.as_void_ptr(), 16, src.as_void_ptr(), 32, 64);
        cmd_copy_resource(cl_ptr, dst.as_void_ptr(), src.as_void_ptr());
    }
    let recorded = host_impl.captured_buffer_copies.lock().unwrap().clone();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].src.buffer, slab_id);
    assert_eq!(recorded[0].src.offset, 0x100 + 32);
    assert_eq!(recorded[0].src.size, 64);
    assert_eq!(recorded[0].dst_buffer, slab_id);
    assert_eq!(recorded[0].dst_offset, 0x500 + 16);
    assert_eq!(recorded[1].src.offset, 0x100);
    assert_eq!(recorded[1].src.size, 128);
    assert_eq!(recorded[1].dst_offset, 0x500);

    drop(cl);
    drop(src);
    drop(dst);
    host.destroy_buffer(slab_id);
}

#[test]
fn om_stencil_ref_and_blend_factor_persist_across_segments_reset_and_clear_state() {
    let host = Arc::new(ReplayTestHost::new().with_dynamic_om_features());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("compute cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let factor = [0.25f32, 0.5, 0.75, 1.0];

    // Setting OM dynamic state while on a Compute segment must persist in Recording
    // even though no Graphics segment is active yet.
    unsafe {
        cmd_om_set_blend_factor(cl_ptr, &factor);
        cmd_om_set_stencil_ref(cl_ptr, 0x33);
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.blend_factor, Some(factor));
        assert_eq!(rec.stencil_ref, Some(0x33));
        // Switching Compute -> Graphics replays both stored values onto the new segment.
        let gfx_cmd = rec
            .ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
            .expect("graphics segment");
        let ops = host
            .ops
            .lock()
            .unwrap()
            .get(&gfx_cmd)
            .cloned()
            .unwrap_or_default();
        assert!(
            ops.contains(&"set_blend_factor"),
            "expected set_blend_factor replay on graphics segment, got {ops:?}"
        );
        assert!(
            ops.contains(&"set_stencil_reference"),
            "expected set_stencil_reference replay on graphics segment, got {ops:?}"
        );
        // Opening a render pass on the same Graphics segment also replays dynamic OM state.
        let tex = host_dyn
            .create_texture(
                &gantry_host_api::resource::TextureDesc::texture_2d(
                    4,
                    4,
                    Format::R8G8B8A8Unorm,
                    gantry_host_api::resource::TextureUsage {
                        render_target: true,
                        ..Default::default()
                    },
                )
                .starting_in(ResourceState::RenderTarget),
            )
            .expect("rt");
        let rtv = host_dyn
            .create_texture_view(&gantry_host_api::resource::TextureViewDesc {
                texture: tex,
                dimension: gantry_host_api::resource::TextureViewDimension::D2,
                format: Format::R8G8B8A8Unorm,
                aspect: TextureAspect::Color,
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
            })
            .expect("rtv");
        rec.bound_rtvs.push(rtv);
        let before_pass_ops = host.ops.lock().unwrap().get(&gfx_cmd).map_or(0, Vec::len);
        let pass_cmd = rec.ensure_pass_open(&*host_dyn).expect("render pass open");
        assert_eq!(pass_cmd, gfx_cmd);
        let pass_ops = host
            .ops
            .lock()
            .unwrap()
            .get(&gfx_cmd)
            .map(|v| v[before_pass_ops..].to_vec())
            .unwrap_or_default();
        assert!(
            pass_ops.contains(&"set_blend_factor"),
            "expected set_blend_factor replay in ensure_pass_open, got {pass_ops:?}"
        );
        assert!(
            pass_ops.contains(&"set_stencil_reference"),
            "expected set_stencil_reference replay in ensure_pass_open, got {pass_ops:?}"
        );
    }

    // ClearState clears both persisted dynamic OM values so a subsequent Graphics segment
    // does not replay stale values.
    unsafe {
        cmd_clear_state(cl_ptr, std::ptr::null_mut());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.blend_factor, None);
        assert_eq!(rec.stencil_ref, None);
        let _ = rec.ensure_segment_kind(&*host_dyn, CommandListKind::Compute);
        let gfx_cmd2 = rec
            .ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
            .expect("graphics segment 2");
        let ops2 = host
            .ops
            .lock()
            .unwrap()
            .get(&gfx_cmd2)
            .cloned()
            .unwrap_or_default();
        assert!(!ops2.contains(&"set_blend_factor"));
        assert!(!ops2.contains(&"set_stencil_reference"));
    }

    // Re-set then Reset clears both persisted dynamic OM values as well.
    unsafe {
        cmd_om_set_blend_factor(cl_ptr, &factor);
        cmd_om_set_stencil_ref(cl_ptr, 0x77);
        assert_eq!(
            cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()),
            S_OK
        );
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.blend_factor, None);
        assert_eq!(rec.stencil_ref, None);
    }
}

#[test]
fn uma_auto_import_halves_failed_slab_and_clamps_to_host_max_buffer_bytes() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use gantry_host_api::device::Features;

    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const REGION_SIZE: usize = 1024 * 1024;
    const MAX_IMPORT_BYTES: u64 = 256 * KIB;
    const PAGE_READWRITE: u32 = 0x04;

    struct NoopPin;
    impl GuestMemoryPin for NoopPin {}
    struct CountPinner {
        pins: AtomicUsize,
        last_size: AtomicUsize,
    }
    impl GuestMemoryPinner for CountPinner {
        fn pin_readable(&self, _addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pins.fetch_add(1, Ordering::Relaxed);
            self.last_size.store(size, Ordering::Relaxed);
            Some(Box::new(NoopPin))
        }
    }

    struct CappedImportHost {
        inner: gantry_host_api::mock::MockHost,
        import_limit: u64,
        attempted_sizes: Mutex<Vec<u64>>,
    }
    impl HostGpu for CappedImportHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn host_memory_import_alignment(&self) -> Option<u64> {
            Some(64 * KIB)
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            _host_ptr: usize,
        ) -> GpuResult<BufferId> {
            self.attempted_sizes.lock().unwrap().push(desc.size);
            if desc.size > self.import_limit {
                return Err(GpuError::OutOfMemory);
            }
            self.inner.create_buffer(desc)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: BufferId) {
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(&self, id: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn texture_desc(&self, id: TextureId) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, id: CommandListId) {
            self.inner.destroy_command_list(id);
        }
        fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(id)
        }
        fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(id)
        }
        fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(id)
        }
        fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(id, barriers)
        }
        fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(id, copy)
        }
        fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(id, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            id: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(id, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            id: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(id, copy)
        }
        fn clear_render_target(
            &self,
            id: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(id, view, color)
        }
        fn clear_depth_stencil(
            &self,
            id: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(id, view, depth, stencil)
        }
        fn begin_render_pass(&self, id: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
            self.inner.begin_render_pass(id, desc)
        }
        fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(id)
        }
        fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(id, vps)
        }
        fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(id, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            id: CommandListId,
            pipe: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(id, pipe)
        }
        fn bind_compute_pipeline(
            &self,
            id: CommandListId,
            pipe: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(id, pipe)
        }
        fn set_root_constants(
            &self,
            id: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(id, constants)
        }
        fn set_root_descriptor(
            &self,
            id: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(id, descriptor)
        }
        fn set_descriptor_table(
            &self,
            id: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(id, table)
        }
        fn set_vertex_buffers(
            &self,
            id: CommandListId,
            slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(id, slot, views)
        }
        fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(id, view)
        }
        fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(id, args)
        }
        fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(id, args)
        }
        fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(id, args)
        }
        fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(value)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    assert_eq!(
        effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 8 * 1024 * MIB, 64 * KIB),
        MAX_UMA_AUTO_IMPORT_WINDOW
    );
    assert_eq!(
        effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 2 * 1024 * MIB, 64 * KIB),
        2 * 1024 * MIB
    );
    assert_eq!(
        effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 128 * MIB + 123, 64 * KIB),
        128 * MIB
    );
    assert_eq!(
        effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 0, 64 * KIB),
        MAX_UMA_AUTO_IMPORT_WINDOW
    );
    assert_eq!(
        effective_uma_max_window(MAX_UMA_AUTO_IMPORT_WINDOW, 32 * KIB, 64 * KIB),
        0
    );

    let backing = vec![0u8; REGION_SIZE + 64 * 1024];
    let base_va = (backing.as_ptr() as usize + 65535) & !65535;
    let base_va_u64 = base_va as u64;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        (base_va_u64..base_va_u64 + REGION_SIZE as u64)
            .contains(&va)
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: REGION_SIZE,
                region_base: base_va,
                region_size: REGION_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
    });

    let host = Arc::new(CappedImportHost {
        inner: gantry_host_api::mock::MockHost::new(),
        import_limit: MAX_IMPORT_BYTES,
        attempted_sizes: Mutex::new(Vec::new()),
    });
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let pinner = Arc::new(CountPinner {
        pins: AtomicUsize::new(0),
        last_size: AtomicUsize::new(0),
    });
    let uma = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(pinner.clone()),
        true,
    ));
    assert_eq!(
        uma.max_window,
        effective_uma_max_window(
            MAX_UMA_AUTO_IMPORT_WINDOW,
            host_dyn.features().max_buffer_bytes,
            64 * KIB
        )
    );

    let target_va = base_va_u64 + 512 * KIB + 128;
    let (buf_id, off, rem) = uma
        .resolve_or_auto_import_buffer(target_va, 1024)
        .expect("halving fallback should succeed at 256 KiB");
    assert_eq!(
        *host.attempted_sizes.lock().unwrap(),
        vec![1024 * KIB, 512 * KIB, 256 * KIB]
    );
    assert_eq!(pinner.pins.load(Ordering::Relaxed), 3);
    assert_eq!(pinner.last_size.load(Ordering::Relaxed), 256 * KIB as usize);
    assert!(rem >= 1024);
    assert_eq!(host_dyn.buffer_desc(buf_id).unwrap().size, 256 * KIB);
    assert_eq!(off % 128, 0);
}

#[test]
fn texture_state_transitions_commit_only_after_submit_and_clear_on_reset() {
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;

    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let tex_desc = gantry_host_api::resource::TextureDesc::texture_2d(
        16,
        16,
        Format::R8G8B8A8Unorm,
        gantry_host_api::resource::TextureUsage {
            render_target: true,
            copy_source: true,
            sampled: true,
            ..Default::default()
        },
    )
    .with_mips(2)
    .starting_in(ResourceState::RenderTarget);
    let tex_id = host.create_texture(&tex_desc).expect("texture");
    let tracker = UploadTracker::default();
    let res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 2,
            format: 28,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        },
        crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        crate::types::D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );
    res.state
        .inner
        .set_tracked_texture_state(ResourceState::RenderTarget);

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // 1. Subresource-1-only barrier must NOT update subresource-0 tracked state.
    let sub1_barrier = D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        u: crate::types::D3D12_RESOURCE_BARRIER_UNION {
            transition: crate::types::D3D12_RESOURCE_TRANSITION_BARRIER {
                resource: res.as_void_ptr(),
                subresource: 1,
                state_before: 0x4,  // RENDER_TARGET
                state_after: 0x800, // COPY_SOURCE
            },
        },
    };
    unsafe {
        cmd_resource_barrier(cl_ptr, 1, &sub1_barrier);
    }
    cl.state.apply_texture_state_transitions();
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::RenderTarget
    );

    // 2. Whole-resource legacy ResourceBarrier records pending transition without mutating
    //    live state until commit; Reset drops it cleanly.
    let whole_barrier = D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        u: crate::types::D3D12_RESOURCE_BARRIER_UNION {
            transition: crate::types::D3D12_RESOURCE_TRANSITION_BARRIER {
                resource: res.as_void_ptr(),
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: 0x4,  // RENDER_TARGET
                state_after: 0x800, // COPY_SOURCE
            },
        },
    };
    unsafe {
        cmd_resource_barrier(cl_ptr, 1, &whole_barrier);
    }
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::RenderTarget
    );
    unsafe {
        assert_eq!(
            cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()),
            S_OK
        );
    }
    cl.state.apply_texture_state_transitions();
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::RenderTarget
    );

    // 3. Re-record and commit via apply_texture_state_transitions (simulating submit Ok).
    unsafe {
        cmd_resource_barrier(cl_ptr, 1, &whole_barrier);
    }
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::RenderTarget
    );
    cl.state.apply_texture_state_transitions();
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::CopySource
    );

    // 4. Enhanced Barrier (slot 146) transitions CopySource -> PixelShaderResource on commit.
    let tb = crate::enhanced_barriers::D3D12_TEXTURE_BARRIER {
        sync_before: 0,
        sync_after: 0,
        access_before: 0,
        access_after: 0,
        layout_before: crate::enhanced_barriers::D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        layout_after: crate::enhanced_barriers::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        p_resource: res.as_void_ptr(),
        subresources: crate::enhanced_barriers::D3D12_BARRIER_SUBRESOURCE_RANGE {
            index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            num_mip_levels: 0,
            first_array_slice: 0,
            num_array_slices: 0,
            first_plane: 0,
            num_planes: 0,
        },
        flags: 0,
    };
    let group = crate::enhanced_barriers::D3D12_BARRIER_GROUP {
        ty: D3D12_BARRIER_TYPE_TEXTURE,
        num_barriers: 1,
        u: crate::enhanced_barriers::D3D12_BARRIER_GROUP_UNION {
            p_texture_barriers: &tb,
        },
    };
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_146(cl_ptr, 1, (&group as *const _) as usize, 0),
            S_OK
        );
    }
    // Uncommitted enhanced barrier must NOT mutate live state.
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::CopySource
    );
    cl.state.apply_texture_state_transitions();
    assert_eq!(
        res.state.inner.current_texture_state(),
        ResourceState::ShaderResource
    );
}

#[test]
fn uma_contiguous_committed_readable_span_coalesces_adjacent_runs() {
    use crate::exports::GuestVirtualAllocation;

    const KIB: u64 = 1024;
    const BASE: u64 = 0x0000_0500_0000_0000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_NOACCESS: u32 = 0x01;

    let make_run = |start: u64, size: u64, committed: bool, protection: u32| {
        (start, size, committed, protection)
    };
    let runs = vec![
        make_run(BASE, 64 * KIB, false, PAGE_READWRITE), // uncommitted guard
        make_run(BASE + 64 * KIB, 64 * KIB, true, PAGE_READWRITE), // run 1 (before)
        make_run(BASE + 128 * KIB, 64 * KIB, true, PAGE_READWRITE), // run 2 (initial)
        make_run(BASE + 192 * KIB, 64 * KIB, true, PAGE_READWRITE), // run 3 (after)
        make_run(BASE + 256 * KIB, 64 * KIB, true, PAGE_NOACCESS), // unreadable stop
        // Disjoint run past a gap.
        make_run(BASE + 512 * KIB, 64 * KIB, true, PAGE_READWRITE),
    ];
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        runs.iter()
            .find(|&&(start, size, _, _)| va >= start && va < start + size)
            .map(
                |&(start, size, committed, protection)| GuestVirtualAllocation {
                    allocation_base: BASE as usize,
                    allocation_size: (576 * KIB) as usize,
                    region_base: start as usize,
                    region_size: size as usize,
                    committed,
                    protection,
                    is_physical: false,
                },
            )
    });

    // Coalesces run 1 + run 2 + run 3, stops at uncommitted head and unreadable tail.
    assert_eq!(
        contiguous_committed_readable_span(&query, BASE + 128 * KIB + 16, 4 * KIB, 1024 * KIB),
        Ok((BASE + 64 * KIB, 192 * KIB))
    );
    // Respects max_window once [va .. va + min_span) is covered (run 2 + run 3 = 128 KiB).
    assert_eq!(
        contiguous_committed_readable_span(&query, BASE + 128 * KIB, 4 * KIB, 128 * KIB),
        Ok((BASE + 128 * KIB, 128 * KIB))
    );
    // When min_span straddles forward past max_window, forward walk still includes the next
    // contiguous run so valid straddling spans aren't falsely rejected.
    assert_eq!(
        contiguous_committed_readable_span(&query, BASE + 128 * KIB + 48 * KIB, 32 * KIB, 64 * KIB),
        Ok((BASE + 128 * KIB, 128 * KIB))
    );
    // Rejects zero, unmapped, uncommitted, and unreadable initial runs.
    assert_eq!(
        contiguous_committed_readable_span(&query, 0, 16, 64 * KIB),
        Err("zero_va")
    );
    assert_eq!(
        contiguous_committed_readable_span(&query, BASE + 400 * KIB, 16, 64 * KIB),
        Err("unmapped_va")
    );
    assert_eq!(
        contiguous_committed_readable_span(&query, BASE + 16, 16, 64 * KIB),
        Err("uncommitted")
    );
    assert_eq!(
        contiguous_committed_readable_span(&query, BASE + 256 * KIB + 16, 16, 64 * KIB),
        Err("unreadable")
    );
}

#[test]
fn uma_auto_importer_coalesces_multi_run_arena_for_buffer_and_slab() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    const KIB: usize = 1024;
    const RUN_SIZE: usize = 64 * KIB;
    const ARENA_SIZE: usize = 3 * RUN_SIZE;
    const PAGE_READWRITE: u32 = 0x04;

    struct NoopPin;
    impl GuestMemoryPin for NoopPin {}
    struct NoopPinner;
    impl GuestMemoryPinner for NoopPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(NoopPin))
        }
    }

    let backing = vec![0u8; ARENA_SIZE + RUN_SIZE];
    let base_va = (backing.as_ptr() as usize + (RUN_SIZE - 1)) & !(RUN_SIZE - 1);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr < base_va || addr >= base_va + ARENA_SIZE {
            return None;
        }
        let run_idx = (addr - base_va) / RUN_SIZE;
        Some(GuestVirtualAllocation {
            allocation_base: base_va,
            allocation_size: ARENA_SIZE,
            region_base: base_va + run_idx * RUN_SIZE,
            region_size: RUN_SIZE,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    });

    let host_impl = Arc::new(ReplayTestHost::new());
    *host_impl.import_align.lock().unwrap() = Some(RUN_SIZE as u64);
    let host: Arc<dyn HostGpu> = host_impl;
    // 1. resolve_or_auto_import_buffer discovers all 3 contiguous 64 KiB runs as one slab.
    let reg1 = Arc::new(BufferAddressRegistry::default());
    let uma1 = UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&reg1),
        Some(Arc::clone(&query)),
        Some(Arc::new(NoopPinner)),
        true,
    );
    let (buf1, off1, rem1) = uma1
        .resolve_or_auto_import_buffer((base_va + RUN_SIZE - 256) as u64, 1024)
        .expect("multi-run buffer import");
    assert_eq!(off1, (RUN_SIZE - 256) as u64);
    assert_eq!(rem1, (ARENA_SIZE - (RUN_SIZE - 256)) as u64);
    assert_eq!(host.buffer_desc(buf1).unwrap().size, ARENA_SIZE as u64);

    // 2. resolve_or_import_slab also discovers all 3 contiguous runs as one slab.
    let reg2 = Arc::new(BufferAddressRegistry::default());
    let uma2 = UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&reg2),
        Some(query),
        Some(Arc::new(NoopPinner)),
        true,
    );
    let (buf2, off2) = uma2
        .resolve_or_import_slab((base_va + RUN_SIZE - 256) as u64, 1024)
        .expect("multi-run slab import");
    assert_eq!(off2, (RUN_SIZE - 256) as u64);
    assert_eq!(host.buffer_desc(buf2).unwrap().size, ARENA_SIZE as u64);
}

#[test]
fn uma_import_overlap_fallback_creates_coherent_guest_va_sync_buffer_and_drops_safely() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::{ActiveHostImportRegistry, UploadTracker};
    use gantry_host_api::device::Features;

    const KIB: usize = 1024;
    const PAGE: usize = 4 * KIB;
    const ALIGN: usize = 64 * KIB;
    const ARENA_SIZE: usize = 4 * ALIGN;
    const PAGE_READWRITE: u32 = 0x04;

    struct TrackingPin {
        dropped: Arc<AtomicUsize>,
    }
    impl Drop for TrackingPin {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl GuestMemoryPin for TrackingPin {}

    struct TrackingPinner {
        pinned: AtomicUsize,
        dropped: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for TrackingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pinned.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(TrackingPin {
                dropped: Arc::clone(&self.dropped),
            }))
        }
    }

    struct FallbackTestHost {
        inner: gantry_host_api::mock::MockHost,
        features: Features,
        created_buffers: AtomicUsize,
        destroyed_buffers: Arc<AtomicUsize>,
        fail_wait_idle: AtomicBool,
    }
    impl HostGpu for FallbackTestHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn host_memory_import_alignment(&self) -> Option<u64> {
            Some(ALIGN as u64)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.created_buffers.fetch_add(1, Ordering::Relaxed);
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: BufferId) {
            self.destroyed_buffers.fetch_add(1, Ordering::Relaxed);
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(&self, id: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn texture_desc(&self, id: TextureId) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, id: CommandListId) {
            self.inner.destroy_command_list(id);
        }
        fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(id)
        }
        fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(id)
        }
        fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(id)
        }
        fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(id, barriers)
        }
        fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(id, copy)
        }
        fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(id, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            id: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(id, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            id: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(id, copy)
        }
        fn clear_render_target(
            &self,
            id: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(id, view, color)
        }
        fn clear_depth_stencil(
            &self,
            id: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(id, view, depth, stencil)
        }
        fn begin_render_pass(&self, id: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
            self.inner.begin_render_pass(id, desc)
        }
        fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(id)
        }
        fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(id, vps)
        }
        fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(id, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            id: CommandListId,
            pipe: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(id, pipe)
        }
        fn bind_compute_pipeline(
            &self,
            id: CommandListId,
            pipe: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(id, pipe)
        }
        fn set_root_constants(
            &self,
            id: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(id, constants)
        }
        fn set_root_descriptor(
            &self,
            id: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(id, descriptor)
        }
        fn set_descriptor_table(
            &self,
            id: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(id, table)
        }
        fn set_vertex_buffers(
            &self,
            id: CommandListId,
            slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(id, slot, views)
        }
        fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(id, view)
        }
        fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(id, args)
        }
        fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(id, args)
        }
        fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(id, args)
        }
        fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(value)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            if self.fail_wait_idle.load(Ordering::Relaxed) {
                return Err(GpuError::DeviceLost);
            }
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let mut backing = vec![0u8; ARENA_SIZE + ALIGN];
    let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let base_off = base_va - backing.as_ptr() as usize;
    // Seed initial vertex data in guest RAM.
    backing[base_off + 128..base_off + 136].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        (base_va..base_va + ARENA_SIZE)
            .contains(&addr)
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: ARENA_SIZE,
                region_base: base_va,
                region_size: ARENA_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
    });

    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    // Reserve a conflicting live host import directly inside `[base_va .. base_va + ALIGN)`.
    let _blocker = active_imports
        .try_reserve(base_va, ALIGN)
        .expect("reserve conflicting import");

    // 1. Without upload_tracker, backwards-compatible UmaAutoImporter returns Err("import_overlap").
    let mock_no_tracker_impl = Arc::new(ReplayTestHost::new());
    *mock_no_tracker_impl.import_align.lock().unwrap() = Some(ALIGN as u64);
    let mock_no_tracker: Arc<dyn HostGpu> = mock_no_tracker_impl;
    let reg_no_tracker = Arc::new(BufferAddressRegistry::default());
    let uma_no_tracker = UmaAutoImporter::new(
        Arc::clone(&mock_no_tracker),
        Arc::clone(&reg_no_tracker),
        Some(Arc::clone(&query)),
        Some(Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
        })),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports));
    assert_eq!(
        uma_no_tracker.resolve_or_auto_import_buffer((base_va + 128) as u64, 512),
        Err("import_overlap")
    );

    // 2. With upload_tracker, fallback creates a coherent GuestVaSync buffer, populates initial
    //    bytes, deduplicates on repeat calls, syncs updates on flush_all_mapped, and cleans up
    //    safely on Drop when wait_idle succeeds.
    let inner_mock = gantry_host_api::mock::MockHost::new();
    let mut features = inner_mock.features().clone();
    features.max_buffer_bytes = 64 * KIB as u64;
    let destroyed = Arc::new(AtomicUsize::new(0));
    let host = Arc::new(FallbackTestHost {
        inner: inner_mock,
        features,
        created_buffers: AtomicUsize::new(0),
        destroyed_buffers: Arc::clone(&destroyed),
        fail_wait_idle: AtomicBool::new(false),
    });
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dropped_pins = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(TrackingPinner {
        pinned: AtomicUsize::new(0),
        dropped: Arc::clone(&dropped_pins),
    });
    let tracker = Arc::new(UploadTracker::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Some(Arc::clone(&query)),
        Some(pinner.clone()),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports))
    .with_upload_tracker(Arc::clone(&tracker))
    .with_max_window_for_test(ARENA_SIZE as u64);

    // Request exceeding host max_buffer_bytes cap (64 KiB) fails cleanly with import_overlap.
    assert_eq!(
        uma.resolve_or_auto_import_buffer((base_va + 128) as u64, (128 * KIB) as u64),
        Err("import_overlap")
    );
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);

    let (buf_id, off, rem) = uma
        .resolve_or_auto_import_buffer((base_va + 128) as u64, 512)
        .expect("overlap fallback should succeed");
    assert_eq!(off, 128);
    assert!(rem >= 512);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(pinner.pinned.load(Ordering::Relaxed), 1);
    assert_eq!(host_dyn.buffer_desc(buf_id).unwrap().size, PAGE as u64);

    // Initial bytes are immediately populated in host buffer.
    let mut readback = [0u8; 8];
    let mut mapped = host_dyn.map_buffer(buf_id, 128, 8).unwrap();
    mapped.read(0, &mut readback).unwrap();
    host_dyn.unmap_buffer(mapped);
    assert_eq!(readback, [1, 2, 3, 4, 5, 6, 7, 8]);

    // Repeat IASetVertexBuffers call hits BufferAddressRegistry in O(1) with zero re-alloc.
    let (buf_id2, off2, _rem2) = uma
        .resolve_or_auto_import_buffer((base_va + 128) as u64, 512)
        .expect("deduplicated fallback hit");
    assert_eq!(buf_id2, buf_id);
    assert_eq!(off2, off);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);

    // Mutating guest RAM and flushing UploadTracker updates the host buffer coherently.
    backing[base_off + 128..base_off + 136].copy_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2]);
    tracker.flush_all_mapped().unwrap();
    let mut mapped = host_dyn.map_buffer(buf_id, 128, 8).unwrap();
    mapped.read(0, &mut readback).unwrap();
    host_dyn.unmap_buffer(mapped);
    assert_eq!(readback, [9, 8, 7, 6, 5, 4, 3, 2]);

    // Dropping UmaAutoImporter after wait_idle() == Ok destroys buffer and drops pin.
    assert_eq!(destroyed.load(Ordering::Relaxed), 0);
    assert_eq!(dropped_pins.load(Ordering::Relaxed), 0);
    drop(uma);
    assert_eq!(destroyed.load(Ordering::Relaxed), 1);
    assert_eq!(dropped_pins.load(Ordering::Relaxed), 1);

    // 3. Respects MAX_UMA_OVERLAP_FALLBACK_COUNT cap and leaks buffer+pin on wait_idle error.
    let fail_destroyed = Arc::new(AtomicUsize::new(0));
    let fail_inner = gantry_host_api::mock::MockHost::new();
    let fail_features = fail_inner.features().clone();
    let fail_host = Arc::new(FallbackTestHost {
        inner: fail_inner,
        features: fail_features,
        created_buffers: AtomicUsize::new(0),
        destroyed_buffers: Arc::clone(&fail_destroyed),
        fail_wait_idle: AtomicBool::new(true),
    });
    let fail_dropped_pins = Arc::new(AtomicUsize::new(0));
    let fail_pinner = Arc::new(TrackingPinner {
        pinned: AtomicUsize::new(0),
        dropped: Arc::clone(&fail_dropped_pins),
    });
    let fail_tracker = Arc::new(UploadTracker::default());
    let fail_reg = Arc::new(BufferAddressRegistry::default());
    let fail_uma = UmaAutoImporter::new(
        fail_host.clone(),
        Arc::clone(&fail_reg),
        Some(Arc::clone(&query)),
        Some(fail_pinner),
        true,
    )
    .with_active_host_imports(Arc::clone(&active_imports))
    .with_upload_tracker(fail_tracker);
    // Pre-fill count to MAX_UMA_OVERLAP_FALLBACK_COUNT - 1 and verify one succeeds, next fails.
    let (_ok_id, _, _) = fail_uma
        .resolve_or_auto_import_buffer((base_va + 128) as u64, 64)
        .expect("fallback before wait_idle failure");
    {
        let mut st = fail_uma.imported_regions.lock().unwrap();
        assert_eq!(st.fallback_buffers.len(), 1);
        assert_eq!(st.overlap_fallback_count, 1);
        assert_eq!(st.overlap_fallback_bytes, PAGE as u64);
        assert_eq!(st.no_import_fallback_count, 0);
        assert_eq!(st.no_import_fallback_bytes, 0);
        let dummy = Arc::clone(&st.fallback_buffers[0].resource_inner);
        let dummy_id = st.fallback_buffers[0].buf_id;
        while st.fallback_buffers.len() < MAX_UMA_OVERLAP_FALLBACK_COUNT {
            st.fallback_buffers.push(OverlapFallbackBuffer {
                base: base_va as u64,
                size: PAGE as u64,
                buf_id: dummy_id,
                resource_inner: Arc::clone(&dummy),
            });
            st.overlap_fallback_count += 1;
        }
    }
    assert_eq!(
        fail_uma.resolve_or_auto_import_buffer((base_va + 2 * PAGE) as u64, 64),
        Err("import_overlap")
    );
    // Drop with failing wait_idle() MUST NOT destroy the buffer or drop the pin.
    drop(fail_uma);
    assert_eq!(fail_destroyed.load(Ordering::Relaxed), 0);
    assert_eq!(fail_dropped_pins.load(Ordering::Relaxed), 0);
}

#[test]
fn uma_no_import_align_fallback_cmdlist_ib_vb_root_cbv_and_sync() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::UploadTracker;
    use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_FORMAT_R16_UINT};
    use gantry_host_api::device::Features;

    const KIB: usize = 1024;
    const PAGE: usize = 4 * KIB;
    const ALIGN: usize = 64 * KIB;
    const ARENA_SIZE: usize = 2 * ALIGN;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_NOACCESS: u32 = 0x01;

    struct TrackingPin(Arc<AtomicUsize>);
    impl Drop for TrackingPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl GuestMemoryPin for TrackingPin {}

    struct TrackingPinner {
        pinned: AtomicUsize,
        dropped: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for TrackingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pinned.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(TrackingPin(Arc::clone(&self.dropped))))
        }
    }

    let mut backing = vec![0u8; ARENA_SIZE + ALIGN];
    let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let base_off = base_va - backing.as_ptr() as usize;
    let base_va_u64 = base_va as u64;
    let unreadable_va = base_va_u64 + 0x40_0000;

    // Place IB, VB, and root CBV in separate 4 KiB pages to exercise multi-buffer fallback.
    let ib_off = 0x0000 + 64;
    let vb_off = PAGE + 128;
    let cbv_off = 2 * PAGE + 256;
    backing[base_off + ib_off..base_off + ib_off + 6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    backing[base_off + vb_off..base_off + vb_off + 8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    backing[base_off + cbv_off..base_off + cbv_off + 8]
        .copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        if (base_va..base_va + ARENA_SIZE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: ARENA_SIZE,
                region_base: base_va,
                region_size: ARENA_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if va == unreadable_va {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE,
                region_base: addr,
                region_size: PAGE,
                committed: true,
                protection: PAGE_NOACCESS,
                is_physical: false,
            })
        } else {
            None
        }
    });

    // 1. Without upload_tracker, missing import alignment still fails closed with no_import_align.
    let no_tracker_host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let no_tracker_uma = UmaAutoImporter::new(
        Arc::clone(&no_tracker_host),
        Arc::new(BufferAddressRegistry::default()),
        Some(Arc::clone(&query)),
        Some(Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
        })),
        true,
    );
    assert_eq!(
        no_tracker_uma.resolve_or_auto_import_buffer(base_va_u64 + ib_off as u64, 6),
        Err("no_import_align")
    );

    // 2. With upload_tracker + memory_pinner and import_alignment == None, IB, VB, and root CBV
    //    succeed through GuestVaSync fallback and mirror subsequent guest writes.
    let host_impl = Arc::new(ReplayTestHost::new());
    assert_eq!(host_impl.host_memory_import_alignment(), None);
    let host_dyn: Arc<dyn HostGpu> = host_impl;
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = Arc::new(UploadTracker::default());
    let dropped_pins = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(TrackingPinner {
        pinned: AtomicUsize::new(0),
        dropped: Arc::clone(&dropped_pins),
    });
    let uma = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(Arc::clone(&query)),
            Some(pinner.clone()),
            true,
        )
        .with_upload_tracker(Arc::clone(&tracker)),
    );

    // Sibling `resolve_or_import_slab` stays zero-copy-only and returns None cleanly.
    assert_eq!(
        uma.resolve_or_import_slab(base_va_u64 + ib_off as u64, 6),
        None
    );

    // Unreadable VA fails closed; `require_full_span` enforces span bounds.
    assert_eq!(
        uma.resolve_or_auto_import_buffer(unreadable_va, 16),
        Err("unreadable")
    );
    assert_eq!(
        uma.resolve_or_auto_import_buffer(base_va_u64 + ARENA_SIZE as u64 - 16, 64),
        Err("span_exceeds_buffer")
    );

    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let rs_id = host_dyn
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Cbv {
                shader_register: 0,
                register_space: 0,
            },
        ]))
        .expect("rs");
    let rs = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );

    let ib_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + ib_off as u64,
        size_in_bytes: 6,
        format: DXGI_FORMAT_R16_UINT,
    };
    let vb_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: base_va_u64 + vb_off as u64,
        size_in_bytes: 8,
        stride_in_bytes: 4,
    };
    let cl_ptr = cl.as_void_ptr();
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    unsafe {
        (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.ia_set_index_buffer)(cl_ptr, &ib_view);
        (xvt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb_view);
        (xvt.set_graphics_root_constant_buffer_view)(cl_ptr, 0, base_va_u64 + cbv_off as u64);
    }

    let (ib_buf, ib_bound_off, vb_buf, vb_bound_off, cbv_host_addr) = {
        let rec = cl.state.recording.lock().unwrap();
        let ib = rec.index_buffer.expect("index buffer bound");
        let (_, vbs) = rec
            .vertex_buffers
            .iter()
            .find(|(slot, _)| *slot == 0)
            .expect("vertex buffer bound");
        let (cbv_addr, cbv_rem, cbv_buf_id, _) = rec
            .graphics_root
            .descriptors
            .get(&0)
            .copied()
            .expect("root cbv bound");
        assert!(cbv_rem >= 256);
        assert!(cbv_buf_id.is_some());
        (ib.buffer, ib.offset, vbs[0].buffer, vbs[0].offset, cbv_addr)
    };
    let (cbv_buf, cbv_bound_off, _) = buffer_addrs
        .resolve(base_va_u64 + cbv_off as u64)
        .expect("cbv registered");
    assert_eq!(
        host_dyn.buffer_address(cbv_buf).unwrap() + cbv_bound_off,
        cbv_host_addr
    );
    assert_eq!(pinner.pinned.load(Ordering::Relaxed), 3);

    let read_host = |buf: BufferId, off: u64, len: usize| {
        let mut out = vec![0u8; len];
        let mut mapped = host_dyn.map_buffer(buf, off, len as u64).unwrap();
        mapped.read(0, &mut out).unwrap();
        host_dyn.unmap_buffer(mapped);
        out
    };
    assert_eq!(read_host(ib_buf, ib_bound_off, 6), [0, 0, 1, 0, 2, 0]);
    assert_eq!(read_host(vb_buf, vb_bound_off, 8), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(
        read_host(cbv_buf, cbv_bound_off, 8),
        [10, 20, 30, 40, 50, 60, 70, 80]
    );

    // Mutate guest RAM and verify flush_all_mapped updates all three fallback buffers.
    backing[base_off + ib_off..base_off + ib_off + 6].copy_from_slice(&[2, 0, 1, 0, 0, 0]);
    backing[base_off + vb_off..base_off + vb_off + 8].copy_from_slice(&[8, 7, 6, 5, 4, 3, 2, 1]);
    backing[base_off + cbv_off..base_off + cbv_off + 8]
        .copy_from_slice(&[80, 70, 60, 50, 40, 30, 20, 10]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(read_host(ib_buf, ib_bound_off, 6), [2, 0, 1, 0, 0, 0]);
    assert_eq!(read_host(vb_buf, vb_bound_off, 8), [8, 7, 6, 5, 4, 3, 2, 1]);
    assert_eq!(
        read_host(cbv_buf, cbv_bound_off, 8),
        [80, 70, 60, 50, 40, 30, 20, 10]
    );

    // 3. Cap exhaustion returns original `no_import_align` token (not `import_overlap`).
    {
        let mut st = uma.imported_regions.lock().unwrap();
        assert_eq!(st.no_import_fallback_count, 3);
        assert_eq!(st.overlap_fallback_count, 0);
        assert_eq!(st.overlap_fallback_bytes, 0);
        let dummy = Arc::clone(&st.fallback_buffers[0].resource_inner);
        let dummy_id = st.fallback_buffers[0].buf_id;
        while st.fallback_buffers.len() < MAX_UMA_NO_IMPORT_FALLBACK_COUNT {
            st.fallback_buffers.push(OverlapFallbackBuffer {
                base: base_va_u64,
                size: PAGE as u64,
                buf_id: dummy_id,
                resource_inner: Arc::clone(&dummy),
            });
            st.no_import_fallback_count += 1;
        }
    }
    assert_eq!(
        uma.resolve_or_auto_import_buffer(base_va_u64 + (4 * PAGE) as u64, 64),
        Err("no_import_align")
    );
    // Reset count and verify total-byte cap also returns `no_import_align`.
    {
        let mut st = uma.imported_regions.lock().unwrap();
        st.fallback_buffers.truncate(3);
        st.no_import_fallback_count = 3;
        st.no_import_fallback_bytes = MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES;
    }
    assert_eq!(
        uma.resolve_or_auto_import_buffer(base_va_u64 + (4 * PAGE) as u64, 64),
        Err("no_import_align")
    );

    drop(cl);
    drop(uma);
    assert_eq!(dropped_pins.load(Ordering::Relaxed), 3);

    // 4. Single-buffer cap exceeding max_buffer_bytes preserves `no_import_align`.
    let mut small_host = ReplayTestHost::new();
    let mut small_features: Features = small_host.features.clone();
    small_features.max_buffer_bytes = 64 * KIB as u64;
    small_host.features = small_features;
    let small_uma = UmaAutoImporter::new(
        Arc::new(small_host),
        Arc::new(BufferAddressRegistry::default()),
        Some(query),
        Some(Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
        })),
        true,
    )
    .with_upload_tracker(Arc::new(UploadTracker::default()))
    .with_max_window_for_test(ARENA_SIZE as u64);
    assert_eq!(
        small_uma.resolve_or_auto_import_buffer(base_va_u64, (96 * KIB) as u64),
        Err("no_import_align")
    );
}

#[test]
fn uma_import_unsupported_falls_back_immediately_without_bisection() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::UploadTracker;

    const KIB: usize = 1024;
    const PAGE: usize = 4 * KIB;
    const ALIGN: usize = 64 * KIB;
    const ARENA_SIZE: usize = 4 * ALIGN;
    const PAGE_READWRITE: u32 = 0x04;

    struct TrackingPin(Arc<AtomicUsize>);
    impl Drop for TrackingPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl GuestMemoryPin for TrackingPin {}

    struct TrackingPinner {
        pinned: AtomicUsize,
        dropped: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for TrackingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pinned.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(TrackingPin(Arc::clone(&self.dropped))))
        }
    }

    let mut backing = vec![0u8; ARENA_SIZE + ALIGN];
    let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let base_off = base_va - backing.as_ptr() as usize;
    backing[base_off + 64..base_off + 72].copy_from_slice(&[11, 22, 33, 44, 55, 66, 77, 88]);

    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        (base_va..base_va + ARENA_SIZE)
            .contains(&addr)
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: ARENA_SIZE,
                region_base: base_va,
                region_size: ARENA_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
    });

    let make_host = |max_buffer_bytes: u64| {
        let mut host = ReplayTestHost::new();
        host.features.max_buffer_bytes = max_buffer_bytes;
        *host.import_align.lock().unwrap() = Some(ALIGN as u64);
        host.import_unsupported.store(true, Ordering::Relaxed);
        Arc::new(host)
    };

    // 1. Without upload_tracker, returns `import_unsupported` with exactly one import attempt.
    let host_no_tracker = make_host(ARENA_SIZE as u64);
    let uma_no_tracker = UmaAutoImporter::new(
        host_no_tracker.clone(),
        Arc::new(BufferAddressRegistry::default()),
        Some(Arc::clone(&query)),
        Some(Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
        })),
        true,
    );
    assert_eq!(
        uma_no_tracker.resolve_or_auto_import_buffer((base_va + 64) as u64, 128),
        Err("import_unsupported")
    );
    assert_eq!(host_no_tracker.import_attempts.load(Ordering::Relaxed), 1);
    assert_eq!(host_no_tracker.created_buffers.load(Ordering::Relaxed), 0);

    // 2. With upload_tracker, falls back immediately on `Unsupported` with exactly one attempt.
    let host = make_host(ARENA_SIZE as u64);
    let tracker = Arc::new(UploadTracker::default());
    let dropped_pins = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(TrackingPinner {
        pinned: AtomicUsize::new(0),
        dropped: Arc::clone(&dropped_pins),
    });
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::new(BufferAddressRegistry::default()),
        Some(Arc::clone(&query)),
        Some(pinner.clone()),
        true,
    )
    .with_upload_tracker(Arc::clone(&tracker));

    // Sibling `resolve_or_import_slab` returns None cleanly with one import attempt.
    assert_eq!(uma.resolve_or_import_slab((base_va + 64) as u64, 128), None);
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 1);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);

    let (buf_id, off, rem) = uma
        .resolve_or_auto_import_buffer((base_va + 64) as u64, 128)
        .expect("unsupported import falls back to GuestVaSync");
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 2);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(off, 64);
    assert!(rem >= 128);
    assert_eq!(host.buffer_desc(buf_id).unwrap().size, PAGE as u64);

    let mut readback = [0u8; 8];
    let mut mapped = host.map_buffer(buf_id, 64, 8).unwrap();
    mapped.read(0, &mut readback).unwrap();
    host.unmap_buffer(mapped);
    assert_eq!(readback, [11, 22, 33, 44, 55, 66, 77, 88]);

    backing[base_off + 64..base_off + 72].copy_from_slice(&[88, 77, 66, 55, 44, 33, 22, 11]);
    tracker.flush_all_mapped().unwrap();
    let mut mapped = host.map_buffer(buf_id, 64, 8).unwrap();
    mapped.read(0, &mut readback).unwrap();
    host.unmap_buffer(mapped);
    assert_eq!(readback, [88, 77, 66, 55, 44, 33, 22, 11]);

    drop(uma);
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 1);
    // 1 pin dropped immediately after failed import in resolve_or_import_slab,
    // 1 pin dropped after failed import in ensure_imported, 1 pin owned by GuestVaSync.
    assert_eq!(dropped_pins.load(Ordering::Relaxed), 3);

    // 3. Over-cap request returns `import_unsupported` (not `import_overlap`).
    let small_host = make_host(64 * KIB as u64);
    let small_uma = UmaAutoImporter::new(
        small_host.clone(),
        Arc::new(BufferAddressRegistry::default()),
        Some(query),
        Some(Arc::new(TrackingPinner {
            pinned: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
        })),
        true,
    )
    .with_upload_tracker(Arc::new(UploadTracker::default()))
    .with_max_window_for_test(ARENA_SIZE as u64);
    assert_eq!(
        small_uma.resolve_or_auto_import_buffer((base_va + 64) as u64, (96 * KIB) as u64),
        Err("import_unsupported")
    );
    assert_eq!(small_host.created_buffers.load(Ordering::Relaxed), 0);
}

#[test]
fn uma_fallback_caps_split_and_isolated_by_kind() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::{ActiveHostImportRegistry, UploadTracker};

    const MIB: u64 = 1024 * 1024;
    const KIB: usize = 1024;
    const PAGE: usize = 4 * KIB;
    const ALIGN: usize = 64 * KIB;
    const ARENA_SIZE: usize = 4 * ALIGN;
    const PAGE_READWRITE: u32 = 0x04;

    // 1. Verify exact cap constants and `host.features().max_buffer_bytes` clamping.
    assert_eq!(MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES, 64 * MIB);
    assert_eq!(MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES, 256 * MIB);
    assert_eq!(MAX_UMA_OVERLAP_FALLBACK_COUNT, 64);
    assert_eq!(
        MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES,
        (256 * MIB).min(usize::MAX as u64)
    );
    assert_eq!(
        MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES,
        (2048 * MIB).min(usize::MAX as u64)
    );
    assert_eq!(MAX_UMA_NO_IMPORT_FALLBACK_COUNT, 1024);

    assert_eq!(uma_fallback_caps(true, 0), (64 * MIB, 256 * MIB, 64));
    assert_eq!(
        uma_fallback_caps(true, 512 * MIB),
        (64 * MIB, 256 * MIB, 64)
    );
    assert_eq!(
        uma_fallback_caps(true, 128 * MIB),
        (64 * MIB, 256 * MIB, 64)
    );
    assert_eq!(
        uma_fallback_caps(true, 64 * KIB as u64),
        (64 * KIB as u64, 256 * MIB, 64)
    );
    assert_eq!(
        uma_fallback_caps(false, 0),
        (
            MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_COUNT,
        )
    );
    assert_eq!(
        uma_fallback_caps(false, 512 * MIB),
        (
            MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_COUNT,
        )
    );
    assert_eq!(
        uma_fallback_caps(false, 128 * MIB),
        (
            (128 * MIB).min(MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES),
            MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_COUNT,
        )
    );
    assert_eq!(
        uma_fallback_caps(false, 64 * KIB as u64),
        (
            64 * KIB as u64,
            MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_COUNT,
        )
    );

    struct NoopPin;
    impl GuestMemoryPin for NoopPin {}
    struct NoopPinner;
    impl GuestMemoryPinner for NoopPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(NoopPin))
        }
    }

    let backing = vec![0u8; ARENA_SIZE + ALIGN];
    let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        (base_va..base_va + ARENA_SIZE)
            .contains(&addr)
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: ARENA_SIZE,
                region_base: base_va,
                region_size: ARENA_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
    });

    // 2. `import_overlap` enforces 256 MiB / 64 caps, unaffected by exhausted no-import pool.
    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let _blocker = active_imports
        .try_reserve(base_va, ALIGN)
        .expect("reserve conflicting import");
    let overlap_host = Arc::new(ReplayTestHost::new());
    *overlap_host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let overlap_uma = UmaAutoImporter::new(
        overlap_host,
        Arc::new(BufferAddressRegistry::default()),
        Some(Arc::clone(&query)),
        Some(Arc::new(NoopPinner)),
        true,
    )
    .with_active_host_imports(active_imports)
    .with_upload_tracker(Arc::new(UploadTracker::default()))
    .with_max_window_for_test(ARENA_SIZE as u64);
    {
        let mut st = overlap_uma.imported_regions.lock().unwrap();
        st.no_import_fallback_bytes = MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES;
        st.no_import_fallback_count = MAX_UMA_NO_IMPORT_FALLBACK_COUNT;
    }
    assert!(
        overlap_uma
            .resolve_or_auto_import_buffer((base_va + 64) as u64, 128)
            .is_ok(),
        "exhausted no-import pool must not starve import_overlap"
    );
    {
        let st = overlap_uma.imported_regions.lock().unwrap();
        assert_eq!(st.overlap_fallback_count, 1);
        assert_eq!(st.overlap_fallback_bytes, PAGE as u64);
    }
    {
        let mut st = overlap_uma.imported_regions.lock().unwrap();
        st.overlap_fallback_bytes = MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES;
    }
    assert_eq!(
        overlap_uma.resolve_or_auto_import_buffer((base_va + PAGE + 64) as u64, 128),
        Err("import_overlap")
    );
    {
        let mut st = overlap_uma.imported_regions.lock().unwrap();
        st.overlap_fallback_bytes = PAGE as u64;
        st.overlap_fallback_count = MAX_UMA_OVERLAP_FALLBACK_COUNT;
    }
    assert_eq!(
        overlap_uma.resolve_or_auto_import_buffer((base_va + 2 * PAGE + 64) as u64, 128),
        Err("import_overlap")
    );

    // 3. `no_import_align` succeeds past overlap caps & when overlap pool is exhausted, and fails
    //    at 2 GiB / 1024.
    let no_align_host = Arc::new(ReplayTestHost::new());
    let no_align_uma = UmaAutoImporter::new(
        no_align_host,
        Arc::new(BufferAddressRegistry::default()),
        Some(Arc::clone(&query)),
        Some(Arc::new(NoopPinner)),
        true,
    )
    .with_upload_tracker(Arc::new(UploadTracker::default()))
    .with_max_window_for_test(ARENA_SIZE as u64);
    {
        let mut st = no_align_uma.imported_regions.lock().unwrap();
        st.overlap_fallback_bytes = MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES;
        st.overlap_fallback_count = MAX_UMA_OVERLAP_FALLBACK_COUNT;
        st.no_import_fallback_bytes = MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES;
        st.no_import_fallback_count = MAX_UMA_OVERLAP_FALLBACK_COUNT;
    }
    assert!(
        no_align_uma
            .resolve_or_auto_import_buffer((base_va + 64) as u64, 128)
            .is_ok(),
        "no_import_align must succeed past overlap caps and with exhausted overlap pool"
    );
    {
        let st = no_align_uma.imported_regions.lock().unwrap();
        assert_eq!(
            st.no_import_fallback_count,
            MAX_UMA_OVERLAP_FALLBACK_COUNT + 1
        );
        assert_eq!(
            st.no_import_fallback_bytes,
            MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES + PAGE as u64
        );
    }
    {
        let mut st = no_align_uma.imported_regions.lock().unwrap();
        st.no_import_fallback_bytes = MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES;
    }
    assert_eq!(
        no_align_uma.resolve_or_auto_import_buffer((base_va + PAGE + 64) as u64, 128),
        Err("no_import_align")
    );
    {
        let mut st = no_align_uma.imported_regions.lock().unwrap();
        st.no_import_fallback_bytes = PAGE as u64;
        st.no_import_fallback_count = MAX_UMA_NO_IMPORT_FALLBACK_COUNT;
    }
    assert_eq!(
        no_align_uma.resolve_or_auto_import_buffer((base_va + 2 * PAGE + 64) as u64, 128),
        Err("no_import_align")
    );

    // 4. `import_unsupported` succeeds past overlap caps & when overlap pool is exhausted, and
    //    fails at 2 GiB / 1024.
    let unsup_host = Arc::new(ReplayTestHost::new());
    *unsup_host.import_align.lock().unwrap() = Some(ALIGN as u64);
    unsup_host.import_unsupported.store(true, Ordering::Relaxed);
    let unsup_uma = UmaAutoImporter::new(
        unsup_host,
        Arc::new(BufferAddressRegistry::default()),
        Some(query),
        Some(Arc::new(NoopPinner)),
        true,
    )
    .with_upload_tracker(Arc::new(UploadTracker::default()))
    .with_max_window_for_test(ARENA_SIZE as u64);
    {
        let mut st = unsup_uma.imported_regions.lock().unwrap();
        st.overlap_fallback_bytes = MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES;
        st.overlap_fallback_count = MAX_UMA_OVERLAP_FALLBACK_COUNT;
        st.no_import_fallback_bytes = MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES;
        st.no_import_fallback_count = MAX_UMA_OVERLAP_FALLBACK_COUNT;
    }
    assert!(
        unsup_uma
            .resolve_or_auto_import_buffer((base_va + 64) as u64, 128)
            .is_ok(),
        "import_unsupported must succeed past overlap caps and with exhausted overlap pool"
    );
    {
        let mut st = unsup_uma.imported_regions.lock().unwrap();
        st.no_import_fallback_bytes = MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES;
    }
    assert_eq!(
        unsup_uma.resolve_or_auto_import_buffer((base_va + PAGE + 64) as u64, 128),
        Err("import_unsupported")
    );
    {
        let mut st = unsup_uma.imported_regions.lock().unwrap();
        st.no_import_fallback_bytes = PAGE as u64;
        st.no_import_fallback_count = MAX_UMA_NO_IMPORT_FALLBACK_COUNT;
    }
    assert_eq!(
        unsup_uma.resolve_or_auto_import_buffer((base_va + 2 * PAGE + 64) as u64, 128),
        Err("import_unsupported")
    );
}

#[test]
fn f16_conversion_roundtrip_and_edge_cases() {
    // Signed zeros, exact normals, subnormal, infinities, NaN.
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);

    for val in [1.0f32, -1.0, 0.5, 2.5, 65504.0, -65504.0, 0.00006103515625] {
        let h = f32_to_f16(val);
        assert_eq!(f16_to_f32(h), val, "roundtrip failed for {val}");
    }

    // Smallest positive subnormal f16 = 2^-24.
    let min_sub = f16_to_f32(0x0001);
    assert_eq!(min_sub, 2.0f32.powi(-24));
    assert_eq!(f32_to_f16(min_sub), 0x0001);

    // Overflow -> Inf, NaN -> quiet NaN.
    assert_eq!(f32_to_f16(100_000.0), 0x7C00);
    assert_eq!(f32_to_f16(-100_000.0), 0xFC00);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
    assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}

#[test]
fn expand_rectlist_vertex_data_float_half_norm_and_bounds() {
    // Layout (stride 28 bytes):
    //  0.. 8: Float32x2 (pos)
    //  8..12: Float16x2 (uv)
    // 12..16: Unorm8x4  (color)
    // 16..18: Snorm8x2  (nrm8)
    // 18..22: Unorm16x2 (u16n)
    // 22..24: Snorm16   (s16n)
    // 24..28: Uint32    (tag - preserved from v0)
    // Plus an out-of-stride element at offset 26 (Float32 reaches 30 > 28) which must not panic.
    let elems = vec![
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float16x2),
        VertexElement::new(2, 0, 12, VertexFormat::Unorm8x4),
        VertexElement::new(3, 0, 16, VertexFormat::Snorm8x2),
        VertexElement::new(4, 0, 18, VertexFormat::Unorm16x2),
        VertexElement::new(5, 0, 22, VertexFormat::Snorm16),
        VertexElement::new(6, 0, 24, VertexFormat::Uint32),
        VertexElement::new(7, 0, 26, VertexFormat::Float32),
    ];
    let stride = 28usize;
    let encode = |pos: [f32; 2],
                  uv: [f32; 2],
                  rgba: [u8; 4],
                  sn8: [i8; 2],
                  un16: [u16; 2],
                  sn16: i16,
                  tag: u32| {
        let mut v = vec![0u8; stride];
        v[0..4].copy_from_slice(&pos[0].to_le_bytes());
        v[4..8].copy_from_slice(&pos[1].to_le_bytes());
        v[8..10].copy_from_slice(&f32_to_f16(uv[0]).to_le_bytes());
        v[10..12].copy_from_slice(&f32_to_f16(uv[1]).to_le_bytes());
        v[12..16].copy_from_slice(&rgba);
        v[16] = sn8[0] as u8;
        v[17] = sn8[1] as u8;
        v[18..20].copy_from_slice(&un16[0].to_le_bytes());
        v[20..22].copy_from_slice(&un16[1].to_le_bytes());
        v[22..24].copy_from_slice(&sn16.to_le_bytes());
        v[24..28].copy_from_slice(&tag.to_le_bytes());
        v
    };
    let mut src = Vec::new();
    // Rectangle corners: v0=(0,0), v1=(10,0), v2=(10,20) => v3=(0,20)
    src.extend_from_slice(&encode(
        [0.0, 0.0],
        [0.0, 0.0],
        [10, 200, 0, 255],
        [-128, 50],
        [1000, 60000],
        -32768,
        0xDEAD_BEEF,
    ));
    src.extend_from_slice(&encode(
        [10.0, 0.0],
        [1.0, 0.0],
        [10, 50, 200, 255],
        [0, 10],
        [0, 1000],
        0,
        0x1111_1111,
    ));
    src.extend_from_slice(&encode(
        [10.0, 20.0],
        [1.0, 1.0],
        [20, 200, 100, 255],
        [10, 120],
        [2000, 50000],
        1000,
        0x2222_2222,
    ));

    let out = expand_rectlist_vertex_data(&src, stride, 1, &elems).expect("expand");
    assert_eq!(out.len(), 6 * stride);
    let v0 = &src[0..stride];
    let v1 = &src[stride..2 * stride];
    let v2 = &src[2 * stride..3 * stride];
    // Verify emitted order: (v0, v1, v2, v0, v2, v3)
    assert_eq!(&out[0..stride], v0);
    assert_eq!(&out[stride..2 * stride], v1);
    assert_eq!(&out[2 * stride..3 * stride], v2);
    assert_eq!(&out[3 * stride..4 * stride], v0);
    assert_eq!(&out[4 * stride..5 * stride], v2);
    let v3 = &out[5 * stride..6 * stride];
    assert_eq!(f32::from_le_bytes(v3[0..4].try_into().unwrap()), 0.0);
    assert_eq!(f32::from_le_bytes(v3[4..8].try_into().unwrap()), 20.0);
    assert_eq!(f16_to_f32(u16::from_le_bytes([v3[8], v3[9]])), 0.0);
    assert_eq!(f16_to_f32(u16::from_le_bytes([v3[10], v3[11]])), 1.0);
    // Unorm8x4 clamped to [0, 255]: [10+20-10=20, 200+200-50=350->255, 0+100-200=-100->0, 255]
    assert_eq!(&v3[12..16], &[20, 255, 0, 255]);
    // Snorm8x2 clamped to [-127, 127]: [-127+10-0=-117, 50+120-10=160->127]
    assert_eq!(v3[16] as i8, -117);
    assert_eq!(v3[17] as i8, 127);
    // Unorm16x2 clamped to [0, 65535]: [3000, 65535]
    assert_eq!(u16::from_le_bytes([v3[18], v3[19]]), 3000);
    assert_eq!(u16::from_le_bytes([v3[20], v3[21]]), 65535);
    // Snorm16 clamped to [-32767, 32767]: [-32767+1000-0=-31767]
    assert_eq!(i16::from_le_bytes([v3[22], v3[23]]), -31767);
    // Uint32 tag preserved from v0
    assert_eq!(
        u32::from_le_bytes(v3[24..28].try_into().unwrap()),
        0xDEAD_BEEF
    );
}

struct TopoCaptureHost {
    inner: gantry_host_api::mock::MockHost,
    features: gantry_host_api::device::Features,
    reject_rect_list: AtomicBool,
    created_topologies: Mutex<HashMap<GraphicsPipelineId, PrimitiveTopology>>,
    bound_topologies: Mutex<Vec<PrimitiveTopology>>,
    events: Mutex<Vec<String>>,
    uploaded_buffers: Mutex<HashMap<BufferId, Vec<u8>>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    wait_idle_calls: AtomicUsize,
}

impl TopoCaptureHost {
    fn new() -> Self {
        Self::with_rect_list(false, false)
    }

    fn with_rect_list(rect_list: bool, reject_rect_list: bool) -> Self {
        let inner = gantry_host_api::mock::MockHost::new();
        let mut features = *inner.features();
        features.rect_list = rect_list;
        Self {
            inner,
            features,
            reject_rect_list: AtomicBool::new(reject_rect_list),
            created_topologies: Mutex::new(HashMap::new()),
            bound_topologies: Mutex::new(Vec::new()),
            events: Mutex::new(Vec::new()),
            uploaded_buffers: Mutex::new(HashMap::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            wait_idle_calls: AtomicUsize::new(0),
        }
    }
}

impl HostGpu for TopoCaptureHost {
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(id);
        self.inner.destroy_buffer(id);
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<u64> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(
        &self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, mut range: gantry_host_api::resource::MappedRange<'_>) {
        let buf_id = range.buffer();
        let mut copy = vec![0u8; range.len() as usize];
        let _ = range.read(0, &mut copy);
        self.uploaded_buffers.lock().unwrap().insert(buf_id, copy);
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id);
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let mut forwarded = desc.clone();
        if desc.topology == PrimitiveTopology::RectList
            && self.features.rect_list
            && !self.reject_rect_list.load(Ordering::Relaxed)
        {
            forwarded.topology = PrimitiveTopology::TriangleList;
        }
        let id = self.inner.create_graphics_pipeline(&forwarded)?;
        self.created_topologies
            .lock()
            .unwrap()
            .insert(id, desc.topology);
        Ok(id)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn barriers(&self, cmd: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(cmd, barriers)
    }
    fn copy_buffer(&self, cmd: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(cmd, copy)
    }
    fn copy_texture(&self, cmd: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(cmd, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        cmd: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(cmd, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        cmd: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(cmd, copy)
    }
    fn clear_render_target(
        &self,
        cmd: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(cmd, view, color)
    }
    fn clear_depth_stencil(
        &self,
        cmd: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(cmd, view, depth, stencil)
    }
    fn begin_render_pass(&self, cmd: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(cmd, desc)
    }
    fn end_render_pass(&self, cmd: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(cmd)
    }
    fn bind_graphics_pipeline(
        &self,
        cmd: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        if let Some(topo) = self
            .created_topologies
            .lock()
            .unwrap()
            .get(&pipeline)
            .copied()
        {
            self.bound_topologies.lock().unwrap().push(topo);
        }
        self.inner.bind_graphics_pipeline(cmd, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        cmd: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(cmd, pipeline)
    }
    fn set_root_constants(
        &self,
        cmd: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(cmd, constants)
    }
    fn set_root_descriptor(&self, cmd: CommandListId, descriptor: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(cmd, descriptor)
    }
    fn set_descriptor_table(
        &self,
        cmd: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(cmd, table)
    }
    fn set_viewports(&self, cmd: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(cmd, viewports)
    }
    fn set_scissors(&self, cmd: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(cmd, scissors)
    }
    fn set_vertex_buffers(
        &self,
        cmd: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.events.lock().unwrap().push(format!(
            "set_vb slot={first_slot} buf={}",
            opaque_buffer_id(views[0].buffer)
        ));
        self.inner.set_vertex_buffers(cmd, first_slot, views)
    }
    fn set_index_buffer(&self, cmd: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.events.lock().unwrap().push(format!(
            "set_ib buf={} fmt={:?}",
            opaque_buffer_id(view.buffer),
            view.format
        ));
        self.inner.set_index_buffer(cmd, view)
    }
    fn draw(&self, cmd: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.events.lock().unwrap().push(format!(
            "draw vc={} ic={} fv={} fi={}",
            args.vertex_count, args.instance_count, args.first_vertex, args.first_instance
        ));
        self.inner.draw(cmd, args)
    }
    fn draw_indexed(&self, cmd: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.events.lock().unwrap().push(format!(
            "draw_idx ic={} inst={} fi={} bv={} finst={}",
            args.index_count,
            args.instance_count,
            args.first_index,
            args.base_vertex,
            args.first_instance
        ));
        self.inner.draw_indexed(cmd, args)
    }
    fn dispatch(&self, cmd: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(cmd, args)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

fn make_topo_test_env(
    is_xbox: bool,
    query: Option<crate::exports::VirtualAllocationQueryCallback>,
    vertices: Vec<VertexElement>,
    per_instance_slots: Vec<u32>,
) -> (
    Arc<TopoCaptureHost>,
    Arc<BufferAddressRegistry>,
    ComPtr<ID3D12GraphicsCommandList>,
    ComPtr<ID3D12PipelineState>,
) {
    make_topo_test_env_with_host(
        Arc::new(TopoCaptureHost::new()),
        is_xbox,
        query,
        vertices,
        per_instance_slots,
    )
}

fn make_topo_test_env_with_host(
    host: Arc<TopoCaptureHost>,
    is_xbox: bool,
    query: Option<crate::exports::VirtualAllocationQueryCallback>,
    vertices: Vec<VertexElement>,
    per_instance_slots: Vec<u32>,
) -> (
    Arc<TopoCaptureHost>,
    Arc<BufferAddressRegistry>,
    ComPtr<ID3D12GraphicsCommandList>,
    ComPtr<ID3D12PipelineState>,
) {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma_importer = query.map(|q| {
        Arc::new(UmaAutoImporter::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Some(q),
            None,
            is_xbox,
        ))
    });
    let cl = new_command_list_with_vtbl(
        &CMDLIST_VTBL,
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::default()),
        Arc::clone(&buffer_addrs),
        Arc::new(DualDepthUavRegistry::default()),
        uma_importer,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        0,
        std::ptr::null_mut(),
        is_xbox,
    )
    .expect("cmdlist");
    let rs_id = host_dyn
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .unwrap();
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0u32; 1]),
        Arc::new(vec![0u32; 1]),
        vertices,
        per_instance_slots,
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            Format::R8G8B8A8Unorm,
        )],
        None,
        gantry_host_api::pipeline::DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    );
    let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);
    let rt_tex = host_dyn
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            1,
            1,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .unwrap();
    let rt_view = host_dyn
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            rt_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.bound_rtvs.push(rt_view);
        rec.bound_rtv0_dims = Some((1, 1));
        rec.bound_rtv0_tex_id = Some(rt_tex);
    }
    unsafe { ((*cl.vtbl).set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr()) };
    (host, buffer_addrs, cl, pso)
}

#[test]
fn xbox_rectlist_instanced_expands_multi_slot_skips_per_instance_and_restores_vb() {
    // Slot 0: Float32x2 pos (per-vertex), Slot 1: Float32x2 uv (per-vertex), Slot 2: Float32 inst (per-instance).
    let mut vb0: Vec<u8> = Vec::new();
    for [x, y] in [[0.0f32, 0.0], [2.0, 0.0], [2.0, 3.0]] {
        vb0.extend_from_slice(&x.to_le_bytes());
        vb0.extend_from_slice(&y.to_le_bytes());
    }
    let mut vb1: Vec<u8> = Vec::new();
    for [u, v] in [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0]] {
        vb1.extend_from_slice(&u.to_le_bytes());
        vb1.extend_from_slice(&v.to_le_bytes());
    }
    let vb2 = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<u8>>();
    let ranges = vec![
        (vb0.as_ptr() as u64, vb0.len() as u64),
        (vb1.as_ptr() as u64, vb1.len() as u64),
        (vb2.as_ptr() as u64, vb2.len() as u64),
    ];
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        ranges
            .iter()
            .find(|(b, s)| addr >= *b as usize && addr < (*b + *s) as usize)
            .map(|(b, s)| crate::exports::GuestVirtualAllocation {
                allocation_base: *b as usize,
                allocation_size: *s as usize,
                region_base: *b as usize,
                region_size: *s as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
    });
    let (host, buffer_addrs, cl, _pso) = make_topo_test_env(
        true,
        Some(query),
        vec![
            VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
            VertexElement::new(1, 1, 0, VertexFormat::Float32x2),
            VertexElement::new(2, 2, 0, VertexFormat::Float32),
        ],
        vec![2],
    );
    let h_vb0 = host
        .create_buffer(
            &BufferDesc::new(
                vb0.len() as u64,
                BufferUsage {
                    vertex: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let h_vb1 = host
        .create_buffer(
            &BufferDesc::new(
                vb1.len() as u64,
                BufferUsage {
                    vertex: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let h_vb2 = host
        .create_buffer(
            &BufferDesc::new(
                vb2.len() as u64,
                BufferUsage {
                    vertex: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    buffer_addrs.insert(vb0.as_ptr() as u64, vb0.len() as u64, h_vb0);
    buffer_addrs.insert(vb1.as_ptr() as u64, vb1.len() as u64, h_vb1);
    buffer_addrs.insert(vb2.as_ptr() as u64, vb2.len() as u64, h_vb2);
    let views = [
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb0.as_ptr() as u64,
            size_in_bytes: vb0.len() as u32,
            stride_in_bytes: 8,
        },
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb1.as_ptr() as u64,
            size_in_bytes: vb1.len() as u32,
            stride_in_bytes: 8,
        },
        D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb2.as_ptr() as u64,
            size_in_bytes: vb2.len() as u32,
            stride_in_bytes: 4,
        },
    ];
    unsafe {
        ((*cl.vtbl).ia_set_vertex_buffers)(cl.as_void_ptr(), 0, 3, views.as_ptr());
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 2, 0, 1);
    }

    // Only slots 0 and 1 got temp buffers (slot 2 per-instance untouched).
    assert_eq!(host.uploaded_buffers.lock().unwrap().len(), 2);
    let events = host.events.lock().unwrap().clone();
    assert!(events.iter().any(|e| e == "draw vc=6 ic=2 fv=0 fi=1"));
    assert_eq!(
        events[events.len() - 2],
        format!("set_vb slot=0 buf={}", opaque_buffer_id(h_vb0))
    );
    assert_eq!(
        events[events.len() - 1],
        format!("set_vb slot=1 buf={}", opaque_buffer_id(h_vb1))
    );
    assert_eq!(cl.state.recording.lock().unwrap().scratch_buffers.len(), 2);
    assert_eq!(cl.state.recording.lock().unwrap().raw_topology, 17);

    // Verify v3 position in uploaded slot-0 buffer is (0, 3).
    let buf_ids: Vec<BufferId> = cl.state.recording.lock().unwrap().scratch_buffers.clone();
    let data0 = host
        .uploaded_buffers
        .lock()
        .unwrap()
        .get(&buf_ids[0])
        .unwrap()
        .clone();
    assert_eq!(f32::from_le_bytes(data0[40..44].try_into().unwrap()), 0.0);
    assert_eq!(f32::from_le_bytes(data0[44..48].try_into().unwrap()), 3.0);
    let data1 = host
        .uploaded_buffers
        .lock()
        .unwrap()
        .get(&buf_ids[1])
        .unwrap()
        .clone();
    assert_eq!(f32::from_le_bytes(data1[40..44].try_into().unwrap()), 0.0);
    assert_eq!(f32::from_le_bytes(data1[44..48].try_into().unwrap()), 1.0);

    // Close + Reset of a never-submitted command list destroys temp scratch buffers
    // immediately with zero `wait_idle()` calls.
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        unsafe { ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
    assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
    assert_eq!(cl.state.recording.lock().unwrap().raw_topology, 0);
}

#[test]
fn xbox_rectlist_instanced_non_readable_vb_falls_back_to_triangle_list() {
    let (host, _addrs, cl, _pso) = make_topo_test_env(true, None, Vec::new(), Vec::new());
    unsafe {
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
    }
    assert!(host.uploaded_buffers.lock().unwrap().is_empty());
    assert_eq!(
        *host.events.lock().unwrap(),
        vec!["draw vc=3 ic=1 fv=0 fi=0"]
    );
}

#[test]
fn xbox_rectlist_indexed_u16_and_u32_expands_with_base_vertex_and_restores_vb() {
    // 4 vertices; index triple (1, 2, 3) with base_vertex = -1 gathers (0, 1, 2).
    let mut vb: Vec<u8> = Vec::new();
    for [x, y] in [[0.0f32, 0.0], [5.0, 0.0], [5.0, 7.0], [99.0, 99.0]] {
        vb.extend_from_slice(&x.to_le_bytes());
        vb.extend_from_slice(&y.to_le_bytes());
    }
    let ib16: Vec<u8> = [1u16, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    let ib32: Vec<u8> = [1u32, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    for (ib_bytes, dxgi_fmt) in [
        (ib16, crate::types::DXGI_FORMAT_R16_UINT),
        (ib32, crate::types::DXGI_FORMAT_R32_UINT),
    ] {
        let ranges = vec![
            (vb.as_ptr() as u64, vb.len() as u64),
            (ib_bytes.as_ptr() as u64, ib_bytes.len() as u64),
        ];
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            ranges
                .iter()
                .find(|(b, s)| addr >= *b as usize && addr < (*b + *s) as usize)
                .map(|(b, s)| crate::exports::GuestVirtualAllocation {
                    allocation_base: *b as usize,
                    allocation_size: *s as usize,
                    region_base: *b as usize,
                    region_size: *s as usize,
                    committed: true,
                    protection: 0x04,
                    is_physical: false,
                })
        });
        let (host, buffer_addrs, cl, _pso) = make_topo_test_env(
            true,
            Some(query),
            vec![VertexElement::new(0, 0, 0, VertexFormat::Float32x2)],
            Vec::new(),
        );
        let h_vb = host
            .create_buffer(&BufferDesc::new(
                vb.len() as u64,
                BufferUsage {
                    vertex: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        let h_ib = host
            .create_buffer(&BufferDesc::new(
                ib_bytes.len() as u64,
                BufferUsage {
                    index: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        buffer_addrs.insert(vb.as_ptr() as u64, vb.len() as u64, h_vb);
        buffer_addrs.insert(ib_bytes.as_ptr() as u64, ib_bytes.len() as u64, h_ib);
        let vbv = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb.as_ptr() as u64,
            size_in_bytes: vb.len() as u32,
            stride_in_bytes: 8,
        };
        let ibv = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: ib_bytes.as_ptr() as u64,
            size_in_bytes: ib_bytes.len() as u32,
            format: dxgi_fmt,
        };
        unsafe {
            ((*cl.vtbl).ia_set_vertex_buffers)(cl.as_void_ptr(), 0, 1, &vbv);
            ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &ibv);
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
            );
            ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 3, 1, 0, -1, 0);
        }
        let events = host.events.lock().unwrap().clone();
        assert!(events.iter().any(|e| e == "draw vc=6 ic=1 fv=0 fi=0"));
        assert_eq!(
            events.last().unwrap(),
            &format!("set_vb slot=0 buf={}", opaque_buffer_id(h_vb))
        );
        let buf_id = cl.state.recording.lock().unwrap().scratch_buffers[0];
        let data = host
            .uploaded_buffers
            .lock()
            .unwrap()
            .get(&buf_id)
            .unwrap()
            .clone();
        assert_eq!(f32::from_le_bytes(data[40..44].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(data[44..48].try_into().unwrap()), 7.0);
    }
}

#[test]
fn xbox_quadlist_instanced_generates_indices_and_restores_ib() {
    let (host, buffer_addrs, cl, _pso) = make_topo_test_env(true, None, Vec::new(), Vec::new());
    let h_ib = host
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage {
                index: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    buffer_addrs.insert(0x4000_0000, 16, h_ib);
    let orig_ib = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: 0x4000_0000,
        size_in_bytes: 16,
        format: crate::types::DXGI_FORMAT_R16_UINT,
    };
    unsafe {
        ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &orig_ib);
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
        );
        // 2 quads (8 vertices) with start_vertex = 4 -> base_vertex = 4, 12 indices.
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 8, 3, 4, 2);
    }
    let events = host.events.lock().unwrap().clone();
    assert!(
        events
            .iter()
            .any(|e| e == "draw_idx ic=12 inst=3 fi=0 bv=4 finst=2")
    );
    assert_eq!(
        events.last().unwrap(),
        &format!("set_ib buf={} fmt=Uint16", opaque_buffer_id(h_ib))
    );
    let ib_buf = cl.state.recording.lock().unwrap().scratch_buffers[0];
    let raw = host
        .uploaded_buffers
        .lock()
        .unwrap()
        .get(&ib_buf)
        .unwrap()
        .clone();
    let indices: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
}

#[test]
fn xbox_quadlist_indexed_u16_and_u32_expands_indices_and_restores_ib() {
    // Two quads starting at start_index = 4 (leading sentinel quad skipped).
    let ib16: Vec<u8> = [99u16, 98, 97, 96, 10, 11, 12, 13, 20, 21, 22, 23]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let ib32: Vec<u8> = [99u32, 98, 97, 96, 10, 11, 12, 13, 20, 21, 22, 23]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    for (ib_bytes, dxgi_fmt, expect_fmt_dbg, elem_size) in [
        (ib16, crate::types::DXGI_FORMAT_R16_UINT, "Uint16", 2usize),
        (ib32, crate::types::DXGI_FORMAT_R32_UINT, "Uint32", 4usize),
    ] {
        let ib_base = ib_bytes.as_ptr() as usize;
        let ib_len = ib_bytes.len();
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            (addr >= ib_base && addr < ib_base + ib_len).then_some(
                crate::exports::GuestVirtualAllocation {
                    allocation_base: ib_base,
                    allocation_size: ib_len,
                    region_base: ib_base,
                    region_size: ib_len,
                    committed: true,
                    protection: 0x04,
                    is_physical: false,
                },
            )
        });
        let (host, buffer_addrs, cl, _pso) =
            make_topo_test_env(true, Some(query), Vec::new(), Vec::new());
        let h_ib = host
            .create_buffer(&BufferDesc::new(
                ib_len as u64,
                BufferUsage {
                    index: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        buffer_addrs.insert(ib_base as u64, ib_len as u64, h_ib);
        let orig_ib = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: ib_base as u64,
            size_in_bytes: ib_len as u32,
            format: dxgi_fmt,
        };
        unsafe {
            ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &orig_ib);
            ((*cl.vtbl).ia_set_primitive_topology)(
                cl.as_void_ptr(),
                D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
            );
            ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 8, 2, 4, -3, 1);
        }
        let events = host.events.lock().unwrap().clone();
        assert!(
            events
                .iter()
                .any(|e| e == "draw_idx ic=12 inst=2 fi=0 bv=-3 finst=1")
        );
        assert_eq!(
            events.last().unwrap(),
            &format!("set_ib buf={} fmt={expect_fmt_dbg}", opaque_buffer_id(h_ib))
        );
        let temp_ib_id = cl.state.recording.lock().unwrap().scratch_buffers[0];
        let raw = host
            .uploaded_buffers
            .lock()
            .unwrap()
            .get(&temp_ib_id)
            .unwrap()
            .clone();
        let got: Vec<u32> = raw
            .chunks_exact(elem_size)
            .map(|c| {
                if elem_size == 2 {
                    u32::from(u16::from_le_bytes([c[0], c[1]]))
                } else {
                    u32::from_le_bytes(c.try_into().unwrap())
                }
            })
            .collect();
        assert_eq!(got, vec![10, 11, 12, 10, 12, 13, 20, 21, 22, 20, 22, 23]);
    }

    // Unreadable IB falls back cleanly to plain draw_indexed without dropping the draw.
    let (host, buffer_addrs, cl, _pso) = make_topo_test_env(true, None, Vec::new(), Vec::new());
    let h_ib = host
        .create_buffer(&BufferDesc::new(
            16,
            BufferUsage {
                index: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    buffer_addrs.insert(0x5000_0000, 16, h_ib);
    let orig_ib = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: 0x5000_0000,
        size_in_bytes: 16,
        format: crate::types::DXGI_FORMAT_R32_UINT,
    };
    unsafe {
        ((*cl.vtbl).ia_set_index_buffer)(cl.as_void_ptr(), &orig_ib);
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
        );
        ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 4, 1, 0, 0, 0);
    }
    assert!(host.uploaded_buffers.lock().unwrap().is_empty());
    assert!(
        host.events
            .lock()
            .unwrap()
            .iter()
            .any(|e| e == "draw_idx ic=4 inst=1 fi=0 bv=0 finst=0")
    );
}

#[test]
fn windows_cmdlist_does_not_lower_xbox_rectlist_or_quadlist() {
    let (host, _addrs, cl, _pso) = make_topo_test_env(false, None, Vec::new(), Vec::new());
    unsafe {
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
        );
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 4, 1, 0, 0);
    }
    assert!(host.uploaded_buffers.lock().unwrap().is_empty());
    assert_eq!(
        *host.events.lock().unwrap(),
        vec!["draw vc=3 ic=1 fv=0 fi=0", "draw vc=4 ic=1 fv=0 fi=0"]
    );
}

fn make_test_device_and_query_heap(
    host: Arc<dyn HostGpu>,
    ty: crate::types::D3D12_QUERY_HEAP_TYPE,
    count: u32,
) -> (
    ComPtr<crate::device::ID3D12Device>,
    ComPtr<crate::query_heap::ID3D12QueryHeap>,
) {
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        crate::device::d3d12_create_device(&host, 0, &crate::com::IID_ID3D12DEVICE, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    let dev = unsafe { ComPtr::from_raw_owned(dev_ptr as *mut crate::device::ID3D12Device) };
    let desc = crate::types::D3D12_QUERY_HEAP_DESC {
        ty,
        count,
        node_mask: 0,
    };
    let qh = crate::query_heap::new_query_heap(dev.clone(), desc);
    (dev, qh)
}

#[test]
fn xbox_copymem_slot_62_validates_and_records_host_and_uma_copies() {
    use super::xbox_slots::xbox_cmdlist_ext_slot_62;
    use crate::com::E_INVALIDARG;
    use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;

    let raw_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let addrs = Arc::new(BufferAddressRegistry::default());
    let cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::clone(&addrs),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Verify vtable slot 62 (offset 0x1f0) points directly at `xbox_cmdlist_ext_slot_62`.
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    assert_eq!(
        unsafe { *vtbl_words.add(62) },
        xbox_cmdlist_ext_slot_62 as *const () as usize
    );

    // Null / unregistered `this` rejected.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(std::ptr::null_mut(), 0x1000, 0x2000, 16, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(0xDEAD_BEEFusize as *mut c_void, 0x1000, 0x2000, 16, 0) },
        E_INVALIDARG
    );

    // Zero-size copy is a validated no-op returning S_OK without touching memory.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, 0, 0, 0, 0x42) },
        S_OK
    );
    assert!(cl.state.snapshot_pending_uma_copies().is_empty());
    assert!(raw_host.captured_buffer_copies.lock().unwrap().is_empty());

    // Overflow and null-VA non-zero copies return E_INVALIDARG.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, u64::MAX - 8, 0x2000, 16, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, 0x1000, u64::MAX - 4, 16, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, 0, 0x2000, 16, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, 0x1000, 0, 16, 0) },
        E_INVALIDARG
    );

    // Host-buffer copy path records `copy_buffer` + `ReplayOp::CopyBuffer`.
    let desc = BufferDesc::new(
        64,
        BufferUsage {
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload);
    let src_id = host.create_buffer(&desc).unwrap();
    let dst_id = host.create_buffer(&desc).unwrap();
    let src_va = 0x5000_0000u64;
    let dst_va = 0x5000_1000u64;
    addrs.insert(src_va, 64, src_id);
    addrs.insert(dst_va, 64, dst_id);

    // Same-buffer same-offset is a no-op returning S_OK.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, src_va, src_va, 16, 0) },
        S_OK
    );
    assert!(raw_host.captured_buffer_copies.lock().unwrap().is_empty());

    // Distinct host buffers: records single `copy_buffer` and replays on resubmission.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, dst_va + 8, src_va + 4, 32, 0x7) },
        S_OK
    );
    {
        let copies = raw_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src.buffer, src_id);
        assert_eq!(copies[0].src.offset, 4);
        assert_eq!(copies[0].dst().buffer, dst_id);
        assert_eq!(copies[0].dst_offset, 8);
        assert_eq!(copies[0].src.size, 32);
    }

    // Same-buffer overlapping copy bounces through a scratch buffer.
    raw_host.captured_buffer_copies.lock().unwrap().clear();
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, src_va + 8, src_va, 32, 0) },
        S_OK
    );
    {
        let copies = raw_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[0].src.buffer, src_id);
        assert_eq!(copies[0].src.offset, 0);
        assert_eq!(copies[1].dst().buffer, src_id);
        assert_eq!(copies[1].dst_offset, 8);
        assert_eq!(copies[0].dst().buffer, copies[1].src.buffer);
        assert!(cl.state.has_scratch_buffers());
    }

    // Unregistered non-zero guest VAs record a deferred UMA copy.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, 0x6000_0000, 0x6000_1000, 64, 0x11) },
        S_OK
    );
    assert_eq!(cl.state.snapshot_pending_uma_copies().len(), 1);

    // Close + replay re-emits the recorded host copy operations.
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl_ptr) }, S_OK);
    // Closed list rejects slot 62 with E_INVALIDARG.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, dst_va, src_va, 16, 0) },
        E_INVALIDARG
    );
    raw_host.captured_buffer_copies.lock().unwrap().clear();
    let replay_ids = cl.state.materialize_replay_segments().expect("replay");
    assert_eq!(replay_ids.len(), 1);
    let replay_ops = raw_host
        .ops
        .lock()
        .unwrap()
        .get(&replay_ids[0])
        .cloned()
        .unwrap_or_default();
    for id in replay_ids {
        host.destroy_command_list(id);
    }
    assert_eq!(
        replay_ops,
        vec!["copy_buffer", "copy_buffer", "barriers", "copy_buffer"]
    );
    {
        let copies = raw_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 3);
        assert_eq!(copies[0].src.buffer, src_id);
        assert_eq!(copies[0].dst().buffer, dst_id);
        assert_eq!(copies[0].src.size, 32);
    }

    // Reset clears pending UMA copies.
    assert_eq!(
        unsafe { ((*cl.vtbl).reset)(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(cl.state.snapshot_pending_uma_copies().is_empty());

    // ClearState resets only pipeline and binding state; already-recorded UMA copies stay queued
    // until Reset so submission runs them as if ClearState had not been called.
    assert_eq!(
        unsafe { xbox_cmdlist_ext_slot_62(cl_ptr, 0x6000_0000, 0x6000_1000, 64, 0) },
        S_OK
    );
    assert_eq!(cl.state.snapshot_pending_uma_copies().len(), 1);
    unsafe { ((*cl.vtbl).clear_state)(cl_ptr, std::ptr::null_mut()) };
    assert_eq!(cl.state.snapshot_pending_uma_copies().len(), 1);
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl_ptr) }, S_OK);
    assert_eq!(
        unsafe { ((*cl.vtbl).reset)(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(cl.state.snapshot_pending_uma_copies().is_empty());

    // Privacy-safe trace formatters never include addresses.
    let rec_line = crate::trace::format_xbox_copymem_trace("host_copy", 64, 0x3, S_OK);
    assert!(rec_line.contains("mode=host_copy size=64 flags=0x00000003"));
    let skip_line = crate::trace::format_xbox_copymem_skipped_trace("src_unreadable", 32);
    assert_eq!(
        skip_line,
        "[nyxia-d3d12] xbox_copymem_skipped reason=src_unreadable size=32"
    );

    host.destroy_buffer(src_id);
    host.destroy_buffer(dst_id);
}

#[test]
fn cmdlist_queries_validate_bounds_types_and_record_pending_resolves() {
    use crate::query_heap::{
        D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
        D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1,
        D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3,
        D3D12_QUERY_TYPE_TIMESTAMP, query_entry_size_for_heap, query_heap_desc,
    };
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1,
        D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    };

    assert_eq!(
        query_entry_size_for_heap(D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_OCCLUSION),
        Some(8)
    );
    assert_eq!(
        query_entry_size_for_heap(
            D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            D3D12_QUERY_HEAP_TYPE_OCCLUSION
        ),
        Some(8)
    );
    assert_eq!(
        query_entry_size_for_heap(D3D12_QUERY_TYPE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_TIMESTAMP),
        Some(8)
    );
    assert_eq!(
        query_entry_size_for_heap(
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
        ),
        Some(88)
    );
    assert_eq!(
        query_entry_size_for_heap(
            D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0,
            D3D12_QUERY_HEAP_TYPE_SO_STATISTICS
        ),
        Some(16)
    );
    assert_eq!(
        query_entry_size_for_heap(
            D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3,
            D3D12_QUERY_HEAP_TYPE_SO_STATISTICS
        ),
        Some(16)
    );
    assert_eq!(
        query_entry_size_for_heap(
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS1,
            D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1
        ),
        Some(112)
    );
    assert_eq!(
        query_entry_size_for_heap(D3D12_QUERY_TYPE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_OCCLUSION),
        None
    );

    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let (_dev, ts_heap) =
        make_test_device_and_query_heap(Arc::clone(&host), D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8);
    let (_dev2, occ_heap) =
        make_test_device_and_query_heap(Arc::clone(&host), D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4);
    let (_dev3, ps_heap) = make_test_device_and_query_heap(
        Arc::clone(&host),
        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
        2,
    );
    let (_dev4, so_heap) =
        make_test_device_and_query_heap(Arc::clone(&host), D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 2);

    assert_eq!(query_heap_desc(ts_heap.as_void_ptr()).unwrap().count, 8);
    assert!(query_heap_desc(std::ptr::null()).is_none());

    let tracker = crate::resource::UploadTracker::default();
    let buf_id = host
        .create_buffer(
            &BufferDesc::new(
                256,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let dst_res = crate::resource::new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(256, 0),
        crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_READBACK),
        crate::types::D3D12_HEAP_FLAG_NONE,
        MemoryClass::Readback,
        0,
        &tracker,
    );

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Invalid handles, incompatible query types, overflow offset (`u64::MAX - 8`), unaligned
    // offset, and out-of-bounds ranges must all be rejected without queueing resolves.
    unsafe {
        ((*cl.vtbl).begin_query)(cl_ptr, std::ptr::null_mut(), D3D12_QUERY_TYPE_OCCLUSION, 0);
        ((*cl.vtbl).end_query)(cl_ptr, ts_heap.as_void_ptr(), D3D12_QUERY_TYPE_TIMESTAMP, 8);
        // Overflow offset
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            1,
            dst_res.as_void_ptr(),
            u64::MAX - 8,
        );
        // Unaligned offset
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            1,
            dst_res.as_void_ptr(),
            4,
        );
        // Out-of-bounds query count
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            6,
            4,
            dst_res.as_void_ptr(),
            0,
        );
        // Range u32 wrap
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            u32::MAX,
            2,
            dst_res.as_void_ptr(),
            0,
        );
        // Incompatible type vs heap
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            1,
            dst_res.as_void_ptr(),
            0,
        );
        // Destination buffer too small for 3 * 88 = 264 bytes (> 256)
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ps_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            0,
            2,
            dst_res.as_void_ptr(),
            128,
        );
        // Null destination
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            1,
            std::ptr::null_mut(),
            0,
        );
    }
    assert!(cl.state.snapshot_pending_query_resolves().is_empty());

    // Valid resolves enqueue in order.
    unsafe {
        ((*cl.vtbl).begin_query)(
            cl_ptr,
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_OCCLUSION,
            0,
        );
        ((*cl.vtbl).end_query)(
            cl_ptr,
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_OCCLUSION,
            0,
        );
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_OCCLUSION,
            0,
            1,
            dst_res.as_void_ptr(),
            0,
        );
        ((*cl.vtbl).end_query)(cl_ptr, ts_heap.as_void_ptr(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            2,
            dst_res.as_void_ptr(),
            8,
        );
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            so_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0,
            0,
            1,
            dst_res.as_void_ptr(),
            32,
        );
    }
    assert_eq!(cl.state.snapshot_pending_query_resolves().len(), 3);

    // Closed list rejects ResolveQueryData.
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl_ptr) }, S_OK);
    unsafe {
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ts_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            1,
            dst_res.as_void_ptr(),
            0,
        );
    }
    assert_eq!(cl.state.snapshot_pending_query_resolves().len(), 3);

    // Reset clears pending query resolves.
    assert_eq!(
        unsafe { ((*cl.vtbl).reset)(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(cl.state.snapshot_pending_query_resolves().is_empty());

    // ClearState resets only pipeline and binding state; already-recorded query resolves stay
    // queued until Reset so submission materializes them as if ClearState had not been called.
    unsafe {
        ((*cl.vtbl).resolve_query_data)(
            cl_ptr,
            ps_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            0,
            1,
            dst_res.as_void_ptr(),
            0,
        );
    }
    assert_eq!(cl.state.snapshot_pending_query_resolves().len(), 1);
    unsafe { ((*cl.vtbl).clear_state)(cl_ptr, std::ptr::null_mut()) };
    assert_eq!(cl.state.snapshot_pending_query_resolves().len(), 1);
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl_ptr) }, S_OK);
    assert_eq!(
        unsafe { ((*cl.vtbl).reset)(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(cl.state.snapshot_pending_query_resolves().is_empty());
}

#[test]
fn uma_auto_importer_physical_range_never_imports_or_permanently_pins() {
    use crate::exports::{
        BackingAlias, BackingAliasResolver, GuestMemoryPin, GuestMemoryPinner,
        GuestVirtualAllocation,
    };
    use crate::resource::UploadTracker;

    const ALIGN: usize = 64 * 1024;
    const PAGE_READWRITE: u32 = 0x04;
    const TOTAL_SIZE: usize = 2 * ALIGN; // [0..ALIGN) non-physical, [ALIGN..2*ALIGN) MEM_PHYSICAL

    struct LivePin(Arc<AtomicUsize>);
    impl Drop for LivePin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    impl GuestMemoryPin for LivePin {}

    struct LivePinner {
        allow: Arc<AtomicBool>,
        acquires: Arc<AtomicUsize>,
        live: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for LivePinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            if !self.allow.load(Ordering::Acquire) {
                return None;
            }
            self.acquires.fetch_add(1, Ordering::AcqRel);
            self.live.fetch_add(1, Ordering::AcqRel);
            Some(Box::new(LivePin(Arc::clone(&self.live))))
        }
    }

    let mut backing = vec![0u8; TOTAL_SIZE + ALIGN];
    let base_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let base_off = base_va - backing.as_ptr() as usize;
    let phys_va = base_va + ALIGN;
    let phys_off = base_off + ALIGN;
    backing[base_off..base_off + 16].fill(0x21);
    backing[phys_off + 64..phys_off + 72].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

    let phys_committed = Arc::new(AtomicBool::new(true));
    let phys_committed_q = Arc::clone(&phys_committed);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (base_va..phys_va).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: ALIGN,
                region_base: base_va,
                region_size: ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if (phys_va..phys_va + ALIGN).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_va,
                allocation_size: ALIGN,
                region_base: phys_va,
                region_size: ALIGN,
                committed: phys_committed_q.load(Ordering::Acquire),
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    let make_host = |import_align: Option<u64>| {
        let host = ReplayTestHost::new();
        *host.import_align.lock().unwrap() = import_align;
        Arc::new(host)
    };

    // Mark `[phys_va .. phys_va + ALIGN)` as a non-contiguous/unmapped sparse alias range.
    let alias_resolver: BackingAliasResolver = Arc::new(move |va: u64, size: u64| {
        let end = va.saturating_add(size.max(1));
        let phys_start = phys_va as u64;
        let phys_end = (phys_va + ALIGN) as u64;
        if va < phys_end && end > phys_start {
            BackingAlias::NonContiguousOrUnmapped
        } else {
            BackingAlias::NotAliased
        }
    });

    // 1. Without UploadTracker, non-contiguous sparse range returns distinct `"physical_range"`
    //    token with zero `import_host_buffer` calls and zero pins.
    let no_tracker_host = make_host(Some(ALIGN as u64));
    let no_tracker_acquires = Arc::new(AtomicUsize::new(0));
    let no_tracker_live = Arc::new(AtomicUsize::new(0));
    let no_tracker_uma = UmaAutoImporter::new(
        no_tracker_host.clone(),
        Arc::new(BufferAddressRegistry::with_backing_alias_resolver(Some(
            Arc::clone(&alias_resolver),
        ))),
        Some(Arc::clone(&query)),
        Some(Arc::new(LivePinner {
            allow: Arc::new(AtomicBool::new(true)),
            acquires: Arc::clone(&no_tracker_acquires),
            live: Arc::clone(&no_tracker_live),
        })),
        true,
    )
    .with_backing_alias_resolver(Some(Arc::clone(&alias_resolver)));
    assert_eq!(
        no_tracker_uma.resolve_or_auto_import_buffer((phys_va + 64) as u64, 128),
        Err("physical_range")
    );
    assert_eq!(no_tracker_host.import_attempts.load(Ordering::Relaxed), 0);
    assert_eq!(no_tracker_acquires.load(Ordering::Acquire), 0);
    assert_eq!(no_tracker_live.load(Ordering::Acquire), 0);

    // 2. With UploadTracker, non-contiguous sparse range uses GuestVaSync with transient
    //    pinning: zero `import_host_buffer`, zero permanent pins, syncs when mapped, skips when
    //    unmapped.
    let host = make_host(Some(ALIGN as u64));
    let tracker = Arc::new(UploadTracker::default());
    let allow_pin = Arc::new(AtomicBool::new(true));
    let acquires = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(LivePinner {
        allow: Arc::clone(&allow_pin),
        acquires: Arc::clone(&acquires),
        live: Arc::clone(&live),
    });
    let uma = UmaAutoImporter::new(
        host.clone(),
        Arc::new(BufferAddressRegistry::with_backing_alias_resolver(Some(
            Arc::clone(&alias_resolver),
        ))),
        Some(Arc::clone(&query)),
        Some(pinner.clone()),
        true,
    )
    .with_upload_tracker(Arc::clone(&tracker))
    .with_backing_alias_resolver(Some(Arc::clone(&alias_resolver)));

    // `resolve_or_import_slab` refuses NonContiguousOrUnmapped ranges cleanly without importing or
    // pinning.
    assert_eq!(uma.resolve_or_import_slab((phys_va + 64) as u64, 128), None);
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 0);
    assert_eq!(acquires.load(Ordering::Acquire), 0);
    assert_eq!(live.load(Ordering::Acquire), 0);

    let (phys_buf, phys_buf_off, phys_rem) = uma
        .resolve_or_auto_import_buffer((phys_va + 64) as u64, 128)
        .expect("non-contiguous sparse range falls back to transient-pinned GuestVaSync");
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 0);
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(phys_buf_off, 64);
    assert!(phys_rem >= 128);
    // Transient initial-snapshot pin acquired once and immediately released (0 live pins).
    assert_eq!(acquires.load(Ordering::Acquire), 1);
    assert_eq!(live.load(Ordering::Acquire), 0);

    let read_host = |h: &ReplayTestHost, buf: BufferId, off: u64, len: usize| {
        let mut out = vec![0u8; len];
        let mut mapped = h.map_buffer(buf, off, len as u64).unwrap();
        mapped.read(0, &mut out).unwrap();
        h.unmap_buffer(mapped);
        out
    };
    assert_eq!(read_host(&host, phys_buf, 64, 8), [1, 2, 3, 4, 5, 6, 7, 8]);

    // Mutate guest RAM -> flush acquires transient pin, syncs bytes, releases pin immediately.
    backing[phys_off + 64..phys_off + 72].copy_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(acquires.load(Ordering::Acquire), 2);
    assert_eq!(live.load(Ordering::Acquire), 0);
    assert_eq!(read_host(&host, phys_buf, 64, 8), [9, 8, 7, 6, 5, 4, 3, 2]);

    // Unmap physical range -> flush skips cleanly without faulting or holding pins.
    phys_committed.store(false, Ordering::Release);
    backing[phys_off + 64..phys_off + 72].copy_from_slice(&[0xEE; 8]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(live.load(Ordering::Acquire), 0);
    assert_eq!(read_host(&host, phys_buf, 64, 8), [9, 8, 7, 6, 5, 4, 3, 2]);

    // Remap physical range -> flush resumes syncing and releases transient pin immediately.
    phys_committed.store(true, Ordering::Release);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(acquires.load(Ordering::Acquire), 3);
    assert_eq!(live.load(Ordering::Acquire), 0);
    assert_eq!(read_host(&host, phys_buf, 64, 8), [0xEE; 8]);

    // 3. Direct clamped-slab call whose speculative suffix bleeds into an aliased destination
    //    trims cleanly back to `[base_va .. base_va + ALIGN)` (never pinning `phys_va`), while
    //    targeting `phys_va` directly returns `"physical_range"` with zero imports or pins.
    {
        let mut st = uma.imported_regions.lock().unwrap();
        assert_eq!(
            uma.try_import_clamped_slab_locked(
                &mut st.slabs,
                phys_va,
                64,
                phys_va as u64,
                (phys_va + ALIGN) as u64,
                ALIGN as u64,
            ),
            Err("physical_range")
        );
        assert_eq!(host.import_attempts.load(Ordering::Relaxed), 0);
        assert_eq!(live.load(Ordering::Acquire), 0);

        let (trimmed_base, trimmed_size, _) = uma
            .try_import_clamped_slab_locked(
                &mut st.slabs,
                base_va,
                64,
                base_va as u64,
                (phys_va + ALIGN) as u64,
                ALIGN as u64,
            )
            .expect("speculative wing overlapping aliased destination trims cleanly");
        assert_eq!((trimmed_base, trimmed_size), (base_va as u64, ALIGN as u64));
        assert_eq!(host.import_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(live.load(Ordering::Acquire), 1);
    }

    // 4. Ordinary non-physical range adjacent to aliased range resolves from the trimmed zero-copy
    //    slab unchanged.
    let (reg_buf, reg_off, reg_rem) = uma
        .resolve_or_auto_import_buffer(base_va as u64, 64)
        .expect("adjacent non-physical range retains zero-copy import");
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 1);
    assert_eq!(reg_off, 0);
    assert_eq!(reg_rem, ALIGN as u64);
    assert_eq!(live.load(Ordering::Acquire), 1);
    let _ = reg_buf;

    // 5. Request straddling non-physical into sparse physical refuses import and adds ZERO
    //    permanent pins.
    let (_straddle_buf, _, straddle_rem) = uma
        .resolve_or_auto_import_buffer((phys_va - 16) as u64, 64)
        .expect("straddling request falls back to transient-pinned GuestVaSync");
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 1);
    assert!(straddle_rem >= 64);
    assert_eq!(live.load(Ordering::Acquire), 1);

    drop(uma);
    assert_eq!(live.load(Ordering::Acquire), 0);

    // 6. `no_import_align` path (`import_alignment == None`) over MEM_PHYSICAL also uses
    //    transient pinning (zero permanent pins) even when static.
    let no_align_host = make_host(None);
    let no_align_tracker = Arc::new(UploadTracker::default());
    let no_align_live = Arc::new(AtomicUsize::new(0));
    let no_align_acquires = Arc::new(AtomicUsize::new(0));
    let no_align_uma = UmaAutoImporter::new(
        no_align_host,
        Arc::new(BufferAddressRegistry::default()),
        Some(query),
        Some(Arc::new(LivePinner {
            allow: Arc::new(AtomicBool::new(true)),
            acquires: Arc::clone(&no_align_acquires),
            live: Arc::clone(&no_align_live),
        })),
        true,
    )
    .with_upload_tracker(Arc::clone(&no_align_tracker));
    let _ = no_align_uma
        .resolve_or_auto_import_buffer((phys_va + 64) as u64, 128)
        .expect("no_import_align physical fallback succeeds");
    assert_eq!(no_align_acquires.load(Ordering::Acquire), 1);
    assert_eq!(no_align_live.load(Ordering::Acquire), 0);
    no_align_tracker.flush_all_mapped().unwrap();
    assert_eq!(no_align_acquires.load(Ordering::Acquire), 2);
    assert_eq!(no_align_live.load(Ordering::Acquire), 0);
    drop(no_align_uma);
}

#[test]
fn compute_segment_splits_at_dispatch_budget_with_state_replay_reset_and_resubmit() {
    use crate::pipeline::new_compute_pipeline;
    use crate::root_sig::new_root_signature;
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    };
    use gantry_host_api::descriptor::DescriptorHeapDesc;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
        TableRange,
    };

    let mut host_val = ReplayTestHost::new();
    host_val.features.descriptor_heap_roots = true;
    let host = Arc::new(host_val);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());

    let host_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("host descriptor heap");
    let (storage, _) = crate::heap::try_alloc_descriptor_heap_storage(16).expect("storage");
    let srv_heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Empty; 16],
    )
    .expect("srv heap");
    let gpu_handle = crate::heap::encode_gpu_handle(srv_heap.state.heap_id, 2);

    let cbv_buf = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("cbv buffer");
    let cbv_addr = host_dyn.buffer_address(cbv_buf).expect("cbv addr");

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let rs_params = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParameter::Cbv {
            shader_register: 1,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &table_ranges,
        },
    ];
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&rs_params))
        .expect("root sig");
    let rs_com = new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: table_ranges.to_vec(),
            },
        ],
        Vec::new(),
    );

    let cs_id = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pso");
    let pso_com = new_compute_pipeline(Arc::clone(&host_dyn), cs_id);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("compute command list");
    let cl_ptr = cl.as_void_ptr();

    let heaps = [srv_heap.as_void_ptr()];
    let const_words = [0x1122_3344u32, 0x5566_7788u32];
    unsafe {
        super::roots::cmd_set_descriptor_heaps(cl_ptr, 1, heaps.as_ptr());
        cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, pso_com.as_void_ptr());
        super::roots::cmd_set_compute_root_32bit_constants(
            cl_ptr,
            0,
            const_words.len() as u32,
            const_words.as_ptr().cast(),
            0,
        );
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 1, cbv_addr);
        cmd_set_compute_root_descriptor_table(cl_ptr, 2, gpu_handle);
    }

    // Exactly COMPUTE_SEGMENT_MAX_DISPATCHES (2048) dispatches stay in 1 compute segment.
    for i in 0..COMPUTE_SEGMENT_MAX_DISPATCHES {
        unsafe { super::draws::cmd_dispatch(cl_ptr, i + 1, 1, 1) };
    }
    assert!(
        !cl.state.has_split_compute_segments(),
        "exactly COMPUTE_SEGMENT_MAX_DISPATCHES dispatches must stay in one segment"
    );
    assert_eq!(cl.state.recording.lock().unwrap().segments.len(), 1);
    assert_eq!(
        cl.state.recording.lock().unwrap().segments[0].dispatch_count,
        COMPUTE_SEGMENT_MAX_DISPATCHES
    );

    // Next COMPUTE_SEGMENT_MAX_DISPATCHES + 2 dispatches split across segments 2 and 3 (2048 + 2048 + 2).
    let extra_dispatches = COMPUTE_SEGMENT_MAX_DISPATCHES + 2;
    for i in 0..extra_dispatches {
        unsafe {
            super::draws::cmd_dispatch(cl_ptr, COMPUTE_SEGMENT_MAX_DISPATCHES + i + 1, 1, 1);
        }
    }
    assert!(
        cl.state.has_split_compute_segments(),
        "exceeding COMPUTE_SEGMENT_MAX_DISPATCHES must split compute segments"
    );
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    assert!(cl.state.last_recorded_error_op().is_none());

    let closed_ids = cl.state.collect_closed_segments().expect("closed segments");
    assert_eq!(
        closed_ids.len(),
        3,
        "expected 3 split compute segments (2048 + 2048 + 2)"
    );

    let expected_counts = [
        COMPUTE_SEGMENT_MAX_DISPATCHES as usize,
        COMPUTE_SEGMENT_MAX_DISPATCHES as usize,
        2usize,
    ];
    let heap_calls = host.descriptor_heap_calls.lock().unwrap().clone();
    for (idx, (&seg_id, &expected_dispatches)) in
        closed_ids.iter().zip(expected_counts.iter()).enumerate()
    {
        assert!(
            heap_calls
                .iter()
                .any(|(id, hs)| *id == seg_id && hs.as_slice() == [host_heap]),
            "segment {idx} must replay descriptor heaps"
        );
        let ops = host.ops_for(seg_id);
        let first_dispatch = ops
            .iter()
            .position(|&op| op == "dispatch")
            .expect("segment must contain dispatches");
        let setup_ops = &ops[..first_dispatch];
        assert!(
            setup_ops.contains(&"bind_compute_pipeline"),
            "segment {idx} must bind compute pipeline before dispatch: {setup_ops:?}"
        );
        assert!(
            setup_ops.contains(&"set_root_constants"),
            "segment {idx} must flush root constants before dispatch: {setup_ops:?}"
        );
        assert!(
            setup_ops.contains(&"set_root_descriptor"),
            "segment {idx} must flush root CBV before dispatch: {setup_ops:?}"
        );
        assert!(
            setup_ops.contains(&"set_descriptor_table"),
            "segment {idx} must flush descriptor table before dispatch: {setup_ops:?}"
        );
        assert_eq!(
            ops.iter().filter(|&&op| op == "dispatch").count(),
            expected_dispatches,
            "segment {idx} dispatch count mismatch"
        );
    }

    // Closed resubmission replays all 3 split segments onto fresh handles with identical state.
    let replayed = cl
        .state
        .materialize_replay_segments()
        .expect("materialize split compute replay");
    assert_eq!(replayed.len(), 3);
    let replay_heap_calls = host.descriptor_heap_calls.lock().unwrap().clone();
    for (idx, (&replay_id, &expected_dispatches)) in
        replayed.iter().zip(expected_counts.iter()).enumerate()
    {
        assert!(!closed_ids.contains(&replay_id));
        assert!(
            replay_heap_calls
                .iter()
                .any(|(id, hs)| *id == replay_id && hs.as_slice() == [host_heap]),
            "replayed segment {idx} must set descriptor heaps"
        );
        let ops = host.ops_for(replay_id);
        let first_dispatch = ops
            .iter()
            .position(|&op| op == "dispatch")
            .expect("replayed segment must contain dispatches");
        let setup_ops = &ops[..first_dispatch];
        assert!(setup_ops.contains(&"bind_compute_pipeline"));
        assert!(setup_ops.contains(&"set_root_constants"));
        assert!(setup_ops.contains(&"set_root_descriptor"));
        assert!(setup_ops.contains(&"set_descriptor_table"));
        assert_eq!(
            ops.iter().filter(|&&op| op == "dispatch").count(),
            expected_dispatches
        );
        host_dyn.destroy_command_list(replay_id);
    }

    // Reset clears dispatch_count and has_split_compute_segments cleanly.
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(!cl.state.has_split_compute_segments());
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert_eq!(rec.segments[0].dispatch_count, 0);
    }
    unsafe {
        super::roots::cmd_set_descriptor_heaps(cl_ptr, 1, heaps.as_ptr());
        cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, pso_com.as_void_ptr());
        for _ in 0..COMPUTE_SEGMENT_MAX_DISPATCHES {
            super::draws::cmd_dispatch(cl_ptr, 1, 1, 1);
        }
    }
    assert!(!cl.state.has_split_compute_segments());
    assert_eq!(cl.state.recording.lock().unwrap().segments.len(), 1);
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    assert_eq!(cl.state.collect_closed_segments().expect("closed").len(), 1);

    drop(cl);
    drop(pso_com);
    drop(rs_com);
    drop(srv_heap);
    host_dyn.destroy_buffer(cbv_buf);
}

#[test]
fn deferred_graphics_pipeline_failure_at_bind_latches_close_error_without_placeholder() {
    use crate::pipeline::PipelineKind;
    use crate::trace::snapshot_gpu_execution_milestones;
    let host = Arc::new(ReplayTestHost::new());
    // Transient host failure: not memoized, so the recovery leg below retries and succeeds.
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let new_list = || {
        new_command_list(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create command list")
    };
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0u32; 1]),
        Arc::new(vec![0u32; 1]),
        Vec::new(),
        Vec::new(),
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            Format::R8G8B8A8Unorm,
        )],
        None,
        gantry_host_api::pipeline::DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    );
    let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);
    let PipelineKind::Graphics(shared) = &pso.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(
        shared.variants.materialized_len(),
        0,
        "base variant is deferred"
    );

    // Host failure at the deferred first bind: the recording error is latched and surfaces at
    // `Close`; no placeholder pipeline is bound and nothing is materialized.
    host.fail_graphics_pipeline.store(true, Ordering::Relaxed);
    let before = snapshot_gpu_execution_milestones();
    let failing = new_list();
    unsafe {
        cmd_set_pipeline_state(failing.as_void_ptr(), pso.as_void_ptr());
        assert_ne!(cmd_close(failing.as_void_ptr()), S_OK);
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.deferred_create_errors >= 1);
    assert_eq!(shared.variants.materialized_len(), 0);
    assert!(
        failing
            .state
            .recording
            .lock()
            .unwrap()
            .bound_graphics_variant
            .is_none(),
        "no placeholder pipeline may be bound"
    );

    // Failures are not cached: once the host recovers the same PSO binds, compiles on demand,
    // and the list closes cleanly.
    host.fail_graphics_pipeline.store(false, Ordering::Relaxed);
    let before = snapshot_gpu_execution_milestones();
    let ok = new_list();
    unsafe {
        cmd_set_pipeline_state(ok.as_void_ptr(), pso.as_void_ptr());
        assert_eq!(cmd_close(ok.as_void_ptr()), S_OK);
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(shared.variants.materialized_len(), 1);
    assert!(delta.pso.demand_compile_count >= 1);
    assert!(delta.pso.materialized[0] >= 1);
    assert!(delta.pso.bound_unique[0] >= 1);
    assert!(delta.pso.host_pipeline_create_us[0] > 0 || delta.pso.demand_compile_us_total > 0);
}

#[test]
fn deferred_compute_pipeline_failure_at_bind_latches_close_error_and_gates_dispatch() {
    use crate::pipeline::{
        ComputePipelineTemplate, ComputeSpirvMeta, PipelineKind,
        new_compute_pipeline_with_shared_template,
    };
    use crate::trace::snapshot_gpu_execution_milestones;
    let host = Arc::new(ReplayTestHost::new());
    // Transient host failure: not memoized, so the recovery leg below retries and succeeds.
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let new_list = || {
        new_command_list(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
            std::ptr::null_mut(),
        )
        .expect("create command list")
    };
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let make_pso = |marker: u32| {
        new_compute_pipeline_with_shared_template(
            Arc::clone(&host_dyn),
            Arc::new(ComputePipelineTemplate::new(
                rs_id,
                Arc::new(vec![0x0723_0203, marker]),
                None,
                None,
                None,
            )),
            Vec::new(),
            ComputeSpirvMeta::default(),
        )
    };
    let good = make_pso(1);
    let bad = make_pso(2);
    let template_of = |pso: &crate::pipeline::ID3D12PipelineState| match &pso.state.kind {
        PipelineKind::Compute(t) => Arc::clone(t),
        _ => panic!("expected compute pipeline"),
    };
    let (good_t, bad_t) = (template_of(&good), template_of(&bad));
    assert!(!good_t.is_materialized(), "host pipeline is deferred");

    let before = snapshot_gpu_execution_milestones();
    let cl = new_list();
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    assert!(
        good_t.is_materialized(),
        "first SetPipelineState compiled it"
    );
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.demand_compile_count >= 1);
    assert!(delta.pso.materialized[2] >= 1);
    assert!(delta.pso.bound_unique[2] >= 1);

    // The deferred host create fails at the next bind: the error is latched (surfaces at Close),
    // the previous binding is dropped, and later dispatches are gated: nothing is dispatched
    // with a stale or placeholder pipeline.
    host.fail_compute_pipeline.store(true, Ordering::Relaxed);
    let before = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
        super::draws::cmd_dispatch(cl.as_void_ptr(), 2, 1, 1);
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.deferred_create_errors >= 1);
    assert!(!bad_t.is_materialized());
    assert!(cl.state.recording.lock().unwrap().compute_pso.is_none());
    assert_eq!(
        host.captured_dispatches.lock().unwrap().len(),
        1,
        "dispatches after the failed bind are gated"
    );
    assert_eq!(cl.state.last_recorded_error_op(), Some("SetPipelineState"));
    assert_ne!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);

    // Failures are not cached: once the host recovers the same PSO binds, compiles on demand and
    // the list closes cleanly.
    host.fail_compute_pipeline.store(false, Ordering::Relaxed);
    let ok = new_list();
    unsafe {
        cmd_set_pipeline_state(ok.as_void_ptr(), bad.as_void_ptr());
        super::draws::cmd_dispatch(ok.as_void_ptr(), 1, 1, 1);
        assert_eq!(cmd_close(ok.as_void_ptr()), S_OK);
    }
    assert!(bad_t.is_materialized());
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 2);
}

#[test]
fn deferred_mesh_pipeline_failure_at_bind_latches_close_error_and_gates_mesh_draws() {
    use crate::pipeline::{
        MeshPipelineTemplate, PipelineKind, new_mesh_pipeline_with_shared_template,
    };
    use crate::trace::snapshot_gpu_execution_milestones;
    let host = Arc::new(ReplayTestHost::new());
    // Transient host failure: not memoized, so the recovery leg below retries and succeeds.
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let new_list = || {
        new_command_list(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create command list")
    };
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let make_pso = |marker: u32| {
        new_mesh_pipeline_with_shared_template(
            Arc::clone(&host_dyn),
            Arc::new(MeshPipelineTemplate::new(
                rs_id,
                Arc::new(vec![0x0723_0203, marker]),
                Arc::new(vec![0x0723_0203, 9]),
                vec![gantry_host_api::pipeline::RenderTargetState::new(
                    Format::R8G8B8A8Unorm,
                )],
                None,
                gantry_host_api::pipeline::DepthState::default(),
                gantry_host_api::pipeline::RasterState::default(),
                1,
                None,
                None,
                None,
                None,
            )),
            Vec::new(),
        )
    };
    let good = make_pso(1);
    let bad = make_pso(2);
    let template_of = |pso: &crate::pipeline::ID3D12PipelineState| match &pso.state.kind {
        PipelineKind::Mesh(t) => Arc::clone(t),
        _ => panic!("expected mesh pipeline"),
    };
    let (good_t, bad_t) = (template_of(&good), template_of(&bad));
    assert!(!good_t.is_materialized(), "host pipeline is deferred");

    let before = snapshot_gpu_execution_milestones();
    let cl = new_list();
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    assert!(
        good_t.is_materialized(),
        "first SetPipelineState compiled it"
    );
    assert!(matches!(
        cl.state.recording.lock().unwrap().graphics_pso,
        Some(BoundGraphicsPso::Mesh(_))
    ));
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.demand_compile_count >= 1);
    assert!(delta.pso.materialized[1] >= 1);
    assert!(delta.pso.bound_unique[1] >= 1);

    // Deferred host failure at the next mesh bind: latched at Close, the previous mesh binding is
    // dropped (graphics_pso = None) so mesh draws, direct or indirect, fail closed instead of
    // running with a stale pipeline, and no placeholder pipeline is bound.
    host.fail_mesh_pipeline.store(true, Ordering::Relaxed);
    let before = snapshot_gpu_execution_milestones();
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr()) };
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.deferred_create_errors >= 1);
    assert!(!bad_t.is_materialized());
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert!(rec.graphics_pso.is_none());
        assert!(rec.bound_graphics_variant.is_none());
        let cmd = host_dyn
            .create_command_list(CommandListKind::Graphics)
            .expect("scratch segment");
        assert_eq!(
            rec.flush_graphics_root(&host_dyn, cmd),
            Err("no_graphics_pipeline"),
            "DispatchMesh (direct and indirect) is gated on the bound graphics PSO"
        );
        host_dyn.destroy_command_list(cmd);
    }
    assert_eq!(cl.state.last_recorded_error_op(), Some("SetPipelineState"));
    assert_ne!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);

    host.fail_mesh_pipeline.store(false, Ordering::Relaxed);
    let ok = new_list();
    unsafe {
        cmd_set_pipeline_state(ok.as_void_ptr(), bad.as_void_ptr());
        assert_eq!(cmd_close(ok.as_void_ptr()), S_OK);
    }
    assert!(bad_t.is_materialized());
}

// ---------------------------------------------------------------------------------------------
// Deferred pipeline failure parity: Xbox-origin lists degrade to a skipped `Unavailable` PSO (as
// eager creation does) while Windows-origin lists stay fail-closed; deterministic host failures
// are memoized so repeated binds never hit the host again.
// ---------------------------------------------------------------------------------------------

fn new_origin_test_list(
    host: &Arc<dyn HostGpu>,
    list_type: crate::types::D3D12_COMMAND_LIST_TYPE,
    is_xbox: bool,
) -> ComPtr<ID3D12GraphicsCommandList> {
    new_command_list_with_vtbl(
        &CMDLIST_VTBL,
        Arc::clone(host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(DualDepthUavRegistry::default()),
        None,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        list_type,
        std::ptr::null_mut(),
        is_xbox,
    )
    .expect("create command list")
}

fn deferred_graphics_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: gantry_host_api::RootSignatureId,
    marker: u32,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    crate::pipeline::new_graphics_pipeline(
        Arc::clone(host),
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(vec![0x0723_0203, marker]),
            Arc::new(vec![0u32; 1]),
            Vec::new(),
            Vec::new(),
            vec![gantry_host_api::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            None,
            gantry_host_api::pipeline::DepthState::default(),
            gantry_host_api::pipeline::RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            // An attached root-signature owner lets a topology-override variant compile at draw
            // time (ensure_graphics_variant).
            Some(Arc::new(
                crate::host_handle::OwnedRootSignature::new_detached(Arc::clone(host), rs_id),
            )),
        ),
    )
}

fn deferred_mesh_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: gantry_host_api::RootSignatureId,
    marker: u32,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    use crate::pipeline::{MeshPipelineTemplate, new_mesh_pipeline_with_shared_template};
    new_mesh_pipeline_with_shared_template(
        Arc::clone(host),
        Arc::new(MeshPipelineTemplate::new(
            rs_id,
            Arc::new(vec![0x0723_0203, marker]),
            Arc::new(vec![0x0723_0203, 9]),
            vec![gantry_host_api::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            None,
            gantry_host_api::pipeline::DepthState::default(),
            gantry_host_api::pipeline::RasterState::default(),
            1,
            None,
            None,
            None,
            None,
        )),
        Vec::new(),
    )
}

fn deferred_compute_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: gantry_host_api::RootSignatureId,
    marker: u32,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    use crate::pipeline::{
        ComputePipelineTemplate, ComputeSpirvMeta, new_compute_pipeline_with_shared_template,
    };
    new_compute_pipeline_with_shared_template(
        Arc::clone(host),
        Arc::new(ComputePipelineTemplate::new(
            rs_id,
            Arc::new(vec![0x0723_0203, marker]),
            None,
            None,
            None,
        )),
        Vec::new(),
        ComputeSpirvMeta::default(),
    )
}

fn replay_draw_op_count(host: &ReplayTestHost, cl: &ComPtr<ID3D12GraphicsCommandList>) -> usize {
    let rec = cl.state.recording.lock().unwrap();
    rec.segments
        .iter()
        .filter_map(|seg| seg.id)
        .flat_map(|id| host.ops_for(id))
        .filter(|op| *op == "draw")
        .count()
}

#[test]
fn xbox_deferred_graphics_failure_skips_draws_without_poisoning_close_and_latches() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let good = deferred_graphics_pso(&host_dyn, rs_id, 1);
    let bad = deferred_graphics_pso(&host_dyn, rs_id, 2);
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );

    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 1);
    assert!(matches!(
        cl.state.recording.lock().unwrap().graphics_pso,
        Some(BoundGraphicsPso::Vertex(_))
    ));

    // Deterministic host failure: the first bind compiles once and fails; every later bind of
    // the same PSO replays the memoized failure without touching the host.
    host.fail_graphics_pipeline.store(true, Ordering::Relaxed);
    for _ in 0..3 {
        unsafe {
            cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr());
            super::draws::cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
        }
        let rec = cl.state.recording.lock().unwrap();
        let info = rec.unavailable_graphics_pso.expect("unavailable PSO bound");
        assert_eq!(info.stage, crate::trace::PsoTraceStage::Vertex);
        assert_eq!(info.reason, "synthetic graphics pipeline failure");
        assert!(rec.graphics_pso.is_none(), "stale binding dropped");
        assert!(rec.bound_graphics_variant.is_none());
        assert!(rec.graphics_root.pso_params.is_none());
        assert!(rec.last_error.is_none(), "Xbox parity: no Close poisoning");
    }
    assert_eq!(
        host.graphics_create_calls.load(Ordering::Relaxed),
        2,
        "one good compile plus exactly one failing host create"
    );
    assert_eq!(replay_draw_op_count(&host, &cl), 0, "draws skipped cleanly");

    // A subsequent valid PSO bind on the same list works and clears the unavailable state.
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(matches!(
            rec.graphics_pso,
            Some(BoundGraphicsPso::Vertex(_))
        ));
    }
    assert_eq!(cl.state.last_recorded_error_op(), None);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_graphics_transient_failure_degrades_but_is_retried() {
    let host = Arc::new(ReplayTestHost::new());
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = deferred_graphics_pso(&host_dyn, rs_id, 1);
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );

    host.fail_graphics_pipeline.store(true, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    let info = cl
        .state
        .recording
        .lock()
        .unwrap()
        .unavailable_graphics_pso
        .expect("transient failure also degrades on Xbox, matching eager creation");
    assert_eq!(info.reason, "out_of_memory");
    // Transient errors are never memoized: the next bind retries the host.
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 2);

    host.fail_graphics_pipeline.store(false, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 3);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(rec.graphics_pso.is_some());
    }
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn deferred_graphics_topology_variant_failure_xbox_skips_cleanly_windows_fails_closed() {
    use crate::pipeline::PipelineKind;
    for is_xbox in [true, false] {
        let host = Arc::new(ReplayTestHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let rs_id = host
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
            .expect("rs");
        let pso = deferred_graphics_pso(&host_dyn, rs_id, 1);
        let PipelineKind::Graphics(shared) = &pso.state.kind else {
            panic!("expected graphics pipeline");
        };
        let cl = new_origin_test_list(
            &host_dyn,
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            is_xbox,
        );
        unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
        assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 1);

        // The base variant is live; a topology override compiles a second variant at draw time
        // (`ensure_graphics_variant`) and that deterministic host create fails.
        host.fail_graphics_pipeline.store(true, Ordering::Relaxed);
        let scratch = host_dyn
            .create_command_list(CommandListKind::Graphics)
            .expect("scratch segment");
        for round in 0..3 {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.topology = Some(PrimitiveTopology::LineList);
            rec.graphics_pso = Some(BoundGraphicsPso::Vertex(Arc::clone(shared)));
            assert!(
                !rec.ensure_graphics_variant(&*host_dyn, scratch),
                "the current draw is skipped (xbox={is_xbox}, round={round})"
            );
            assert!(rec.graphics_pso.is_none());
            assert!(rec.bound_graphics_variant.is_none());
            if is_xbox {
                let info = rec.unavailable_graphics_pso.expect("unavailable PSO");
                assert_eq!(info.stage, crate::trace::PsoTraceStage::Vertex);
                assert!(rec.last_error.is_none(), "no Close poisoning on Xbox");
            } else {
                assert!(rec.unavailable_graphics_pso.is_none());
                assert!(rec.last_error.is_some(), "Windows stays fail-closed");
            }
        }
        assert_eq!(
            host.graphics_create_calls.load(Ordering::Relaxed),
            2,
            "base compile plus one failing variant compile; re-binds hit the latch (xbox={is_xbox})"
        );
        host_dyn.destroy_command_list(scratch);
        let hr = unsafe { cmd_close(cl.as_void_ptr()) };
        if is_xbox {
            assert_eq!(hr, S_OK);
        } else {
            assert_eq!(hr, E_FAIL);
        }
    }
}

#[test]
fn windows_deferred_graphics_deterministic_failure_is_latched_and_still_fails_close() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let bad = deferred_graphics_pso(&host_dyn, rs_id, 2);
    host.fail_graphics_pipeline.store(true, Ordering::Relaxed);
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        false,
    );
    for _ in 0..3 {
        unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr()) };
        assert_eq!(cl.state.last_recorded_error_op(), Some("SetPipelineState"));
        assert!(
            cl.state
                .recording
                .lock()
                .unwrap()
                .unavailable_graphics_pso
                .is_none()
        );
    }
    assert_eq!(
        host.graphics_create_calls.load(Ordering::Relaxed),
        1,
        "the deterministic failure is memoized across repeated binds"
    );
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, E_FAIL);
    // A fresh list sees the same latched failure without another host compile.
    let cl2 = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        false,
    );
    unsafe { cmd_set_pipeline_state(cl2.as_void_ptr(), bad.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(unsafe { cmd_close(cl2.as_void_ptr()) }, E_FAIL);
}

#[test]
fn xbox_deferred_mesh_failure_skips_cleanly_and_latches_deterministic_errors() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let good = deferred_mesh_pso(&host_dyn, rs_id, 1);
    let bad = deferred_mesh_pso(&host_dyn, rs_id, 2);
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );

    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    assert_eq!(host.mesh_create_calls.load(Ordering::Relaxed), 1);
    host.fail_mesh_pipeline.store(true, Ordering::Relaxed);
    for _ in 0..3 {
        unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr()) };
        let rec = cl.state.recording.lock().unwrap();
        let info = rec.unavailable_graphics_pso.expect("unavailable PSO bound");
        assert_eq!(info.stage, crate::trace::PsoTraceStage::Mesh);
        assert_eq!(info.reason, "synthetic mesh pipeline failure");
        assert!(rec.graphics_pso.is_none());
        assert!(rec.bound_graphics_variant.is_none());
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.mesh_create_calls.load(Ordering::Relaxed), 2);

    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(matches!(rec.graphics_pso, Some(BoundGraphicsPso::Mesh(_))));
    }
    assert_eq!(cl.state.last_recorded_error_op(), None);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_compute_failure_skips_dispatches_cleanly_and_latches_deterministic_errors() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let good = deferred_compute_pso(&host_dyn, rs_id, 1);
    let bad = deferred_compute_pso(&host_dyn, rs_id, 2);
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        true,
    );

    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    assert_eq!(host.compute_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);

    host.fail_compute_pipeline.store(true, Ordering::Relaxed);
    for _ in 0..3 {
        unsafe {
            cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr());
            super::draws::cmd_dispatch(cl.as_void_ptr(), 2, 1, 1);
        }
        let rec = cl.state.recording.lock().unwrap();
        let info = rec.unavailable_compute_pso.expect("unavailable PSO bound");
        assert_eq!(info.stage, crate::trace::PsoTraceStage::Compute);
        assert_eq!(info.reason, "synthetic compute pipeline failure");
        assert!(rec.compute_pso.is_none());
        assert!(rec.compute_root.pso_params.is_none());
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.compute_create_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        host.captured_dispatches.lock().unwrap().len(),
        1,
        "dispatches against the unavailable PSO are skipped"
    );

    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 3, 1, 1);
    }
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .unavailable_compute_pso
            .is_none()
    );
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 2);
    assert_eq!(cl.state.last_recorded_error_op(), None);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

// ---------------------------------------------------------------------------------------------
// Deferred compute SPIR-V translation (#783 Option A, stage 1). Xbox-origin compute PSOs keep the
// raw guest bytecode and translate inside the single-flight leader at first bind or prewarm.
// ---------------------------------------------------------------------------------------------

/// A pending (untranslated) compute PSO over `bytes`, backed by `cache` and an empty root
/// signature `rs_id`, exactly as `CreateComputePipelineState` builds it on an Xbox-origin device.
fn pending_compute_pso(
    host: &Arc<dyn HostGpu>,
    cache: &Arc<crate::shader::ShaderCache>,
    rs_id: gantry_host_api::RootSignatureId,
    bytes: &[u8],
    max_spirv_words: usize,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    use crate::compute_translation::{ComputeMaterializerContext, PendingComputeTranslation};
    use crate::pipeline::{
        ComputePipelineTemplate, ComputeSpirvMeta, new_compute_pipeline_with_shared_template,
    };
    let rs_meta = crate::root_sig::NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let pending = PendingComputeTranslation {
        mem_charge: Default::default(),
        raw_bytecode: bytes.into(),
        rs_meta: rs_meta.clone(),
        ctx: ComputeMaterializerContext {
            shader_cache: Arc::clone(cache),
            host: Arc::clone(host),
            reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
            inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
        },
    };
    new_compute_pipeline_with_shared_template(
        Arc::clone(host),
        Arc::new(ComputePipelineTemplate::new_pending(
            rs_id,
            None,
            pending,
            crate::compute_translation::raw_bytecode_digest(bytes),
            max_spirv_words,
            None,
        )),
        rs_meta.parameters,
        // Placeholder metadata, as the device create path passes for a deferred PSO.
        ComputeSpirvMeta::default(),
    )
}

fn spirv_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn xbox_deferred_compute_translation_failures_latch_skip_cleanly_and_recover() {
    use crate::trace::{classify_shader_bridge_error, snapshot_gpu_execution_milestones};
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");

    let good_bytes = spirv_bytes(&[0x0723_0203, 0x0001_0600, 1, 1, 0]);
    // Not a shader at all: deterministic bridge failure.
    let malformed_bytes = b"this is not a shader blob".to_vec();
    // Valid module, but larger (6 words) than the 2-word budget it is checked against.
    let over_budget_bytes = spirv_bytes(&[0x0723_0203, 0x0001_0600, 2, 1, 0, 0x0001_0000]);

    // Expected malformed-shader token, computed on an unrelated cache.
    let expected_malformed = crate::shader::ShaderCache::new()
        .get_or_compile_with_root_info_and_budget(
            &malformed_bytes,
            gantry_host_api::pipeline::ShaderStage::Compute,
            None,
            0,
        )
        .err()
        .map(|e| classify_shader_bridge_error(&e).1)
        .expect("malformed shader must not translate");

    let good = pending_compute_pso(&host_dyn, &cache, rs_id, &good_bytes, 0);
    let malformed = pending_compute_pso(&host_dyn, &cache, rs_id, &malformed_bytes, 0);
    let over_budget = pending_compute_pso(&host_dyn, &cache, rs_id, &over_budget_bytes, 2);
    let tmpl_of = |pso: &crate::pipeline::ID3D12PipelineState| match &pso.state.kind {
        crate::pipeline::PipelineKind::Compute(t) => Arc::clone(t),
        _ => panic!("expected compute pipeline"),
    };
    let (good_t, malformed_t, over_t) =
        (tmpl_of(&good), tmpl_of(&malformed), tmpl_of(&over_budget));
    // Creating pending templates translated nothing.
    assert_eq!(cache.stats().misses, 0);
    assert!(good_t.is_translation_pending() && malformed_t.is_translation_pending());

    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        true,
    );
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    assert_eq!(cache.stats().misses, 1, "only the bound PSO was translated");
    assert!(good_t.resolved().is_some());

    let before = snapshot_gpu_execution_milestones();
    for (bad, tmpl, reason) in [
        (&malformed, &malformed_t, expected_malformed),
        (
            &over_budget,
            &over_t,
            crate::compute_translation::COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
        ),
    ] {
        let mut after_first = None;
        for round in 0..3 {
            unsafe {
                cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr());
                super::draws::cmd_dispatch(cl.as_void_ptr(), 2, 1, 1);
            }
            {
                let rec = cl.state.recording.lock().unwrap();
                let info = rec.unavailable_compute_pso.expect("unavailable PSO bound");
                assert_eq!(info.stage, crate::trace::PsoTraceStage::Compute);
                assert_eq!(info.reason, reason);
                assert!(rec.compute_pso.is_none(), "stale binding dropped");
                assert!(rec.compute_root.pso_params.is_none());
                assert!(rec.last_error.is_none(), "Xbox parity: no Close poisoning");
            }
            if round == 0 {
                after_first = Some(cache.stats());
            }
        }
        // The deterministic failure is latched in the template: re-binds never reach the shader
        // cache again (no hit, no miss), and the PSO never materializes a host pipeline.
        let s0 = after_first.unwrap();
        let s1 = cache.stats();
        assert_eq!((s1.hits, s1.misses), (s0.hits, s0.misses), "latched");
        assert!(!tmpl.is_materialized());
        assert!(tmpl.resolved().is_none());
        // A latched deterministic failure is a final outcome, not a pending translation.
        assert!(!tmpl.is_translation_pending());
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.unavailable_pso_dispatches_skipped >= 6);
    assert_eq!(host.compute_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        host.captured_dispatches.lock().unwrap().len(),
        1,
        "dispatches against unavailable PSOs are skipped"
    );

    // A subsequent valid compute PSO on the same list executes normally and Close stays S_OK.
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 3, 1, 1);
    }
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .unavailable_compute_pso
            .is_none()
    );
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 2);
    assert_eq!(cl.state.last_recorded_error_op(), None);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_compute_transient_host_failure_retries_without_retranslating() {
    let host = Arc::new(ReplayTestHost::new());
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = pending_compute_pso(
        &host_dyn,
        &cache,
        rs_id,
        &spirv_bytes(&[0x0723_0203, 0x0001_0600, 5, 1, 0]),
        0,
    );
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        true,
    );

    host.fail_compute_pipeline.store(true, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    let info = cl
        .state
        .recording
        .lock()
        .unwrap()
        .unavailable_compute_pso
        .expect("a transient failure also degrades on Xbox");
    assert_eq!(info.reason, "out_of_memory");
    // Not memoized: the next bind retries the host, but the translation result is kept.
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.compute_create_calls.load(Ordering::Relaxed), 2);
    assert_eq!(cache.stats().misses, 1, "translated once, host retried");

    host.fail_compute_pipeline.store(false, Ordering::Relaxed);
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    assert_eq!(host.compute_create_calls.load(Ordering::Relaxed), 3);
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(
        cache.stats().hits,
        0,
        "resolved state reused, not re-fetched"
    );
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .unavailable_compute_pso
            .is_none()
    );
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_compute_bda_and_psb_guards_use_resolved_metadata() {
    use crate::pipeline::tests::{
        clean_compute_spirv_for_tests, unrooted_bda_compute_spirv_for_tests,
    };
    use crate::trace::snapshot_gpu_execution_milestones;
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let clean = pending_compute_pso(
        &host_dyn,
        &cache,
        rs_id,
        &spirv_bytes(&clean_compute_spirv_for_tests()),
        0,
    );
    let unrooted = pending_compute_pso(
        &host_dyn,
        &cache,
        rs_id,
        &spirv_bytes(&unrooted_bda_compute_spirv_for_tests()),
        0,
    );
    // The COM objects carry only construction-time placeholders for a deferred PSO ...
    for pso in [&clean, &unrooted] {
        assert_eq!(pso.state.workgroup_size, [1, 1, 1]);
        assert!(!pso.state.uses_unrooted_bda && !pso.state.uses_unbounded_psb_bitcast);
        assert_eq!(
            pso.state.compute_meta(),
            crate::pipeline::ComputeSpirvMeta::default()
        );
    }
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        true,
    );

    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), clean.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.compute_workgroup_size, [64, 1, 1], "resolved LocalSize");
        assert!(!rec.compute_pso_uses_unrooted_bda);
        assert!(!rec.compute_pso_uses_unbounded_psb_bitcast);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);

    // ... but binding resolves the real metadata atomically with the host pipeline, so the
    // unrooted-BDA / unbounded-PSB guards are enforced and the dispatch is skipped.
    let before = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), unrooted.as_void_ptr());
        super::draws::cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.compute_pso.is_some(), "pipeline itself is bound");
        assert_eq!(rec.compute_workgroup_size, [8, 8, 1]);
        assert!(rec.compute_pso_uses_unrooted_bda);
        assert!(rec.compute_pso_uses_unbounded_psb_bitcast);
    }
    assert_eq!(
        host.captured_dispatches.lock().unwrap().len(),
        1,
        "guarded dispatch skipped, not silently executed"
    );
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.inline_va_dispatches_skipped >= 1);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);

    // Windows-origin lists never apply the Xbox-only guards.
    let win = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        false,
    );
    unsafe {
        cmd_set_pipeline_state(win.as_void_ptr(), unrooted.as_void_ptr());
        super::draws::cmd_dispatch(win.as_void_ptr(), 1, 1, 1);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 2);
}

// ---------------------------------------------------------------------------------------------
// Deferred mesh SPIR-V translation (#783 Option A, stage 2). Xbox-origin mesh PSOs keep the raw
// guest mesh/pixel bytecode and translate inside the single-flight leader at first bind or
// prewarm.
// ---------------------------------------------------------------------------------------------

/// A pending (untranslated) mesh PSO over `ms_bytes` and an optional `ps_bytes`, backed by
/// `cache` and an empty root signature `rs_id`, exactly as `CreatePipelineState` builds it on an
/// Xbox-origin device (one `R8G8B8A8_UNORM` render target).
fn pending_mesh_pso(
    host: &Arc<dyn HostGpu>,
    cache: &Arc<crate::shader::ShaderCache>,
    rs_id: gantry_host_api::RootSignatureId,
    ms_bytes: &[u8],
    ps_bytes: Option<&[u8]>,
    max_spirv_words: usize,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    use crate::compute_translation::raw_bytecode_digest;
    use crate::mesh_compute_templates::MeshPipelineState;
    use crate::mesh_translation::{MeshMaterializerContext, PendingMeshTranslation};
    use crate::pipeline::{MeshPipelineTemplate, new_mesh_pipeline_with_shared_template};
    let rs_meta = crate::root_sig::NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let render_targets = vec![gantry_host_api::pipeline::RenderTargetState::new(
        Format::R8G8B8A8Unorm,
    )];
    let pending = PendingMeshTranslation {
        mem_charge: Default::default(),
        ms_bytes: ms_bytes.into(),
        ps_bytes: ps_bytes.map(Into::into),
        rs_meta: rs_meta.clone(),
        render_targets: render_targets.clone(),
        ctx: MeshMaterializerContext {
            shader_cache: Arc::clone(cache),
            host: Arc::clone(host),
            reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
            inline_sampler_root_sigs: Arc::new(Mutex::new(HashMap::new())),
        },
    };
    new_mesh_pipeline_with_shared_template(
        Arc::clone(host),
        Arc::new(MeshPipelineTemplate::new_pending(
            rs_id,
            None,
            pending,
            raw_bytecode_digest(ms_bytes),
            ps_bytes.map(raw_bytecode_digest),
            MeshPipelineState {
                render_targets,
                depth_format: None,
                depth: gantry_host_api::pipeline::DepthState::default(),
                raster: gantry_host_api::pipeline::RasterState::default(),
                sample_count: 1,
            },
            max_spirv_words,
            None,
            None,
        )),
        rs_meta.parameters,
    )
}

fn mesh_template_of_pso(
    pso: &crate::pipeline::ID3D12PipelineState,
) -> Arc<crate::pipeline::MeshPipelineTemplate> {
    match &pso.state.kind {
        crate::pipeline::PipelineKind::Mesh(t) => Arc::clone(t),
        _ => panic!("expected mesh pipeline"),
    }
}

#[test]
fn xbox_deferred_mesh_translation_failures_latch_skip_cleanly_and_recover() {
    use crate::trace::{classify_shader_bridge_error, snapshot_gpu_execution_milestones};
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");

    let good_ms = spirv_bytes(&[0x0723_0203, 0x0001_0600, 1, 1, 0]);
    let good_ps = spirv_bytes(&[0x0723_0203, 0x0001_0600, 9, 1, 0]);
    // Not a shader at all: deterministic bridge failure on either stage.
    let malformed = b"this is not a shader blob".to_vec();
    // Valid modules, but larger (6 words) than the 5-word budget they are checked against.
    let big = spirv_bytes(&[0x0723_0203, 0x0001_0600, 2, 1, 0, 0x0001_0000]);

    let expected_malformed = |stage| {
        crate::shader::ShaderCache::new()
            .get_or_compile_with_root_info_and_budget(&malformed, stage, None, 0)
            .err()
            .map(|e| classify_shader_bridge_error(&e).1)
            .expect("malformed shader must not translate")
    };
    let budget = crate::compute_translation::COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR;

    let good = pending_mesh_pso(&host_dyn, &cache, rs_id, &good_ms, Some(&good_ps), 5);
    let bad_ms = pending_mesh_pso(&host_dyn, &cache, rs_id, &malformed, Some(&good_ps), 5);
    let bad_ps = pending_mesh_pso(&host_dyn, &cache, rs_id, &good_ms, Some(&malformed), 5);
    let over_ms = pending_mesh_pso(&host_dyn, &cache, rs_id, &big, Some(&good_ps), 5);
    let over_ps = pending_mesh_pso(&host_dyn, &cache, rs_id, &good_ms, Some(&big), 5);
    let good_t = mesh_template_of_pso(&good);
    // Creating pending templates translated nothing.
    assert_eq!(cache.stats().misses, 0);
    assert!(good_t.is_translation_pending() && good_t.retains_raw_bytecode());

    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    assert_eq!(host.mesh_create_calls.load(Ordering::Relaxed), 1);
    assert!(matches!(
        cl.state.recording.lock().unwrap().graphics_pso,
        Some(BoundGraphicsPso::Mesh(_))
    ));
    assert_eq!(
        cache.stats().misses,
        2,
        "only the bound pair was translated"
    );
    assert!(good_t.resolved().is_some());
    assert!(!good_t.is_translation_pending());
    assert!(
        !good_t.retains_raw_bytecode(),
        "raw bytecode is released once resolved"
    );

    let before = snapshot_gpu_execution_milestones();
    for (bad, reason) in [
        (
            &bad_ms,
            expected_malformed(gantry_host_api::pipeline::ShaderStage::Mesh),
        ),
        (
            &bad_ps,
            expected_malformed(gantry_host_api::pipeline::ShaderStage::Fragment),
        ),
        (&over_ms, budget),
        (&over_ps, budget),
    ] {
        let tmpl = mesh_template_of_pso(bad);
        let mut after_first = None;
        for round in 0..3 {
            unsafe {
                cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr());
                cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
            }
            {
                let rec = cl.state.recording.lock().unwrap();
                let info = rec.unavailable_graphics_pso.expect("unavailable PSO bound");
                assert_eq!(info.stage, crate::trace::PsoTraceStage::Mesh);
                assert_eq!(info.reason, reason);
                assert!(rec.graphics_pso.is_none(), "stale binding dropped");
                assert!(rec.bound_graphics_variant.is_none());
                assert!(rec.graphics_root.pso_params.is_none());
                assert!(rec.last_error.is_none(), "Xbox parity: no Close poisoning");
            }
            if round == 0 {
                after_first = Some(cache.stats());
            }
        }
        // The deterministic failure is latched in the template: re-binds never reach the shader
        // cache again, the PSO never materializes a host pipeline, and the raw guest bytecode
        // is released.
        let s0 = after_first.unwrap();
        let s1 = cache.stats();
        assert_eq!((s1.hits, s1.misses), (s0.hits, s0.misses), "latched");
        assert!(!tmpl.is_materialized());
        assert!(tmpl.resolved().is_none());
        assert!(!tmpl.is_translation_pending(), "a latched failure is final");
        assert!(!tmpl.retains_raw_bytecode());
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.unavailable_pso_draws_skipped >= 12);
    assert!(delta.pso.deferred_create_errors >= 4);
    assert_eq!(
        host.mesh_create_calls.load(Ordering::Relaxed),
        1,
        "no host pipeline for failed translations"
    );
    assert_eq!(replay_draw_op_count(&host, &cl), 0, "draws skipped cleanly");

    // A subsequent valid mesh PSO on the same list binds normally and Close stays S_OK.
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(matches!(rec.graphics_pso, Some(BoundGraphicsPso::Mesh(_))));
    }
    assert_eq!(cl.state.last_recorded_error_op(), None);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);

    // Windows-origin lists stay fail-closed: the latched translation failure poisons Close.
    let win = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        false,
    );
    unsafe { cmd_set_pipeline_state(win.as_void_ptr(), bad_ms.as_void_ptr()) };
    assert_eq!(win.state.last_recorded_error_op(), Some("SetPipelineState"));
    assert_eq!(unsafe { cmd_close(win.as_void_ptr()) }, E_FAIL);
}

#[test]
fn xbox_deferred_mesh_transient_host_failure_retries_without_retranslating() {
    let host = Arc::new(ReplayTestHost::new());
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = pending_mesh_pso(
        &host_dyn,
        &cache,
        rs_id,
        &spirv_bytes(&[0x0723_0203, 0x0001_0600, 5, 1, 0]),
        Some(&spirv_bytes(&[0x0723_0203, 0x0001_0600, 6, 1, 0])),
        0,
    );
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );

    host.fail_mesh_pipeline.store(true, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    let info = cl
        .state
        .recording
        .lock()
        .unwrap()
        .unavailable_graphics_pso
        .expect("a transient failure also degrades on Xbox");
    assert_eq!(info.reason, "out_of_memory");
    assert_eq!(cache.stats().misses, 2);
    // Not memoized: the next bind retries the host, but the translation result is kept.
    let hits_after_first = cache.stats().hits;
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.mesh_create_calls.load(Ordering::Relaxed), 2);
    assert_eq!(cache.stats().misses, 2, "translated once, host retried");
    assert_eq!(
        cache.stats().hits,
        hits_after_first,
        "resolved state reused, not re-fetched"
    );

    host.fail_mesh_pipeline.store(false, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.mesh_create_calls.load(Ordering::Relaxed), 3);
    assert_eq!(cache.stats().misses, 2);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(matches!(rec.graphics_pso, Some(BoundGraphicsPso::Mesh(_))));
    }
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_mesh_bda_and_psb_guards_use_resolved_metadata() {
    use crate::pipeline::tests::{
        clean_compute_spirv_for_tests, unrooted_bda_compute_spirv_for_tests,
    };
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let clean_ms = spirv_bytes(&clean_compute_spirv_for_tests());
    let bda = spirv_bytes(&unrooted_bda_compute_spirv_for_tests());
    // A guard-relevant module in either stage must flip the flags.
    let clean = pending_mesh_pso(&host_dyn, &cache, rs_id, &clean_ms, Some(&clean_ms), 0);
    let bda_ps = pending_mesh_pso(&host_dyn, &cache, rs_id, &clean_ms, Some(&bda), 0);
    let bda_ms = pending_mesh_pso(&host_dyn, &cache, rs_id, &bda, Some(&clean_ms), 0);
    // The COM objects carry only construction-time placeholders for a deferred PSO ...
    for pso in [&clean, &bda_ps, &bda_ms] {
        assert!(!pso.state.uses_unrooted_bda && !pso.state.uses_unbounded_psb_bitcast);
        assert_eq!(
            pso.state.graphics_guard_flags(),
            crate::pipeline::GraphicsSpirvMeta::default()
        );
    }
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), clean.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(rec.graphics_pso, Some(BoundGraphicsPso::Mesh(_))));
        assert!(!rec.graphics_pso_uses_unrooted_bda);
        assert!(!rec.graphics_pso_uses_unguarded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_guarded_mutating_psb_bitcast);
        assert!(!rec.graphics_pso_uses_unbounded_psb_bitcast);
    }
    // ... but binding resolves the real flags atomically with the host pipeline, so the
    // unrooted-BDA / unbounded-PSB guards are enforced for the freshly bound mesh PSO.
    for pso in [&bda_ps, &bda_ms] {
        unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(rec.graphics_pso, Some(BoundGraphicsPso::Mesh(_))));
        assert!(rec.graphics_pso_uses_unrooted_bda);
        assert!(rec.graphics_pso_uses_unguarded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_guarded_mutating_psb_bitcast);
        assert!(rec.graphics_pso_uses_unbounded_psb_bitcast);
        assert_eq!(
            pso.state.graphics_guard_flags(),
            crate::pipeline::GraphicsSpirvMeta {
                uses_unrooted_bda: true,
                uses_unguarded_psb_bitcast: true,
                uses_guarded_mutating_psb_bitcast: false,
                uses_unbounded_psb_bitcast: true,
                mutating_root_param_mask: 0,
                mutating_unknown_root: false,
                mutating_va_translated: false,
            }
        );
    }
    // Rebinding the clean PSO clears them again (no stale flags from the previous binding).
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), clean.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.graphics_pso_uses_unrooted_bda);
        assert!(!rec.graphics_pso_uses_unguarded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_guarded_mutating_psb_bitcast);
        assert!(!rec.graphics_pso_uses_unbounded_psb_bitcast);
    }
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

// ---------------------------------------------------------------------------------------------
// Deferred graphics SPIR-V translation (#783 Option A, stage 3)
// ---------------------------------------------------------------------------------------------

fn pending_graphics_pso(
    host: &Arc<dyn HostGpu>,
    cache: &Arc<crate::shader::ShaderCache>,
    rs_id: gantry_host_api::RootSignatureId,
    vs_bytes: &[u8],
    ps_bytes: Option<&[u8]>,
    max_spirv_words: usize,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    let rs_meta = crate::root_sig::NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let rs_owner = Arc::new(crate::host_handle::OwnedRootSignature::new_detached(
        Arc::clone(host),
        rs_id,
    ));
    let render_targets = vec![gantry_host_api::pipeline::RenderTargetState::new(
        Format::R8G8B8A8Unorm,
    )];
    let pending = crate::graphics_translation::PendingGraphicsTranslation {
        mem_charge: Default::default(),
        vs_bytes: vs_bytes.into(),
        ps_bytes: ps_bytes.map(Into::into),
        rs_meta: rs_meta.clone(),
        render_targets: render_targets.clone(),
        ctx: crate::graphics_translation::GraphicsMaterializerContext {
            shader_cache: Arc::clone(cache),
            host: Arc::clone(host),
            reaper: Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached()),
            inline_sampler_root_sigs: Arc::new(Mutex::new(std::collections::HashMap::new())),
        },
    };
    let vs_digest = crate::compute_translation::raw_bytecode_digest(vs_bytes);
    let ps_digest = ps_bytes.map(crate::compute_translation::raw_bytecode_digest);
    crate::pipeline::new_graphics_pipeline_with_shared_template(
        Arc::clone(host),
        Arc::new(crate::pipeline::GraphicsPipelineTemplate::new_pending(
            rs_id,
            Some(rs_owner),
            pending,
            vs_digest,
            ps_digest,
            crate::pipeline::GraphicsPipelineState {
                vertices: Vec::new(),
                per_instance_slots: Vec::new(),
                render_targets,
                depth_format: None,
                depth: gantry_host_api::pipeline::DepthState::default(),
                raster: gantry_host_api::pipeline::RasterState::default(),
                sample_count: 1,
                base_topology: PrimitiveTopology::TriangleList,
            },
            max_spirv_words,
            None,
            crate::frame_inspect::PsoInspectMeta {
                ordinal: None,
                stage: "graphics",
                depth_test: Some(false),
                depth_write: Some(false),
                blend0_enabled: Some(false),
                write_mask0: Some(0xF),
            },
        )),
        rs_meta.parameters,
    )
}

fn graphics_template_of_pso(
    pso: &crate::pipeline::ID3D12PipelineState,
) -> Arc<crate::pipeline::GraphicsPipelineTemplate> {
    match &pso.state.kind {
        crate::pipeline::PipelineKind::Graphics(t) => Arc::clone(t),
        _ => panic!("expected graphics pipeline"),
    }
}

#[test]
fn xbox_deferred_graphics_translation_failures_latch_skip_cleanly_and_recover() {
    use crate::trace::{classify_shader_bridge_error, snapshot_gpu_execution_milestones};
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");

    let good_vs = spirv_bytes(&[0x0723_0203, 0x0001_0600, 1, 1, 0]);
    let good_ps = spirv_bytes(&[0x0723_0203, 0x0001_0600, 9, 1, 0]);
    let malformed = b"this is not a shader blob".to_vec();
    let big = spirv_bytes(&[0x0723_0203, 0x0001_0600, 2, 1, 0, 0x0001_0000]);

    let expected_malformed = |stage| {
        crate::shader::ShaderCache::new()
            .get_or_compile_with_root_info_and_budget(&malformed, stage, None, 0)
            .err()
            .map(|e| classify_shader_bridge_error(&e).1)
            .expect("malformed shader must not translate")
    };
    let budget = crate::compute_translation::COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR;

    let good = pending_graphics_pso(&host_dyn, &cache, rs_id, &good_vs, Some(&good_ps), 5);
    let bad_vs = pending_graphics_pso(&host_dyn, &cache, rs_id, &malformed, Some(&good_ps), 5);
    let bad_ps = pending_graphics_pso(&host_dyn, &cache, rs_id, &good_vs, Some(&malformed), 5);
    let over_vs = pending_graphics_pso(&host_dyn, &cache, rs_id, &big, Some(&good_ps), 5);
    let over_ps = pending_graphics_pso(&host_dyn, &cache, rs_id, &good_vs, Some(&big), 5);
    let good_t = graphics_template_of_pso(&good);
    assert_eq!(cache.stats().misses, 0);
    assert!(good_t.is_translation_pending() && good_t.retains_raw_bytecode());

    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 1);
    assert!(matches!(
        cl.state.recording.lock().unwrap().graphics_pso,
        Some(BoundGraphicsPso::Vertex(_))
    ));
    assert_eq!(cache.stats().misses, 2);
    assert!(good_t.resolved().is_some());
    assert!(!good_t.is_translation_pending());
    assert!(!good_t.retains_raw_bytecode());

    let before = snapshot_gpu_execution_milestones();
    for (bad, reason) in [
        (
            &bad_vs,
            expected_malformed(gantry_host_api::pipeline::ShaderStage::Vertex),
        ),
        (
            &bad_ps,
            expected_malformed(gantry_host_api::pipeline::ShaderStage::Fragment),
        ),
        (&over_vs, budget),
        (&over_ps, budget),
    ] {
        let tmpl = graphics_template_of_pso(bad);
        let mut after_first = None;
        for round in 0..3 {
            unsafe {
                cmd_set_pipeline_state(cl.as_void_ptr(), bad.as_void_ptr());
                cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
            }
            {
                let rec = cl.state.recording.lock().unwrap();
                let info = rec.unavailable_graphics_pso.expect("unavailable PSO bound");
                assert_eq!(info.stage, crate::trace::PsoTraceStage::Vertex);
                assert_eq!(info.reason, reason);
                assert!(rec.graphics_pso.is_none());
                assert!(rec.bound_graphics_variant.is_none());
                assert!(rec.graphics_root.pso_params.is_none());
                assert!(rec.last_error.is_none());
            }
            if round == 0 {
                after_first = Some(cache.stats());
            }
        }
        let s0 = after_first.unwrap();
        let s1 = cache.stats();
        assert_eq!((s1.hits, s1.misses), (s0.hits, s0.misses));
        assert!(!tmpl.is_variant_materialized(PrimitiveTopology::TriangleList));
        assert!(tmpl.resolved().is_none());
        assert!(!tmpl.is_translation_pending());
        assert!(!tmpl.retains_raw_bytecode());
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.unavailable_pso_draws_skipped >= 12);
    assert!(delta.pso.deferred_create_errors >= 4);
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(replay_draw_op_count(&host, &cl), 0);

    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), good.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(matches!(
            rec.graphics_pso,
            Some(BoundGraphicsPso::Vertex(_))
        ));
    }
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);

    // Windows-origin stays fail-closed.
    let win = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        false,
    );
    unsafe { cmd_set_pipeline_state(win.as_void_ptr(), bad_vs.as_void_ptr()) };
    assert_eq!(win.state.last_recorded_error_op(), Some("SetPipelineState"));
    assert_eq!(unsafe { cmd_close(win.as_void_ptr()) }, E_FAIL);
}

#[test]
fn xbox_deferred_graphics_ensure_variant_failure_degrades_cleanly() {
    use crate::trace::snapshot_gpu_execution_milestones;
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let big = spirv_bytes(&[0x0723_0203, 0x0001_0600, 3, 1, 0, 0x0001_0000]);
    let good_ps = spirv_bytes(&[0x0723_0203, 0x0001_0600, 4, 1, 0]);
    let over_vs = pending_graphics_pso(&host_dyn, &cache, rs_id, &big, Some(&good_ps), 5);
    let tmpl = graphics_template_of_pso(&over_vs);

    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );
    let before = snapshot_gpu_execution_milestones();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        let cmd = rec
            .ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
            .expect("segment");
        rec.graphics_pso = Some(BoundGraphicsPso::Vertex(Arc::clone(&tmpl)));
        rec.topology = Some(PrimitiveTopology::TriangleStrip);
        assert!(!rec.ensure_graphics_variant(&*host_dyn, cmd));
        let info = rec.unavailable_graphics_pso.expect("unavailable PSO");
        assert_eq!(
            info.reason,
            crate::compute_translation::COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR
        );
        assert!(rec.graphics_pso.is_none());
        assert!(rec.last_error.is_none());
    }
    assert!(!tmpl.is_translation_pending());
    assert!(!tmpl.retains_raw_bytecode());
    unsafe { cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0) };
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.unavailable_pso_draws_skipped >= 1);
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_graphics_transient_host_failure_retries_without_retranslating() {
    let host = Arc::new(ReplayTestHost::new());
    host.pipeline_failure_transient
        .store(true, Ordering::Relaxed);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = pending_graphics_pso(
        &host_dyn,
        &cache,
        rs_id,
        &spirv_bytes(&[0x0723_0203, 0x0001_0600, 5, 1, 0]),
        Some(&spirv_bytes(&[0x0723_0203, 0x0001_0600, 6, 1, 0])),
        0,
    );
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );

    host.fail_graphics_pipeline.store(true, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    let info = cl
        .state
        .recording
        .lock()
        .unwrap()
        .unavailable_graphics_pso
        .expect("transient failure degrades on Xbox");
    assert_eq!(info.reason, "out_of_memory");
    assert_eq!(cache.stats().misses, 2);
    let hits_after_first = cache.stats().hits;
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 2);
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(cache.stats().hits, hits_after_first);

    host.fail_graphics_pipeline.store(false, Ordering::Relaxed);
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 3);
    assert_eq!(cache.stats().misses, 2);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(matches!(
            rec.graphics_pso,
            Some(BoundGraphicsPso::Vertex(_))
        ));
    }
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_deferred_graphics_bda_and_psb_guards_use_resolved_metadata() {
    use crate::pipeline::tests::{
        clean_compute_spirv_for_tests, unrooted_bda_compute_spirv_for_tests,
    };
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let cache = Arc::new(crate::shader::ShaderCache::new());
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let clean_spv = spirv_bytes(&clean_compute_spirv_for_tests());
    let bda = spirv_bytes(&unrooted_bda_compute_spirv_for_tests());
    let clean = pending_graphics_pso(&host_dyn, &cache, rs_id, &clean_spv, Some(&clean_spv), 0);
    let bda_ps = pending_graphics_pso(&host_dyn, &cache, rs_id, &clean_spv, Some(&bda), 0);
    let bda_vs = pending_graphics_pso(&host_dyn, &cache, rs_id, &bda, Some(&clean_spv), 0);
    for pso in [&clean, &bda_ps, &bda_vs] {
        assert!(!pso.state.uses_unrooted_bda && !pso.state.uses_unbounded_psb_bitcast);
        assert_eq!(
            pso.state.graphics_guard_flags(),
            crate::pipeline::GraphicsSpirvMeta::default()
        );
    }
    let cl = new_origin_test_list(
        &host_dyn,
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        true,
    );
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), clean.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            rec.graphics_pso,
            Some(BoundGraphicsPso::Vertex(_))
        ));
        assert!(!rec.graphics_pso_uses_unrooted_bda);
        assert!(!rec.graphics_pso_uses_unguarded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_guarded_mutating_psb_bitcast);
        assert!(!rec.graphics_pso_uses_unbounded_psb_bitcast);
    }
    for pso in [&bda_ps, &bda_vs] {
        unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr()) };
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            rec.graphics_pso,
            Some(BoundGraphicsPso::Vertex(_))
        ));
        assert!(rec.graphics_pso_uses_unrooted_bda);
        assert!(rec.graphics_pso_uses_unguarded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_guarded_mutating_psb_bitcast);
        assert!(rec.graphics_pso_uses_unbounded_psb_bitcast);
        assert_eq!(
            pso.state.graphics_guard_flags(),
            crate::pipeline::GraphicsSpirvMeta {
                uses_unrooted_bda: true,
                uses_unguarded_psb_bitcast: true,
                uses_guarded_mutating_psb_bitcast: false,
                uses_unbounded_psb_bitcast: true,
                mutating_root_param_mask: 0,
                mutating_unknown_root: false,
                mutating_va_translated: false,
            }
        );
    }
    unsafe { cmd_set_pipeline_state(cl.as_void_ptr(), clean.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.graphics_pso_uses_unrooted_bda);
        assert!(!rec.graphics_pso_uses_unguarded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_guarded_mutating_psb_bitcast);
        assert!(!rec.graphics_pso_uses_unbounded_psb_bitcast);
    }
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

fn attachmentless_graphics_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: gantry_host_api::RootSignatureId,
    marker: u32,
) -> ComPtr<crate::pipeline::ID3D12PipelineState> {
    crate::pipeline::new_graphics_pipeline(
        Arc::clone(host),
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(vec![0x0723_0203, marker]),
            Arc::new(vec![0u32; 1]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            gantry_host_api::pipeline::DepthState::default(),
            gantry_host_api::pipeline::RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            Some(Arc::new(
                crate::host_handle::OwnedRootSignature::new_detached(Arc::clone(host), rs_id),
            )),
        ),
    )
}

#[test]
fn attachmentless_render_pass_derives_area_from_scissor_or_viewport_and_clamps_negative_origins() {
    use gantry_host_api::command::{Rect, ScissorRect, Viewport};
    use gantry_host_api::mock::MockHost;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // Pure area derivation checks (scissor precedence, negative clamping, viewport fallback).
    assert_eq!(
        super::recording::derive_attachmentless_render_area(
            &[ScissorRect {
                x: -4,
                y: -2,
                width: 20,
                height: 12,
            }],
            &[Viewport::new(0.0, 0.0, 100.0, 100.0)],
        ),
        Some(Rect::new(0, 0, 16, 10))
    );
    assert_eq!(
        super::recording::derive_attachmentless_render_area(
            &[],
            &[Viewport {
                x: -2.0,
                y: 4.0,
                width: 18.0,
                height: 12.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        ),
        Some(Rect::new(0, 4, 16, 12))
    );
    assert_eq!(
        super::recording::derive_attachmentless_render_area(
            &[ScissorRect {
                x: -10,
                y: 0,
                width: 5,
                height: 10,
            }],
            &[Viewport::new(0.0, 0.0, 32.0, 32.0)],
        ),
        None
    );
    assert_eq!(
        super::recording::derive_attachmentless_render_area(
            &[],
            &[Viewport {
                x: f32::NAN,
                y: 0.0,
                width: 16.0,
                height: 16.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        ),
        None
    );

    // 1. Live MockHost test: scissor-derived area (clamped negative origin) + draw inside pass.
    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = attachmentless_graphics_pso(&host, rs_id, 1);
    let cl = new_origin_test_list(&host, crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
        let vp = crate::types::D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = crate::types::D3D12_RECT {
            left: -4,
            top: -2,
            right: 16,
            bottom: 10,
        };
        cmd_rs_set_viewports(cl.as_void_ptr(), 1, &vp);
        cmd_rs_set_scissor_rects(cl.as_void_ptr(), 1, &sc);
        cmd_om_set_render_targets(cl.as_void_ptr(), 0, std::ptr::null(), 0, std::ptr::null());
        cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
    }
    assert_eq!(
        unsafe { cmd_close(cl.as_void_ptr()) },
        S_OK,
        "attachment-less draw with clamped scissor area must succeed on MockHost"
    );
    let (ops, _, _) = cl.state.snapshot_for_frame_inspect();
    let begin_idx = ops
        .iter()
        .position(|op| {
            matches!(
                op,
                ReplayOpRef::BeginRenderPass {
                    colors,
                    depth: None,
                    area: Some(area),
                } if colors.is_empty() && area == Rect::new(0, 0, 16, 10)
            )
        })
        .expect("expected attachment-less BeginRenderPass with clamped area (0, 0, 16, 10)");
    let draw_idx = ops
        .iter()
        .position(|op| matches!(op, ReplayOpRef::Draw(_)))
        .expect("expected Draw op");
    let end_idx = ops
        .iter()
        .position(|op| matches!(op, ReplayOpRef::EndRenderPass))
        .expect("expected EndRenderPass op");
    assert!(
        begin_idx < draw_idx && draw_idx < end_idx,
        "draw must land inside the attachment-less render pass (begin={begin_idx}, draw={draw_idx}, end={end_idx})"
    );

    // 2. Viewport fallback when no scissor is set.
    let cl_vp = new_origin_test_list(&host, crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    unsafe {
        cmd_set_pipeline_state(cl_vp.as_void_ptr(), pso.as_void_ptr());
        let vp = crate::types::D3D12_VIEWPORT {
            top_left_x: -2.0,
            top_left_y: 4.0,
            width: 18.0,
            height: 12.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        cmd_rs_set_viewports(cl_vp.as_void_ptr(), 1, &vp);
        cmd_om_set_render_targets(
            cl_vp.as_void_ptr(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
        cmd_draw_instanced(cl_vp.as_void_ptr(), 3, 1, 0, 0);
    }
    assert_eq!(unsafe { cmd_close(cl_vp.as_void_ptr()) }, S_OK);
    let (vp_ops, _, _) = cl_vp.state.snapshot_for_frame_inspect();
    assert!(vp_ops.iter().any(|op| {
        matches!(
            op,
            ReplayOpRef::BeginRenderPass {
                colors,
                depth: None,
                area: Some(area),
            } if colors.is_empty() && area == Rect::new(0, 4, 16, 12)
        )
    }));
}

#[test]
fn attachmentless_render_pass_zero_or_missing_area_fails_closed_without_drawing() {
    use gantry_host_api::mock::MockHost;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = attachmentless_graphics_pso(&host, rs_id, 2);

    // Case A: scissor fully left of origin (`[-10..-5]`) has positive raw extent so
    // `RSSetScissorRects` succeeds, but clamps to zero width -> `BeginRenderPass` fails closed.
    let cl_neg = new_origin_test_list(&host, crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    unsafe {
        cmd_set_pipeline_state(cl_neg.as_void_ptr(), pso.as_void_ptr());
        let vp = crate::types::D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 32.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let neg_sc = crate::types::D3D12_RECT {
            left: -10,
            top: 0,
            right: -5,
            bottom: 10,
        };
        cmd_rs_set_viewports(cl_neg.as_void_ptr(), 1, &vp);
        cmd_rs_set_scissor_rects(cl_neg.as_void_ptr(), 1, &neg_sc);
        cmd_om_set_render_targets(
            cl_neg.as_void_ptr(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
        cmd_draw_instanced(cl_neg.as_void_ptr(), 3, 1, 0, 0);
    }
    assert_eq!(
        cl_neg.state.last_recorded_error_op(),
        Some("BeginRenderPass")
    );
    let (ops_neg, _, _) = cl_neg.state.snapshot_for_frame_inspect();
    assert!(
        !ops_neg.iter().any(|op| matches!(op, ReplayOpRef::Draw(_))),
        "must never draw outside a render pass when clamped scissor is empty"
    );
    assert_eq!(unsafe { cmd_close(cl_neg.as_void_ptr()) }, E_FAIL);

    // Case B: zero-area scissor in `Recording::scissors` -> `ensure_pass_open` fails closed
    // with `BeginRenderPass` and opens no pass.
    let cl_zero = new_origin_test_list(&host, crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    unsafe {
        cmd_set_pipeline_state(cl_zero.as_void_ptr(), pso.as_void_ptr());
        cmd_om_set_render_targets(
            cl_zero.as_void_ptr(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
    }
    {
        let mut rec = cl_zero.state.recording.lock().unwrap();
        rec.scissors = vec![gantry_host_api::command::ScissorRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        }];
    }
    unsafe { cmd_draw_instanced(cl_zero.as_void_ptr(), 3, 1, 0, 0) };
    assert_eq!(
        cl_zero.state.last_recorded_error_op(),
        Some("BeginRenderPass")
    );
    let (ops_zero, _, _) = cl_zero.state.snapshot_for_frame_inspect();
    assert!(
        !ops_zero.iter().any(|op| matches!(op, ReplayOpRef::Draw(_))),
        "must never draw outside a render pass when zero-area fails closed"
    );
    assert_eq!(unsafe { cmd_close(cl_zero.as_void_ptr()) }, E_FAIL);

    // Case C: neither scissor nor viewport set -> fails closed with BeginRenderPass error.
    let cl_none = new_origin_test_list(&host, crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    unsafe {
        cmd_set_pipeline_state(cl_none.as_void_ptr(), pso.as_void_ptr());
        cmd_om_set_render_targets(
            cl_none.as_void_ptr(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
        cmd_draw_instanced(cl_none.as_void_ptr(), 3, 1, 0, 0);
    }
    assert_eq!(
        cl_none.state.last_recorded_error_op(),
        Some("BeginRenderPass")
    );
    let (ops_none, _, _) = cl_none.state.snapshot_for_frame_inspect();
    assert!(!ops_none.iter().any(|op| matches!(op, ReplayOpRef::Draw(_))));
    assert_eq!(unsafe { cmd_close(cl_none.as_void_ptr()) }, E_FAIL);
}

fn make_native_rectlist_test_env(
    host: Arc<TopoCaptureHost>,
    is_xbox: bool,
) -> (
    Arc<TopoCaptureHost>,
    ComPtr<ID3D12GraphicsCommandList>,
    ComPtr<ID3D12PipelineState>,
) {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let cl = new_command_list_with_vtbl(
        &CMDLIST_VTBL,
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::default()),
        buffer_addrs,
        Arc::new(DualDepthUavRegistry::default()),
        None,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        0,
        std::ptr::null_mut(),
        is_xbox,
    )
    .expect("cmdlist");
    let rs_id = host_dyn
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .unwrap();
    let rs_owner = Arc::new(crate::host_handle::OwnedRootSignature::new_detached(
        Arc::clone(&host_dyn),
        rs_id,
    ));
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0u32; 1]),
        Arc::new(vec![0u32; 1]),
        Vec::new(),
        Vec::new(),
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            Format::R8G8B8A8Unorm,
        )],
        None,
        gantry_host_api::pipeline::DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        Some(rs_owner),
    );
    let pso = crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), tmpl);
    let rt_tex = host_dyn
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            1,
            1,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .unwrap();
    let rt_view = host_dyn
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            rt_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.bound_rtvs.push(rt_view);
        rec.bound_rtv0_dims = Some((1, 1));
        rec.bound_rtv0_tex_id = Some(rt_tex);
    }
    unsafe { ((*cl.vtbl).set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr()) };
    (host, cl, pso)
}

#[test]
fn xbox_rectlist_uses_native_pipeline_variant_when_host_supports_rect_list() {
    let host = Arc::new(TopoCaptureHost::with_rect_list(true, false));
    let (host, cl, _pso) = make_native_rectlist_test_env(host, true);
    unsafe {
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        // No vertex or index buffer bound (procedural draw); native RectList dispatches directly.
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 2, 0, 1);
        ((*cl.vtbl).draw_indexed_instanced)(cl.as_void_ptr(), 6, 1, 2, 0, 3);
    }
    assert_eq!(
        cl.state.recording.lock().unwrap().topology,
        Some(PrimitiveTopology::RectList)
    );
    assert!(host.uploaded_buffers.lock().unwrap().is_empty());
    assert!(
        host.bound_topologies
            .lock()
            .unwrap()
            .contains(&PrimitiveTopology::RectList),
        "expected RectList variant to be bound before draws"
    );
    assert_eq!(
        *host.events.lock().unwrap(),
        vec![
            "draw vc=3 ic=2 fv=0 fi=1",
            "draw_idx ic=6 inst=1 fi=2 bv=0 finst=3",
        ]
    );
}

#[test]
fn desktop_topology_17_never_selects_native_rect_list() {
    let host = Arc::new(TopoCaptureHost::with_rect_list(true, false));
    let (host, cl, _pso) = make_native_rectlist_test_env(host, false);
    unsafe {
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
    }
    assert_ne!(
        cl.state.recording.lock().unwrap().topology,
        Some(PrimitiveTopology::RectList)
    );
    assert_eq!(
        cl.state.recording.lock().unwrap().topology,
        Some(PrimitiveTopology::TriangleList)
    );
    assert!(
        !host
            .bound_topologies
            .lock()
            .unwrap()
            .contains(&PrimitiveTopology::RectList),
        "desktop D3D12 topology 17 must never bind a RectList pipeline"
    );
}

#[test]
fn xbox_rectlist_host_rejection_fails_closed_without_triangle_fallback() {
    let host = Arc::new(TopoCaptureHost::with_rect_list(true, true));
    let (host, cl, _pso) = make_native_rectlist_test_env(host, true);
    unsafe {
        ((*cl.vtbl).ia_set_primitive_topology)(
            cl.as_void_ptr(),
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        ((*cl.vtbl).draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
    }
    assert!(host.uploaded_buffers.lock().unwrap().is_empty());
    assert!(
        host.events.lock().unwrap().is_empty(),
        "host rejecting RectList must fail closed without drawing as TriangleList"
    );
    let unavail = cl
        .state
        .recording
        .lock()
        .unwrap()
        .unavailable_graphics_pso
        .expect("expected graphics PSO to degrade to unavailable");
    assert_eq!(unavail.stage, crate::trace::PsoTraceStage::Vertex);
    assert_eq!(
        unavail.reason,
        crate::trace::classify_host_pipeline_error(&GpuError::Unsupported("rect list"))
    );
}

#[test]
fn phase_root_uses_directly_indexed_heap_and_reset_clears_flag() {
    use crate::cmdlist::recording::PhaseRootState;
    use crate::root_sig::RootParamMeta;

    let mut phase = PhaseRootState::default();
    // Neither bound root signature nor PSO metadata: fail safe.
    assert!(phase.uses_directly_indexed_heap());

    // Bound empty or table-only root signature WITHOUT PSO metadata: must still fail safe.
    phase.bound = true;
    assert!(phase.uses_directly_indexed_heap());
    phase.params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![gantry_host_api::pipeline::TableRange::new(
                gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                4,
            )],
        },
    ];
    assert!(phase.uses_directly_indexed_heap());

    // Once known non-bindless PSO metadata is bound, table-only/empty root sig skips full scan.
    phase.pso_params = Some(Arc::new(phase.params.clone()));
    assert!(!phase.uses_directly_indexed_heap());

    // Direct heap roots in either `params` or `pso_params` must trigger full scan.
    phase.params.push(RootParamMeta::ResourceHeap);
    assert!(phase.uses_directly_indexed_heap());
    phase.params.pop();
    phase.params.push(RootParamMeta::SamplerHeap);
    assert!(phase.uses_directly_indexed_heap());
    phase.params.pop();
    assert!(!phase.uses_directly_indexed_heap());
    phase.pso_params = Some(Arc::new(vec![RootParamMeta::ResourceHeap]));
    assert!(phase.uses_directly_indexed_heap());
    phase.pso_params = Some(Arc::new(vec![RootParamMeta::SamplerHeap]));
    assert!(phase.uses_directly_indexed_heap());
    phase.pso_params = Some(Arc::new(vec![]));
    assert!(!phase.uses_directly_indexed_heap());
    phase.bound = false;
    // Known empty PSO metadata still overrides unbound root sig.
    assert!(!phase.uses_directly_indexed_heap());
    // Dropping PSO metadata restores fail-safe behavior.
    phase.pso_params = None;
    assert!(phase.uses_directly_indexed_heap());

    // `Reset` clears `uses_directly_indexed_heap`.
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let alloc =
        crate::allocator::new_command_allocator(crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cl = new_command_list(
        host,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();
    cl.state.set_uses_directly_indexed_heap_for_test(true);
    assert!(cl.state.uses_directly_indexed_heap());
    unsafe {
        assert_eq!(((*cl.vtbl).close)(cl.as_void_ptr()), S_OK);
        assert_eq!(
            ((*cl.vtbl).reset)(cl.as_void_ptr(), alloc.as_void_ptr(), std::ptr::null_mut()),
            S_OK
        );
    }
    assert!(!cl.state.uses_directly_indexed_heap());
}

#[test]
fn root_flush_gates_uses_directly_indexed_heap_on_root_and_pso_flag() {
    use crate::pipeline::{
        ComputePipelineTemplate, ComputeSpirvMeta, GraphicsVariantCache,
        new_compute_pipeline_with_root_params, new_compute_pipeline_with_shared_template,
        new_graphics_pipeline_with_root_params,
    };
    use crate::root_sig::RootParamMeta;
    use gantry_host_api::pipeline::{DepthState, PrimitiveTopology, RasterState};

    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .unwrap();
    // Helper: minimal valid SPIR-V module with PushConstant member 0 accessed (or not).
    let build_pc_spv = |exec_model: u32, access_heap: bool| -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 20, 0];
        let mut emit = |op: u32, ops: &[u32]| {
            w.push((((ops.len() + 1) as u32) << 16) | op);
            w.extend_from_slice(ops);
        };
        emit(17, &[1]); // OpCapability Shader
        emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
        emit(15, &[exec_model, 10, 0x6E69_616D, 0]); // OpEntryPoint "main"
        if exec_model == 5 {
            emit(16, &[10, 17, 1, 1, 1]); // OpExecutionMode LocalSize 1 1 1
        }
        emit(19, &[1]); // OpTypeVoid
        emit(33, &[2, 1]); // OpTypeFunction
        emit(21, &[3, 32, 0]); // OpTypeInt u32
        emit(23, &[4, 3, 4]); // OpTypeVector uvec4
        emit(30, &[5, 4]); // OpTypeStruct { uvec4 }
        emit(32, &[6, 9, 5]); // OpTypePointer PushConstant struct
        emit(32, &[7, 9, 4]); // OpTypePointer PushConstant uvec4
        emit(43, &[3, 8, 0]); // OpConstant u32 0
        emit(59, &[6, 9, 9]); // OpVariable PushConstant
        emit(54, &[1, 10, 0, 2]); // OpFunction main
        emit(248, &[11]); // OpLabel
        if access_heap {
            emit(65, &[7, 12, 9, 8]); // OpAccessChain %pc_var 0 (ResourceHeap)
        }
        emit(253, &[]); // OpReturn
        emit(56, &[]); // OpFunctionEnd
        w
    };
    let cs_clean_spv = build_pc_spv(5, false);
    let cs_heap_spv = build_pc_spv(5, true);
    let cs_id = host
        .create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
            rs,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&cs_clean_spv),
                "main",
            ),
        ))
        .unwrap();
    let cmd = host
        .create_command_list(gantry_host_api::command::CommandListKind::Graphics)
        .unwrap();

    let heap_params = vec![RootParamMeta::ResourceHeap];
    let non_heap_params = vec![RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];

    let make_cl = || {
        new_command_list(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap()
    };

    // --- Compute path (end-to-end SPIR-V scan + missing-metadata conservative default) ---
    let cs_no_meta =
        new_compute_pipeline_with_root_params(Arc::clone(&host), cs_id, heap_params.clone());
    assert!(cs_no_meta.state.uses_directly_indexed_heap());

    let cs_non_bindless = new_compute_pipeline_with_shared_template(
        Arc::clone(&host),
        Arc::new(ComputePipelineTemplate::new_with_meta(
            rs,
            Arc::new(cs_clean_spv),
            ComputeSpirvMeta::default(),
        )),
        heap_params.clone(),
        ComputeSpirvMeta::default(),
    );
    assert!(!cs_non_bindless.state.uses_directly_indexed_heap());

    let cs_bindless = new_compute_pipeline_with_shared_template(
        Arc::clone(&host),
        Arc::new(ComputePipelineTemplate::new_with_meta(
            rs,
            Arc::new(cs_heap_spv),
            ComputeSpirvMeta::default(),
        )),
        heap_params.clone(),
        ComputeSpirvMeta::default(),
    );
    assert!(cs_bindless.state.uses_directly_indexed_heap());

    let cl = make_cl();
    unsafe {
        ((*cl.vtbl).set_pipeline_state)(cl.as_void_ptr(), cs_non_bindless.as_void_ptr());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.bound = true;
        rec.compute_root.params = heap_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(heap_params.clone()));
        assert!(!rec.compute_pso_uses_directly_indexed_heap);
        // Root sig has ResourceHeap, PSO does NOT read the heap -> must NOT trigger full scan.
        assert_eq!(rec.flush_compute_root(&host, cmd, None, false), Ok(()));
        assert!(!rec.uses_directly_indexed_heap);
    }

    // Switching to a bindless PSO and flushing (even with non-dirty roots) marks full scan.
    unsafe {
        ((*cl.vtbl).set_pipeline_state)(cl.as_void_ptr(), cs_bindless.as_void_ptr());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert!(rec.compute_pso_uses_directly_indexed_heap);
        assert_eq!(rec.flush_compute_root(&host, cmd, None, false), Ok(()));
        assert!(rec.uses_directly_indexed_heap);
    }

    // PSO says true, but root sig has NO heap params -> must NOT trigger full scan.
    let cl2 = make_cl();
    unsafe {
        ((*cl2.vtbl).set_pipeline_state)(cl2.as_void_ptr(), cs_bindless.as_void_ptr());
    }
    {
        let mut rec = cl2.state.recording.lock().unwrap();
        rec.compute_root.bound = true;
        rec.compute_root.params = non_heap_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(non_heap_params.clone()));
        assert_eq!(rec.flush_compute_root(&host, cmd, None, false), Ok(()));
        assert!(!rec.uses_directly_indexed_heap);
    }

    // --- Graphics path (end-to-end SPIR-V scan via `new_graphics_pipeline_with_root_params`) ---
    let vs_clean = Arc::new(build_pc_spv(0, false));
    let ps_clean = Arc::new(build_pc_spv(4, false));
    let ps_heap = Arc::new(build_pc_spv(4, true));

    let make_gfx_pso = |vs: Arc<Vec<u32>>, ps: Arc<Vec<u32>>| {
        let tmpl = crate::pipeline::GraphicsPipelineTemplate::new(
            rs,
            vs,
            ps,
            vec![],
            vec![],
            vec![],
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            GraphicsVariantCache::new(),
            None,
        );
        new_graphics_pipeline_with_root_params(Arc::clone(&host), tmpl, heap_params.clone())
    };
    let gfx_clean = make_gfx_pso(Arc::clone(&vs_clean), ps_clean);
    let gfx_heap = make_gfx_pso(vs_clean, ps_heap);
    assert!(!gfx_clean.state.uses_directly_indexed_heap());
    assert!(gfx_heap.state.uses_directly_indexed_heap());

    let cl3 = make_cl();
    unsafe {
        ((*cl3.vtbl).set_pipeline_state)(cl3.as_void_ptr(), gfx_clean.as_void_ptr());
    }
    {
        let mut rec = cl3.state.recording.lock().unwrap();
        rec.graphics_root.bound = true;
        rec.graphics_root.params = heap_params.clone();
        rec.graphics_root.pso_params = Some(Arc::new(heap_params.clone()));
        assert!(!rec.graphics_pso_uses_directly_indexed_heap);
        assert_eq!(
            rec.flush_graphics_root_with_shadow(&host, cmd, None, false),
            Ok(())
        );
        assert!(!rec.uses_directly_indexed_heap);
    }

    // Switching to the bindless-PS graphics PSO marks full scan on flush.
    unsafe {
        ((*cl3.vtbl).set_pipeline_state)(cl3.as_void_ptr(), gfx_heap.as_void_ptr());
    }
    {
        let mut rec = cl3.state.recording.lock().unwrap();
        assert!(rec.graphics_pso_uses_directly_indexed_heap);
        assert_eq!(
            rec.flush_graphics_root_with_shadow(&host, cmd, None, false),
            Ok(())
        );
        assert!(rec.uses_directly_indexed_heap);
    }
}
