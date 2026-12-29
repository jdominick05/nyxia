//! A root constant call may carry more words than its parameter declares, and its source need not
//! be aligned. The words that fit are written; what is left out is counted.

use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc};

use super::*;
use crate::cmdlist::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_signature, cmd_set_graphics_root_32bit_constants,
    cmd_set_graphics_root_signature,
};
use crate::command_signature::parse_and_validate_desc;
use crate::device::DeviceOrigin;
use crate::trace::snapshot_gpu_execution_milestones;
use crate::types::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_INDIRECT_ARGUMENT_CONSTANT, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_UNION,
};

struct Env {
    cl: crate::com::ComPtr<ID3D12GraphicsCommandList>,
    signature: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
}

/// Parameters 0 and 1 are root constants of three and two dwords.
fn env() -> Env {
    let env = env_without_signature();
    let list = env.cl.as_void_ptr();
    // SAFETY: Live command list and root signature.
    unsafe {
        cmd_set_compute_root_signature(list, env.signature.as_void_ptr());
        cmd_set_graphics_root_signature(list, env.signature.as_void_ptr());
    }
    env
}

/// The same list and signature, with nothing set on the list.
fn env_without_signature() -> Env {
    let host_dyn: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let parameters = [3, 2].map(|dword_count| RootParameter::Constants {
        shader_register: dword_count,
        register_space: 0,
        dword_count,
    });
    let id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&parameters))
        .expect("root signature");
    let signature = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        id,
        [3, 2]
            .map(|dword_count| RootParamMeta::Constants {
                shader_register: dword_count,
                register_space: 0,
                dword_count,
            })
            .to_vec(),
        Vec::new(),
    );
    let cl = new_command_list(
        host_dyn,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");
    Env { cl, signature }
}

impl Env {
    /// The words recorded for both parameters of one phase.
    fn words(&self, compute: bool) -> [Option<Vec<u32>>; 2] {
        let rec = self.cl.state.recording.lock().expect("recording");
        let phase = if compute {
            &rec.compute_root
        } else {
            &rec.graphics_root
        };
        [0, 1].map(|index| phase.constants.get(&index).cloned())
    }
}

#[test]
fn more_words_than_the_parameter_has_write_the_ones_that_fit() {
    let env = env();
    let list = env.cl.as_void_ptr();
    let words = [11u32, 22, 33, 44];
    // SAFETY: Live command list; four readable words.
    unsafe {
        cmd_set_compute_root_32bit_constants(list, 0, 4, words.as_ptr().cast(), 0);
        cmd_set_graphics_root_32bit_constants(list, 0, 4, words.as_ptr().cast(), 1);
    }
    assert_eq!(env.words(true), [Some(vec![11, 22, 33]), None]);
    assert_eq!(env.words(false), [Some(vec![0, 11, 22]), None]);
}

#[test]
fn a_misaligned_source_is_read() {
    let env = env();
    let bytes: [u8; 16] = std::array::from_fn(|i| i as u8);
    // One byte off a four-byte boundary, whatever the array's own address is.
    let base = bytes.as_ptr() as usize;
    let skip = (5 - base % 4) % 4;
    // SAFETY: Live command list; eight readable bytes from `skip`.
    unsafe {
        cmd_set_compute_root_32bit_constants(
            env.cl.as_void_ptr(),
            1,
            2,
            bytes[skip..].as_ptr().cast(),
            0,
        );
    }
    let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|b| bytes[at + b]));
    assert_eq!(env.words(true)[1], Some(vec![word(skip), word(skip + 4)]));
}

#[test]
fn a_call_that_writes_nothing_leaves_the_parameters_alone() {
    let env = env();
    let list = env.cl.as_void_ptr();
    let words = [7u32; 4];
    let before = snapshot_gpu_execution_milestones();
    // SAFETY: Live command list; readable words or a null source.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 0, 7, 3);
        cmd_set_compute_root_32bit_constant(list, 9, 7, 0);
        cmd_set_compute_root_32bit_constants(list, 0, 3, std::ptr::null(), 0);
        cmd_set_compute_root_32bit_constants(list, 0, 0, words.as_ptr().cast(), 0);
    }
    assert_eq!(env.words(true), [None, None]);
    // Other tests run beside this one, so each counter is at least this call's share.
    let counted = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(counted.root_constants_offset_past_end >= 1);
    assert!(counted.root_constants_no_parameter >= 1);
    assert!(counted.root_constants_null_source >= 1);
    assert!(counted.root_constants_empty >= 1);
}

#[test]
fn calls_before_a_signature_and_truncated_calls_are_counted() {
    let env = env_without_signature();
    let list = env.cl.as_void_ptr();
    let words = [7u32; 4];
    let before = snapshot_gpu_execution_milestones();
    // SAFETY: Live command list, root signature and four readable words.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 0, 7, 0);
        cmd_set_compute_root_signature(list, env.signature.as_void_ptr());
        cmd_set_compute_root_32bit_constants(list, 0, 4, words.as_ptr().cast(), 0);
    }
    let counted = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(counted.root_constants_truncated >= 1);
    assert!(counted.root_constants_no_root_signature >= 1);
}

#[test]
fn a_console_signature_may_name_more_words_than_the_parameter_holds() {
    let env = env();
    let parses = |origin, offset, count| {
        let arguments = [
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                data: D3D12_INDIRECT_ARGUMENT_UNION {
                    constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                        root_parameter_index: 0,
                        dest_offset_in_32bit_values: offset,
                        num_32bit_values_to_set: count,
                    },
                },
            },
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                // SAFETY: A dispatch argument reads no union member.
                data: unsafe { std::mem::zeroed() },
            },
        ];
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 32,
            num_argument_descs: 2,
            p_argument_descs: arguments.as_ptr(),
            node_mask: 0,
        };
        // SAFETY: Live descriptor, arguments and root signature.
        unsafe { parse_and_validate_desc(&desc, env.signature.as_void_ptr(), origin) }.is_ok()
    };
    assert!(parses(DeviceOrigin::Xbox, 0, 4));
    assert!(!parses(DeviceOrigin::Xbox, 3, 1), "no word fits");
    assert!(parses(DeviceOrigin::Windows, 0, 3));
    assert!(!parses(DeviceOrigin::Windows, 0, 4));
}
