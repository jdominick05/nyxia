//! Headless Slice 1 Vulkan 1.3 smoke runner and Gantry device probe.
//!
//! Exercises the end-to-end clean-room pipeline:
//! `SzvdWriter` -> `LayeredVfs` (`TitleVfs::read_at` + BLAKE3 `verify`) ->
//! `gfx10_spv` (GFX10.3 -> SPIR-V 1.6) -> `gantry_host::vkhost::VkHost`
//! (`Box<dyn HostGpu>`) -> exact readback with `0` Vulkan validation errors.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context as AnyhowContext, Result, anyhow, ensure};
use gantry_host::context::{Context, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::RootSignatureId;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootConstants, RootDescriptor,
    SubmitDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{EmitOptions, RootBlock, RootShape, SgprBinding, emit_compute_root_with};
use nyxia_os::default_clock;
use nyxia_vfs::{LayeredVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

const LANES: u32 = 64;
const BYTES: u64 = (LANES as u64) * 4;
const CONST_ADD: u32 = 0x1000;
const CONST_BIAS: u32 = 7;
const TIMEOUT_NS: u64 = 10_000_000_000;
const NULL_SOFFSET: u32 = gfx10_spv::gfx10::NULL as u32;
const MAX_DEVICE_PROBE: usize = 4;

/// Result returned by [`run_smoke_report`].
#[derive(Debug, Clone, PartialEq)]
pub struct SmokeReport {
    /// Selected Vulkan adapter display name.
    pub adapter_name: String,
    /// Compute lanes executed and verified via GPU readback.
    pub lanes: u32,
    /// Number of emitted SPIR-V 1.6 words.
    pub spirv_words: usize,
    /// Vulkan validation errors recorded during the run.
    pub validation_errors: usize,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: f64,
}

/// Summary of a detected Vulkan 1.3 adapter surfaced by Gantry `VkHost`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceSummary {
    /// Physical device index usable with `--device N`.
    pub index: usize,
    /// Adapter human-readable name.
    pub name: String,
    /// PCI vendor ID.
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Vulkan API version `(major, minor)`.
    pub api_version: (u32, u32),
    /// Driver version `(major, minor)`.
    pub driver_version: (u32, u32),
    /// Whether host and device share unified memory.
    pub unified_memory: bool,
    /// Reported device-local memory budget in MiB (`0` if unavailable).
    pub memory_budget_mib: u64,
    /// Timeline semaphore support reported by `VkHost`.
    pub timeline_fences: bool,
    /// Dynamic rendering support reported by `VkHost`.
    pub dynamic_rendering: bool,
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("nyxia-app-{prefix}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Encode an RDNA2 MUBUF instruction with `offen` control.
const fn encode_mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | (offset as u32) | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// Clean-room hand-assembled GFX10.3 compute shader:
/// ```text
///   v_lshlrev_b32 v2, 2, v0                 ; byte offset = lane * 4
///   buffer_load_dword v1, v2, s[4:7] offen  ; v1 = srv[lane]
///   v_add_nc_u32 v1, s0, v1                 ; v1 += c0
///   v_add_nc_u32 v1, s1, v1                 ; v1 += c1
///   v_add_nc_u32 v1, v0, v1                 ; v1 += lane
///   buffer_store_dword v1, v2, s[8:11] offen; uav[lane] = v1
///   s_endpgm
/// ```
fn assemble_smoke_compute_shader() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 4, 0, true)); // buffer_load_dword v1, v2, s[4:7] offen
    words.push(0x4A02_0200); // v_add_nc_u32 v1, s0, v1
    words.push(0x4A02_0201); // v_add_nc_u32 v1, s1, v1
    words.push(0x4A02_0300); // v_add_nc_u32 v1, v0, v1
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Enumerate available Vulkan 1.3 adapters through Gantry `VkHost`.
#[must_use]
pub fn probe_vulkan_devices() -> Vec<VulkanDeviceSummary> {
    let mut devices = Vec::new();
    for index in 0..MAX_DEVICE_PROBE {
        let Ok(ctx) = Context::new(false, Some(index), None) else {
            continue;
        };
        let Ok(host) = VkHost::new(ctx) else {
            continue;
        };
        let adapter = host.adapter_info();
        let dev = host.device_info();
        let features = host.features();
        devices.push(VulkanDeviceSummary {
            index,
            name: adapter.name.clone(),
            vendor_id: adapter.vendor_id,
            device_id: adapter.device_id,
            api_version: dev.api_version,
            driver_version: dev.driver_version,
            unified_memory: dev.unified_memory,
            memory_budget_mib: dev.memory_budget / (1024 * 1024),
            timeline_fences: features.timeline_fences,
            dynamic_rendering: features.dynamic_rendering,
        });
    }
    devices
}

/// Run the headless Slice 1 smoke test and print the standard summary line.
pub fn run_smoke(device: Option<usize>, validation: bool) -> Result<()> {
    let report = run_smoke_report(device, validation)?;
    println!(
        "nyxia smoke PASS: device={} | lanes={} | spirv_words={} | validation_errors={} | elapsed_ms={:.2}",
        report.adapter_name,
        report.lanes,
        report.spirv_words,
        report.validation_errors,
        report.elapsed_ms
    );
    Ok(())
}

/// Execute the Slice 1 `.szvd` -> `gfx10-spv` -> `VkHost` smoke pipeline and
/// return structured telemetry for CLI or GUI callers.
pub fn run_smoke_report(device: Option<usize>, validation: bool) -> Result<SmokeReport> {
    let clock = default_clock();
    let t0 = clock.now_nanos();
    let baseline_errors = validation_errors();

    // 1. Pack synthetic directory containing clean-room GFX10.3 compute shader into .szvd.
    let tmp = TempDir::new("smoke")?;
    let input_dir = tmp.path().join("pkg");
    let archive_path = tmp.path().join("smoke.szvd");
    fs::create_dir_all(input_dir.join("shaders"))?;

    let expected_shader_bytes = assemble_smoke_compute_shader();
    let expected_shader_hash = *blake3::hash(&expected_shader_bytes).as_bytes();
    fs::write(
        input_dir.join("shaders/compute_smoke.bin"),
        &expected_shader_bytes,
    )?;
    fs::write(input_dir.join("manifest.txt"), b"nyxia-smoke-v1\n")?;

    SzvdWriter::pack_dir(&input_dir, &archive_path, SzvdOptions::default())
        .context("failed to pack smoke .szvd")?;

    // 2. Mount via LayeredVfs (TitleVfs), verify container, read shader via read_at, check BLAKE3.
    let reader = Arc::new(SzvdReader::open(&archive_path)?);
    let vfs = LayeredVfs::new(vec![reader as Arc<dyn TitleVfs>])?;
    let verify_report = vfs.verify()?;
    ensure!(
        verify_report.merkle_verified,
        "Merkle verification did not run"
    );

    let handle = vfs.open("SHADERS/COMPUTE_SMOKE.BIN")?;
    let mut shader_bytes = vec![0u8; handle.size() as usize];
    let n = vfs.read_at(&handle, 0, &mut shader_bytes)?;
    ensure!(n == expected_shader_bytes.len(), "short shader read");
    ensure!(
        *blake3::hash(&shader_bytes).as_bytes() == expected_shader_hash,
        "loaded shader BLAKE3 mismatch"
    );

    // 3. Compile GFX10.3 machine code -> SPIR-V 1.6 via gfx10-spv.
    let program = gfx10_spv::ir::build(&shader_bytes, false, 16)
        .map_err(|e| anyhow!("gfx10_spv::ir::build failed: {e}"))?;
    let tid_x = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, val)| *val)
        .ok_or_else(|| anyhow!("shader program does not read ThreadIdInGroup(0) v0"))?;
    let io = Io {
        inputs: vec![(tid_x, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(
        &[
            RootShape::Constants(2),
            RootShape::Descriptor,
            RootShape::Descriptor,
        ],
        false,
    )?;
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (6, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (7, SgprBinding::Descriptor { field: 1, dword: 3 }),
        (8, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (9, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (10, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (11, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let spirv_module = emit_compute_root_with(
        &program,
        &io,
        &root_block,
        &bindings,
        [LANES, 1, 1],
        0,
        EmitOptions::default(),
    )?;

    // 4. Execute on Box<dyn HostGpu> (gantry_host::vkhost::VkHost) with validation & readback.
    let context = Context::new(validation, device, None)?;
    let adapter_name = {
        let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
        let name = host.adapter_info().name.clone();

        let root_params = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let root_sig: RootSignatureId =
            host.create_root_signature(&RootSignatureDesc::new(&root_params))?;
        let pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
            root_sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&spirv_module.words),
                "main",
            ),
        ))?;

        let upload = host.create_buffer(
            &BufferDesc::new(
                BYTES,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let srv = host.create_buffer(
            &BufferDesc::new(
                BYTES,
                BufferUsage {
                    copy_dest: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )?;
        let uav = host.create_buffer(
            &BufferDesc::new(
                BYTES,
                BufferUsage {
                    copy_source: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )?;
        let readback = host.create_buffer(
            &BufferDesc::new(BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;

        let input_words: Vec<u32> = (0..LANES).map(|i| (i * 11) + 3).collect();
        let input_bytes: Vec<u8> = input_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        {
            let mut mapped = host.map_buffer(upload, 0, BYTES)?;
            mapped.write(0, &input_bytes)?;
            host.unmap_buffer(mapped);
        }

        let cmd = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(cmd)?;
        host.barriers(
            cmd,
            &[
                Barrier::buffer(srv, ResourceState::Common, ResourceState::CopyDest),
                Barrier::buffer(uav, ResourceState::Common, ResourceState::UnorderedAccess),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )?;
        host.copy_buffer(
            cmd,
            &BufferCopy::new(BufferRange::new(upload, 0, BYTES), srv, 0),
        )?;
        host.barriers(
            cmd,
            &[Barrier::buffer(
                srv,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            )],
        )?;
        host.bind_compute_pipeline(cmd, pipeline)?;
        host.set_root_constants(cmd, RootConstants::new(0, &[CONST_ADD, CONST_BIAS]))?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 1,
                address: host.buffer_address(srv)?,
                size: BYTES,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 2,
                address: host.buffer_address(uav)?,
                size: BYTES,
            },
        )?;
        host.dispatch(cmd, DispatchArgs::new(1, 1, 1))?;
        host.barriers(
            cmd,
            &[Barrier::buffer(
                uav,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            )],
        )?;
        host.copy_buffer(
            cmd,
            &BufferCopy::new(BufferRange::new(uav, 0, BYTES), readback, 0),
        )?;
        host.end_command_list(cmd)?;

        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(TIMEOUT_NS))?;

        let mut got_bytes = vec![0u8; BYTES as usize];
        {
            let mut mapped = host.map_buffer(readback, 0, BYTES)?;
            mapped.read(0, &mut got_bytes)?;
            host.unmap_buffer(mapped);
        }
        let got_words: Vec<u32> = got_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want_words: Vec<u32> = input_words
            .iter()
            .enumerate()
            .map(|(lane, &val)| {
                val.wrapping_add(CONST_ADD)
                    .wrapping_add(CONST_BIAS)
                    .wrapping_add(lane as u32)
            })
            .collect();
        ensure!(
            got_words == want_words,
            "GPU readback mismatch: got {got_words:?}, expected {want_words:?}"
        );

        host.destroy_fence(fence);
        host.destroy_command_list(cmd);
        host.destroy_buffer(readback);
        host.destroy_buffer(uav);
        host.destroy_buffer(srv);
        host.destroy_buffer(upload);
        host.destroy_compute_pipeline(pipeline);
        host.destroy_root_signature(root_sig);
        drop(host);
        name
    };

    let errors = validation_errors().saturating_sub(baseline_errors);
    ensure!(
        errors == 0,
        "smoke failed with {errors} Vulkan validation error(s)"
    );

    let elapsed = Duration::from_nanos(clock.now_nanos().saturating_sub(t0));
    Ok(SmokeReport {
        adapter_name,
        lanes: LANES,
        spirv_words: spirv_module.words.len(),
        validation_errors: errors,
        elapsed_ms: elapsed.as_secs_f64() * 1000.0,
    })
}
