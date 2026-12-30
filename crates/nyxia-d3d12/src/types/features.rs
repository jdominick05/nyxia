use super::{D3D_ROOT_SIGNATURE_VERSION, DXGI_FORMAT};
use crate::com::GUID;

// ============================================================================
// Shader cache types & constants
// ============================================================================

/// `D3D12_SHADER_CACHE_MODE`.
pub type D3D12_SHADER_CACHE_MODE = u32;
/// `D3D12_SHADER_CACHE_MODE_MEMORY` (`0`): volatile in-memory cache.
pub const D3D12_SHADER_CACHE_MODE_MEMORY: D3D12_SHADER_CACHE_MODE = 0;
/// `D3D12_SHADER_CACHE_MODE_DISK` (`1`): disk-backed cache mode.
pub const D3D12_SHADER_CACHE_MODE_DISK: D3D12_SHADER_CACHE_MODE = 1;

/// `D3D12_SHADER_CACHE_FLAGS` bitmask.
pub type D3D12_SHADER_CACHE_FLAGS = u32;
/// No shader cache flags.
pub const D3D12_SHADER_CACHE_FLAG_NONE: D3D12_SHADER_CACHE_FLAGS = 0;
/// Cache implicitly versioned by the driver (`0x1`).
pub const D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED: D3D12_SHADER_CACHE_FLAGS = 0x1;
/// Store cache in the working directory (`0x2`).
pub const D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR: D3D12_SHADER_CACHE_FLAGS = 0x2;

/// `D3D12_SHADER_CACHE_SESSION_DESC` (48 bytes on x64, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D3D12_SHADER_CACHE_SESSION_DESC {
    /// Unique cache identifier (`GUID`).
    pub identifier: GUID,
    /// Cache mode (`D3D12_SHADER_CACHE_MODE`).
    pub mode: D3D12_SHADER_CACHE_MODE,
    /// Cache flags (`D3D12_SHADER_CACHE_FLAGS`).
    pub flags: D3D12_SHADER_CACHE_FLAGS,
    /// Maximum in-memory cache size in bytes (0 -> documented default 1 KB).
    pub maximum_in_memory_cache_size_bytes: u32,
    /// Maximum in-memory cache entries (0 -> documented default 128).
    pub maximum_in_memory_cache_entries: u32,
    /// Maximum value file size for disk mode (0 -> documented default 128 MB).
    pub maximum_value_file_size_bytes: u32,
    /// Application/driver cache version (`UINT64`; any value accepted).
    pub version: u64,
}

impl Default for D3D12_SHADER_CACHE_SESSION_DESC {
    fn default() -> Self {
        Self {
            identifier: GUID::new(0, 0, 0, [0; 8]),
            mode: 0,
            flags: 0,
            maximum_in_memory_cache_size_bytes: 0,
            maximum_in_memory_cache_entries: 0,
            maximum_value_file_size_bytes: 0,
            version: 0,
        }
    }
}

// ============================================================================
// CheckFeatureSupport types & constants
// ============================================================================

/// `D3D12_FEATURE` enum value.
pub type D3D12_FEATURE = u32;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS`.
pub const D3D12_FEATURE_D3D12_OPTIONS: D3D12_FEATURE = 0;
/// Query `D3D12_FEATURE_DATA_ARCHITECTURE`.
pub const D3D12_FEATURE_ARCHITECTURE: D3D12_FEATURE = 1;
/// Query `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
pub const D3D12_FEATURE_FEATURE_LEVELS: D3D12_FEATURE = 2;
/// Query `D3D12_FEATURE_DATA_FORMAT_SUPPORT`.
pub const D3D12_FEATURE_FORMAT_SUPPORT: D3D12_FEATURE = 3;
/// Query `D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS`.
pub const D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS: D3D12_FEATURE = 4;
/// Query `D3D12_FEATURE_DATA_FORMAT_INFO`.
pub const D3D12_FEATURE_FORMAT_INFO: D3D12_FEATURE = 5;
/// Query `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT`.
pub const D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: D3D12_FEATURE = 6;
/// Query `D3D12_FEATURE_DATA_SHADER_MODEL`.
pub const D3D12_FEATURE_SHADER_MODEL: D3D12_FEATURE = 7;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS1`.
pub const D3D12_FEATURE_D3D12_OPTIONS1: D3D12_FEATURE = 8;
/// Query `D3D12_FEATURE_DATA_ROOT_SIGNATURE`.
pub const D3D12_FEATURE_ROOT_SIGNATURE: D3D12_FEATURE = 12;
/// Query `D3D12_FEATURE_DATA_ARCHITECTURE1`.
pub const D3D12_FEATURE_ARCHITECTURE1: D3D12_FEATURE = 16;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS2`.
pub const D3D12_FEATURE_D3D12_OPTIONS2: D3D12_FEATURE = 18;
/// Query `D3D12_FEATURE_DATA_SHADER_CACHE` (`19`).
pub const D3D12_FEATURE_SHADER_CACHE: D3D12_FEATURE = 19;
/// Query `D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY` (`20`).
pub const D3D12_FEATURE_COMMAND_QUEUE_PRIORITY: D3D12_FEATURE = 20;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS3` (`21`).
pub const D3D12_FEATURE_D3D12_OPTIONS3: D3D12_FEATURE = 21;
/// Query `D3D12_FEATURE_DATA_EXISTING_HEAPS`.
pub const D3D12_FEATURE_EXISTING_HEAPS: D3D12_FEATURE = 22;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS4` (`23`).
pub const D3D12_FEATURE_D3D12_OPTIONS4: D3D12_FEATURE = 23;
/// Query `D3D12_FEATURE_DATA_CROSS_NODE` (`25`).
pub const D3D12_FEATURE_CROSS_NODE: D3D12_FEATURE = 25;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS5`.
pub const D3D12_FEATURE_D3D12_OPTIONS5: D3D12_FEATURE = 27;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS6` (`30`).
pub const D3D12_FEATURE_D3D12_OPTIONS6: D3D12_FEATURE = 30;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS7`.
pub const D3D12_FEATURE_D3D12_OPTIONS7: D3D12_FEATURE = 32;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS8` (`36`).
pub const D3D12_FEATURE_D3D12_OPTIONS8: D3D12_FEATURE = 36;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS9` (`37`).
pub const D3D12_FEATURE_D3D12_OPTIONS9: D3D12_FEATURE = 37;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS12`.
pub const D3D12_FEATURE_D3D12_OPTIONS12: D3D12_FEATURE = 41;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS13` (`42`).
pub const D3D12_FEATURE_D3D12_OPTIONS13: D3D12_FEATURE = 42;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS16` (`45`).
pub const D3D12_FEATURE_D3D12_OPTIONS16: D3D12_FEATURE = 45;

/// `D3D_FEATURE_LEVEL_11_0`.
pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
/// `D3D_FEATURE_LEVEL_11_1`.
pub const D3D_FEATURE_LEVEL_11_1: u32 = 0xb100;
/// `D3D_FEATURE_LEVEL_12_0`.
pub const D3D_FEATURE_LEVEL_12_0: u32 = 0xc000;
/// `D3D_FEATURE_LEVEL_12_1`.
pub const D3D_FEATURE_LEVEL_12_1: u32 = 0xc100;
/// `D3D_FEATURE_LEVEL_12_2`.
pub const D3D_FEATURE_LEVEL_12_2: u32 = 0xc200;

/// `D3D_SHADER_MODEL_6_0`.
pub const D3D_SHADER_MODEL_6_0: u32 = 0x60;
/// `D3D_SHADER_MODEL_6_6`.
pub const D3D_SHADER_MODEL_6_6: u32 = 0x66;

/// `D3D12_FORMAT_SUPPORT1` bitmask.
pub type D3D12_FORMAT_SUPPORT1 = u32;
/// Format can be used as a buffer.
pub const D3D12_FORMAT_SUPPORT1_BUFFER: D3D12_FORMAT_SUPPORT1 = 0x0000_0001;
/// Format can be used as a vertex buffer.
pub const D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER: D3D12_FORMAT_SUPPORT1 = 0x0000_0002;
/// Format can be used as an index buffer.
pub const D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER: D3D12_FORMAT_SUPPORT1 = 0x0000_0004;
/// Format can be used as a 1D texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURE1D: D3D12_FORMAT_SUPPORT1 = 0x0000_0010;
/// Format can be used as a 2D texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURE2D: D3D12_FORMAT_SUPPORT1 = 0x0000_0020;
/// Format can be used as a 3D texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURE3D: D3D12_FORMAT_SUPPORT1 = 0x0000_0040;
/// Format can be used as a cube texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURECUBE: D3D12_FORMAT_SUPPORT1 = 0x0000_0080;
/// Format supports `Load` in shaders.
pub const D3D12_FORMAT_SUPPORT1_SHADER_LOAD: D3D12_FORMAT_SUPPORT1 = 0x0000_0100;
/// Format supports `Sample` in shaders.
pub const D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE: D3D12_FORMAT_SUPPORT1 = 0x0000_0200;
/// Format supports mipmaps.
pub const D3D12_FORMAT_SUPPORT1_MIP: D3D12_FORMAT_SUPPORT1 = 0x0000_1000;
/// Format can be used as a render target.
pub const D3D12_FORMAT_SUPPORT1_RENDER_TARGET: D3D12_FORMAT_SUPPORT1 = 0x0000_4000;
/// Format supports blendable render target operations.
pub const D3D12_FORMAT_SUPPORT1_BLENDABLE: D3D12_FORMAT_SUPPORT1 = 0x0000_8000;
/// Format can be used as a depth-stencil target.
pub const D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL: D3D12_FORMAT_SUPPORT1 = 0x0001_0000;
/// Format supports multisample resolve.
pub const D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE: D3D12_FORMAT_SUPPORT1 = 0x0004_0000;
/// Format supports display scanout.
pub const D3D12_FORMAT_SUPPORT1_DISPLAY: D3D12_FORMAT_SUPPORT1 = 0x0008_0000;
/// Format can be cast within its bit layout.
pub const D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT: D3D12_FORMAT_SUPPORT1 = 0x0010_0000;
/// Format supports multisample render targets.
pub const D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET: D3D12_FORMAT_SUPPORT1 = 0x0020_0000;
/// Format supports multisample shader load.
pub const D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD: D3D12_FORMAT_SUPPORT1 = 0x0040_0000;
/// Format supports typed UAVs.
pub const D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW: D3D12_FORMAT_SUPPORT1 = 0x0100_0000;

/// `D3D12_FORMAT_SUPPORT2` bitmask.
pub type D3D12_FORMAT_SUPPORT2 = u32;
/// Format supports atomic add on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD: D3D12_FORMAT_SUPPORT2 = 0x0000_0001;
/// Format supports bitwise atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS: D3D12_FORMAT_SUPPORT2 = 0x0000_0002;
/// Format supports compare-exchange atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE:
    D3D12_FORMAT_SUPPORT2 = 0x0000_0004;
/// Format supports atomic exchange on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE: D3D12_FORMAT_SUPPORT2 = 0x0000_0008;
/// Format supports signed min/max atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX: D3D12_FORMAT_SUPPORT2 = 0x0000_0010;
/// Format supports unsigned min/max atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX: D3D12_FORMAT_SUPPORT2 = 0x0000_0020;
/// Format supports typed UAV loads.
pub const D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD: D3D12_FORMAT_SUPPORT2 = 0x0000_0040;
/// Format supports typed UAV stores.
pub const D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE: D3D12_FORMAT_SUPPORT2 = 0x0000_0080;

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS {
    /// Double-precision float shader ops supported.
    pub double_precision_float_shader_ops: i32,
    /// Output-merger logic op supported.
    pub output_merger_logic_op: i32,
    /// Min-precision support flags.
    pub min_precision_support: u32,
    /// Tiled resources tier (`0..=3`).
    pub tiled_resources_tier: u32,
    /// Resource binding tier (`1..=3`).
    pub resource_binding_tier: u32,
    /// PS-specified stencil ref supported.
    pub ps_specified_stencil_ref_supported: i32,
    /// Typed UAV load for additional formats supported.
    pub typed_uav_load_additional_formats: i32,
    /// Rasterizer-ordered views supported.
    pub rovs_supported: i32,
    /// Conservative rasterization tier (`0..=3`).
    pub conservative_rasterization_tier: u32,
    /// Max GPU virtual address bits per resource.
    pub max_gpu_virtual_address_bits_per_resource: u32,
    /// 64KB standard swizzle supported.
    pub standard_swizzle_64kb_supported: i32,
    /// Cross-node sharing tier.
    pub cross_node_sharing_tier: u32,
    /// Cross-adapter row-major texture supported.
    pub cross_adapter_row_major_texture_supported: i32,
    /// VP and RT array index from any shader feeding rasterizer supported.
    pub vp_and_rt_array_index_from_any_shader_feeding_rasterizer_supported_without_gs_emulation:
        i32,
    /// Resource heap tier (`1..=2`).
    pub resource_heap_tier: u32,
}

/// `D3D12_FEATURE_DATA_ARCHITECTURE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_ARCHITECTURE {
    /// Node index (input).
    pub node_index: u32,
    /// Tile-based renderer.
    pub tile_based_renderer: i32,
    /// Unified memory architecture.
    pub uma: i32,
    /// Cache-coherent UMA.
    pub cache_coherent_uma: i32,
}

/// `D3D12_FEATURE_DATA_ARCHITECTURE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_ARCHITECTURE1 {
    /// Node index (input).
    pub node_index: u32,
    /// Tile-based renderer.
    pub tile_based_renderer: i32,
    /// Unified memory architecture.
    pub uma: i32,
    /// Cache-coherent UMA.
    pub cache_coherent_uma: i32,
    /// Isolated MMU.
    pub isolated_mmu: i32,
}

/// `D3D12_FEATURE_DATA_EXISTING_HEAPS`: whether heaps from an existing address are supported.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_EXISTING_HEAPS {
    /// Non-zero (`TRUE`) when `ID3D12Device3::OpenExistingHeapFromAddress` is supported.
    pub supported: i32,
}

/// `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_FEATURE_DATA_FEATURE_LEVELS {
    /// Number of requested feature levels (input).
    pub num_feature_levels: u32,
    /// Pointer to requested feature levels array (input).
    pub p_feature_levels_requested: *const u32,
    /// Highest supported feature level (output).
    pub max_supported_feature_level: u32,
}

/// `D3D12_FEATURE_DATA_FORMAT_SUPPORT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_FORMAT_SUPPORT {
    /// `DXGI_FORMAT` (input).
    pub format: DXGI_FORMAT,
    /// `D3D12_FORMAT_SUPPORT1` flags (output).
    pub support1: D3D12_FORMAT_SUPPORT1,
    /// `D3D12_FORMAT_SUPPORT2` flags (output).
    pub support2: D3D12_FORMAT_SUPPORT2,
}

/// `D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
    /// `DXGI_FORMAT` (input).
    pub format: DXGI_FORMAT,
    /// Sample count (input).
    pub sample_count: u32,
    /// Multisample quality level flags (input).
    pub flags: u32,
    /// Number of quality levels (output).
    pub num_quality_levels: u32,
}

/// `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT {
    /// Max GPU virtual address bits per resource.
    pub max_gpu_virtual_address_bits_per_resource: u32,
    /// Max GPU virtual address bits per process.
    pub max_gpu_virtual_address_bits_per_process: u32,
}

/// `D3D12_FEATURE_DATA_SHADER_MODEL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_SHADER_MODEL {
    /// Highest shader model (input/output).
    pub highest_shader_model: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
    /// Wave/subgroup operations supported.
    pub wave_ops: i32,
    /// Minimum wave lane count.
    pub wave_lane_count_min: u32,
    /// Maximum wave lane count.
    pub wave_lane_count_max: u32,
    /// Total lane count.
    pub total_lane_count: u32,
    /// Expanded compute resource states supported.
    pub expanded_compute_resource_states: i32,
    /// 64-bit integer shader ops supported.
    pub int64_shader_ops: i32,
}

/// `D3D12_FEATURE_DATA_ROOT_SIGNATURE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_ROOT_SIGNATURE {
    /// Highest root signature version (input/output).
    pub highest_version: D3D_ROOT_SIGNATURE_VERSION,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS5`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
    /// SRV-only tiled resource tier 3.
    pub srv_only_tiled_resource_tier3: i32,
    /// Render passes tier.
    pub render_passes_tier: u32,
    /// Raytracing tier.
    pub raytracing_tier: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS7`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS7 {
    /// Mesh shader tier.
    pub mesh_shader_tier: u32,
    /// Sampler feedback tier.
    pub sampler_feedback_tier: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS12`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS12 {
    /// Mesh shader primitives pipeline statistic includes culled primitives.
    pub ms_primitives_pipeline_statistic_includes_culled_primitives: i32,
    /// Enhanced barriers supported.
    pub enhanced_barriers_supported: i32,
    /// Relaxed format casting supported.
    pub relaxed_format_casting_supported: i32,
}

/// `D3D12_SHADER_CACHE_SUPPORT_FLAGS` bitmask.
pub type D3D12_SHADER_CACHE_SUPPORT_FLAGS = u32;
/// No shader caching support.
pub const D3D12_SHADER_CACHE_SUPPORT_NONE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0;
/// CachedPSO pipeline-state member support (`0x1`).
pub const D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x1;
/// Pipeline library support (`0x2`).
pub const D3D12_SHADER_CACHE_SUPPORT_LIBRARY: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x2;
/// Automatic in-process cache (`0x4`).
pub const D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x4;
/// Automatic disk cache (`0x8`).
pub const D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x8;
/// Driver-managed cache (`0x10`).
pub const D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x10;
/// Explicit shader-cache clear control (`0x20`).
pub const D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x20;
/// Shader cache session deletion support (`0x40`).
pub const D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x40;

/// `D3D12_FEATURE_DATA_SHADER_CACHE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_SHADER_CACHE {
    /// Supported shader-caching feature bits.
    pub support_flags: D3D12_SHADER_CACHE_SUPPORT_FLAGS,
}

/// `D3D12_FEATURE_DATA_FORMAT_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_FORMAT_INFO {
    /// `DXGI_FORMAT` (input).
    pub format: DXGI_FORMAT,
    /// Number of planes for `format` (output).
    pub plane_count: u8,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS2`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS2 {
    /// Depth-bounds test supported (`BOOL`).
    pub depth_bounds_test_supported: i32,
    /// Programmable sample positions tier (`0..=2`).
    pub programmable_sample_positions_tier: u32,
}

/// `D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY {
    /// Command list type (input).
    pub command_list_type: u32,
    /// Queue priority level (input).
    pub priority: u32,
    /// Whether `priority` is supported for `command_list_type` (`BOOL`, output).
    pub priority_for_type_is_supported: i32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS3`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS3 {
    /// Timestamp queries supported on copy queues (`BOOL`).
    pub copy_queue_timestamp_queries_supported: i32,
    /// Casting between fully typed formats supported (`BOOL`).
    pub casting_fully_typed_format_supported: i32,
    /// `D3D12_COMMAND_LIST_SUPPORT_FLAGS` for `WriteBufferImmediate`.
    pub write_buffer_immediate_support_flags: u32,
    /// View instancing tier (`0..=3`).
    pub view_instancing_tier: u32,
    /// Pixel shader barycentrics supported (`BOOL`).
    pub barycentrics_supported: i32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS4 {
    /// 64KB-aligned MSAA textures supported (`BOOL`).
    pub msaa_64kb_aligned_texture_supported: i32,
    /// Shared resource compatibility tier (`0..=2`).
    pub shared_resource_compatibility_tier: u32,
    /// Native 16-bit shader ops supported (`BOOL`).
    pub native_16bit_shader_ops_supported: i32,
}

/// `D3D12_FEATURE_DATA_CROSS_NODE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_CROSS_NODE {
    /// Cross-node sharing tier (`0..=3`).
    pub sharing_tier: u32,
    /// Cross-node atomic shader instructions supported (`BOOL`).
    pub atomic_shader_instructions: i32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS6`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS6 {
    /// Additional 2x4, 4x2, and 4x4 shading rates supported (`BOOL`).
    pub additional_shading_rates_supported: i32,
    /// Per-primitive shading rate with viewport indexing supported (`BOOL`).
    pub per_primitive_shading_rate_supported_with_viewport_indexing: i32,
    /// Variable shading rate tier (`0..=2`).
    pub variable_shading_rate_tier: u32,
    /// Shading rate image tile size in pixels.
    pub shading_rate_image_tile_size: u32,
    /// Background processing supported (`BOOL`).
    pub background_processing_supported: i32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS8`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS8 {
    /// Unaligned block-compressed textures supported (`BOOL`).
    pub unaligned_block_textures_supported: i32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS9`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS9 {
    /// Mesh shader pipeline statistics supported (`BOOL`).
    pub mesh_shader_pipeline_stats_supported: i32,
    /// Full-range `SV_RenderTargetArrayIndex` supported in mesh shaders (`BOOL`).
    pub mesh_shader_supports_full_range_render_target_array_index: i32,
    /// 64-bit integer atomics on typed resources supported (`BOOL`).
    pub atomic_int64_on_typed_resource_supported: i32,
    /// 64-bit integer atomics on groupshared memory supported (`BOOL`).
    pub atomic_int64_on_group_shared_supported: i32,
    /// Derivatives in mesh and amplification shaders supported (`BOOL`).
    pub derivatives_in_mesh_and_amplification_shaders_supported: i32,
    /// WaveMMA tier (`0..=1`).
    pub wave_mma_tier: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS13`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS13 {
    /// Unrestricted buffer-texture copy pitch supported (`BOOL`).
    pub unrestricted_buffer_texture_copy_pitch_supported: i32,
    /// Unrestricted vertex element alignment supported (`BOOL`).
    pub unrestricted_vertex_element_alignment_supported: i32,
    /// Inverted viewport height flips Y supported (`BOOL`).
    pub inverted_viewport_height_flips_y_supported: i32,
    /// Inverted viewport depth flips Z supported (`BOOL`).
    pub inverted_viewport_depth_flips_z_supported: i32,
    /// Texture copy between dimensions supported (`BOOL`).
    pub texture_copy_between_dimensions_supported: i32,
    /// Independent alpha blend factor supported (`BOOL`).
    pub alpha_blend_factor_supported: i32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS16`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS16 {
    /// Dynamic depth bias supported (`BOOL`).
    pub dynamic_depth_bias_supported: i32,
    /// GPU upload heap (`D3D12_HEAP_TYPE_GPU_UPLOAD`) supported (`BOOL`).
    pub gpu_upload_heap_supported: i32,
}

const _: () = {
    use std::mem::{align_of, size_of};
    assert!(size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() == 8);
    assert!(align_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() == 4);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>() == 8);
    assert!(size_of::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>() == 12);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() == 20);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>() == 12);
    assert!(size_of::<D3D12_FEATURE_DATA_CROSS_NODE>() == 8);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS6>() == 20);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>() == 4);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>() == 24);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS13>() == 24);
    assert!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() == 8);
};
