use std::ffi::c_void;

use crate::com::HRESULT;
use crate::types::{DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

/// `DXGI_ERROR_NOT_FOUND` (`0x887A0002`).
pub const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;

/// `DXGI_USAGE_RENDER_TARGET_OUTPUT`.
pub const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 1 << 5;

/// `DXGI_SWAP_EFFECT_FLIP_DISCARD`.
pub const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;

/// `DXGI_SCALING_STRETCH`.
pub const DXGI_SCALING_STRETCH: u32 = 0;

/// `DXGI_ALPHA_MODE_UNSPECIFIED`.
pub const DXGI_ALPHA_MODE_UNSPECIFIED: u32 = 0;

/// Win32 `LUID` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LUID {
    /// Low 32 bits.
    pub low_part: u32,
    /// High 32 bits.
    pub high_part: i32,
}

/// `DXGI_RATIONAL` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DXGI_RATIONAL {
    /// Numerator.
    pub numerator: u32,
    /// Denominator.
    pub denominator: u32,
}

/// `DXGI_MODE_DESC` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DXGI_MODE_DESC {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Refresh rate.
    pub refresh_rate: DXGI_RATIONAL,
    /// Pixel format.
    pub format: DXGI_FORMAT,
    /// Scanline ordering.
    pub scanline_ordering: u32,
    /// Scaling mode.
    pub scaling: u32,
}

/// `DXGI_SWAP_CHAIN_DESC` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DXGI_SWAP_CHAIN_DESC {
    /// Buffer display mode.
    pub buffer_desc: DXGI_MODE_DESC,
    /// Multisample parameters.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Buffer usage flags.
    pub buffer_usage: u32,
    /// Number of back buffers.
    pub buffer_count: u32,
    /// Output window handle (ignored in headless/cross-platform sink).
    pub output_window: *mut c_void,
    /// Windowed flag (`1` for windowed).
    pub windowed: i32,
    /// Swap effect.
    pub swap_effect: u32,
    /// Swapchain flags.
    pub flags: u32,
}

/// `DXGI_SWAP_CHAIN_DESC1` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DXGI_SWAP_CHAIN_DESC1 {
    /// Back buffer width in pixels.
    pub width: u32,
    /// Back buffer height in pixels.
    pub height: u32,
    /// Back buffer DXGI format.
    pub format: DXGI_FORMAT,
    /// Stereo flag (`0` for mono).
    pub stereo: i32,
    /// Multisample parameters.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Buffer usage flags.
    pub buffer_usage: u32,
    /// Number of back buffers.
    pub buffer_count: u32,
    /// Scaling mode.
    pub scaling: u32,
    /// Swap effect.
    pub swap_effect: u32,
    /// Alpha mode.
    pub alpha_mode: u32,
    /// Swapchain flags.
    pub flags: u32,
}

impl Default for DXGI_SWAP_CHAIN_DESC1 {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC::default(),
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        }
    }
}

/// `DXGI_ADAPTER_DESC1` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DXGI_ADAPTER_DESC1 {
    /// UTF-16 adapter description string.
    pub description: [u16; 128],
    /// PCI vendor ID.
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Subsystem ID.
    pub sub_sys_id: u32,
    /// Revision.
    pub revision: u32,
    /// Dedicated video memory in bytes.
    pub dedicated_video_memory: usize,
    /// Dedicated system memory in bytes.
    pub dedicated_system_memory: usize,
    /// Shared system memory in bytes.
    pub shared_system_memory: usize,
    /// Locally unique identifier.
    pub adapter_luid: LUID,
    /// Adapter flags.
    pub flags: u32,
}
