use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, Filter, SamplerBorder, SamplerDesc, SamplerDescEx,
    SamplerReduction,
};

/// Convert D3D12 comparison function (`1..=8`) to Gantry [`CompareOp`].
pub const fn d3d12_compare_op(v: u32) -> CompareOp {
    match v {
        1 => CompareOp::Never,
        2 => CompareOp::Less,
        3 => CompareOp::Equal,
        4 => CompareOp::LessEqual,
        5 => CompareOp::Greater,
        6 => CompareOp::NotEqual,
        7 => CompareOp::GreaterEqual,
        _ => CompareOp::Always,
    }
}

/// `D3D12_SAMPLER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3D12_SAMPLER_DESC {
    /// Filter mode (`D3D12_FILTER`).
    pub filter: u32,
    /// Address mode U (`1` = Wrap, `2` = Mirror, `3` = Clamp, `4` = Border, `5` = MirrorOnce).
    pub address_u: u32,
    /// Address mode V.
    pub address_v: u32,
    /// Address mode W.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (`1..=16`).
    pub max_anisotropy: u32,
    /// Comparison function (`1..=8`).
    pub comparison_func: u32,
    /// Border color RGBA.
    pub border_color: [f32; 4],
    /// Minimum LOD.
    pub min_lod: f32,
    /// Maximum LOD.
    pub max_lod: f32,
}

impl Default for D3D12_SAMPLER_DESC {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 8, // ALWAYS
            border_color: [0.0, 0.0, 0.0, 0.0],
            min_lod: 0.0,
            max_lod: f32::MAX,
        }
    }
}

/// Convert D3D12 texture address mode (`1..=5`) to Gantry [`AddressMode`].
pub const fn d3d12_address_mode(v: u32) -> AddressMode {
    match v {
        2 => AddressMode::Mirror,
        3 => AddressMode::Clamp,
        4 => AddressMode::Border,
        5 => AddressMode::MirrorOnce,
        _ => AddressMode::Wrap,
    }
}

/// Convert [`D3D12_SAMPLER_DESC`] to Gantry [`SamplerDesc`].
///
/// Public D3D12 semantics use `MaxAnisotropy` only for anisotropic filters (the `0x40`
/// filter bit, covering anisotropic/comparison-anisotropic/min/max-anisotropic encodings).
/// Non-anisotropic filters normalize to `max_anisotropy = 1` so Gantry/Vulkan does not enable
/// anisotropy the guest did not request; anisotropic filters keep the guest value clamped to
/// at least 1 (existing slot-22 behavior).
pub fn d3d12_sampler_to_gantry(desc: &D3D12_SAMPLER_DESC) -> SamplerDesc {
    // D3D12_FILTER encodes min/mag/mip bits and comparison bit (0x80).
    let is_comparison = (desc.filter & 0x80) != 0;
    let is_aniso = (desc.filter & 0x40) != 0;
    let min_linear = is_aniso || (desc.filter & 0x10) != 0;
    let mag_linear = is_aniso || (desc.filter & 0x04) != 0;
    let mip_linear = is_aniso || (desc.filter & 0x01) != 0;
    let filter = if min_linear || mag_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mip_filter = if mip_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let border_color = if desc.border_color == [1.0, 1.0, 1.0, 1.0] {
        BorderColor::OpaqueWhite
    } else if desc.border_color == [0.0, 0.0, 0.0, 1.0] {
        BorderColor::OpaqueBlack
    } else {
        BorderColor::TransparentBlack
    };
    let max_anisotropy = if is_aniso {
        desc.max_anisotropy.max(1)
    } else {
        1
    };
    SamplerDesc {
        filter,
        mip_filter,
        address_u: d3d12_address_mode(desc.address_u),
        address_v: d3d12_address_mode(desc.address_v),
        address_w: d3d12_address_mode(desc.address_w),
        mip_lod_bias: desc.mip_lod_bias,
        max_anisotropy,
        compare: is_comparison.then(|| d3d12_compare_op(desc.comparison_func)),
        min_lod: desc.min_lod,
        max_lod: desc.max_lod,
        border_color,
    }
}

/// `D3D12_SAMPLER_FLAGS` (`ID3D12Device11::CreateSampler2` / `D3D12_SAMPLER_DESC2`).
pub type D3D12_SAMPLER_FLAGS = u32;
/// No sampler flags.
pub const D3D12_SAMPLER_FLAG_NONE: D3D12_SAMPLER_FLAGS = 0;
/// Interpret the border color union as integer RGBA values.
pub const D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR: D3D12_SAMPLER_FLAGS = 0x1;
/// Sampler coordinates are not normalized.
pub const D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES: D3D12_SAMPLER_FLAGS = 0x2;

/// `D3D12_SAMPLER_DESC2` border-color union (`FloatBorderColor` / `UintBorderColor`).
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_SAMPLER_BORDER_COLOR {
    /// Floating-point RGBA border color.
    pub float_border_color: [f32; 4],
    /// Unsigned integer RGBA border color (same bytes as `float_border_color`).
    pub uint_border_color: [u32; 4],
}

impl D3D12_SAMPLER_BORDER_COLOR {
    /// Construct from floating-point RGBA components.
    pub const fn from_floats(rgba: [f32; 4]) -> Self {
        Self {
            float_border_color: rgba,
        }
    }

    /// Construct from unsigned integer RGBA components.
    pub const fn from_uints(rgba: [u32; 4]) -> Self {
        Self {
            uint_border_color: rgba,
        }
    }

    /// Return the floating-point RGBA components (bit-preserving union read).
    pub const fn floats(&self) -> [f32; 4] {
        // SAFETY: Both union fields are 16-byte arrays occupying the same storage.
        unsafe { self.float_border_color }
    }

    /// Return the unsigned integer RGBA components (bit-preserving union read).
    pub const fn uints(&self) -> [u32; 4] {
        // SAFETY: Both union fields are 16-byte arrays occupying the same storage.
        unsafe { self.uint_border_color }
    }

    /// Return the four RGBA components as raw 32-bit bit patterns.
    pub const fn bit_patterns(&self) -> [u32; 4] {
        let value = self.uints();
        [value[0], value[1], value[2], value[3]]
    }
}

impl Default for D3D12_SAMPLER_BORDER_COLOR {
    fn default() -> Self {
        Self::from_floats([0.0, 0.0, 0.0, 0.0])
    }
}

/// `D3D12_SAMPLER_DESC2` (56 bytes, alignment 4; matches SDK 10.0.26100.0 `um/d3d12.h`).
///
/// This SDK layout has no extra LOD-bias field after `Flags`. Field order:
/// `Filter` (0), `AddressU` (4), `AddressV` (8), `AddressW` (12), `MipLODBias` (16),
/// `MaxAnisotropy` (20), `ComparisonFunc` (24), the anonymous border-color union (28),
/// `MinLOD` (44), `MaxLOD` (48), `Flags` (52).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_SAMPLER_DESC2 {
    /// Filter mode (`D3D12_FILTER`).
    pub filter: u32,
    /// Address mode U (`1` = Wrap, `2` = Mirror, `3` = Clamp, `4` = Border, `5` = MirrorOnce).
    pub address_u: u32,
    /// Address mode V.
    pub address_v: u32,
    /// Address mode W.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (`1..=16`).
    pub max_anisotropy: u32,
    /// Comparison function (`1..=8` for comparison filters).
    pub comparison_func: u32,
    /// Float/uint RGBA border color union.
    pub border_color: D3D12_SAMPLER_BORDER_COLOR,
    /// Minimum LOD.
    pub min_lod: f32,
    /// Maximum LOD.
    pub max_lod: f32,
    /// `D3D12_SAMPLER_FLAGS`.
    pub flags: D3D12_SAMPLER_FLAGS,
}

impl Default for D3D12_SAMPLER_DESC2 {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 8, // ALWAYS
            border_color: D3D12_SAMPLER_BORDER_COLOR::default(),
            min_lod: 0.0,
            max_lod: f32::MAX,
            flags: D3D12_SAMPLER_FLAG_NONE,
        }
    }
}

/// Convert a [`D3D12_SAMPLER_DESC2`] to Gantry [`SamplerDescEx`], or `None` if unrepresentable.
///
/// Rejects non-zero sampler flags (`UINT_BORDER_COLOR`, `NON_NORMALIZED_COORDINATES`, and
/// unknown bits), malformed filter type bits, out-of-range address modes, out-of-range
/// anisotropy for anisotropic filters, out-of-range comparison functions, non-finite floats,
/// inverted LOD ranges, and anisotropic filters whose min/mag/mip type bits are not all
/// linear. Non-anisotropic filters ignore `max_anisotropy` and normalize it to `1`, matching
/// public D3D12 semantics and the legacy slot-22 conversion.
pub fn d3d12_sampler_desc2_to_gantry(desc: &D3D12_SAMPLER_DESC2) -> Option<SamplerDescEx> {
    if desc.flags != D3D12_SAMPLER_FLAG_NONE {
        return None;
    }
    let filter = desc.filter;
    if filter & !0x1FF != 0 {
        return None;
    }
    let reduction_bits = (filter >> 7) & 0x3;
    let min_bits = (filter >> 4) & 0x3;
    let mag_bits = (filter >> 2) & 0x3;
    let mip_bits = filter & 0x3;
    let anisotropic = (filter & 0x40) != 0;
    if anisotropic {
        if min_bits != 1 || mag_bits != 1 || mip_bits != 1 {
            return None;
        }
    } else if min_bits > 1 || mag_bits > 1 || mip_bits > 1 {
        return None;
    }
    let min_filter = if min_bits == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mag_filter = if mag_bits == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mip_filter = if mip_bits == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let reduction = match reduction_bits {
        0 | 1 => SamplerReduction::WeightedAverage,
        2 => SamplerReduction::Min,
        _ => SamplerReduction::Max,
    };
    let compare = if reduction_bits == 1 {
        if !(1..=8).contains(&desc.comparison_func) {
            return None;
        }
        Some(d3d12_compare_op(desc.comparison_func))
    } else {
        None
    };
    let map_address = |mode: u32| -> Option<AddressMode> {
        match mode {
            1 => Some(AddressMode::Wrap),
            2 => Some(AddressMode::Mirror),
            3 => Some(AddressMode::Clamp),
            4 => Some(AddressMode::Border),
            5 => Some(AddressMode::MirrorOnce),
            _ => None,
        }
    };
    let address_u = map_address(desc.address_u)?;
    let address_v = map_address(desc.address_v)?;
    let address_w = map_address(desc.address_w)?;
    let max_anisotropy = if anisotropic {
        if !(1..=16).contains(&desc.max_anisotropy) {
            return None;
        }
        desc.max_anisotropy
    } else {
        1
    };
    if !desc.mip_lod_bias.is_finite()
        || !desc.min_lod.is_finite()
        || !desc.max_lod.is_finite()
        || !(desc.min_lod <= desc.max_lod)
    {
        return None;
    }
    let border_floats = desc.border_color.floats();
    if !border_floats.iter().all(|component| component.is_finite()) {
        return None;
    }
    let border = SamplerBorder::custom_float(border_floats).canonical();
    let legacy = SamplerDesc {
        filter: min_filter,
        mip_filter,
        address_u,
        address_v,
        address_w,
        mip_lod_bias: desc.mip_lod_bias,
        max_anisotropy,
        compare,
        min_lod: desc.min_lod,
        max_lod: desc.max_lod,
        border_color: BorderColor::TransparentBlack,
    };
    let mut ex = SamplerDescEx::from_legacy(&legacy);
    ex.min_filter = min_filter;
    ex.mag_filter = mag_filter;
    ex.mip_filter = mip_filter;
    ex.reduction = reduction;
    ex.address_u = address_u;
    ex.address_v = address_v;
    ex.address_w = address_w;
    ex.mip_lod_bias = desc.mip_lod_bias;
    ex.max_anisotropy = max_anisotropy;
    ex.compare = compare;
    ex.min_lod = desc.min_lod;
    ex.max_lod = desc.max_lod;
    ex.border = border;
    Some(ex)
}

/// Xbox-origin extended sampler descriptor (`ID3D12Device` slot 61).
///
/// Covers offsets `0x00..0x54` (84 bytes, `#[repr(C)]`, alignment 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3D12_SAMPLER_DESC_X {
    /// Reserved / flags (`+0x00`).
    pub flags: u32,
    /// Minification filter (`+0x04`: `0` = point, `1` = linear, `2`/`3` = aniso/other).
    pub min_filter: u32,
    /// Magnification filter (`+0x08`: `0` = point, `1` = linear, `2`/`3` = aniso/other).
    pub mag_filter: u32,
    /// Mip filter (`+0x0C`: `0` = point, `1` = linear, `2`/`3` = aniso/other).
    pub mip_filter: u32,
    /// Reduction mode (`+0x10`: `0` = standard, `1` = comparison, others sanitized).
    pub reduction: u32,
    /// Filter mode flags (`+0x14`).
    pub filter_mode_flags: u32,
    /// Texture address mode U (`+0x18`: `1` = Wrap, `2` = Mirror, `3` = Clamp, `4` = Border, `5` = MirrorOnce).
    pub address_u: u32,
    /// Texture address mode V (`+0x1C`).
    pub address_v: u32,
    /// Texture address mode W (`+0x20`).
    pub address_w: u32,
    /// Minimum LOD (`+0x24`).
    pub min_lod: f32,
    /// Maximum LOD (`+0x28`).
    pub max_lod: f32,
    /// Reserved / padding (`+0x2C`).
    pub reserved0: u32,
    /// Mip LOD bias (`+0x30`).
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (`+0x34`, clamped to `1..=16` when anisotropic).
    pub max_anisotropy: u32,
    /// Reserved / padding (`+0x38..+0x40`).
    pub reserved1: [u32; 2],
    /// Comparison function (`+0x40`: `1..=8`).
    pub comparison_func: u32,
    /// Border color RGBA (`+0x44`).
    pub border_color: [f32; 4],
}

impl Default for D3D12_SAMPLER_DESC_X {
    fn default() -> Self {
        Self {
            flags: 0,
            min_filter: 1,
            mag_filter: 1,
            mip_filter: 1,
            reduction: 0,
            filter_mode_flags: 0,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            min_lod: 0.0,
            max_lod: f32::MAX,
            reserved0: 0,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            reserved1: [0, 0],
            comparison_func: 8,
            border_color: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Convert an Xbox-origin [`D3D12_SAMPLER_DESC_X`] into a Gantry [`SamplerDesc`].
///
/// Unknown enum values are sanitized to safe defaults (`Filter::Linear`, `AddressMode::Clamp`,
/// `CompareOp::Never`). Anisotropy is enabled when any filter stage encodes `2` or `3` and is
/// clamped to `1..=16`; non-anisotropic filters normalize `max_anisotropy` to `1`. Non-finite
/// LOD bias/bounds and inverted or negative LOD ranges are sanitized to finite ordered values.
#[must_use]
pub fn d3d12_sampler_x_to_gantry(desc: &D3D12_SAMPLER_DESC_X) -> SamplerDesc {
    let min_linear = desc.min_filter != 0;
    let mag_linear = desc.mag_filter != 0;
    let mip_linear = desc.mip_filter != 0;
    let filter = if min_linear || mag_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mip_filter = if mip_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let is_aniso = matches!(desc.min_filter, 2 | 3)
        || matches!(desc.mag_filter, 2 | 3)
        || matches!(desc.mip_filter, 2 | 3);
    let max_anisotropy = if is_aniso {
        desc.max_anisotropy.clamp(1, 16)
    } else {
        1
    };
    let map_address = |v: u32| -> AddressMode {
        match v {
            1 => AddressMode::Wrap,
            2 => AddressMode::Mirror,
            3 => AddressMode::Clamp,
            4 => AddressMode::Border,
            5 => AddressMode::MirrorOnce,
            _ => AddressMode::Clamp,
        }
    };
    let compare = if desc.reduction == 1 {
        Some(match desc.comparison_func {
            1..=8 => d3d12_compare_op(desc.comparison_func),
            _ => CompareOp::Never,
        })
    } else {
        None
    };
    let border_color = if desc.border_color == [1.0, 1.0, 1.0, 1.0] {
        BorderColor::OpaqueWhite
    } else if desc.border_color == [0.0, 0.0, 0.0, 1.0] {
        BorderColor::OpaqueBlack
    } else {
        BorderColor::TransparentBlack
    };
    let mip_lod_bias = if desc.mip_lod_bias.is_finite() {
        desc.mip_lod_bias
    } else {
        0.0
    };
    let min_lod = if desc.min_lod.is_finite() && desc.min_lod >= 0.0 {
        desc.min_lod
    } else {
        0.0
    };
    let max_lod = if desc.max_lod.is_finite() {
        desc.max_lod.max(min_lod)
    } else {
        f32::MAX
    };
    SamplerDesc {
        filter,
        mip_filter,
        address_u: map_address(desc.address_u),
        address_v: map_address(desc.address_v),
        address_w: map_address(desc.address_w),
        mip_lod_bias,
        max_anisotropy,
        compare,
        min_lod,
        max_lod,
        border_color,
    }
}

/// Convert D3D12 sampler filter / address mode defaults into Gantry [`SamplerDesc`].
pub const fn default_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        filter: Filter::Linear,
        mip_filter: Filter::Linear,
        address_u: AddressMode::Wrap,
        address_v: AddressMode::Wrap,
        address_w: AddressMode::Wrap,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        compare: None,
        min_lod: 0.0,
        max_lod: f32::MAX,
        border_color: BorderColor::TransparentBlack,
    }
}
