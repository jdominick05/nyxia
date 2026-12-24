//! Shared stable names for Gantry [`Format`] values.

use gantry_host_api::resource::Format;

/// Return a static privacy-safe name for a Gantry [`Format`].
///
/// Single shared source for descriptor traces, the frame inspector JSON tokens and PNG file names.
/// `Format` is `#[non_exhaustive]` in the external Gantry crate, so the compiler requires a
/// wildcard arm; every variant known at the pinned revision is listed explicitly above it and the
/// `every_known_format_has_a_name` test fails if one is missing from this table. A Gantry pin bump
/// that adds variants must extend both this match and that test list.
#[must_use]
pub(crate) const fn format_name(fmt: Format) -> &'static str {
    match fmt {
        Format::R32G32B32A32Float => "R32G32B32A32Float",
        Format::R32G32B32A32Uint => "R32G32B32A32Uint",
        Format::R32G32B32A32Sint => "R32G32B32A32Sint",
        Format::R32G32B32Float => "R32G32B32Float",
        Format::R16G16B16A16Float => "R16G16B16A16Float",
        Format::R16G16B16A16Unorm => "R16G16B16A16Unorm",
        Format::R16G16B16A16Uint => "R16G16B16A16Uint",
        Format::R16G16B16A16Snorm => "R16G16B16A16Snorm",
        Format::R16G16B16A16Sint => "R16G16B16A16Sint",
        Format::R32G32Float => "R32G32Float",
        Format::R32G32Uint => "R32G32Uint",
        Format::R32G32Sint => "R32G32Sint",
        Format::D32FloatS8Uint => "D32FloatS8Uint",
        Format::R10G10B10A2Unorm => "R10G10B10A2Unorm",
        Format::R10G10B10A2Uint => "R10G10B10A2Uint",
        Format::R11G11B10Float => "R11G11B10Float",
        Format::R8G8B8A8Unorm => "R8G8B8A8Unorm",
        Format::R8G8B8A8UnormSrgb => "R8G8B8A8UnormSrgb",
        Format::R8G8B8A8Uint => "R8G8B8A8Uint",
        Format::R8G8B8A8Snorm => "R8G8B8A8Snorm",
        Format::R8G8B8A8Sint => "R8G8B8A8Sint",
        Format::R16G16Float => "R16G16Float",
        Format::R16G16Unorm => "R16G16Unorm",
        Format::R16G16Uint => "R16G16Uint",
        Format::R16G16Snorm => "R16G16Snorm",
        Format::R16G16Sint => "R16G16Sint",
        Format::D32Float => "D32Float",
        Format::R32Float => "R32Float",
        Format::R32Uint => "R32Uint",
        Format::R32Sint => "R32Sint",
        Format::D24UnormS8Uint => "D24UnormS8Uint",
        Format::R8G8Unorm => "R8G8Unorm",
        Format::R8G8Uint => "R8G8Uint",
        Format::R8G8Snorm => "R8G8Snorm",
        Format::R8G8Sint => "R8G8Sint",
        Format::R16Float => "R16Float",
        Format::D16Unorm => "D16Unorm",
        Format::R16Unorm => "R16Unorm",
        Format::R16Uint => "R16Uint",
        Format::R16Snorm => "R16Snorm",
        Format::R16Sint => "R16Sint",
        Format::R8Unorm => "R8Unorm",
        Format::R8Uint => "R8Uint",
        Format::R8Snorm => "R8Snorm",
        Format::R8Sint => "R8Sint",
        Format::A8Unorm => "A8Unorm",
        Format::R9G9B9E5Ufloat => "R9G9B9E5Ufloat",
        Format::Bc1Unorm => "Bc1Unorm",
        Format::Bc1UnormSrgb => "Bc1UnormSrgb",
        Format::Bc2Unorm => "Bc2Unorm",
        Format::Bc2UnormSrgb => "Bc2UnormSrgb",
        Format::Bc3Unorm => "Bc3Unorm",
        Format::Bc3UnormSrgb => "Bc3UnormSrgb",
        Format::Bc4Unorm => "Bc4Unorm",
        Format::Bc4Snorm => "Bc4Snorm",
        Format::Bc5Unorm => "Bc5Unorm",
        Format::Bc5Snorm => "Bc5Snorm",
        Format::B5G6R5Unorm => "B5G6R5Unorm",
        Format::B5G5R5A1Unorm => "B5G5R5A1Unorm",
        Format::B8G8R8A8Unorm => "B8G8R8A8Unorm",
        Format::B8G8R8A8UnormSrgb => "B8G8R8A8UnormSrgb",
        Format::Bc6hUfloat => "Bc6hUfloat",
        Format::Bc6hSfloat => "Bc6hSfloat",
        Format::Bc7Unorm => "Bc7Unorm",
        Format::Bc7UnormSrgb => "Bc7UnormSrgb",
        _ => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::format_name;
    use gantry_host_api::resource::Format;

    /// Every Format variant known at the pinned Gantry revision.
    const KNOWN_FORMATS: &[Format] = &[
        Format::A8Unorm,
        Format::B5G5R5A1Unorm,
        Format::B5G6R5Unorm,
        Format::B8G8R8A8Unorm,
        Format::B8G8R8A8UnormSrgb,
        Format::Bc1Unorm,
        Format::Bc1UnormSrgb,
        Format::Bc2Unorm,
        Format::Bc2UnormSrgb,
        Format::Bc3Unorm,
        Format::Bc3UnormSrgb,
        Format::Bc4Snorm,
        Format::Bc4Unorm,
        Format::Bc5Snorm,
        Format::Bc5Unorm,
        Format::Bc6hSfloat,
        Format::Bc6hUfloat,
        Format::Bc7Unorm,
        Format::Bc7UnormSrgb,
        Format::D16Unorm,
        Format::D24UnormS8Uint,
        Format::D32Float,
        Format::D32FloatS8Uint,
        Format::R10G10B10A2Uint,
        Format::R10G10B10A2Unorm,
        Format::R11G11B10Float,
        Format::R16Float,
        Format::R16G16B16A16Float,
        Format::R16G16B16A16Sint,
        Format::R16G16B16A16Snorm,
        Format::R16G16B16A16Uint,
        Format::R16G16B16A16Unorm,
        Format::R16G16Float,
        Format::R16G16Sint,
        Format::R16G16Snorm,
        Format::R16G16Uint,
        Format::R16G16Unorm,
        Format::R16Sint,
        Format::R16Snorm,
        Format::R16Uint,
        Format::R16Unorm,
        Format::R32Float,
        Format::R32G32B32A32Float,
        Format::R32G32B32A32Sint,
        Format::R32G32B32A32Uint,
        Format::R32G32B32Float,
        Format::R32G32Float,
        Format::R32G32Sint,
        Format::R32G32Uint,
        Format::R32Sint,
        Format::R32Uint,
        Format::R8G8B8A8Sint,
        Format::R8G8B8A8Snorm,
        Format::R8G8B8A8Uint,
        Format::R8G8B8A8Unorm,
        Format::R8G8B8A8UnormSrgb,
        Format::R8G8Sint,
        Format::R8G8Snorm,
        Format::R8G8Uint,
        Format::R8G8Unorm,
        Format::R8Sint,
        Format::R8Snorm,
        Format::R8Uint,
        Format::R8Unorm,
        Format::R9G9B9E5Ufloat,
    ];

    #[test]
    fn every_known_format_has_a_name() {
        for &f in KNOWN_FORMATS {
            let name = format_name(f);
            assert_ne!(name, "Unknown", "{f:?} is missing from format_name");
            assert_eq!(name, format!("{f:?}"), "token must equal the variant name");
        }
    }
}
