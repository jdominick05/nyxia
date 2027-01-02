//! Clean-room Xbox GDK / GameCore HLE (`xcrdapi`, `gameinput`, `xmem`, `d3d12_xs`, `xg_xs`).
//!
//! Implemented strictly from public Microsoft GDK / Direct3D12 / GameInput documentation.

mod d3d12_xs;
mod gameinput;
mod xg_types;
mod xg_xs;
mod xmem;

pub use self::gameinput::{
    GAMEINPUT_ASYNC_ENUMERATION, GAMEINPUT_BATTERY_NOT_PRESENT, GAMEINPUT_BLOCKING_ENUMERATION,
    GAMEINPUT_DEVICE_CONNECTED, GAMEINPUT_DEVICE_INPUT_ENABLED, GAMEINPUT_E_DEVICE_DISCONNECTED,
    GAMEINPUT_E_DEVICE_NOT_FOUND, GAMEINPUT_E_READING_NOT_FOUND, GAMEINPUT_E_REFERENCE_TOO_OLD,
    GAMEINPUT_FAMILY_VIRTUAL, GAMEINPUT_KIND_GAMEPAD, GAMEINPUT_KIND_KEYBOARD,
    GAMEINPUT_KIND_MOUSE, GAMEINPUT_KIND_RACING_WHEEL, GAMEINPUT_NO_ENUMERATION,
    GameInputBatteryState, GameInputDeviceInfo, GameInputGamepadState, GameInputUsage,
    GameInputVersion, win64_game_input_create,
};
pub use self::xg_types::{
    XGMipLevelLayout, XGPackedMipInfo, XGPlaneLayout, XGResourceDesc, XGResourceLayout,
    XGSubresourceTiling, XGTileShape,
};
pub use self::xmem::{
    GuestLogicalExtent, GuestLogicalExtentSource, XMemTitleHookAllocOutcome,
    XMemVirtualAllocStatsSnapshot, XMemWorkingSetStatistics, query_xmem_logical_extent,
    xmem_alloc_guest, xmem_alloc_through_title_hooks, xmem_free_guest, xmem_virtual_alloc_stats,
};
pub(crate) use self::xmem::{
    PhysicalPageIoError, XMEM_PAGE_SIZE_DEFAULT, mapped_ranges_for_physical_write,
    read_physical_pages, validate_physical_pages, win64_xmem_allocate_physical_pages,
    win64_xmem_free_physical_pages, win64_xmem_map_physical_pages, write_physical_pages,
    xmem_prune_va_pfn_range,
};
#[cfg(test)]
pub(crate) use self::xmem::{
    XMemMappingOp, xmem_apply_mapping_ops, xmem_apply_mapping_ops_with_pfns,
};

use self::d3d12_xs::{
    win64_d3d12_configure_virtual_memory_x, win64_d3d12_serialize_versioned_root_signature,
    win64_d3d12_xbox_create_device,
};
use self::xg_xs::{win64_xg_create_texture_computer, win64_xg_suggest_swizzle_mode};
use self::xmem::{
    win64_xmem_alloc, win64_xmem_alloc_default, win64_xmem_free, win64_xmem_free_default,
    win64_xmem_get_working_set_statistics, win64_xmem_is_tools_mem_available,
    win64_xmem_map_physical_pages_scatter, win64_xmem_transfer_memory, win64_xmem_virtual_alloc,
    win64_xmem_virtual_query,
};

use crate::exports::ExportRegistry;

/// Register all Xbox GameCore HLE exports (`xcrdapi`, `gameinput`, `xmem`, `d3d12_xs`, `xg_xs`).
pub fn register_gamecore_exports(registry: &mut ExportRegistry) {
    // xcrdapi.dll -> DirectStorage HLE (Xbox IDStorageFactoryX* default)
    registry.register_fn(
        "xcrdapi",
        "DStorageGetFactory",
        crate::dstorage::win64_xcrdapi_dstorage_get_factory as *const () as usize,
    );

    // gameinput.dll -> named + Ordinal(#1)
    let gi_addr = win64_game_input_create as *const () as usize;
    registry.register_fn("gameinput", "GameInputCreate", gi_addr);
    registry.register_ordinal("gameinput", 1, gi_addr);

    // xmem.dll
    let xmem_fns: [(&str, usize); 13] = [
        ("XMemAlloc", win64_xmem_alloc as *const () as usize),
        (
            "XMemAllocDefault",
            win64_xmem_alloc_default as *const () as usize,
        ),
        ("XMemFree", win64_xmem_free as *const () as usize),
        (
            "XMemFreeDefault",
            win64_xmem_free_default as *const () as usize,
        ),
        (
            "XMemAllocatePhysicalPages",
            win64_xmem_allocate_physical_pages as *const () as usize,
        ),
        (
            "XMemFreePhysicalPages",
            win64_xmem_free_physical_pages as *const () as usize,
        ),
        (
            "XMemMapPhysicalPages",
            win64_xmem_map_physical_pages as *const () as usize,
        ),
        (
            "XMemMapPhysicalPagesScatter",
            win64_xmem_map_physical_pages_scatter as *const () as usize,
        ),
        (
            "XMemVirtualAlloc",
            win64_xmem_virtual_alloc as *const () as usize,
        ),
        (
            "XMemVirtualQuery",
            win64_xmem_virtual_query as *const () as usize,
        ),
        (
            "XMemTransferMemory",
            win64_xmem_transfer_memory as *const () as usize,
        ),
        (
            "XMemGetWorkingSetStatistics",
            win64_xmem_get_working_set_statistics as *const () as usize,
        ),
        (
            "XMemIsToolsMemAvailable",
            win64_xmem_is_tools_mem_available as *const () as usize,
        ),
    ];
    for (name, addr) in xmem_fns {
        registry.register_fn("xmem", name, addr);
    }

    // d3d12_xs.dll
    registry.register_fn(
        "d3d12_xs",
        "D3D12XboxCreateDevice",
        win64_d3d12_xbox_create_device as *const () as usize,
    );
    registry.register_fn(
        "d3d12_xs",
        "D3D12ConfigureVirtualMemoryX",
        win64_d3d12_configure_virtual_memory_x as *const () as usize,
    );
    registry.register_fn(
        "d3d12_xs",
        "D3D12SerializeVersionedRootSignature",
        win64_d3d12_serialize_versioned_root_signature as *const () as usize,
    );

    // xg_xs.dll
    registry.register_fn(
        "xg_xs",
        "XGCreateTextureComputer",
        win64_xg_create_texture_computer as *const () as usize,
    );
    registry.register_fn(
        "xg_xs",
        "XGSuggestSwizzleMode",
        win64_xg_suggest_swizzle_mode as *const () as usize,
    );
}

#[cfg(test)]
#[path = "tests/mod.rs"]
mod tests;
