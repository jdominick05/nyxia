//! Xbox-origin extended command-list discovery slots and tracing helpers.

mod arg_probe;
mod discovery;
mod draw_dispatch;
mod draw_mesh;
mod memory_sync;
mod state;

#[cfg(test)]
mod tests;

use super::barriers::{
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73,
    xbox_cmdlist_ext_slot_74, xbox_cmdlist_ext_slot_146,
};
use super::vtable::{
    XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT, XboxCmdlistTailVtbl,
    XboxGraphicsCommandListExtensionFn,
};

#[cfg(test)]
pub(super) use arg_probe::argument_shape;
pub(super) use arg_probe::on_close as probe_slot_args_on_close;
pub use draw_mesh::{DirectMeshDrawStats, snapshot_direct_mesh_draw_stats};

pub use discovery::{
    XboxExtSlotStat, format_xbox_cmdlist_ext_slot_summary, format_xbox_cmdlist_ext_slot_trace,
    format_xbox_cmdlist_pre_heaps_slot_trace, snapshot_xbox_cmdlist_ext_slot_stats,
};

pub(crate) use discovery::capture_caller_address;
#[cfg_attr(not(test), allow(unused_imports))]
pub(super) use discovery::{
    XboxCmdlistExtThisClass, XboxCmdlistExtTraceArgs, claim_xbox_cmdlist_ext_slot_once,
    format_xbox_cmdlist_ext_handler_trace, trace_xbox_cmdlist_ext_handler_with,
};
#[allow(unused_imports)]
pub(super) use discovery::{
    XboxExtSlotTable, XboxExtSlotTraceKind, XboxExtSlotTraceOutput,
    format_xbox_cmdlist_ext_slot_trace_with_kind, select_external_caller_frame,
    should_emit_periodic_summary, snapshot_xbox_cmdlist_ext_slot_stats_from,
};
#[cfg(test)]
pub(super) use discovery::{
    record_xbox_cmdlist_ext_slot_kind_with, record_xbox_cmdlist_ext_slot_with,
    trace_xbox_cmdlist_ext_slot_with,
};
pub(super) use discovery::{
    xbox_ext_slot_00, xbox_pre_heaps_slot_27, xbox_pre_heaps_slot_28, xbox_pre_heaps_slot_29,
    xbox_pre_heaps_slot_30, xbox_pre_heaps_slot_31,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub(super) use draw_dispatch::{
    DEFAULT_INLINE_UPLOAD_CHUNK_BYTES, MAX_INLINE_UPLOAD_ALIGNMENT, MAX_INLINE_UPLOAD_ALLOC_BYTES,
};
pub(super) use draw_dispatch::{xbox_cmdlist_ext_slot_80, xbox_cmdlist_ext_slot_148};
pub(super) use memory_sync::{
    xbox_cmdlist_ext_slot_62, xbox_cmdlist_ext_slot_85, xbox_cmdlist_ext_slot_86,
};
pub(super) use state::{
    xbox_cmdlist_ext_slot_70, xbox_cmdlist_ext_slot_75, xbox_cmdlist_ext_slot_101,
    xbox_cmdlist_ext_slot_126, xbox_cmdlist_ext_slot_142,
};

use discovery::{
    xbox_ext_slot_01, xbox_ext_slot_02, xbox_ext_slot_03, xbox_ext_slot_04, xbox_ext_slot_05,
    xbox_ext_slot_06, xbox_ext_slot_07, xbox_ext_slot_08, xbox_ext_slot_09, xbox_ext_slot_10,
    xbox_ext_slot_11, xbox_ext_slot_12, xbox_ext_slot_13, xbox_ext_slot_14, xbox_ext_slot_15,
    xbox_ext_slot_16, xbox_ext_slot_17, xbox_ext_slot_18, xbox_ext_slot_19, xbox_ext_slot_20,
    xbox_ext_slot_21, xbox_ext_slot_22, xbox_ext_slot_23, xbox_ext_slot_24, xbox_ext_slot_25,
    xbox_ext_slot_26, xbox_ext_slot_27, xbox_ext_slot_28, xbox_ext_slot_29, xbox_ext_slot_30,
    xbox_ext_slot_31, xbox_ext_slot_32, xbox_ext_slot_33, xbox_ext_slot_34, xbox_ext_slot_35,
    xbox_ext_slot_36, xbox_ext_slot_37, xbox_ext_slot_38, xbox_ext_slot_39, xbox_ext_slot_40,
    xbox_ext_slot_41, xbox_ext_slot_42, xbox_ext_slot_43, xbox_ext_slot_44, xbox_ext_slot_45,
    xbox_ext_slot_46, xbox_ext_slot_47, xbox_ext_slot_48, xbox_ext_slot_49, xbox_ext_slot_50,
    xbox_ext_slot_51, xbox_ext_slot_52, xbox_ext_slot_53, xbox_ext_slot_54, xbox_ext_slot_55,
    xbox_ext_slot_56, xbox_ext_slot_57, xbox_ext_slot_58, xbox_ext_slot_59, xbox_ext_slot_60,
    xbox_ext_slot_61, xbox_ext_slot_62, xbox_ext_slot_63, xbox_ext_slot_64, xbox_ext_slot_65,
    xbox_ext_slot_66, xbox_ext_slot_67, xbox_ext_slot_68, xbox_ext_slot_69, xbox_ext_slot_70,
    xbox_ext_slot_73, xbox_ext_slot_74, xbox_ext_slot_75, xbox_ext_slot_76, xbox_ext_slot_77,
    xbox_ext_slot_78, xbox_ext_slot_80, xbox_ext_slot_81, xbox_ext_slot_82, xbox_ext_slot_83,
    xbox_ext_slot_84, xbox_ext_slot_85, xbox_ext_slot_86, xbox_ext_slot_87, xbox_ext_slot_88,
    xbox_ext_slot_89, xbox_ext_slot_90, xbox_ext_slot_91, xbox_ext_slot_92, xbox_ext_slot_93,
    xbox_ext_slot_94, xbox_ext_slot_95, xbox_ext_slot_96, xbox_ext_slot_97, xbox_ext_slot_98,
    xbox_ext_slot_99, xbox_ext_slot_100, xbox_ext_slot_101, xbox_ext_slot_102, xbox_ext_slot_103,
    xbox_ext_slot_104, xbox_ext_slot_105, xbox_ext_slot_106, xbox_ext_slot_107, xbox_ext_slot_108,
    xbox_ext_slot_109, xbox_ext_slot_110, xbox_ext_slot_111, xbox_ext_slot_112, xbox_ext_slot_113,
    xbox_ext_slot_114, xbox_ext_slot_115, xbox_ext_slot_116, xbox_ext_slot_117, xbox_ext_slot_118,
    xbox_ext_slot_119, xbox_ext_slot_120, xbox_ext_slot_121, xbox_ext_slot_122, xbox_ext_slot_123,
    xbox_ext_slot_124, xbox_ext_slot_125, xbox_ext_slot_126, xbox_ext_slot_127, xbox_ext_slot_128,
    xbox_ext_slot_129, xbox_ext_slot_130, xbox_ext_slot_131, xbox_ext_slot_132, xbox_ext_slot_133,
    xbox_ext_slot_134, xbox_ext_slot_135, xbox_ext_slot_136, xbox_ext_slot_137, xbox_ext_slot_138,
    xbox_ext_slot_139, xbox_ext_slot_140, xbox_ext_slot_141, xbox_ext_slot_142, xbox_ext_slot_143,
    xbox_ext_slot_144, xbox_ext_slot_145, xbox_ext_slot_146, xbox_ext_slot_147, xbox_ext_slot_148,
    xbox_ext_slot_149, xbox_ext_slot_150, xbox_ext_slot_151, xbox_ext_slot_152, xbox_ext_slot_153,
    xbox_ext_slot_154, xbox_ext_slot_155, xbox_ext_slot_156, xbox_ext_slot_157, xbox_ext_slot_158,
    xbox_ext_slot_159, xbox_ext_slot_160, xbox_ext_slot_161, xbox_ext_slot_162, xbox_ext_slot_163,
    xbox_ext_slot_164, xbox_ext_slot_165, xbox_ext_slot_166, xbox_ext_slot_167, xbox_ext_slot_168,
    xbox_ext_slot_169, xbox_ext_slot_170, xbox_ext_slot_171, xbox_ext_slot_172, xbox_ext_slot_173,
    xbox_ext_slot_174, xbox_ext_slot_175, xbox_ext_slot_176, xbox_ext_slot_177, xbox_ext_slot_178,
    xbox_ext_slot_179, xbox_ext_slot_180, xbox_ext_slot_181, xbox_ext_slot_182, xbox_ext_slot_183,
    xbox_ext_slot_184, xbox_ext_slot_185, xbox_ext_slot_186, xbox_ext_slot_187, xbox_ext_slot_188,
    xbox_ext_slot_189, xbox_ext_slot_190, xbox_ext_slot_191, xbox_ext_slot_192, xbox_ext_slot_193,
    xbox_ext_slot_194, xbox_ext_slot_195,
};
use state::{xbox_cmdlist_ext_slot_131, xbox_cmdlist_ext_slot_132, xbox_cmdlist_ext_slot_139};

/// Build the nyxia-owned tail for slots `60..=255`.
///
/// Discovery indices `0..=70`, `73..=78`, and `80..=195` point at distinct traced `E_NOTIMPL`
/// stubs; indices `71`, `72`, and `79` (slots `131`, `132`, and `139`) point at the observed
/// console-origin handlers. The value initializes the trailing `xbox_discovery` field of the static
/// `CMDLIST_VTBL`.
pub(super) const fn xbox_discovery_slots()
-> [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT] {
    [
        xbox_ext_slot_00,
        xbox_ext_slot_01,
        xbox_ext_slot_02,
        xbox_ext_slot_03,
        xbox_ext_slot_04,
        xbox_ext_slot_05,
        xbox_ext_slot_06,
        xbox_ext_slot_07,
        xbox_ext_slot_08,
        xbox_ext_slot_09,
        xbox_ext_slot_10,
        xbox_ext_slot_11,
        xbox_ext_slot_12,
        xbox_ext_slot_13,
        xbox_ext_slot_14,
        xbox_ext_slot_15,
        xbox_ext_slot_16,
        xbox_ext_slot_17,
        xbox_ext_slot_18,
        xbox_ext_slot_19,
        xbox_ext_slot_20,
        xbox_ext_slot_21,
        xbox_ext_slot_22,
        xbox_ext_slot_23,
        xbox_ext_slot_24,
        xbox_ext_slot_25,
        xbox_ext_slot_26,
        xbox_ext_slot_27,
        xbox_ext_slot_28,
        xbox_ext_slot_29,
        xbox_ext_slot_30,
        xbox_ext_slot_31,
        xbox_ext_slot_32,
        xbox_ext_slot_33,
        xbox_ext_slot_34,
        xbox_ext_slot_35,
        xbox_ext_slot_36,
        xbox_ext_slot_37,
        xbox_ext_slot_38,
        xbox_ext_slot_39,
        xbox_ext_slot_40,
        xbox_ext_slot_41,
        xbox_ext_slot_42,
        xbox_ext_slot_43,
        xbox_ext_slot_44,
        xbox_ext_slot_45,
        xbox_ext_slot_46,
        xbox_ext_slot_47,
        xbox_ext_slot_48,
        xbox_ext_slot_49,
        xbox_ext_slot_50,
        xbox_ext_slot_51,
        xbox_ext_slot_52,
        xbox_ext_slot_53,
        xbox_ext_slot_54,
        xbox_ext_slot_55,
        xbox_ext_slot_56,
        xbox_ext_slot_57,
        xbox_ext_slot_58,
        xbox_ext_slot_59,
        xbox_ext_slot_60,
        xbox_ext_slot_61,
        xbox_ext_slot_62,
        xbox_ext_slot_63,
        xbox_ext_slot_64,
        xbox_ext_slot_65,
        xbox_ext_slot_66,
        xbox_ext_slot_67,
        xbox_ext_slot_68,
        xbox_ext_slot_69,
        xbox_ext_slot_70,
        xbox_cmdlist_ext_slot_131,
        xbox_cmdlist_ext_slot_132,
        xbox_ext_slot_73,
        xbox_ext_slot_74,
        xbox_ext_slot_75,
        xbox_ext_slot_76,
        xbox_ext_slot_77,
        xbox_ext_slot_78,
        xbox_cmdlist_ext_slot_139,
        xbox_ext_slot_80,
        xbox_ext_slot_81,
        xbox_ext_slot_82,
        xbox_ext_slot_83,
        xbox_ext_slot_84,
        xbox_ext_slot_85,
        xbox_ext_slot_86,
        xbox_ext_slot_87,
        xbox_ext_slot_88,
        xbox_ext_slot_89,
        xbox_ext_slot_90,
        xbox_ext_slot_91,
        xbox_ext_slot_92,
        xbox_ext_slot_93,
        xbox_ext_slot_94,
        xbox_ext_slot_95,
        xbox_ext_slot_96,
        xbox_ext_slot_97,
        xbox_ext_slot_98,
        xbox_ext_slot_99,
        xbox_ext_slot_100,
        xbox_ext_slot_101,
        xbox_ext_slot_102,
        xbox_ext_slot_103,
        xbox_ext_slot_104,
        xbox_ext_slot_105,
        xbox_ext_slot_106,
        xbox_ext_slot_107,
        xbox_ext_slot_108,
        xbox_ext_slot_109,
        xbox_ext_slot_110,
        xbox_ext_slot_111,
        xbox_ext_slot_112,
        xbox_ext_slot_113,
        xbox_ext_slot_114,
        xbox_ext_slot_115,
        xbox_ext_slot_116,
        xbox_ext_slot_117,
        xbox_ext_slot_118,
        xbox_ext_slot_119,
        xbox_ext_slot_120,
        xbox_ext_slot_121,
        xbox_ext_slot_122,
        xbox_ext_slot_123,
        xbox_ext_slot_124,
        xbox_ext_slot_125,
        xbox_ext_slot_126,
        xbox_ext_slot_127,
        xbox_ext_slot_128,
        xbox_ext_slot_129,
        xbox_ext_slot_130,
        xbox_ext_slot_131,
        xbox_ext_slot_132,
        xbox_ext_slot_133,
        xbox_ext_slot_134,
        xbox_ext_slot_135,
        xbox_ext_slot_136,
        xbox_ext_slot_137,
        xbox_ext_slot_138,
        xbox_ext_slot_139,
        xbox_ext_slot_140,
        xbox_ext_slot_141,
        xbox_ext_slot_142,
        xbox_ext_slot_143,
        xbox_ext_slot_144,
        xbox_ext_slot_145,
        xbox_ext_slot_146,
        xbox_ext_slot_147,
        xbox_ext_slot_148,
        xbox_ext_slot_149,
        xbox_ext_slot_150,
        xbox_ext_slot_151,
        xbox_ext_slot_152,
        xbox_ext_slot_153,
        xbox_ext_slot_154,
        xbox_ext_slot_155,
        xbox_ext_slot_156,
        xbox_ext_slot_157,
        xbox_ext_slot_158,
        xbox_ext_slot_159,
        xbox_ext_slot_160,
        xbox_ext_slot_161,
        xbox_ext_slot_162,
        xbox_ext_slot_163,
        xbox_ext_slot_164,
        xbox_ext_slot_165,
        xbox_ext_slot_166,
        xbox_ext_slot_167,
        xbox_ext_slot_168,
        xbox_ext_slot_169,
        xbox_ext_slot_170,
        xbox_ext_slot_171,
        xbox_ext_slot_172,
        xbox_ext_slot_173,
        xbox_ext_slot_174,
        xbox_ext_slot_175,
        xbox_ext_slot_176,
        xbox_ext_slot_177,
        xbox_ext_slot_178,
        xbox_ext_slot_179,
        xbox_ext_slot_180,
        xbox_ext_slot_181,
        xbox_ext_slot_182,
        xbox_ext_slot_183,
        xbox_ext_slot_184,
        xbox_ext_slot_185,
        xbox_ext_slot_186,
        xbox_ext_slot_187,
        xbox_ext_slot_188,
        xbox_ext_slot_189,
        xbox_ext_slot_190,
        xbox_ext_slot_191,
        xbox_ext_slot_192,
        xbox_ext_slot_193,
        xbox_ext_slot_194,
        xbox_ext_slot_195,
    ]
}

/// Copy `N` consecutive entries from `xbox_discovery_slots()` starting at vtable slot
/// `start_vtable_slot` (`>= XBOX_CMDLIST_EXT_BASE_SLOT`).
const fn copy_discovery_range<const N: usize>(
    full: &[XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT],
    start_vtable_slot: usize,
) -> [XboxGraphicsCommandListExtensionFn; N] {
    let base = start_vtable_slot - XBOX_CMDLIST_EXT_BASE_SLOT as usize;
    let mut out = [xbox_ext_slot_00 as XboxGraphicsCommandListExtensionFn; N];
    let mut i = 0;
    while i < N {
        out[i] = full[base + i];
        i += 1;
    }
    out
}

/// Build the Xbox-origin command-list tail for slots `62..=255`.
///
/// Wires typed Xbox handlers at slots `62` (`CopyMemoryToMemoryX`), `70` (`OMSetDepthBounds`),
/// `80` (`DispatchX`), `129` (a direct `DispatchMesh`), `85` (`CopyTextureRegionX`), `86` (`CopyResourceX`), `148` (inline
/// command-buffer upload allocation), void counting state hints at `75`, `101`, `126`, and `142`,
/// and overrides Xbox-specific slots `71` (`Write32BitValueBottomOfPipeX`), `72`
/// (`Write64BitValueBottomOfPipeX`), `73` (`Wait32BitValueX`), `74` (`Wait64BitValueX`), and
/// `146` (Enhanced Barriers `Barrier`), while preserving `131`/`132`/`139` and all remaining
/// traced discovery stubs from [`xbox_discovery_slots`].
pub(super) const fn xbox_cmdlist_tail_slots() -> XboxCmdlistTailVtbl {
    let full = xbox_discovery_slots();
    let mut slots_143_147 = copy_discovery_range::<5>(&full, 143);
    slots_143_147[146 - 143] = xbox_cmdlist_ext_slot_146;
    let mut slots_127_141 = copy_discovery_range::<15>(&full, 127);
    slots_127_141[129 - 127] = draw_mesh::xbox_cmdlist_ext_slot_129;
    XboxCmdlistTailVtbl {
        copy_memory_to_memory_x: xbox_cmdlist_ext_slot_62,
        slots_63_69: copy_discovery_range::<7>(&full, 63),
        om_set_depth_bounds: xbox_cmdlist_ext_slot_70,
        slots_71_74: [
            xbox_cmdlist_ext_slot_71,
            xbox_cmdlist_ext_slot_72,
            xbox_cmdlist_ext_slot_73,
            xbox_cmdlist_ext_slot_74,
        ],
        state_hint_75: xbox_cmdlist_ext_slot_75,
        slots_76_79: copy_discovery_range::<4>(&full, 76),
        dispatch_x: xbox_cmdlist_ext_slot_80,
        slots_81_84: copy_discovery_range::<4>(&full, 81),
        copy_texture_region_x: xbox_cmdlist_ext_slot_85,
        copy_resource_x: xbox_cmdlist_ext_slot_86,
        slots_87_100: copy_discovery_range::<14>(&full, 87),
        state_hint_101: xbox_cmdlist_ext_slot_101,
        slots_102_125: copy_discovery_range::<24>(&full, 102),
        state_hint_126: xbox_cmdlist_ext_slot_126,
        slots_127_141,
        state_hint_142: xbox_cmdlist_ext_slot_142,
        slots_143_147,
        inline_upload_alloc: xbox_cmdlist_ext_slot_148,
        slots_149_255: copy_discovery_range::<107>(&full, 149),
    }
}
