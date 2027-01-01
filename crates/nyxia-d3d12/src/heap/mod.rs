//! `ID3D12DescriptorHeap` COM object and device CPU/GPU descriptor handle tables.

mod address_index;
mod batch;
mod commit;
mod descriptor_heap;
mod encoding;
mod memory_heap;
#[cfg(test)]
mod poll_tests;
mod recent_set;
mod registry;
#[cfg(test)]
mod replaced_slot_tests;
mod scan;
mod slot_order;
pub use slot_order::SlotOrder;
pub(crate) use slot_order::SomeSlots;
mod synced_words;
pub use synced_words::SyncedWords;
mod storage;
#[cfg(test)]
mod sweep_bench;
#[cfg(test)]
mod sync_bench;
mod token_room;
mod token_sweep;
mod track_budget;
mod tracked;
mod view_token;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod write_perf_tests;
mod written_slots;

pub(crate) use batch::{XboxCopyTokenSlot, apply_slot_map_run, snapshot_slot_map_range};

#[cfg(test)]
pub(crate) use descriptor_heap::new_descriptor_heap;
pub(crate) use descriptor_heap::new_descriptor_heap_with_last_synced;
pub use descriptor_heap::{DescriptorHeapState, ID3D12DescriptorHeap, ID3D12DescriptorHeapVtbl};
pub use encoding::{
    DESCRIPTOR_HANDLE_INCREMENT, MAX_DESCRIPTOR_GPU_HANDLE_SLOTS, MAX_DESCRIPTOR_HEAP_DESCRIPTORS,
    MAX_XBOX_DESC_TOKENS, XBOX_DESC_TOKEN_MAGIC, decode_gpu_handle, encode_gpu_handle,
};
#[allow(unused_imports)]
pub(crate) use encoding::{
    decode_xbox_desc_token, encode_xbox_desc_token, xbox_desc_token_checksum,
};
pub use memory_heap::{
    ID3D12Heap, ID3D12HeapVtbl, MemoryHeapState, is_active_memory_heap, new_memory_heap,
};
pub(crate) use recent_set::RecentSet;
#[cfg(test)]
pub(crate) use registry::new_test_heap_entry;
pub use registry::{DeferredTextureViewReaper, DescriptorRegistry, ResolvedCpuDescriptor};
pub(crate) use registry::{
    RebindOutcome, RegistryInsertError, descriptor_buffer_bda, descriptor_texture_view_id,
    null_descriptor_for_heap,
};
#[allow(unused_imports)]
pub(crate) use storage::CpuDescriptorSlotStorage;
pub use storage::{BufferViewMeta, CpuDescriptorSlot, HeapEntry, UavTextureSubresource};
pub(crate) use storage::{
    HeapCpuBacking, OwnedHeapBacking, apply_buffer_bda_slot_change, apply_texture_view_slot_change,
    slot_buffer_bda, slot_texture_view_id, try_alloc_descriptor_heap_backing_or_release,
    try_alloc_descriptor_heap_last_synced, try_alloc_descriptor_heap_mirror,
    try_alloc_descriptor_heap_storage,
};
#[cfg(test)]
pub(crate) use storage::{
    record_test_alloc_event, take_test_alloc_events, try_alloc_descriptor_heap_storage_or_release,
};
pub use tracked::WriteTrackingMode;
pub(crate) use view_token::{fill_slabs, is_token_word, with_slab};
pub(crate) use written_slots::WrittenSlotTracker;
