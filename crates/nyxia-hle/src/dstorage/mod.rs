//! Clean-room Win64 COM `DirectStorage` HLE backed by [`nyxia_vfs::TitleVfs`].
//!
//! Implemented strictly from public Microsoft DirectStorage documentation.

mod abi;
mod execute;
mod exports;
mod failures;
mod notify;
mod observe;
mod page_lists;
mod queue;
mod telemetry;
mod worker;

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use self::tests::lock_and_reset_telemetry_for_test;

pub use self::abi::{
    ByHandleFileInformation, DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_FILE,
    DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageConfiguration, DStorageDestination,
    DStorageDestinationMemory, DStorageErrorRecord, DStoragePriorityStats, DStorageQueueDesc,
    DStorageQueueDesc1, DStorageQueueDescXbox, DStorageQueueInfo, DStorageQueueInfo1,
    DStorageQueueInfoXbox, DStorageRequest, DStorageRequestDestinationPagesXbox,
    DStorageRequestDestinationXbox, DStorageRequestOptions, DStorageRequestOptionsXbox,
    DStorageRequestSourceFileXbox, DStorageRequestSourcePagesXbox, DStorageRequestSourceXbox,
    DStorageRequestXbox, DStorageSource, DStorageSourceFile, DStorageSourceMemory, DStorageStats,
    E_FILE_NOT_FOUND, E_HANDLE_EOF, E_NOTIMPL, IDStorageFactoryVtbl, IDStorageFactoryX2Vtbl,
    IDStorageFileVtbl, IDStorageQueueVtbl, IDStorageQueueX2Vtbl, IDStorageStatusArrayVtbl,
    IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X, IID_IDSTORAGE_FACTORY_X1,
    IID_IDSTORAGE_FACTORY_X2, IID_IDSTORAGE_FILE, IID_IDSTORAGE_QUEUE, IID_IDSTORAGE_QUEUE_X,
    IID_IDSTORAGE_QUEUE_X1, IID_IDSTORAGE_QUEUE_X2, IID_IDSTORAGE_STATUS_ARRAY, IID_IUNKNOWN,
};
pub(crate) use self::abi::{format_riid, query_interface_checked};
pub use self::execute::{bcpack_tables, set_bcpack_tables};
pub use self::exports::{
    register_dstorage_exports, win64_dstorage_get_factory, win64_dstorage_set_configuration,
    win64_xcrdapi_dstorage_get_factory,
};
pub use self::failures::DStorageFailedRequests;
pub use self::notify::{
    DStorageGuestWriteNotifier, clear_dstorage_guest_write_notifier_if_generation,
    set_dstorage_guest_write_notifier,
};
pub use self::observe::{DStorageWorkObserver, set_dstorage_work_observer};
pub use self::page_lists::DStoragePageListCounts;
pub use self::telemetry::{
    DSTORAGE_BCPACK_DISTINCT_DST_CAP, DSTORAGE_BCPACK_MODE_COUNT, DStorageDecompressKind,
    DStoragePhaseTimerSnapshot, DStoragePhaseTimers, DStoragePhaseTimersSnapshot,
    DStorageTelemetrySnapshot, begin_dstorage_phase_timers_session, dstorage_phase_timers,
    dstorage_phase_timers_snapshot, dstorage_telemetry_snapshot, format_dstorage_telemetry_summary,
    reset_dstorage_phase_timers, try_dstorage_telemetry_snapshot,
};

#[cfg(test)]
use std::ffi::c_void;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
#[cfg(test)]
use std::sync::{Arc, Condvar, Mutex};

#[cfg(test)]
use nyxia_vfs::{TitleVfs, VfsFileHandle};

#[cfg(test)]
use crate::bcpack::{BcPackMode, BcPackTableSet};
#[cfg(test)]
use crate::gamecore::{PhysicalPageIoError, read_physical_pages, write_physical_pages};
#[cfg(test)]
use crate::gdk::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
#[cfg(test)]
use crate::kernel::KernelContext;

#[cfg(test)]
use self::abi::MAX_DSTORAGE_REQUEST_BYTES;
#[cfg(test)]
use self::execute::{
    DStorageScratch, decompress_zlib_into, execute_request_xbox, map_physical_io_error,
    snapshot_page_array,
};
#[cfg(test)]
use self::queue::{
    DStorageFileObject, DStorageQueueObject, DStorageRequestResult, DStorageStatusArrayObject,
    QueueFlavor, QueuedRequestXbox, create_queue_impl, dstorage_file_vtbl, file_query_interface,
    file_release, queue_cancel_requests_with_tag, queue_close, queue_enqueue_request,
    queue_enqueue_request_xbox, queue_enqueue_set_event, queue_enqueue_signal,
    queue_enqueue_status, queue_get_error_event, queue_query_interface, queue_query_xbox,
    queue_release, queue_retrieve_error_record, queue_submit, status_get_hresult,
    status_is_complete, status_query_interface, status_release,
};
#[cfg(test)]
use self::telemetry::{
    DistinctDstTracker, TELEMETRY_BCPACK_COMPLETED, TELEMETRY_BCPACK_DISTINCT_DST,
    TELEMETRY_BCPACK_DST_BYTES, TELEMETRY_BCPACK_DST_PHYS_REQUESTS, TELEMETRY_BCPACK_DST_SATURATED,
    TELEMETRY_BCPACK_FAILED, TELEMETRY_BCPACK_MISSING_TABLES, TELEMETRY_BCPACK_REQUESTS,
    TELEMETRY_EVENT_ENQUEUED, TELEMETRY_EVENT_FAILED, TELEMETRY_EVENT_SIGNALED,
    TELEMETRY_SIGNAL_ENQUEUED, TELEMETRY_SIGNAL_FAILED, TELEMETRY_SIGNAL_SIGNALED,
    TELEMETRY_STATUS_COMPLETED_ERR, TELEMETRY_STATUS_COMPLETED_OK, TELEMETRY_STATUS_ENQUEUED,
};
#[cfg(test)]
use self::worker::{
    IN_DSTORAGE_POOL_WORKER, MAX_SUBMIT_WORKERS, SegmentRequest, dstorage_worker_pool,
    execute_request_segment, partition_into_waves,
};
