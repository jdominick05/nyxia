//! Lets the application time the work of the storage threads: the file read, the decompression
//! and the copy into guest memory.

use std::any::Any;
use std::sync::OnceLock;

/// Called before a storage request is carried out. The returned value is dropped when it is done.
pub type DStorageWorkObserver = fn() -> Box<dyn Any>;

static OBSERVER: OnceLock<DStorageWorkObserver> = OnceLock::new();

/// Observe the work of storage requests. The first call wins.
pub fn set_dstorage_work_observer(observer: DStorageWorkObserver) {
    let _ = OBSERVER.set(observer);
}

pub(super) fn observe_work() -> Option<Box<dyn Any>> {
    OBSERVER.get().map(|observer| observer())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ffi::c_void;

    use super::super::worker::{SegmentOutcome, SegmentRequest, execute_segment_request};
    use super::super::{
        DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageDestination,
        DStorageDestinationMemory, DStorageRequest, DStorageRequestOptions, DStorageSource,
        DStorageSourceMemory, execute::with_thread_scratch,
    };
    use super::set_dstorage_work_observer;

    // Counted per thread, since the observer is process-wide and other tests run requests.
    thread_local! {
        static STARTED: Cell<u32> = const { Cell::new(0) };
        static ENDED: Cell<u32> = const { Cell::new(0) };
    }

    struct Work;

    impl Drop for Work {
        fn drop(&mut self) {
            ENDED.set(ENDED.get() + 1);
        }
    }

    #[test]
    fn the_observer_covers_each_request_that_is_carried_out() {
        set_dstorage_work_observer(|| {
            STARTED.set(STARTED.get() + 1);
            Box::new(Work)
        });
        let source = [7u8; 16];
        let mut destination = [0u8; 16];
        let request = DStorageRequest {
            options: DStorageRequestOptions::new(
                DSTORAGE_REQUEST_SOURCE_MEMORY,
                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                0,
            ),
            source: DStorageSource {
                memory: DStorageSourceMemory {
                    source: source.as_ptr().cast::<c_void>(),
                    size: 16,
                },
            },
            destination: DStorageDestination {
                memory: DStorageDestinationMemory {
                    buffer: destination.as_mut_ptr().cast::<c_void>(),
                    size: 16,
                },
            },
            uncompressed_size: 16,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        let (started, ended) = (STARTED.get(), ENDED.get());
        let outcome = with_thread_scratch(|scratch| {
            execute_segment_request(
                SegmentRequest::Windows {
                    req: request,
                    _file_ref: None,
                },
                scratch,
            )
        });
        assert!(matches!(outcome, SegmentOutcome::Windows { hr: 0, .. }));
        assert_eq!(destination, source);
        assert_eq!((STARTED.get() - started, ENDED.get() - ended), (1, 1));
    }
}
