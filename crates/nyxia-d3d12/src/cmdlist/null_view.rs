//! What a null root view is bound to.

use std::sync::{Arc, OnceLock};

use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, GpuResult, HostGpu};

/// Bytes behind a null root view: the largest constant buffer, and slack for a load that starts
/// near its end.
const NULL_PAGE_BYTES: u64 = 68 * 1024;

struct NullPage {
    host: Arc<dyn HostGpu>,
    buffer: BufferId,
    address: u64,
}

impl NullPage {
    fn new(host: &Arc<dyn HostGpu>, usage: BufferUsage) -> GpuResult<Self> {
        let desc = BufferDesc::new(NULL_PAGE_BYTES, usage).in_memory(MemoryClass::Upload);
        let buffer = host.create_buffer(&desc)?;
        let address = Self::fill(host.as_ref(), buffer)
            // Nothing has been given its address yet.
            .inspect_err(|_| host.destroy_buffer(buffer))?;
        Ok(Self {
            host: Arc::clone(host),
            buffer,
            address,
        })
    }

    /// Zero the page and return its address.
    fn fill(host: &dyn HostGpu, buffer: BufferId) -> GpuResult<u64> {
        let mut mapped = host.map_buffer(buffer, 0, NULL_PAGE_BYTES)?;
        let filled = mapped.write(0, &vec![0; NULL_PAGE_BYTES as usize]);
        host.unmap_buffer(mapped);
        filled?;
        host.buffer_address(buffer)
    }
}

/// The two pages of a device behind its null root views, made on first use.
///
/// D3D12 reads a null view as 0 and drops writes to it. A shader's size check does that for a
/// view bound with almost no bytes, but not every load and store is checked. CBVs and SRVs get a
/// page of zeros that is only read. UAVs get another one, so that an unchecked store cannot change
/// what CBVs and SRVs read.
#[derive(Default)]
pub(crate) struct NullRootPages {
    read: OnceLock<NullPage>,
    write: OnceLock<NullPage>,
}

impl NullRootPages {
    /// The GPU address of the page for a UAV (`writable`), or of the one for a CBV or SRV.
    pub(crate) fn address(&self, host: &Arc<dyn HostGpu>, writable: bool) -> GpuResult<u64> {
        let cell = if writable { &self.write } else { &self.read };
        if let Some(page) = cell.get() {
            return Ok(page.address);
        }
        let usage = BufferUsage {
            constant: !writable,
            shader_read: true,
            unordered_access: writable,
            ..BufferUsage::NONE
        };
        let page = NullPage::new(host, usage)?;
        let address = page.address;
        match cell.set(page) {
            Ok(()) => Ok(address),
            Err(unused) => {
                // Another thread stored its page first, so this one was never bound.
                unused.host.destroy_buffer(unused.buffer);
                self.address(host, writable)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn buffer(&self, writable: bool) -> Option<BufferId> {
        let cell = if writable { &self.write } else { &self.read };
        cell.get().map(|page| page.buffer)
    }
}

impl Drop for NullRootPages {
    /// Submitted work may still read a page. They are destroyed only once the host has gone
    /// idle, and leaked when that cannot be confirmed. Every command list shares them, so this
    /// runs after the last one and the device are gone.
    fn drop(&mut self) {
        let pages = [self.read.take(), self.write.take()];
        let Some(host) = pages
            .iter()
            .flatten()
            .next()
            .map(|page| Arc::clone(&page.host))
        else {
            return;
        };
        if host.wait_idle().is_ok() {
            for page in pages.into_iter().flatten() {
                host.destroy_buffer(page.buffer);
            }
        }
    }
}
