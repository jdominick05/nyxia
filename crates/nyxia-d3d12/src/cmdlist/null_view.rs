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
        let mut page = Self {
            host: Arc::clone(host),
            buffer: host.create_buffer(&desc)?,
            address: 0,
        };
        let mut mapped = host.map_buffer(page.buffer, 0, NULL_PAGE_BYTES)?;
        let filled = mapped.write(0, &vec![0; NULL_PAGE_BYTES as usize]);
        host.unmap_buffer(mapped);
        filled?;
        page.address = host.buffer_address(page.buffer)?;
        Ok(page)
    }
}

impl Drop for NullPage {
    fn drop(&mut self) {
        self.host.destroy_buffer(self.buffer);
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
        // Another thread may have stored its page first; this one is then destroyed.
        Ok(cell.get_or_init(|| page).address)
    }

    /// Whether there is a page, which submitted work may still be reading.
    pub(crate) fn allocated(&self) -> bool {
        self.read.get().is_some() || self.write.get().is_some()
    }

    #[cfg(test)]
    pub(crate) fn buffer(&self, writable: bool) -> Option<BufferId> {
        let cell = if writable { &self.write } else { &self.read };
        cell.get().map(|page| page.buffer)
    }
}
