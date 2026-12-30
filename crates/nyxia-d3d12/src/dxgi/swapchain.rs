use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use gantry_host_api::resource::{Format, MemoryClass, ResourceState, TextureDesc, TextureUsage};
use gantry_host_api::{GpuError, GpuResult, HostGpu, TextureId};

use crate::com::{
    ComImpl, ComObject, ComPtr, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, E_NOTIMPL,
    E_POINTER, GUID, HRESULT, IID_IDXGI_DEVICE_SUB_OBJECT, IID_IDXGI_OBJECT, IID_IDXGI_SWAP_CHAIN,
    IID_IDXGI_SWAP_CHAIN1, IID_IDXGI_SWAP_CHAIN2, IID_IDXGI_SWAP_CHAIN3, IUnknownVtbl, S_OK,
    unknown_vtbl,
};
use crate::queue::{ID3D12CommandQueue, is_active_queue};
use crate::resource::{ResourceHandle, UploadTracker, new_resource};
use crate::types::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, dxgi_to_format,
};

use super::frame_sink::{FrameSink, PresentedFrame};
use super::readback::{AsyncReadbackRing, StagingReadback, make_ring_flusher};
use super::stubs::{
    dxgi_stub_get_parent, dxgi_stub_get_private_data, dxgi_stub_set_private_data,
    dxgi_stub_set_private_data_interface,
};
use super::swapchain_vtable::IDXGISwapChain3Vtbl;
use super::types::{DXGI_MODE_DESC, DXGI_RATIONAL, DXGI_SWAP_CHAIN_DESC, DXGI_SWAP_CHAIN_DESC1};

struct BackBuffer {
    resource: ComPtr<crate::resource::ID3D12Resource>,
    texture_id: TextureId,
}

struct SwapChainBuffers {
    desc: DXGI_SWAP_CHAIN_DESC1,
    buffers: Vec<BackBuffer>,
    readback: Option<StagingReadback>,
}

/// Inner state of `IDXGISwapChain3`.
pub struct SwapChainState {
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    upload_tracker: Arc<UploadTracker>,
    inner: Mutex<SwapChainBuffers>,
    readback_ring: Arc<Mutex<Option<AsyncReadbackRing>>>,
    readback_flusher: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    has_async_readback: AtomicBool,
    current_index: AtomicU32,
    frame_counter: AtomicU64,
    created_at: Instant,
    /// The command queue that asked for the swap chain, which `GetDevice` answers with. Last,
    /// so that it goes after the back buffers.
    queue: OnceLock<ComPtr<ID3D12CommandQueue>>,
}

impl SwapChainState {
    /// Keep the command queue that asked for the swap chain, as DXGI does. A pointer that is no
    /// live queue is not touched.
    pub(super) fn keep_queue(&self, queue: *mut c_void) {
        if !is_active_queue(queue) {
            return;
        }
        // SAFETY: The registry holds live queues only.
        if let Some(queue) = unsafe { ComPtr::from_raw_addref(queue.cast()) } {
            let _ = self.queue.set(queue);
        }
    }

    /// `Present` for a quiet exit: no GPU work and no frame counted, but the back buffer index
    /// still moves so the guest's buffer rotation stays consistent.
    fn skip_present(&self) {
        let count = self
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .buffers
            .len() as u32;
        if count != 0 {
            let idx = self.current_index.load(Ordering::Acquire);
            self.current_index
                .store((idx + 1) % count, Ordering::Release);
        }
        std::thread::sleep(super::QUIET_PRESENT_PACE);
    }

    fn ensure_readback_flusher(&self) {
        let flusher = {
            let mut guard = self
                .readback_flusher
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if guard.is_some() {
                return;
            }
            let flusher = make_ring_flusher(&self.readback_ring, &self.frame_sink);
            *guard = Some(Arc::clone(&flusher));
            flusher
        };
        self.frame_sink
            .register_readback_flusher(Arc::downgrade(&flusher));
    }

    fn clear_readback_flusher(&self) {
        *self
            .readback_flusher
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Wait for and publish any in-flight async ring-buffered readback frames in FIFO order.
    pub fn flush_readback(&self) -> GpuResult<()> {
        if !self.has_async_readback.load(Ordering::Acquire) {
            return Ok(());
        }
        let res = {
            let mut guard = self.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            let Some(ring) = guard.as_mut() else {
                self.has_async_readback.store(false, Ordering::Release);
                drop(guard);
                self.clear_readback_flusher();
                return Ok(());
            };
            ring.drain()
        };
        match res {
            Ok(frames) => {
                for h in frames.into_iter().flatten() {
                    self.frame_sink.publish_with_meta_at(
                        h.frame,
                        Some(h.tex_id),
                        Some(h.tex_state),
                        Some(h.presented_at),
                    );
                }
                Ok(())
            }
            Err(err) => {
                let mut guard = self.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
                let _ = guard.take();
                self.has_async_readback.store(false, Ordering::Release);
                drop(guard);
                self.clear_readback_flusher();
                Err(err)
            }
        }
    }
}

impl Drop for SwapChainState {
    fn drop(&mut self) {
        self.clear_readback_flusher();
        let drained = {
            let mut guard = self.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            let ring = guard.take();
            self.has_async_readback.store(false, Ordering::Release);
            if !self.frame_sink.is_stop_requested() {
                ring.and_then(|mut r| r.drain().ok())
            } else {
                drop(ring);
                None
            }
        };
        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                self.frame_sink.publish_with_meta_at(
                    h.frame,
                    Some(h.tex_id),
                    Some(h.tex_state),
                    Some(h.presented_at),
                );
            }
        }
    }
}

impl ComImpl for SwapChainState {
    const IIDS: &'static [GUID] = &[
        IID_IDXGI_OBJECT,
        IID_IDXGI_DEVICE_SUB_OBJECT,
        IID_IDXGI_SWAP_CHAIN,
        IID_IDXGI_SWAP_CHAIN1,
        IID_IDXGI_SWAP_CHAIN2,
        IID_IDXGI_SWAP_CHAIN3,
    ];
}

/// `IDXGISwapChain3` COM object type.
pub type IDXGISwapChain3 = ComObject<IDXGISwapChain3Vtbl, SwapChainState>;

static SWAP_CHAIN_VTBL: IDXGISwapChain3Vtbl = IDXGISwapChain3Vtbl {
    unknown: unknown_vtbl::<IDXGISwapChain3Vtbl, SwapChainState>(),
    set_private_data: dxgi_stub_set_private_data,
    set_private_data_interface: dxgi_stub_set_private_data_interface,
    get_private_data: dxgi_stub_get_private_data,
    get_parent: dxgi_stub_get_parent,
    get_device: swap_chain_get_device,
    present: swap_chain_present,
    get_buffer: swap_chain_get_buffer,
    set_fullscreen_state: swap_chain_set_fullscreen_state,
    get_fullscreen_state: swap_chain_get_fullscreen_state,
    get_desc: swap_chain_get_desc,
    resize_buffers: swap_chain_resize_buffers,
    resize_target: swap_chain_ok_ptr_stub,
    get_containing_output: swap_chain_notimpl_out,
    get_frame_statistics: swap_chain_notimpl_ptr,
    get_last_present_count: swap_chain_get_last_present_count,
    get_desc1: swap_chain_get_desc1,
    get_fullscreen_desc: swap_chain_notimpl_ptr,
    get_hwnd: swap_chain_notimpl_out,
    get_core_window: swap_chain_get_core_window,
    present1: swap_chain_present1,
    is_temporary_mono_supported: swap_chain_false_stub,
    get_restrict_to_output: swap_chain_notimpl_out,
    set_background_color: swap_chain_ok_ptr_stub_f32,
    get_background_color: swap_chain_notimpl_f32,
    set_rotation: swap_chain_ok_u32_stub,
    get_rotation: swap_chain_get_rotation,
    set_source_size: swap_chain_ok_u32_u32_stub,
    get_source_size: swap_chain_get_source_size,
    set_maximum_frame_latency: swap_chain_ok_u32_stub,
    get_maximum_frame_latency: swap_chain_get_maximum_frame_latency,
    get_frame_latency_waitable_object: swap_chain_null_stub,
    set_matrix_transform: swap_chain_ok_ptr_stub,
    get_matrix_transform: swap_chain_notimpl_ptr,
    get_current_back_buffer_index: swap_chain_get_current_back_buffer_index,
    check_color_space_support: swap_chain_check_color_space_support,
    set_color_space1: swap_chain_ok_u32_stub,
    resize_buffers1: swap_chain_resize_buffers1,
};

fn format_from_dxgi(dxgi: DXGI_FORMAT) -> Format {
    dxgi_to_format(dxgi).unwrap_or(Format::R8G8B8A8Unorm)
}

fn allocate_back_buffers(
    host: &Arc<dyn HostGpu>,
    upload_tracker: &Arc<UploadTracker>,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Result<Vec<BackBuffer>, ()> {
    let format = format_from_dxgi(desc.format);
    let count = desc.buffer_count.max(1);
    let mut buffers = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let tex_desc = TextureDesc::texture_2d(
            desc.width,
            desc.height,
            format,
            TextureUsage {
                sampled: false,
                unordered_access: false,
                render_target: true,
                depth_stencil: false,
                copy_source: true,
                copy_dest: true,
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(ResourceState::Common);
        let tex_id = host.create_texture(&tex_desc).map_err(|_| ())?;
        let d3d_desc = D3D12_RESOURCE_DESC::texture_2d(
            desc.format,
            u64::from(desc.width),
            desc.height,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let resource = new_resource(
            Arc::clone(host),
            ResourceHandle::Texture { id: tex_id, format },
            d3d_desc,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            upload_tracker,
        );
        buffers.push(BackBuffer {
            resource,
            texture_id: tex_id,
        });
    }
    Ok(buffers)
}

pub(super) fn new_swap_chain(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    desc: DXGI_SWAP_CHAIN_DESC1,
) -> Result<ComPtr<IDXGISwapChain3>, ()> {
    let upload_tracker = Arc::new(UploadTracker::default());
    let buffers = allocate_back_buffers(&host, &upload_tracker, &desc)?;

    Ok(ComObject::new(
        &SWAP_CHAIN_VTBL,
        SwapChainState {
            host,
            frame_sink,
            upload_tracker,
            inner: Mutex::new(SwapChainBuffers {
                desc,
                buffers,
                readback: None,
            }),
            readback_ring: Arc::new(Mutex::new(None)),
            readback_flusher: Mutex::new(None),
            has_async_readback: AtomicBool::new(false),
            current_index: AtomicU32::new(0),
            frame_counter: AtomicU64::new(0),
            created_at: Instant::now(),
            queue: OnceLock::new(),
        },
    ))
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_present(
    this: *mut c_void,
    _sync_interval: u32,
    _flags: u32,
) -> HRESULT {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Present);
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let sink = &sc.state.frame_sink;
    sink.note_present_after_exit();
    if sink.is_quiet_exit() {
        sc.state.skip_present();
        return S_OK;
    }
    if sink.is_stop_requested() {
        return DXGI_ERROR_DEVICE_REMOVED;
    }

    // Zero-readback fast path (with optional native GPU-resident swapchain present).
    if !sink.needs_readback() {
        let (tex_id, tex_state, bb_resource, width, height, format, idx, count) = {
            let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
            let count = guard.buffers.len() as u32;
            if count == 0 {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            let idx = sc.state.current_index.load(Ordering::Acquire) % count;
            let tex_id = guard.buffers[idx as usize].texture_id;
            let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
            let tex_state = bb_resource.current_texture_state();
            let width = guard.desc.width.max(1);
            let height = guard.desc.height.max(1);
            let format = format_from_dxgi(guard.desc.format);
            (
                tex_id,
                tex_state,
                bb_resource,
                width,
                height,
                format,
                idx,
                count,
            )
        };
        if let Some(presenter) = sink.native_presenter() {
            match presenter.present_texture_with_barrier_flag(
                tex_id, width, height, format, tex_state,
            ) {
                Ok((_, transitioned)) => {
                    if transitioned && tex_state == ResourceState::Undefined {
                        bb_resource.set_tracked_texture_state(ResourceState::Common);
                    }
                }
                Err(GpuError::DeviceLost) => return DXGI_ERROR_DEVICE_REMOVED,
                Err(_) => return E_FAIL,
            }
        }
        let drained = if sc.state.has_async_readback.load(Ordering::Acquire) {
            sc.state.clear_readback_flusher();
            let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            sc.state.has_async_readback.store(false, Ordering::Release);
            ring_guard.take().and_then(|mut r| r.drain().ok())
        } else {
            None
        };
        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                sink.publish_with_meta_at(
                    h.frame,
                    Some(h.tex_id),
                    Some(h.tex_state),
                    Some(h.presented_at),
                );
            }
        }
        let frame_index = sc.state.frame_counter.fetch_add(1, Ordering::AcqRel);
        crate::trace::record_presented_frame();
        sink.advance_without_readback();
        sc.state
            .current_index
            .store((idx + 1) % count, Ordering::Release);
        crate::renderdoc::notify_frame_presented(sc.state.host.as_ref(), frame_index, Some(sink));
        crate::frame_inspect::notify_frame_presented(
            &sc.state.host,
            frame_index,
            Some(&bb_resource),
            Some(sink),
        );
        return S_OK;
    }

    // Present natively FIRST when a readback demand (screenshot / dump) is active alongside a
    // GPU-resident swapchain presenter, keeping the readback path synchronized with the post-present
    // layout.
    if let Some(presenter) = sink.native_presenter() {
        let (tex_id, tex_state, bb_resource, width, height, format) = {
            let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
            let count = guard.buffers.len() as u32;
            if count == 0 {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            let idx = sc.state.current_index.load(Ordering::Acquire) % count;
            let tex_id = guard.buffers[idx as usize].texture_id;
            let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
            let tex_state = bb_resource.current_texture_state();
            let width = guard.desc.width.max(1);
            let height = guard.desc.height.max(1);
            let format = format_from_dxgi(guard.desc.format);
            (tex_id, tex_state, bb_resource, width, height, format)
        };
        match presenter.present_texture_with_barrier_flag(tex_id, width, height, format, tex_state)
        {
            Ok((_, transitioned)) => {
                if transitioned && tex_state == ResourceState::Undefined {
                    bb_resource.set_tracked_texture_state(ResourceState::Common);
                }
            }
            Err(GpuError::DeviceLost) => return DXGI_ERROR_DEVICE_REMOVED,
            Err(_) => return E_FAIL,
        }
    }

    // Everything below copies the frame back to the CPU.
    let _readback = crate::frame_cost::readback(sink.readback_reason());

    if sink.needs_sync_readback() {
        let drained = if sc.state.has_async_readback.load(Ordering::Acquire) {
            sc.state.clear_readback_flusher();
            let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            sc.state.has_async_readback.store(false, Ordering::Release);
            ring_guard.take().and_then(|mut r| r.drain().ok())
        } else {
            None
        };
        let (rgba8, tex_id, tex_state, bb_resource, width, height, idx, count) = {
            let mut guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
            let count = guard.buffers.len() as u32;
            if count == 0 {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            let idx = sc.state.current_index.load(Ordering::Acquire) % count;
            let tex_id = guard.buffers[idx as usize].texture_id;
            let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
            let tex_state = bb_resource.current_texture_state();
            let width = guard.desc.width.max(1);
            let height = guard.desc.height.max(1);
            let format = format_from_dxgi(guard.desc.format);
            if guard.readback.is_none() {
                let readback = match StagingReadback::new(Arc::clone(&sc.state.host)) {
                    Ok(rb) => rb,
                    Err(_) => return E_FAIL,
                };
                guard.readback = Some(readback);
            }
            let Some(readback) = guard.readback.as_mut() else {
                return E_FAIL;
            };
            let rgba8 = match readback.readback_texture_rgba8(
                tex_id,
                width,
                height,
                format,
                tex_state,
            ) {
                Ok(pixels) => pixels,
                Err(_) => {
                    // `wait_fence` uses an infinite timeout, so an error indicates device loss,
                    // an invalid handle, or a mid-record failure. Drop the context so subsequent
                    // `Present` calls reinitialize cleanly and all host handles clean up once.
                    let _ = guard.readback.take();
                    return E_FAIL;
                }
            };
            if tex_state == ResourceState::Undefined {
                bb_resource.set_tracked_texture_state(ResourceState::Common);
            }
            (rgba8, tex_id, tex_state, bb_resource, width, height, idx, count)
        };

        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                sink.publish_with_meta_at(
                    h.frame,
                    Some(h.tex_id),
                    Some(h.tex_state),
                    Some(h.presented_at),
                );
            }
        }
        let frame_index = sc.state.frame_counter.fetch_add(1, Ordering::AcqRel);
        let elapsed_ms = sc.state.created_at.elapsed().as_secs_f64() * 1000.0;
        sink.publish_with_meta(
            PresentedFrame {
                width,
                height,
                rgba8,
                frame_index,
                elapsed_ms,
            },
            Some(tex_id),
            Some(tex_state),
        );
        crate::trace::record_presented_frame();
        sc.state
            .current_index
            .store((idx + 1) % count, Ordering::Release);
        crate::renderdoc::notify_frame_presented(sc.state.host.as_ref(), frame_index, Some(sink));
        crate::frame_inspect::notify_frame_presented(
            &sc.state.host,
            frame_index,
            Some(&bb_resource),
            Some(sink),
        );
        return S_OK;
    }

    // Async mode (FIRST_NONBLACK / continuous): non-blocking 2-slot ring-buffered readback.
    let (tex_id, tex_state, bb_resource, width, height, format, idx, count) = {
        let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
        let count = guard.buffers.len() as u32;
        if count == 0 {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        let idx = sc.state.current_index.load(Ordering::Acquire) % count;
        let tex_id = guard.buffers[idx as usize].texture_id;
        let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
        let tex_state = bb_resource.current_texture_state();
        let width = guard.desc.width.max(1);
        let height = guard.desc.height.max(1);
        let format = format_from_dxgi(guard.desc.format);
        (
            tex_id,
            tex_state,
            bb_resource,
            width,
            height,
            format,
            idx,
            count,
        )
    };

    // Ensure the ring and its non-owning sink flusher are registered before submitting work so
    // `FrameSink::flush_pending_readbacks` can never miss even the very first async frame.
    let needs_ring = {
        let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
        if ring_guard.is_none() {
            let ring = match AsyncReadbackRing::new(Arc::clone(&sc.state.host)) {
                Ok(r) => r,
                Err(_) => return E_FAIL,
            };
            *ring_guard = Some(ring);
            sc.state.has_async_readback.store(true, Ordering::Release);
            true
        } else {
            false
        }
    };
    if needs_ring {
        sc.state.ensure_readback_flusher();
    }

    let harvested = {
        let frame_index = sc.state.frame_counter.load(Ordering::Acquire);
        let elapsed_ms = sc.state.created_at.elapsed().as_secs_f64() * 1000.0;
        let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
        if ring_guard.is_none() {
            let ring = match AsyncReadbackRing::new(Arc::clone(&sc.state.host)) {
                Ok(r) => r,
                Err(_) => return E_FAIL,
            };
            *ring_guard = Some(ring);
            sc.state.has_async_readback.store(true, Ordering::Release);
        }
        let Some(ring) = ring_guard.as_mut() else {
            return E_FAIL;
        };
        match ring.submit_and_harvest(
            tex_id,
            width,
            height,
            format,
            tex_state,
            frame_index,
            elapsed_ms,
        ) {
            Ok(frames) => frames,
            Err(_) => {
                let _ = ring_guard.take();
                sc.state.has_async_readback.store(false, Ordering::Release);
                drop(ring_guard);
                sc.state.clear_readback_flusher();
                return E_FAIL;
            }
        }
    };
    if tex_state == ResourceState::Undefined {
        bb_resource.set_tracked_texture_state(ResourceState::Common);
    }
    sc.state.ensure_readback_flusher();

    let frame_index = sc.state.frame_counter.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_presented_frame();
    for h in harvested.into_iter().flatten() {
        sink.publish_with_meta_at(
            h.frame,
            Some(h.tex_id),
            Some(h.tex_state),
            Some(h.presented_at),
        );
    }
    sc.state
        .current_index
        .store((idx + 1) % count, Ordering::Release);
    crate::renderdoc::notify_frame_presented(sc.state.host.as_ref(), frame_index, Some(sink));
    crate::frame_inspect::notify_frame_presented(
        &sc.state.host,
        frame_index,
        Some(&bb_resource),
        Some(sink),
    );
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_present1(
    this: *mut c_void,
    sync_interval: u32,
    present_flags: u32,
    _present_params: *const c_void,
) -> HRESULT {
    unsafe { swap_chain_present(this, sync_interval, present_flags) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_buffer(
    this: *mut c_void,
    buffer: u32,
    riid: *const GUID,
    pp_surface: *mut *mut c_void,
) -> HRESULT {
    if pp_surface.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_surface = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    let Some(bb) = guard.buffers.get(buffer as usize) else {
        return E_INVALIDARG;
    };
    // A back buffer belongs to the device of the queue that asked for the swap chain.
    if let Some(queue) = sc.state.queue.get() {
        bb.resource.state.device.share(&queue.state.device);
    }
    if !riid.is_null() {
        // SAFETY: Valid `ID3D12Resource` COM pointer.
        return unsafe {
            ((*bb.resource.vtbl).unknown.query_interface)(
                bb.resource.as_void_ptr(),
                riid,
                pp_surface,
            )
        };
    }
    // SAFETY: Valid `ID3D12Resource` COM pointer.
    unsafe {
        ((*bb.resource.vtbl).unknown.add_ref)(bb.resource.as_void_ptr());
        *pp_surface = bb.resource.as_void_ptr();
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_current_back_buffer_index(this: *mut c_void) -> u32 {
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return 0;
    };
    let count = sc
        .state
        .inner
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .buffers
        .len()
        .max(1) as u32;
    sc.state.current_index.load(Ordering::Acquire) % count
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_resize_buffers(
    this: *mut c_void,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: DXGI_FORMAT,
    swap_chain_flags: u32,
) -> HRESULT {
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // Drain pending async readback copies before destroying old back-buffer textures.
    let drained = {
        let drained = {
            let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ring) = ring_guard.as_mut() {
                ring.drain().ok()
            } else {
                None
            }
        };
        let mut guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut next_desc = guard.desc;
        if buffer_count != 0 {
            next_desc.buffer_count = buffer_count;
        }
        if width != 0 {
            next_desc.width = width;
        }
        if height != 0 {
            next_desc.height = height;
        }
        if new_format != DXGI_FORMAT_UNKNOWN {
            next_desc.format = new_format;
        }
        next_desc.flags = swap_chain_flags;

        guard.buffers.clear();
        let Ok(new_bufs) = allocate_back_buffers(&sc.state.host, &sc.state.upload_tracker, &next_desc)
        else {
            return E_FAIL;
        };
        guard.desc = next_desc;
        guard.buffers = new_bufs;
        sc.state.current_index.store(0, Ordering::Release);
        drained
    };
    if let Some(frames) = drained {
        for h in frames.into_iter().flatten() {
            sc.state.frame_sink.publish_with_meta_at(
                h.frame,
                Some(h.tex_id),
                Some(h.tex_state),
                Some(h.presented_at),
            );
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_resize_buffers1(
    this: *mut c_void,
    buffer_count: u32,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    swap_chain_flags: u32,
    _creation_node_mask: *const u32,
    _present_queue: *const *mut c_void,
) -> HRESULT {
    unsafe {
        swap_chain_resize_buffers(this, buffer_count, width, height, format, swap_chain_flags)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_desc1(
    this: *mut c_void,
    p_desc: *mut DXGI_SWAP_CHAIN_DESC1,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    // SAFETY: Checked non-null.
    unsafe { *p_desc = guard.desc };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_desc(
    this: *mut c_void,
    p_desc: *mut DXGI_SWAP_CHAIN_DESC,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    let d1 = guard.desc;
    // SAFETY: Checked non-null.
    unsafe {
        *p_desc = DXGI_SWAP_CHAIN_DESC {
            buffer_desc: DXGI_MODE_DESC {
                width: d1.width,
                height: d1.height,
                refresh_rate: DXGI_RATIONAL {
                    numerator: 60,
                    denominator: 1,
                },
                format: d1.format,
                scanline_ordering: 0,
                scaling: d1.scaling,
            },
            sample_desc: d1.sample_desc,
            buffer_usage: d1.buffer_usage,
            buffer_count: d1.buffer_count,
            output_window: std::ptr::null_mut(),
            windowed: 1,
            swap_effect: d1.swap_effect,
            flags: d1.flags,
        };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_device(
    this: *mut c_void,
    riid: *const GUID,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if pp_device.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if riid.is_null() {
        return E_INVALIDARG;
    }
    let Some(queue) = sc.state.queue.get() else {
        return E_NOTIMPL;
    };
    let queue = queue.as_void_ptr();
    // SAFETY: The swap chain holds a reference on the queue, and the pointers were checked.
    unsafe {
        let vtbl = *(queue as *const *const IUnknownVtbl);
        ((*vtbl).query_interface)(queue, riid, pp_device)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_set_fullscreen_state(
    _this: *mut c_void,
    _fullscreen: i32,
    _target: *mut c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_fullscreen_state(
    _this: *mut c_void,
    p_fullscreen: *mut i32,
    pp_target: *mut *mut c_void,
) -> HRESULT {
    if !p_fullscreen.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_fullscreen = 0 };
    }
    if !pp_target.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_target = std::ptr::null_mut() };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_last_present_count(
    this: *mut c_void,
    p_count: *mut u32,
) -> HRESULT {
    if p_count.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let count = sc.state.frame_counter.load(Ordering::Acquire) as u32;
    // SAFETY: Checked non-null.
    unsafe { *p_count = count };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_core_window(
    _this: *mut c_void,
    _riid: *const GUID,
    pp_unk: *mut *mut c_void,
) -> HRESULT {
    if !pp_unk.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_unk = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_rotation(
    _this: *mut c_void,
    p_rotation: *mut u32,
) -> HRESULT {
    if !p_rotation.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_rotation = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_source_size(
    this: *mut c_void,
    p_width: *mut u32,
    p_height: *mut u32,
) -> HRESULT {
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    if !p_width.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_width = guard.desc.width };
    }
    if !p_height.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_height = guard.desc.height };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_maximum_frame_latency(
    _this: *mut c_void,
    p_max: *mut u32,
) -> HRESULT {
    if !p_max.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_max = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_check_color_space_support(
    _this: *mut c_void,
    _color_space: u32,
    p_support: *mut u32,
) -> HRESULT {
    if !p_support.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_support = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_ptr_stub(
    _this: *mut c_void,
    _ptr: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_ptr_stub_f32(
    _this: *mut c_void,
    _ptr: *const f32,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_u32_stub(_this: *mut c_void, _val: u32) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_u32_u32_stub(
    _this: *mut c_void,
    _a: u32,
    _b: u32,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_notimpl_ptr(_this: *mut c_void, _ptr: *mut c_void) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_notimpl_f32(_this: *mut c_void, _ptr: *mut f32) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_notimpl_out(
    _this: *mut c_void,
    pp: *mut *mut c_void,
) -> HRESULT {
    if !pp.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_false_stub(_this: *mut c_void) -> i32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_null_stub(_this: *mut c_void) -> *mut c_void {
    std::ptr::null_mut()
}
}
