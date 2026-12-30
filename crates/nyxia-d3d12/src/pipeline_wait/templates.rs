//! The templates' compiles under the limit. A pipeline that is ready, or failed for good, is not
//! touched.

use std::sync::Arc;
use std::time::Instant;

use gantry_host_api::pipeline::PrimitiveTopology;
use gantry_host_api::{GpuError, GpuResult, GraphicsPipelineId, HostGpu};

use super::jobs::{self, Job, Key, Request, Waited};
use super::{COMPILING, Interval, interval, note_left_out, stale};
use crate::host_handle::{DeferredHostHandleReaper, OwnedComputePipeline, OwnedGraphicsPipeline};
use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::pipeline::GraphicsPipelineTemplate;

fn request(
    interval: &Interval,
    key: Key,
    stage: &'static str,
    (bytes, digest): (u32, [u8; 32]),
    reaper: &Arc<DeferredHostHandleReaper>,
) -> Request {
    Request {
        key,
        // One reaper a device.
        device: Arc::as_ptr(reaper) as usize,
        stage,
        digest,
        heavy: u64::from(bytes) >= interval.heavy_bytes,
    }
}

fn revoke_check(host: &Arc<dyn HostGpu>) -> Option<Box<dyn Fn() -> bool + Send>> {
    let host = Arc::clone(host);
    Some(Box::new(move || {
        crate::session_host::refused_by_closed_session(&*host, &GpuError::DeviceLost)
    }))
}

/// Wait for a compile within the interval's limit, or say that it is not ready. `Ok` also where
/// no thread could be started: the caller then compiles itself.
fn bounded(
    interval: &Interval,
    request: Request,
    host: &Arc<dyn HostGpu>,
    compile: impl FnOnce() -> GpuResult<()> + Send + 'static,
) -> GpuResult<()> {
    let Some(job) = jobs::start_with_revoke_check(request, compile, revoke_check(host)) else {
        return Ok(());
    };
    let from = Instant::now();
    match job.wait(interval) {
        Waited::Ready(result) => result,
        Waited::Left { first } => {
            if first {
                note_left_out(&job, "compiling", from.elapsed());
            }
            Err(COMPILING)
        }
    }
}

/// Have the `topology` variant ready, within the limit.
fn prepare_variant(
    tmpl: &Arc<GraphicsPipelineTemplate>,
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
    topology: PrimitiveTopology,
) -> GpuResult<()> {
    if tmpl.is_settled(topology) {
        return Ok(());
    }
    let Some(interval) = interval() else {
        return Ok(());
    };
    let key = (Arc::as_ptr(tmpl) as usize, Some(topology));
    let request = request(&interval, key, "graphics", tmpl.size_and_digest(), reaper);
    let (tmpl, job_host, reaper) = (Arc::clone(tmpl), Arc::clone(host), Arc::clone(reaper));
    bounded(&interval, request, host, move || {
        tmpl.get_or_create_owned(&job_host, &reaper, topology)
            .map(drop)
    })
}

/// A graphics pipeline at its bind.
pub(crate) fn variant_owned(
    tmpl: &Arc<GraphicsPipelineTemplate>,
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
    topology: PrimitiveTopology,
) -> GpuResult<Arc<OwnedGraphicsPipeline>> {
    prepare_variant(tmpl, host, reaper, topology)?;
    tmpl.get_or_create_owned(host, reaper, topology)
}

/// A variant a draw asks for.
pub(crate) fn variant(
    tmpl: &Arc<GraphicsPipelineTemplate>,
    host: &dyn HostGpu,
    topology: PrimitiveTopology,
) -> GpuResult<GraphicsPipelineId> {
    if let Some(owner) = tmpl.effective_root_signature_owner() {
        prepare_variant(tmpl, owner.host(), owner.reaper(), topology)?;
    }
    tmpl.get_or_create(host, topology)
}

/// A mesh pipeline at its bind.
pub(crate) fn mesh(
    tmpl: &Arc<MeshPipelineTemplate>,
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
) -> GpuResult<Arc<OwnedGraphicsPipeline>> {
    if !tmpl.is_settled()
        && let Some(interval) = interval()
    {
        let key = (Arc::as_ptr(tmpl) as usize, None);
        let request = request(&interval, key, "mesh", tmpl.size_and_digest(), reaper);
        let (job_tmpl, job_host, job_reaper) =
            (Arc::clone(tmpl), Arc::clone(host), Arc::clone(reaper));
        bounded(&interval, request, host, move || {
            job_tmpl
                .get_or_create_owned(&job_host, &job_reaper)
                .map(drop)
        })?;
    }
    tmpl.get_or_create_owned(host, reaper)
}

/// A compute pipeline at its bind. One that is not ready in time is waited for again at the
/// dispatch, where the bindings say what it may write; the job is then returned.
pub(crate) fn compute(
    tmpl: &Arc<ComputePipelineTemplate>,
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
) -> (GpuResult<Arc<OwnedComputePipeline>>, Option<Arc<Job>>) {
    let pipeline = Arc::as_ptr(tmpl) as usize;
    if !tmpl.is_settled()
        && let Some(interval) = interval()
    {
        let request = request(
            &interval,
            (pipeline, None),
            "compute",
            tmpl.size_and_digest(),
            reaper,
        );
        let (job_tmpl, job_host, job_reaper) =
            (Arc::clone(tmpl), Arc::clone(host), Arc::clone(reaper));
        let job = jobs::start_with_revoke_check(
            request,
            move || {
                job_tmpl
                    .get_or_create_owned(&job_host, &job_reaper)
                    .map(drop)
            },
            revoke_check(host),
        );
        if let Some(job) = job {
            match job.wait_quietly(&interval) {
                None => return (Err(COMPILING), Some(job)),
                Some(Err(err)) => return (Err(err), None),
                Some(Ok(())) => {}
            }
        }
    }
    let prepared = tmpl.get_or_create_owned(host, reaper);
    if prepared.is_ok() {
        stale::ran(pipeline);
    }
    (prepared, None)
}
