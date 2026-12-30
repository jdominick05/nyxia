//! The host copies of one `CopyResource` between textures: every mip and array slice.

use gantry_host_api::command::{Extent3, Offset3, TextureCopy, TextureSubresource};
use gantry_host_api::resource::{Format, SubresourceRange, TextureAspect};
use gantry_host_api::{CommandListId, GpuError, HostGpu, TextureId};

use super::super::recording::{Recording, ReplayOpRef};
use crate::trace::record_left_out_subresource;

/// What one `CopyResource` copies: the mips and slices that both textures have.
pub(super) struct MipChain {
    pub(super) format: Format,
    pub(super) src: (TextureId, TextureAspect),
    pub(super) dst: (TextureId, TextureAspect),
    pub(super) mips: u32,
    pub(super) slices: u32,
}

/// Record the copies of `chain`, the extent of each mip from `extent_of`. Returns whether the
/// host took any of them.
///
/// The host refusing the first subresource fails the list. A later mip or slice that it refuses
/// is left out: the rest of the list is worth more than that one. Any other error, such as a lost
/// device, fails the list wherever it happens.
pub(super) fn record_mip_chain(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    chain: &MipChain,
    extent_of: impl Fn(u32) -> Extent3,
) -> bool {
    let copy_of = |mip: u32, base_layer: u32, layer_count: u32| {
        let side = |(texture, aspect): (TextureId, TextureAspect)| TextureSubresource {
            texture,
            subresource: SubresourceRange {
                aspect,
                base_mip: mip,
                mip_count: 1,
                base_layer,
                layer_count,
            },
            offset: Offset3::ZERO,
        };
        TextureCopy {
            src: side(chain.src),
            dst: side(chain.dst),
            extent: extent_of(mip),
        }
    };
    let mut copied = false;
    for mip in 0..chain.mips {
        // All slices of a mip in one call, and slice by slice only if the host refuses that.
        let whole = copy_of(mip, 0, chain.slices);
        match host.copy_texture(cmd, &whole) {
            Ok(()) => {
                rec.record_op_for("CopyResource", Ok(()), ReplayOpRef::CopyTexture(&whole));
                copied = true;
                continue;
            }
            Err(reason) if chain.slices > 1 && is_refusal(reason) => {}
            Err(reason) if mip > 0 && is_refusal(reason) => {
                record_left_out_subresource(chain.format, mip, 0, &reason);
                continue;
            }
            Err(reason) => {
                rec.record_op_for(
                    "CopyResource",
                    Err(reason),
                    ReplayOpRef::CopyTexture(&whole),
                );
                return copied;
            }
        }
        for slice in 0..chain.slices {
            let one = copy_of(mip, slice, 1);
            match host.copy_texture(cmd, &one) {
                Ok(()) => {
                    rec.record_op_for("CopyResource", Ok(()), ReplayOpRef::CopyTexture(&one));
                    copied = true;
                }
                Err(reason) if (mip, slice) != (0, 0) && is_refusal(reason) => {
                    record_left_out_subresource(chain.format, mip, slice, &reason);
                }
                Err(reason) => {
                    rec.record_op_for("CopyResource", Err(reason), ReplayOpRef::CopyTexture(&one));
                    return copied;
                }
            }
        }
    }
    copied
}

/// Whether the host turned the request itself down, as opposed to failing while doing it.
fn is_refusal(error: GpuError) -> bool {
    matches!(
        error,
        GpuError::InvalidArgument(_) | GpuError::Unsupported(_) | GpuError::OutOfRange
    )
}
