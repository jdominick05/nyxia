use gantry_host_api::pipeline::ShaderStage;

use crate::root_sig::NyrsRootSignature;
use crate::shader::{CompiledSpirv, ShaderBridgeError};

use super::consts::DXBC_MAGIC;
use super::container::parse_dxbc_container;
use super::decode::parse_sm_program;
use super::emit::emit_spirv;

/// Classify a DXBC (`b"DXBC"`) blob into its effective [`crate::shader::TranslatorBucket`].
///
/// Fails closed to [`crate::shader::TranslatorBucket::Dxbc`] when the container cannot be parsed
/// so classification matches [`compile_dxbc_to_spirv_with_root_options_meta`].
pub(crate) fn classify_dxbc_bucket(bytes: &[u8]) -> crate::shader::TranslatorBucket {
    let Ok(container) = parse_dxbc_container(bytes) else {
        return crate::shader::TranslatorBucket::Dxbc;
    };
    if let Some(dxil_bytes) = container.dxil_bytes {
        if crate::nobc_fssm::is_nobc_dxil(dxil_bytes) {
            return crate::shader::TranslatorBucket::NobcFssm;
        }
        return crate::shader::TranslatorBucket::Dxil;
    }
    crate::shader::TranslatorBucket::Dxbc
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words.
pub fn compile_dxbc_to_spirv(
    bytes: &[u8],
    expected_stage: ShaderStage,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root(bytes, expected_stage, None)
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words
/// using an explicit [`NyrsRootSignature`] for Gantry `RootBlock` layout.
pub fn compile_dxbc_to_spirv_with_root(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root_meta(bytes, expected_stage, root_sig).map(|c| c.words)
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words
/// and optional required subgroup size / inline static sampler metadata using an
/// explicit [`NyrsRootSignature`].
pub fn compile_dxbc_to_spirv_with_root_meta(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    compile_dxbc_to_spirv_with_root_options_meta(
        bytes,
        expected_stage,
        root_sig,
        crate::shader::ShaderCompileOptions::default(),
    )
}

#[cfg(test)]
thread_local! {
    static INFER_DXBC_PARAM_WIDTHS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DXBC_BVH_SCAN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_infer_param_widths_calls() {
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn infer_param_widths_calls() -> usize {
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reset_dxbc_bvh_scan_calls() {
    DXBC_BVH_SCAN_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn dxbc_bvh_scan_calls() -> usize {
    DXBC_BVH_SCAN_CALLS.with(std::cell::Cell::get)
}

/// Infer the canonical [`crate::shader::ParamWidthsSpec`] for a DXBC shader
/// container carrying an `NOBC`/`FSSM` payload without running IR build or
/// SPIR-V emission. Non-`NOBC` containers return `ParamWidthsSpec::default()`.
pub(crate) fn infer_dxbc_param_widths(
    bytes: &[u8],
    expected_stage: ShaderStage,
) -> Result<crate::shader::ParamWidthsSpec, ShaderBridgeError> {
    #[cfg(test)]
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(|c| c.set(c.get() + 1));

    if bytes.len() < 4 || bytes[..4] != DXBC_MAGIC {
        return Ok(crate::shader::ParamWidthsSpec::default());
    }
    let container = parse_dxbc_container(bytes)?;
    if let Some(dxil_bytes) = container.dxil_bytes
        && crate::nobc_fssm::is_nobc_dxil(dxil_bytes)
    {
        return crate::nobc_fssm::infer_nobc_fssm_param_widths(
            dxil_bytes,
            &container.inputs,
            expected_stage,
        );
    }
    Ok(crate::shader::ParamWidthsSpec::default())
}

/// Returns whether a compute DXBC container may execute
/// `image_bvh_intersect_ray` or `image_bvh64_intersect_ray` without running IR
/// build or SPIR-V emission.
///
/// Non-compute stages and valid non-`NOBC` containers (real DXIL or SM4/5)
/// return `false`. Any container parse, DXIL header parse, `XBCH`/FSSM unpack,
/// stage mismatch, or GFX10 decode error fails closed and returns `true` so
/// callers preserve conservative cache salting.
pub(crate) fn dxbc_compute_may_use_bvh(bytes: &[u8], expected_stage: ShaderStage) -> bool {
    #[cfg(test)]
    DXBC_BVH_SCAN_CALLS.with(|c| c.set(c.get() + 1));

    if expected_stage != ShaderStage::Compute {
        return false;
    }
    let Ok(container) = parse_dxbc_container(bytes) else {
        return true;
    };
    if let Some(dxil_bytes) = container.dxil_bytes {
        let Ok((_, bitcode)) = crate::dxil::parse_dxil_program_header_raw(dxil_bytes) else {
            return true;
        };
        if bitcode.starts_with(&crate::nobc_fssm::NOBC_MAGIC) {
            return crate::nobc_fssm::nobc_fssm_compute_uses_bvh(dxil_bytes, expected_stage)
                .unwrap_or(true);
        }
        return false;
    }
    if container.has_dxil || container.shader_bytes.is_none() {
        return true;
    }
    false
}

/// Compile a DXBC (`b"DXBC"`) shader container into Vulkan 1.3 SPIR-V 1.6 words
/// and optional required subgroup size / inline static sampler metadata using an
/// explicit [`NyrsRootSignature`] and [`crate::shader::ShaderCompileOptions`].
pub fn compile_dxbc_to_spirv_with_root_options_meta(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    options: crate::shader::ShaderCompileOptions,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    let container = parse_dxbc_container(bytes)?;
    if let Some(dxil_bytes) = container.dxil_bytes {
        if crate::nobc_fssm::is_nobc_dxil(dxil_bytes) {
            return crate::nobc_fssm::compile_nobc_fssm_to_spirv_tagged(
                &container,
                dxil_bytes,
                expected_stage,
                root_sig,
                options,
                options
                    .bvh_telemetry
                    .then(|| crate::rt_control::shader_sample_tag(bytes)),
            );
        }
        return crate::dxil::compile_dxil_to_spirv_with_container_options(
            &container,
            dxil_bytes,
            expected_stage,
            root_sig,
            options
                .bvh_telemetry
                .then(|| crate::rt_control::shader_sample_tag(bytes)),
        );
    }
    if container.has_dxil && container.shader_bytes.is_none() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "DXBC container holds DXIL (SM 6.x LLVM bitcode); SM4/5 DXBC bytecode is required",
        ));
    }
    let shdr_bytes = container.shader_bytes.ok_or(ShaderBridgeError::Malformed(
        "DXBC container missing SHEX/SHDR chunk",
    ))?;
    let prog = parse_sm_program(shdr_bytes)?;
    if prog.stage != expected_stage {
        return Err(ShaderBridgeError::Malformed(
            "DXBC shader stage does not match pipeline stage",
        ));
    }

    emit_spirv(&container, &prog, root_sig).map(CompiledSpirv::without_subgroup_size)
}
