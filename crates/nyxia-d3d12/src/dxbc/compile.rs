use gantry_host_api::pipeline::ShaderStage;

use crate::root_sig::NyrsRootSignature;
use crate::shader::{CompiledSpirv, ShaderBridgeError};

use super::consts::DXBC_MAGIC;
use super::container::parse_dxbc_container;
use super::decode::parse_sm_program;
use super::emit::emit_spirv;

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
}

#[cfg(test)]
pub(crate) fn reset_infer_param_widths_calls() {
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn infer_param_widths_calls() -> usize {
    INFER_DXBC_PARAM_WIDTHS_CALLS.with(std::cell::Cell::get)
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
        return crate::nobc_fssm::infer_nobc_fssm_param_widths(dxil_bytes, expected_stage);
    }
    Ok(crate::shader::ParamWidthsSpec::default())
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
            return crate::nobc_fssm::compile_nobc_fssm_to_spirv_with_options_meta(
                &container,
                dxil_bytes,
                expected_stage,
                root_sig,
                options,
            );
        }
        return crate::dxil::compile_dxil_to_spirv_with_container(
            &container,
            dxil_bytes,
            expected_stage,
            root_sig,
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
