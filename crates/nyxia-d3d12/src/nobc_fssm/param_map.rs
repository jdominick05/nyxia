//! Which parameter each pixel attribute takes.
//!
//! A console pixel shader numbers the attributes it interpolates `0..n`. Its producer numbers
//! the parameters it exports over everything it writes. The two numberings differ whenever the
//! producer writes something the pixel shader does not read, such as a clip distance or an
//! unused row. On the console the driver joins them from the two shader headers: the pixel
//! header states the input slot of each attribute, the producer header states the parameter of
//! each output register.
//!
//! Translation rewrites the attribute field of every interpolation instruction to the parameter
//! number before anything else reads the code, so widths, Locations and the producer's exports
//! all speak of parameters. A table that is missing or does not add up refuses the shader; the
//! attribute number is never taken for the parameter number.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Once;

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::gfx10::{self, Fields, Operand};
use gfx10_spv::ir;

use super::unpack::{UnpackedFssm, is_nobc_dxil, unpack_nobc_fssm};
use crate::dxbc::{DxbcSignatureElement, parse_dxbc_container};
use crate::shader::ShaderBridgeError;

/// The pixel header's table of inputs: `[tag, register, mask, attribute, 0, partner register,
/// slot, flags]`, ending at a record of zeros.
pub(super) const PIXEL_TABLE_OFFSET: usize = 0x138;
const PIXEL_RECORD_BYTES: usize = 8;
/// The producer header's table of parameters: `[tag, register, parameter, register of a packed
/// row, 0, flags]`, ending at a record of zeros.
pub(super) const PRODUCER_TABLE_OFFSET: usize = 0x1dc;
const PRODUCER_RECORD_BYTES: usize = 6;
/// The hardware has 32 parameters, and each table has room for that many records.
const MAX_PARAMS: usize = 32;

/// A user semantic, a clip distance and a cull distance. All three take a parameter.
const RECORD_TAGS: [u8; 3] = [6, 7, 8];
/// The bits of a pixel record's flags byte whose meaning the instructions confirm: read flat
/// with `v_interp_mov_f32` (`0x01`), interpolated (`0x02`), 16-bit (`0x08`) and holding high
/// halves (`0x10`). Translation takes all four from the instructions, so another bit is only
/// reported.
const KNOWN_PIXEL_FLAGS: u8 = 0x01 | 0x02 | 0x08 | 0x10;

const SV_POSITION: u32 = 1;
const SV_CLIP_DISTANCE: u32 = 2;
const SV_CULL_DISTANCE: u32 = 3;

const PIXEL_TABLE: &str = "NOBC FSSM pixel input table is malformed";
const PRODUCER_TABLE: &str = "NOBC FSSM producer output table is malformed";
const UNEXPLAINED_SLOT: &str = "NOBC FSSM pixel input slot is unexplained";
const UNLISTED_ATTRIBUTE: &str = "NOBC FSSM pixel attribute has no input table entry";
const SHARED_PARAMETER: &str = "NOBC FSSM two pixel attributes take one parameter";
const UNLISTED_ACCESS: &str = "NOBC FSSM parameter access is not an interpolation instruction";
const DISAGREEMENT: &str = "NOBC FSSM producer does not export a pixel input";
const FOREIGN_PRODUCER: &str = "NOBC FSSM pixel inputs need a NOBC FSSM producer";

/// The records of a header table. A header that ends before the table has none.
fn records<'a>(
    raw: &'a [u8],
    code_off: usize,
    offset: usize,
    size: usize,
    malformed: &'static str,
) -> Result<Vec<&'a [u8]>, ShaderBridgeError> {
    let header = &raw[..code_off.min(raw.len())];
    let Some(table) = header.get(offset..) else {
        return Ok(Vec::new());
    };
    let table = &table[..table.len().min(size * MAX_PARAMS)];
    let mut found = Vec::new();
    let mut chunks = table.chunks_exact(size);
    let mut ended = false;
    for record in chunks.by_ref() {
        if record.iter().all(|&b| b == 0) {
            ended = true;
            break;
        }
        if !RECORD_TAGS.contains(&record[0]) || record[4] != 0 {
            return Err(ShaderBridgeError::Malformed(malformed));
        }
        found.push(record);
    }
    // Nothing follows the end, and a table that fills the header without one is cut off.
    let rest_is_clear = chunks.all(|r| r.iter().all(|&b| b == 0));
    if !rest_is_clear || (!ended && found.len() < MAX_PARAMS) {
        return Err(ShaderBridgeError::Malformed(malformed));
    }
    Ok(found)
}

/// One pixel attribute and where it comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PixelInput {
    pub attribute: u8,
    pub register: u8,
    pub parameter: u8,
}

/// The pixel header's inputs with their parameters.
///
/// The slot counts the parameters in order, with `SV_Position` counted among them where the
/// pixel signature declares it, although it takes no parameter. Clip and cull distances take
/// one. No other system value has been seen in front of an input, so one that stands there
/// alone leaves the slot unexplained.
pub(super) fn pixel_inputs(
    unpacked: &UnpackedFssm,
    signature: &[DxbcSignatureElement],
) -> Result<Vec<PixelInput>, ShaderBridgeError> {
    let takes_parameter = |sv: u32| matches!(sv, 0 | SV_CLIP_DISTANCE | SV_CULL_DISTANCE);
    let parameter_registers: BTreeSet<u32> = signature
        .iter()
        .filter(|e| takes_parameter(e.system_value_type))
        .map(|e| e.register)
        .collect();
    let position: BTreeSet<u32> = signature
        .iter()
        .filter(|e| e.system_value_type == SV_POSITION)
        .map(|e| e.register)
        .collect();
    let mut inputs: Vec<PixelInput> = Vec::new();
    for record in records(
        &unpacked.raw,
        unpacked.code_off,
        PIXEL_TABLE_OFFSET,
        PIXEL_RECORD_BYTES,
        PIXEL_TABLE,
    )? {
        let (register, attribute, slot, flags) = (record[1], record[3], record[6], record[7]);
        if flags & !KNOWN_PIXEL_FLAGS != 0 {
            static REPORTED: Once = Once::new();
            REPORTED.call_once(|| {
                eprintln!("nyxia: NOBC FSSM pixel input has unexplained flags {flags:#04x}");
            });
        }
        let unexplained = signature.iter().any(|e| {
            e.register < u32::from(register)
                && !takes_parameter(e.system_value_type)
                && e.system_value_type != SV_POSITION
                && !parameter_registers.contains(&e.register)
        });
        if unexplained {
            return Err(ShaderBridgeError::Unsupported(UNEXPLAINED_SLOT));
        }
        let skipped = position.range(..u32::from(register)).count();
        let parameter = u8::try_from(skipped)
            .ok()
            .and_then(|skipped| slot.checked_sub(skipped))
            .filter(|&p| usize::from(p) < MAX_PARAMS)
            .ok_or(ShaderBridgeError::Unsupported(UNEXPLAINED_SLOT))?;
        if usize::from(attribute) >= MAX_PARAMS || inputs.iter().any(|i| i.attribute == attribute) {
            return Err(ShaderBridgeError::Malformed(PIXEL_TABLE));
        }
        if inputs.iter().any(|i| i.parameter == parameter) {
            return Err(ShaderBridgeError::Unsupported(SHARED_PARAMETER));
        }
        inputs.push(PixelInput {
            attribute,
            register,
            parameter,
        });
    }
    Ok(inputs)
}

/// The `(register, parameter)` pairs the producer header lists.
fn producer_outputs(unpacked: &UnpackedFssm) -> Result<BTreeSet<(u8, u8)>, ShaderBridgeError> {
    let mut parameters = BTreeSet::new();
    let mut outputs = BTreeSet::new();
    for record in records(
        &unpacked.raw,
        unpacked.code_off,
        PRODUCER_TABLE_OFFSET,
        PRODUCER_RECORD_BYTES,
        PRODUCER_TABLE,
    )? {
        let (register, parameter) = (record[1], record[2]);
        if usize::from(parameter) >= MAX_PARAMS || !parameters.insert(parameter) {
            return Err(ShaderBridgeError::Malformed(PRODUCER_TABLE));
        }
        outputs.insert((register, parameter));
    }
    Ok(outputs)
}

/// [`check_producer`] over the two containers of a pipeline. A pixel shader that is not NOBC
/// FSSM, or bytes that are no container at all, have no table to check.
pub(crate) fn check_stage_link(producer: &[u8], pixel: &[u8]) -> Result<(), ShaderBridgeError> {
    let Ok(pixel) = parse_dxbc_container(pixel) else {
        return Ok(());
    };
    let Some(pixel_dxil) = pixel.dxil_bytes.filter(|&d| is_nobc_dxil(d)) else {
        return Ok(());
    };
    let pixel_image = unpack_nobc_fssm(pixel_dxil)?;
    let inputs = pixel_inputs(&pixel_image, &pixel.inputs)?;
    if inputs.is_empty() {
        return Ok(());
    }
    let Ok(producer) = parse_dxbc_container(producer) else {
        return Err(ShaderBridgeError::Unsupported(FOREIGN_PRODUCER));
    };
    match producer.dxil_bytes {
        Some(dxil) if is_nobc_dxil(dxil) => {
            check_producer(&unpack_nobc_fssm(dxil)?, &pixel_image, &pixel.inputs)
        }
        Some(_) if exports_by_register(&producer.outputs, &inputs) => Ok(()),
        _ => Err(ShaderBridgeError::Unsupported(FOREIGN_PRODUCER)),
    }
}

/// A DXIL producer exports each register of its output signature at the Location of that number,
/// so it serves a pixel shader whose inputs all take the parameter of their own register.
fn exports_by_register(outputs: &[DxbcSignatureElement], inputs: &[PixelInput]) -> bool {
    inputs.iter().all(|input| {
        input.parameter == input.register
            && outputs.iter().any(|e| {
                e.register == u32::from(input.register) && e.system_value_type != SV_POSITION
            })
    })
}

/// Refuses a producer whose header does not have the parameter of each pixel input at that
/// input's register.
pub(super) fn check_producer(
    producer: &UnpackedFssm,
    pixel: &UnpackedFssm,
    pixel_signature: &[DxbcSignatureElement],
) -> Result<(), ShaderBridgeError> {
    let outputs = producer_outputs(producer)?;
    for input in pixel_inputs(pixel, pixel_signature)? {
        if !outputs.contains(&(input.register, input.parameter)) {
            return Err(ShaderBridgeError::Unsupported(DISAGREEMENT));
        }
    }
    Ok(())
}

/// Rewrites the attribute number of every reachable interpolation instruction of a pixel shader
/// to its parameter number. Other stages and pixel shaders that interpolate nothing are left as
/// they are. Words that are not such an instruction, among them literals and the data behind the
/// code, are never touched.
pub(super) fn renumber_pixel_attributes(
    unpacked: &mut UnpackedFssm,
    signature: &[DxbcSignatureElement],
) -> Result<(), ShaderBridgeError> {
    if unpacked.stage != Some(ShaderStage::Fragment) {
        return Ok(());
    }
    // Code that does not decode or build is left as it is: translation fails on the same bytes
    // and reports them.
    let Ok(decoded) = gfx10::decode(&unpacked.isa) else {
        return Ok(());
    };
    if !decoded
        .iter()
        .any(|inst| inst.name().is_some_and(|n| n.starts_with("v_interp_")))
    {
        return Ok(());
    }
    let Ok(wave64) = super::detect_wave64(&decoded) else {
        return Ok(());
    };
    let Ok(program) = ir::build(&unpacked.isa, wave64, 256) else {
        return Ok(());
    };
    // A block copied to give a loop one entry repeats its instructions, so patch by offset.
    let mut patches: BTreeMap<usize, (u32, u8)> = BTreeMap::new();
    for inst in program.blocks.iter().flat_map(|b| b.insts.iter()) {
        let (offset, shift, attribute) = match &inst.fields {
            Fields::Vintrp {
                attr: Operand::Attr { index, .. },
                ..
            } => (inst.machine.offset, 10, *index),
            Fields::Valu(v) => match v.src.first() {
                // The three-source forms name the attribute in the first source, in the second
                // word.
                Some(&Operand::Attr { index, .. }) => (inst.machine.offset + 4, 0, index),
                _ if inst.name().starts_with("v_interp_") => {
                    return Err(ShaderBridgeError::Unsupported(UNLISTED_ACCESS));
                }
                _ => continue,
            },
            _ if inst.name().starts_with("v_interp_") => {
                return Err(ShaderBridgeError::Unsupported(UNLISTED_ACCESS));
            }
            _ => continue,
        };
        patches.insert(offset, (shift, attribute));
    }
    let inputs = pixel_inputs(unpacked, signature)?;
    for (offset, (shift, attribute)) in patches {
        let parameter = inputs
            .iter()
            .find(|i| i.attribute == attribute)
            .ok_or(ShaderBridgeError::Unsupported(UNLISTED_ATTRIBUTE))?
            .parameter;
        let word = unpacked
            .isa
            .get_mut(offset..offset + 4)
            .ok_or(ShaderBridgeError::Malformed(
                "NOBC FSSM instruction offset out of bounds",
            ))?;
        let old = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        let new = old & !(0x3f << shift) | u32::from(parameter) << shift;
        word.copy_from_slice(&new.to_le_bytes());
    }
    Ok(())
}
