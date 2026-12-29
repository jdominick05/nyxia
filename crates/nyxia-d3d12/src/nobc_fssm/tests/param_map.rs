use std::collections::BTreeSet;

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::gfx10::{self, Fields, Operand};

use super::param_map::{
    PIXEL_TABLE_OFFSET, PRODUCER_TABLE_OFFSET, check_producer, check_stage_link, pixel_inputs,
    renumber_pixel_attributes,
};
use super::unpack::UnpackedFssm;
use crate::dxbc::{DxbcSignatureElement, parse_dxbc_container};
use crate::shader::ShaderBridgeError;

const CODE_OFF: usize = 0x2c0;

/// The linkage table that leaves a synthetic shader's numbering as it is, with its offset in
/// the header: a pixel shader's attribute `n` is parameter `n`, and a producer lists every
/// parameter it exports. The bytes are empty for code that has neither.
pub(crate) fn identity_linkage_table(isa_words: &[u32]) -> (usize, Vec<u8>) {
    let bytes: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = gfx10::decode(&bytes).unwrap_or_default();
    let mut attributes = BTreeSet::new();
    let mut parameters = BTreeSet::new();
    for inst in &decoded {
        match inst.fields(false) {
            Fields::Vintrp {
                attr: Operand::Attr { index, .. },
                ..
            } => {
                attributes.insert(index);
            }
            Fields::Valu(v) => {
                if let Some(&Operand::Attr { index, .. }) = v.src.first() {
                    attributes.insert(index);
                }
            }
            Fields::Exp {
                target: target @ 32..=63,
                ..
            } => {
                parameters.insert(target - 32);
            }
            _ => {}
        }
    }
    if attributes.is_empty() {
        let table = parameters.into_iter().flat_map(|p| [6, 0, p, 0, 0, 0]);
        (PRODUCER_TABLE_OFFSET, table.collect())
    } else {
        let table = attributes
            .into_iter()
            .flat_map(|a| [6, 0, 0xF, a, 0, 0, a, 2]);
        (PIXEL_TABLE_OFFSET, table.collect())
    }
}
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

/// `v_interp_p1ll_f16` / `v_interp_p2_f16`, the three-source forms.
const fn interp_f16(op: u32, vdst: u32, attr: u32, chan: u32, high: u32) -> [u32; 2] {
    let src0 = attr | (chan << 6) | (high << 8);
    [
        0xD400_0000 | (op << 16) | vdst,
        src0 | (0x100 << 9) | (0x102 << 18),
    ]
}

/// Position, clip distance, then user elements, as `(system value, register)`.
fn signature(elements: &[(u32, u32)]) -> Vec<DxbcSignatureElement> {
    elements
        .iter()
        .enumerate()
        .map(|(i, &(system_value_type, register))| DxbcSignatureElement {
            semantic_name: "S".to_owned(),
            semantic_index: u32::try_from(i).expect("index"),
            system_value_type,
            component_type: 3,
            register,
            mask: 0xF,
            read_write_mask: 0xF,
        })
        .collect()
}

fn image(stage: ShaderStage, table: usize, records: &[&[u8]], isa: &[u32]) -> UnpackedFssm {
    let mut raw = vec![0u8; CODE_OFF];
    let mut at = table;
    for record in records {
        raw[at..at + record.len()].copy_from_slice(record);
        at += record.len();
    }
    let isa: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    UnpackedFssm {
        stage: Some(stage),
        xbch_version: 3,
        fssm_version: 0x101,
        body_len: 0,
        section_count: 0,
        code_off: CODE_OFF,
        code_size: isa.len(),
        code_end: CODE_OFF + isa.len(),
        user_data: Vec::new(),
        table1: Vec::new(),
        raw,
        isa,
    }
}

fn pixel(records: &[[u8; 8]], isa: &[u32]) -> UnpackedFssm {
    let records: Vec<&[u8]> = records.iter().map(<[u8; 8]>::as_slice).collect();
    image(ShaderStage::Fragment, PIXEL_TABLE_OFFSET, &records, isa)
}

fn producer(stage: ShaderStage, records: &[[u8; 6]]) -> UnpackedFssm {
    let records: Vec<&[u8]> = records.iter().map(<[u8; 6]>::as_slice).collect();
    image(stage, PRODUCER_TABLE_OFFSET, &records, &[S_ENDPGM])
}

/// A pixel record: attribute `attr` from `register`, input slot `slot`.
const fn input(register: u8, attr: u8, slot: u8) -> [u8; 8] {
    [6, register, 0xF, attr, 0, 0, slot, 2]
}

const fn output(register: u8, parameter: u8) -> [u8; 6] {
    [6, register, parameter, 0, 0, 0]
}

fn words(isa: &[u8]) -> Vec<u32> {
    isa.chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().expect("word")))
        .collect()
}

fn reason<T: std::fmt::Debug>(result: Result<T, ShaderBridgeError>) -> &'static str {
    match result {
        Err(ShaderBridgeError::Malformed(msg) | ShaderBridgeError::Unsupported(msg)) => msg,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn parameters(image: &UnpackedFssm, signature: &[DxbcSignatureElement]) -> Vec<(u8, u8)> {
    pixel_inputs(image, signature)
        .expect("inputs")
        .iter()
        .map(|i| (i.attribute, i.parameter))
        .collect()
}

#[test]
fn the_slot_counts_a_declared_position_and_nothing_else_that_takes_no_parameter() {
    // Position declared before the input, read or not: the slot is one past the parameter.
    let ps = pixel(&[input(1, 0, 1)], &[S_ENDPGM]);
    assert_eq!(parameters(&ps, &signature(&[(1, 0), (0, 1)])), [(0, 0)]);
    // Declared after it, or not at all: the slot is the parameter.
    let ps = pixel(&[input(0, 0, 0)], &[S_ENDPGM]);
    assert_eq!(parameters(&ps, &signature(&[(0, 0), (1, 1)])), [(0, 0)]);
    assert_eq!(parameters(&ps, &signature(&[(0, 0)])), [(0, 0)]);
    // A clip distance takes a parameter, so it is counted by the slot like a user row.
    let ps = pixel(&[input(2, 0, 2)], &[S_ENDPGM]);
    assert_eq!(
        parameters(&ps, &signature(&[(1, 0), (2, 1), (0, 2)])),
        [(0, 1)]
    );
}

#[test]
fn a_slot_that_cannot_be_explained_is_refused() {
    // Another system value alone in front of the input.
    let ps = pixel(&[input(1, 0, 1)], &[S_ENDPGM]);
    assert_eq!(
        reason(pixel_inputs(&ps, &signature(&[(9, 0), (0, 1)]))),
        "NOBC FSSM pixel input slot is unexplained"
    );
    // A slot below the position it counts.
    let ps = pixel(&[input(1, 0, 0)], &[S_ENDPGM]);
    assert_eq!(
        reason(pixel_inputs(&ps, &signature(&[(1, 0), (0, 1)]))),
        "NOBC FSSM pixel input slot is unexplained"
    );
}

#[test]
fn broken_tables_are_refused() {
    let sig = signature(&[(0, 0)]);
    let table = "NOBC FSSM pixel input table is malformed";
    let ps = pixel(&[[9, 0, 0xF, 0, 0, 0, 0, 2]], &[S_ENDPGM]);
    assert_eq!(reason(pixel_inputs(&ps, &sig)), table);
    let ps = pixel(&[input(0, 0, 0), input(0, 0, 1)], &[S_ENDPGM]);
    assert_eq!(reason(pixel_inputs(&ps, &sig)), table);
    let ps = pixel(&[input(0, 32, 0)], &[S_ENDPGM]);
    assert_eq!(reason(pixel_inputs(&ps, &sig)), table);
    // A record behind the end of the table.
    let ps = pixel(&[input(0, 0, 0), [0; 8], input(0, 1, 1)], &[S_ENDPGM]);
    assert_eq!(reason(pixel_inputs(&ps, &sig)), table);
    let ps = pixel(&[input(0, 0, 3), input(0, 1, 3)], &[S_ENDPGM]);
    assert_eq!(
        reason(pixel_inputs(&ps, &sig)),
        "NOBC FSSM two pixel attributes take one parameter"
    );
}

#[test]
fn interpolation_instructions_move_to_their_parameters() {
    // Position in register 0, a clip distance in register 1 and unread rows between the two
    // that are read: attributes 0 and 1 are parameters 1 and 4. Both kinds of p1/p2 and the
    // flat mov move; the literal that looks like an interpolation stays.
    let literal = vintrp(0, 0, 1, 0, 0);
    let isa = [
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(2, 3, 1, 3, 2),
        0xBE80_03FF, // s_mov_b32 s0, literal
        literal,
        S_ENDPGM,
        vintrp(0, 0, 1, 0, 0), // data behind the code
    ];
    let mut ps = pixel(&[input(2, 0, 2), input(5, 1, 5)], &isa);
    let sig = signature(&[(1, 0), (2, 1), (0, 2), (0, 3), (0, 4), (0, 5)]);
    renumber_pixel_attributes(&mut ps, &sig).expect("renumber");
    assert_eq!(
        words(&ps.isa),
        [
            vintrp(0, 2, 1, 0, 0),
            vintrp(1, 2, 1, 0, 1),
            vintrp(2, 3, 4, 3, 2),
            0xBE80_03FF,
            literal,
            S_ENDPGM,
            vintrp(0, 0, 1, 0, 0),
        ]
    );
}

#[test]
fn packed_f16_forms_move_with_their_high_halves() {
    let p1 = interp_f16(0x342, 2, 0, 1, 1);
    let p2 = interp_f16(0x35A, 2, 0, 1, 1);
    let mut ps = pixel(&[input(0, 0, 7)], &[p1[0], p1[1], p2[0], p2[1], S_ENDPGM]);
    renumber_pixel_attributes(&mut ps, &signature(&[(0, 0)])).expect("renumber");
    let want_p1 = interp_f16(0x342, 2, 7, 1, 1);
    let want_p2 = interp_f16(0x35A, 2, 7, 1, 1);
    assert_eq!(
        words(&ps.isa),
        [want_p1[0], want_p1[1], want_p2[0], want_p2[1], S_ENDPGM]
    );
}

#[test]
fn an_attribute_without_a_record_is_refused_and_a_shader_without_attributes_needs_no_table() {
    let mut ps = pixel(&[], &[vintrp(2, 0, 0, 0, 2), S_ENDPGM]);
    assert_eq!(
        reason(renumber_pixel_attributes(&mut ps, &signature(&[(0, 0)]))),
        "NOBC FSSM pixel attribute has no input table entry"
    );
    let mut ps = pixel(&[], &[S_ENDPGM]);
    renumber_pixel_attributes(&mut ps, &[]).expect("nothing to map");
}

#[test]
fn one_pixel_shader_checks_each_producer_on_its_own() {
    let ps = pixel(&[input(1, 0, 1), input(3, 1, 3)], &[S_ENDPGM]);
    let sig = signature(&[(1, 0), (0, 1), (0, 2), (0, 3)]);
    let disagreement = "NOBC FSSM producer does not export a pixel input";
    for stage in [ShaderStage::Vertex, ShaderStage::Mesh] {
        let fits = producer(stage, &[output(1, 0), output(2, 1), output(3, 2)]);
        check_producer(&fits, &ps, &sig).expect("producer");
        // Register 3 went to another parameter than the pixel shader takes it from.
        let shifted = producer(stage, &[[7, 4, 0, 0, 0, 0], output(1, 1), output(3, 3)]);
        assert_eq!(reason(check_producer(&shifted, &ps, &sig)), disagreement);
        // No counterpart at all.
        let missing = producer(stage, &[output(1, 0)]);
        assert_eq!(reason(check_producer(&missing, &ps, &sig)), disagreement);
        let twice = producer(stage, &[output(1, 0), output(3, 0)]);
        assert_eq!(
            reason(check_producer(&twice, &ps, &sig)),
            "NOBC FSSM producer output table is malformed"
        );
    }
}

const DXIL_VS: &[u8] = include_bytes!("../../../tests/fixtures/tri_vs_6_0.dxil");
const FOREIGN: &str = "NOBC FSSM pixel inputs need a NOBC FSSM producer";

/// A NOBC pixel shader that takes `parameter` into register `register`.
fn pixel_container(register: u8, parameter: u8) -> Vec<u8> {
    let table = [6, register, 0xF, 0, 0, 0, parameter, 2];
    super::tests::build_synthetic_nobc_dxbc_with_table(
        ShaderStage::Fragment,
        &[S_ENDPGM],
        &[("COLOR", 0, 3, u32::from(register), 0xF, 0xF)],
        &[],
        (PIXEL_TABLE_OFFSET, &table),
        None,
    )
    .0
}

/// The register of the DXIL fixture's output that is not the position.
fn dxil_output_register() -> u8 {
    let outputs = parse_dxbc_container(DXIL_VS).expect("fixture").outputs;
    let user = outputs.iter().find(|e| e.system_value_type != 1);
    u8::try_from(user.expect("a user output").register).expect("register")
}

#[test]
fn a_dxil_producer_serves_inputs_that_take_the_parameter_of_their_register() {
    let register = dxil_output_register();
    check_stage_link(DXIL_VS, &pixel_container(register, register)).expect("same number");
}

#[test]
fn a_dxil_producer_is_refused_for_any_other_input() {
    let register = dxil_output_register();
    let refused = |producer: &[u8], pixel: Vec<u8>| reason(check_stage_link(producer, &pixel));
    // The parameter is not the register.
    assert_eq!(
        refused(DXIL_VS, pixel_container(register, register + 1)),
        FOREIGN
    );
    // The producer has no output at that register, or only the position.
    assert_eq!(refused(DXIL_VS, pixel_container(7, 7)), FOREIGN);
    assert_eq!(refused(DXIL_VS, pixel_container(0, 0)), FOREIGN);
    // No container at all.
    assert_eq!(
        refused(b"junk", pixel_container(register, register)),
        FOREIGN
    );
}
