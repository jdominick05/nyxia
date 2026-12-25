use super::consts::{
    ADDR_LOGICAL, ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_GLSL450, OP_MEMORY_MODEL, SPIRV_MAGIC,
    SPIRV_VERSION_1_6,
};

pub(crate) struct SpvBuilder {
    pub(crate) next_id: u32,
    pub(crate) caps: Vec<u32>,
    pub(crate) exts: Vec<u32>,
    pub(crate) ext_imports: Vec<u32>,
    pub(crate) entry_points: Vec<u32>,
    pub(crate) exec_modes: Vec<u32>,
    pub(crate) decorations: Vec<u32>,
    pub(crate) types_consts: Vec<u32>,
    pub(crate) body: Vec<u32>,
}

impl SpvBuilder {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            ext_imports: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            body: Vec::new(),
        }
    }

    pub(crate) fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(crate) fn emit(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let wc = (1 + operands.len()) as u32;
        buf.push((wc << 16) | u32::from(opcode));
        buf.extend_from_slice(operands);
    }

    pub(crate) fn emit_str(
        buf: &mut Vec<u32>,
        opcode: u16,
        prefix: &[u32],
        s: &str,
        suffix: &[u32],
    ) {
        let bytes = s.as_bytes();
        let word_count = (bytes.len() + 1).div_ceil(4);
        let mut str_words = vec![0u32; word_count];
        for (i, &b) in bytes.iter().enumerate() {
            str_words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        let total = 1 + prefix.len() + str_words.len() + suffix.len();
        buf.push(((total as u32) << 16) | u32::from(opcode));
        buf.extend_from_slice(prefix);
        buf.extend_from_slice(&str_words);
        buf.extend_from_slice(suffix);
    }

    pub(crate) fn finish(self, use_psb64: bool) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.caps.len()
                + self.exts.len()
                + self.ext_imports.len()
                + 3
                + self.entry_points.len()
                + self.exec_modes.len()
                + self.decorations.len()
                + self.types_consts.len()
                + self.body.len(),
        );
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_6);
        words.push(0);
        words.push(self.next_id);
        words.push(0);
        words.extend_from_slice(&self.caps);
        words.extend_from_slice(&self.exts);
        words.extend_from_slice(&self.ext_imports);
        let addr_model = if use_psb64 {
            ADDR_PHYSICAL_STORAGE_BUFFER64
        } else {
            ADDR_LOGICAL
        };
        Self::emit(&mut words, OP_MEMORY_MODEL, &[addr_model, MEM_GLSL450]);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.body);
        words
    }
}
