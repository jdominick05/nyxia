use crate::shader::ShaderBridgeError;

// ---------------------------------------------------------------------------
// Clean-room LLVM 3.7 Bitcode Stream Reader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(super) enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Clone, Debug)]
pub(super) struct Abbrev {
    pub(super) ops: Vec<AbbrevOp>,
}

pub(super) struct BitReader<'a> {
    bytes: &'a [u8],
    pub(super) bit_pos: usize,
    pub(super) total_bits: usize,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Result<Self, ShaderBridgeError> {
        let total_bits = bytes
            .len()
            .checked_mul(8)
            .ok_or(ShaderBridgeError::Malformed("bitcode length overflow"))?;
        Ok(Self {
            bytes,
            bit_pos: 0,
            total_bits,
        })
    }

    pub(super) fn read_bits(&mut self, width: u32) -> Result<u64, ShaderBridgeError> {
        if width == 0 {
            return Ok(0);
        }
        if width > 64 {
            return Err(ShaderBridgeError::Malformed("bit read width > 64"));
        }
        let end = self
            .bit_pos
            .checked_add(width as usize)
            .ok_or(ShaderBridgeError::Malformed("bit position overflow"))?;
        if end > self.total_bits {
            return Err(ShaderBridgeError::Malformed(
                "unexpected end of bitcode stream",
            ));
        }
        let mut val = 0u64;
        for i in 0..width as usize {
            let bp = self.bit_pos + i;
            let bit = (self.bytes[bp / 8] >> (bp % 8)) & 1;
            val |= u64::from(bit) << i;
        }
        self.bit_pos = end;
        Ok(val)
    }

    pub(super) fn read_vbr(&mut self, width: u32) -> Result<u64, ShaderBridgeError> {
        if !(2..=32).contains(&width) {
            return Err(ShaderBridgeError::Malformed("invalid VBR width"));
        }
        let mask = (1u64 << (width - 1)) - 1;
        let cont_bit = 1u64 << (width - 1);
        let mut val = 0u64;
        let mut shift = 0u32;
        for _ in 0..14 {
            let chunk = self.read_bits(width)?;
            let payload = chunk & mask;
            if shift >= 64 {
                if payload != 0 {
                    return Err(ShaderBridgeError::Malformed("VBR integer too wide"));
                }
            } else {
                if shift > 0 && (payload >> (64 - shift)) != 0 {
                    return Err(ShaderBridgeError::Malformed("VBR integer too wide"));
                }
                val |= payload << shift;
            }
            if (chunk & cont_bit) == 0 {
                return Ok(val);
            }
            shift = shift.saturating_add(width - 1);
        }
        Err(ShaderBridgeError::Malformed("VBR integer too wide"))
    }

    pub(super) fn align_32(&mut self) -> Result<(), ShaderBridgeError> {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            let next = self
                .bit_pos
                .checked_add(32 - rem)
                .ok_or(ShaderBridgeError::Malformed("bit alignment overflow"))?;
            if next > self.total_bits {
                return Err(ShaderBridgeError::Malformed("truncated bitcode alignment"));
            }
            self.bit_pos = next;
        }
        Ok(())
    }

    fn read_char6(&mut self) -> Result<u64, ShaderBridgeError> {
        let v = self.read_bits(6)? as u8;
        let ch = match v {
            0..=25 => b'a' + v,
            26..=51 => b'A' + (v - 26),
            52..=61 => b'0' + (v - 52),
            62 => b'.',
            63 => b'_',
            _ => return Err(ShaderBridgeError::Malformed("invalid Char6 encoding")),
        };
        Ok(u64::from(ch))
    }
}

pub(super) fn decode_sign_rotated(v: u64) -> i64 {
    if (v & 1) == 0 {
        (v >> 1) as i64
    } else if v == 1 {
        i64::MIN
    } else {
        -((v >> 1) as i64)
    }
}

pub(super) fn parse_abbrev_op(
    r: &mut BitReader<'_>,
    is_elem: bool,
) -> Result<AbbrevOp, ShaderBridgeError> {
    let is_literal = r.read_bits(1)?;
    if is_literal == 1 {
        return Ok(AbbrevOp::Literal(r.read_vbr(8)?));
    }
    let enc = r.read_bits(3)?;
    match enc {
        1 => {
            let w = r.read_vbr(5)? as u32;
            if w > 64 {
                return Err(ShaderBridgeError::Malformed("abbrev Fixed width > 64"));
            }
            Ok(AbbrevOp::Fixed(w))
        }
        2 => {
            let w = r.read_vbr(5)? as u32;
            if !(2..=32).contains(&w) {
                return Err(ShaderBridgeError::Malformed("abbrev VBR width invalid"));
            }
            Ok(AbbrevOp::Vbr(w))
        }
        3 => {
            if is_elem {
                return Err(ShaderBridgeError::Malformed("nested array in abbrev"));
            }
            let elem = parse_abbrev_op(r, true)?;
            Ok(AbbrevOp::Array(Box::new(elem)))
        }
        4 => Ok(AbbrevOp::Char6),
        5 => {
            if is_elem {
                return Err(ShaderBridgeError::Malformed("blob inside array abbrev"));
            }
            Ok(AbbrevOp::Blob)
        }
        _ => Err(ShaderBridgeError::Malformed("unknown abbrev encoding")),
    }
}

fn read_abbrev_scalar(r: &mut BitReader<'_>, op: &AbbrevOp) -> Result<u64, ShaderBridgeError> {
    match op {
        AbbrevOp::Literal(v) => Ok(*v),
        AbbrevOp::Fixed(w) => r.read_bits(*w),
        AbbrevOp::Vbr(w) => r.read_vbr(*w),
        AbbrevOp::Char6 => r.read_char6(),
        AbbrevOp::Array(_) | AbbrevOp::Blob => {
            Err(ShaderBridgeError::Malformed("unexpected array/blob scalar"))
        }
    }
}

pub(super) fn decode_abbrev_record(
    r: &mut BitReader<'_>,
    abbrev: &Abbrev,
) -> Result<(u64, Vec<u64>), ShaderBridgeError> {
    let mut vals = Vec::with_capacity(abbrev.ops.len());
    for (idx, op) in abbrev.ops.iter().enumerate() {
        match op {
            AbbrevOp::Array(elem) => {
                if idx + 1 != abbrev.ops.len() {
                    return Err(ShaderBridgeError::Malformed("array not last in abbrev"));
                }
                let len = r.read_vbr(6)? as usize;
                if len > 65536 {
                    return Err(ShaderBridgeError::Malformed("abbrev array too large"));
                }
                for _ in 0..len {
                    vals.push(read_abbrev_scalar(r, elem)?);
                }
            }
            AbbrevOp::Blob => {
                if idx + 1 != abbrev.ops.len() {
                    return Err(ShaderBridgeError::Malformed("blob not last in abbrev"));
                }
                let len = r.read_vbr(6)? as usize;
                r.align_32()?;
                if len > 1_048_576 {
                    return Err(ShaderBridgeError::Malformed("abbrev blob too large"));
                }
                for _ in 0..len {
                    vals.push(r.read_bits(8)?);
                }
                r.align_32()?;
            }
            _ => vals.push(read_abbrev_scalar(r, op)?),
        }
    }
    if vals.is_empty() {
        return Err(ShaderBridgeError::Malformed("empty abbrev record"));
    }
    let code = vals.remove(0);
    Ok((code, vals))
}

pub(super) struct BlockFrame {
    pub(super) block_id: u32,
    pub(super) abbrev_width: u32,
    pub(super) end_bit: usize,
    pub(super) abbrevs: Vec<Abbrev>,
    pub(super) current_setbid: u32,
}
