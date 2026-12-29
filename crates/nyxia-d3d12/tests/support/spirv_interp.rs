//! Runs one invocation of a compute shader on the CPU, with physical storage buffer memory held as
//! a map of words. It knows the operations Gantry's software traversal and the address rewrite
//! emit, and panics on anything else. Adapted from the interpreter in Gantry's BVH tests.

use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug)]
enum Val {
    Bool(bool),
    /// Value and width in bits.
    Bits(u64, u32),
    Comp(Vec<Val>),
    Ptr(Ptr),
}

impl Val {
    fn u64(&self) -> u64 {
        match self {
            Val::Bits(v, _) => *v,
            other => panic!("expected a number, got {other:?}"),
        }
    }

    fn u32(&self) -> u32 {
        self.u64() as u32
    }

    fn f32(&self) -> f32 {
        f32::from_bits(self.u32())
    }

    fn bool(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            other => panic!("expected a bool, got {other:?}"),
        }
    }

    fn parts(&self) -> &[Val] {
        match self {
            Val::Comp(parts) => parts,
            other => panic!("expected a composite, got {other:?}"),
        }
    }
}

#[derive(Clone, Debug)]
enum Ptr {
    Push(Vec<u32>),
    LocalId,
    Phys(u64),
    Scratch(u32, Option<u32>),
    Private(u32),
}

#[derive(Clone, Debug)]
enum Type {
    Bool,
    Int(u32),
    Float,
    Vector(u32, u32),
    Other,
}

struct Module {
    insts: Vec<(u32, Vec<u32>)>,
    types: HashMap<u32, Type>,
    /// Pointee of each pointer type.
    pointees: HashMap<u32, u32>,
    globals: HashMap<u32, Val>,
    member_offsets: HashMap<u32, u32>,
    push_struct: u32,
    functions: HashMap<u32, usize>,
}

struct Machine<'a> {
    push: &'a [u32],
    memory: &'a mut BTreeMap<u64, u32>,
    loaded: Vec<u64>,
    private: HashMap<u32, u32>,
    scratch: HashMap<(u32, u32), u32>,
    steps: u32,
}

fn mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

impl Module {
    fn width(&self, ty: u32) -> u32 {
        match self.types[&ty] {
            Type::Int(w) => w,
            _ => 32,
        }
    }

    fn zero(&self, ty: u32) -> Val {
        match self.types.get(&ty) {
            Some(Type::Bool) => Val::Bool(false),
            Some(Type::Vector(elem, n)) => Val::Comp(vec![self.zero(*elem); *n as usize]),
            _ => Val::Bits(0, self.width(ty)),
        }
    }

    fn parse(words: &[u32]) -> (Self, u32) {
        assert_eq!(words[0], 0x0723_0203);
        let mut insts = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            insts.push((words[at] & 0xFFFF, words[at + 1..at + count].to_vec()));
            at += count;
        }
        let mut m = Module {
            insts: Vec::new(),
            types: HashMap::new(),
            pointees: HashMap::new(),
            globals: HashMap::new(),
            member_offsets: HashMap::new(),
            push_struct: 0,
            functions: HashMap::new(),
        };
        let mut offsets = HashMap::new();
        let mut entry = 0;
        let mut in_function = false;
        for (idx, (op, a)) in insts.iter().enumerate() {
            match *op {
                15 => entry = a[1],
                19 | 30 | 33 => _ = m.types.insert(a[0], Type::Other),
                20 => _ = m.types.insert(a[0], Type::Bool),
                21 => _ = m.types.insert(a[0], Type::Int(a[1])),
                22 => _ = m.types.insert(a[0], Type::Float),
                23 => _ = m.types.insert(a[0], Type::Vector(a[1], a[2])),
                32 => {
                    m.types.insert(a[0], Type::Other);
                    m.pointees.insert(a[0], a[2]);
                }
                1 if !in_function => {
                    let v = m.zero(a[0]);
                    m.globals.insert(a[1], v);
                }
                41 => _ = m.globals.insert(a[1], Val::Bool(true)),
                42 => _ = m.globals.insert(a[1], Val::Bool(false)),
                43 => {
                    let width = m.width(a[0]);
                    let value = if width == 64 {
                        u64::from(a[2]) | (u64::from(a[3]) << 32)
                    } else {
                        u64::from(a[2])
                    };
                    m.globals.insert(a[1], Val::Bits(value, width));
                }
                44 => {
                    let parts = a[2..].iter().map(|id| m.globals[id].clone()).collect();
                    m.globals.insert(a[1], Val::Comp(parts));
                }
                72 if a[2] == 35 => _ = offsets.insert((a[0], a[1]), a[3]),
                59 if !in_function => {
                    let ptr = match a[2] {
                        9 => {
                            m.push_struct = m.pointees[&a[0]];
                            Ptr::Push(Vec::new())
                        }
                        1 => Ptr::LocalId,
                        6 => Ptr::Private(a[1]),
                        other => panic!("unsupported storage class {other}"),
                    };
                    m.globals.insert(a[1], Val::Ptr(ptr));
                }
                54 => {
                    in_function = true;
                    m.functions.insert(a[1], idx);
                }
                _ => {}
            }
        }
        m.member_offsets = offsets
            .into_iter()
            .filter(|((ty, _), _)| *ty == m.push_struct)
            .map(|((_, member), offset)| (member, offset))
            .collect();
        m.insts = insts;
        (m, entry)
    }
}

/// Run one invocation. Returns every physical address a word was loaded from.
pub fn run(words: &[u32], push: &[u32], memory: &mut BTreeMap<u64, u32>) -> Vec<u64> {
    let (module, entry) = Module::parse(words);
    let mut machine = Machine {
        push,
        memory,
        loaded: Vec::new(),
        private: HashMap::new(),
        scratch: HashMap::new(),
        steps: 0,
    };
    machine.call(&module, entry, &[]);
    machine.loaded
}

impl Machine<'_> {
    fn load_word(&mut self, address: u64) -> u32 {
        self.loaded.push(address);
        self.memory.get(&address).copied().unwrap_or(0)
    }

    fn load(&mut self, m: &Module, ptr: &Ptr, ty: u32) -> Val {
        let vector = |n: u32, word: &mut dyn FnMut(u32) -> u32| {
            Val::Comp((0..n).map(|i| Val::Bits(u64::from(word(i)), 32)).collect())
        };
        match ptr {
            Ptr::LocalId => vector(3, &mut |_| 0),
            Ptr::Push(path) => {
                let dword = m.member_offsets[&path[0]] / 4 + path.get(1).copied().unwrap_or(0);
                match m.types[&ty] {
                    Type::Vector(_, n) => vector(n, &mut |i| self.push[(dword + i) as usize]),
                    _ => Val::Bits(u64::from(self.push[dword as usize]), 32),
                }
            }
            Ptr::Phys(address) => match m.types[&ty] {
                Type::Vector(_, n) => {
                    vector(n, &mut |i| self.load_word(address + 4 * u64::from(i)))
                }
                Type::Int(64) => {
                    let lo = self.load_word(*address);
                    let hi = self.load_word(address + 4);
                    Val::Bits(u64::from(lo) | (u64::from(hi) << 32), 64)
                }
                _ => Val::Bits(u64::from(self.load_word(*address)), 32),
            },
            Ptr::Scratch(var, Some(i)) => Val::Bits(
                u64::from(self.scratch.get(&(*var, *i)).copied().unwrap_or(0)),
                32,
            ),
            Ptr::Scratch(_, None) => panic!("load of a whole array"),
            Ptr::Private(var) => {
                Val::Bits(u64::from(self.private.get(var).copied().unwrap_or(0)), 32)
            }
        }
    }

    fn store(&mut self, ptr: &Ptr, value: &Val) {
        match ptr {
            Ptr::Phys(address) => match value {
                Val::Comp(parts) => {
                    for (i, part) in (0u64..).zip(parts) {
                        self.memory.insert(address + 4 * i, part.u32());
                    }
                }
                Val::Bits(v, 64) => {
                    self.memory.insert(*address, *v as u32);
                    self.memory.insert(address + 4, (*v >> 32) as u32);
                }
                v => {
                    self.memory.insert(*address, v.u32());
                }
            },
            Ptr::Scratch(var, Some(i)) => {
                self.scratch.insert((*var, *i), value.u32());
            }
            Ptr::Private(var) => {
                self.private.insert(*var, value.u32());
            }
            other => panic!("store through {other:?}"),
        }
    }

    fn call(&mut self, m: &Module, function: u32, args: &[Val]) -> Option<Val> {
        let mut regs = m.globals.clone();
        let mut pc = m.functions[&function] + 1;
        for arg in args {
            assert_eq!(m.insts[pc].0, 55);
            regs.insert(m.insts[pc].1[1], arg.clone());
            pc += 1;
        }
        let blocks: HashMap<u32, usize> = m.insts[pc..]
            .iter()
            .take_while(|(op, _)| *op != 56)
            .enumerate()
            .filter(|(_, (op, _))| *op == 248)
            .map(|(i, (_, a))| (a[0], pc + i))
            .collect();
        let mut block = m.insts[pc].1[0];
        pc += 1;

        loop {
            self.steps += 1;
            assert!(self.steps < 2_000_000, "the shader did not finish");
            let (op, a) = &m.insts[pc];
            let op = *op;
            let get = |i: usize, regs: &HashMap<u32, Val>| -> Val { regs[&a[i]].clone() };
            let result = match op {
                1 => Some(m.zero(a[0])),
                12 => Some(Val::Bits(
                    u64::from(match a[3] {
                        38 => get(4, &regs).u32().min(get(5, &regs).u32()),
                        41 => get(4, &regs).u32().max(get(5, &regs).u32()),
                        other => panic!("unsupported GLSL instruction {other}"),
                    }),
                    32,
                )),
                57 => {
                    let args: Vec<Val> = a[3..].iter().map(|id| regs[id].clone()).collect();
                    self.call(m, a[2], &args)
                }
                59 => Some(Val::Ptr(Ptr::Scratch(a[1], None))),
                61 => {
                    let Val::Ptr(ptr) = get(2, &regs) else {
                        panic!("load of a non-pointer");
                    };
                    Some(self.load(m, &ptr, a[0]))
                }
                62 => {
                    let Val::Ptr(ptr) = get(0, &regs) else {
                        panic!("store to a non-pointer");
                    };
                    let value = get(1, &regs);
                    self.store(&ptr, &value);
                    None
                }
                65 => Some(Val::Ptr(match get(2, &regs) {
                    Val::Ptr(Ptr::Push(mut path)) => {
                        path.extend(a[3..].iter().map(|id| regs[id].u32()));
                        Ptr::Push(path)
                    }
                    Val::Ptr(Ptr::Scratch(var, None)) => {
                        Ptr::Scratch(var, Some(get(3, &regs).u32()))
                    }
                    other => panic!("access chain into {other:?}"),
                })),
                80 => Some(Val::Comp(
                    a[2..].iter().map(|id| regs[id].clone()).collect(),
                )),
                81 => {
                    let mut value = get(2, &regs);
                    for &index in &a[3..] {
                        value = value.parts()[index as usize].clone();
                    }
                    Some(value)
                }
                83 => Some(get(2, &regs)),
                112 => Some(Val::Bits(
                    u64::from((get(2, &regs).u32() as f32).to_bits()),
                    32,
                )),
                113 => {
                    let w = m.width(a[0]);
                    Some(Val::Bits(get(2, &regs).u64() & mask(w), w))
                }
                114 => {
                    let w = m.width(a[0]);
                    let v = get(2, &regs).u32() as i32 as i64 as u64;
                    Some(Val::Bits(v & mask(w), w))
                }
                120 => Some(Val::Ptr(Ptr::Phys(get(2, &regs).u64()))),
                // OpBitcast between two 32-bit words and a 64-bit integer or a physical pointer, or of
                // the same shape.
                124 => Some(match (get(2, &regs), &m.types[&a[0]]) {
                    (Val::Comp(parts), _) if m.pointees.contains_key(&a[0]) => {
                        Val::Ptr(Ptr::Phys(parts[0].u64() | (parts[1].u64() << 32)))
                    }
                    (Val::Comp(parts), Type::Int(64)) => {
                        Val::Bits(parts[0].u64() | (parts[1].u64() << 32), 64)
                    }
                    (Val::Bits(v, 64), Type::Vector(..)) => {
                        Val::Comp(vec![Val::Bits(v & mask(32), 32), Val::Bits(v >> 32, 32)])
                    }
                    (value, _) => value,
                }),
                128 | 130 | 132 | 137 | 194..=199 => {
                    let w = m.width(a[0]);
                    let (x, y) = (get(2, &regs).u64(), get(3, &regs).u64());
                    let v = match op {
                        128 => x.wrapping_add(y),
                        130 => x.wrapping_sub(y),
                        132 => x.wrapping_mul(y),
                        137 => x % y,
                        194 => x.checked_shr(y as u32).unwrap_or(0),
                        195 => {
                            let shift = (y as u32).min(w - 1);
                            let signed = if w == 64 {
                                x as i64
                            } else {
                                i64::from(x as u32 as i32)
                            };
                            (signed >> shift) as u64
                        }
                        196 => x.checked_shl(y as u32).unwrap_or(0),
                        197 => x | y,
                        198 => x ^ y,
                        _ => x & y,
                    };
                    Some(Val::Bits(v & mask(w), w))
                }
                129 | 131 | 133 => {
                    let (x, y) = (get(2, &regs).f32(), get(3, &regs).f32());
                    let v = match op {
                        129 => x + y,
                        131 => x - y,
                        _ => x * y,
                    };
                    Some(Val::Bits(u64::from(v.to_bits()), 32))
                }
                // OpIAddCarry and OpISubBorrow.
                149 | 150 => {
                    let (x, y) = (get(2, &regs).u32(), get(3, &regs).u32());
                    let (v, carry) = if op == 149 {
                        x.overflowing_add(y)
                    } else {
                        x.overflowing_sub(y)
                    };
                    Some(Val::Comp(vec![
                        Val::Bits(u64::from(v), 32),
                        Val::Bits(u64::from(carry), 32),
                    ]))
                }
                165 => Some(Val::Bool(get(2, &regs).bool() != get(3, &regs).bool())),
                166 => Some(Val::Bool(get(2, &regs).bool() || get(3, &regs).bool())),
                167 => Some(Val::Bool(get(2, &regs).bool() && get(3, &regs).bool())),
                168 => Some(Val::Bool(!get(2, &regs).bool())),
                169 => Some(if get(2, &regs).bool() {
                    get(3, &regs)
                } else {
                    get(4, &regs)
                }),
                170 | 171 | 172 | 174 | 176 | 178 => {
                    let (x, y) = (get(2, &regs).u64(), get(3, &regs).u64());
                    Some(Val::Bool(match op {
                        170 => x == y,
                        171 => x != y,
                        172 => x > y,
                        174 => x >= y,
                        176 => x < y,
                        _ => x <= y,
                    }))
                }
                200 => {
                    let w = m.width(a[0]);
                    Some(Val::Bits(!get(2, &regs).u64() & mask(w), w))
                }
                227 | 234 => {
                    let Val::Ptr(Ptr::Phys(address)) = get(2, &regs) else {
                        panic!("atomic through a non-physical pointer");
                    };
                    let old = self.memory.get(&address).copied().unwrap_or(0);
                    if op == 234 {
                        let add = get(5, &regs).u32();
                        self.memory.insert(address, old.wrapping_add(add));
                    }
                    Some(Val::Bits(u64::from(old), 32))
                }
                246 | 247 => None,
                249 | 250 => {
                    let target = if op == 249 {
                        a[0]
                    } else if get(0, &regs).bool() {
                        a[1]
                    } else {
                        a[2]
                    };
                    let from = block;
                    block = target;
                    pc = blocks[&block] + 1;
                    // Phis of a block read their inputs before any of them is assigned.
                    let mut updates = Vec::new();
                    while m.insts[pc].0 == 245 {
                        let phi = &m.insts[pc].1;
                        let incoming = phi[2..]
                            .chunks_exact(2)
                            .find(|pair| pair[1] == from)
                            .expect("phi predecessor");
                        updates.push((phi[1], regs[&incoming[0]].clone()));
                        pc += 1;
                    }
                    regs.extend(updates);
                    continue;
                }
                253 => return None,
                254 => return Some(get(0, &regs)),
                other => panic!("unsupported SPIR-V opcode {other}"),
            };
            if let Some(value) = result {
                regs.insert(a[1], value);
            }
            pc += 1;
        }
    }
}

/// What a run left in the miss record of the sink at `sink`: the read and write miss counts and
/// the non-zero `(slot, region)` entries of the read and write arrays.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MissRecord {
    pub reads: u32,
    pub writes: u32,
    pub read_regions: Vec<(u32, u32)>,
    pub write_regions: Vec<(u32, u32)>,
}

pub fn miss_record(memory: &BTreeMap<u64, u32>, sink: u64) -> MissRecord {
    use nyxia_d3d12::rt_control as layout;
    let record = sink + u64::from(layout::VA_MISS_RECORD_OFFSET);
    let word = |offset: u32| {
        memory
            .get(&(record + u64::from(offset)))
            .copied()
            .unwrap_or(0)
    };
    let regions = |base: u32| {
        (0..layout::VA_MISS_SLOTS)
            .map(|slot| (slot, word(base + 4 * slot)))
            .filter(|&(_, region)| region != 0)
            .collect()
    };
    MissRecord {
        reads: word(0),
        writes: word(layout::VA_MISS_WRITE_COUNT_OFFSET),
        read_regions: regions(layout::VA_MISS_READ_SLOTS_OFFSET),
        write_regions: regions(layout::VA_MISS_WRITE_SLOTS_OFFSET),
    }
}
