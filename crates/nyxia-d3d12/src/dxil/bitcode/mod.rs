//! Clean-room LLVM 3.7 bitcode stream reader and DXIL module parser.

mod finalize;
mod func_agg;
mod func_insts;
mod func_mem;
mod func_unsupported;
mod module_blocks;
mod parser;
mod reader;

pub use parser::parse_dxil_bitcode;
pub(crate) use parser::parse_dxil_bitcode_for_audit;
