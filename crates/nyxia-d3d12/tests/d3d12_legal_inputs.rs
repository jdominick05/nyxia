//! Integration tests covering legal D3D12 inputs that common middleware libraries
//! (upscalers, denoisers, video/UI libraries, and memory allocators) pass through
//! the exported functions and Win64 COM vtables, plus end-to-end library sequences.

mod d3d12_legal_inputs {
    mod descriptors_and_views;
    mod exports_and_device;
    mod helpers;
    mod resources_and_heaps;
    mod sequences;
}
