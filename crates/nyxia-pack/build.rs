//! Build script for `nyxia-pack` that embeds the Windows PE brand icon.

#[path = "../../tools/win32_icon_res.rs"]
mod win32_icon_res;

fn main() {
    win32_icon_res::embed_windows_icon("nyxia-pack");
}
