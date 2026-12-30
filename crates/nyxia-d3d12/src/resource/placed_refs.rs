//! Which placed textures a descriptor still refers to. The cache of the inline textures knows
//! that of its own; a placed one belongs to a resource of the title, so the idle sweep asks here.
//!
//! One that has had a view, and that two passes find without a slot and no token names, leaves
//! the watch list. The next view of it brings it back and compares it first. A copy takes no
//! view, so one that never had a view stays, and one that a command list copies from stays or
//! comes back with the next pass.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use gantry_host_api::{TextureId, TextureViewId};

use super::DeferredTextureReaper;
use super::xbox_texture::XboxTextureGuestBacking;

static LEFT: AtomicU64 = AtomicU64::new(0);

/// Times a placed texture was found without a descriptor and left alone.
pub(super) fn left_placed() -> u64 {
    LEFT.load(Ordering::Relaxed)
}

struct Placed {
    backing: Weak<XboxTextureGuestBacking>,
    /// Passes in a row that found no view of it in a slot, as far as 2.
    passes_unbound: u8,
    /// Without a slot, but a token named one of its views.
    token_held: bool,
}

#[derive(Default)]
pub(super) struct PlacedRefs {
    /// By the texture its views are made over. Held while a texture is told.
    textures: Mutex<HashMap<TextureId, Placed>>,
}

impl PlacedRefs {
    fn lock(&self) -> MutexGuard<'_, HashMap<TextureId, Placed>> {
        self.textures.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn add(&self, texture: TextureId, backing: &Arc<XboxTextureGuestBacking>) {
        self.lock().entry(texture).or_insert_with(|| Placed {
            backing: Arc::downgrade(backing),
            passes_unbound: 0,
            token_held: false,
        });
    }

    /// The descriptor slots hold `in_slots`. Returns whether a texture has been without one for
    /// two passes and is not yet told so, for which the tokens have to be read.
    pub(super) fn note_slots(
        &self,
        in_slots: &HashSet<TextureViewId>,
        views: &DeferredTextureReaper,
    ) -> bool {
        let mut ask = false;
        self.lock().retain(|&texture, placed| {
            let Some(backing) = placed.backing.upgrade() else {
                return false;
            };
            let in_use = views
                .child_view_in(texture, in_slots)
                .map(|bound| bound || backing.copied_from());
            match in_use {
                None => {}
                Some(true) => {
                    placed.passes_unbound = 0;
                    placed.token_held = false;
                    backing.found_referred();
                }
                Some(false) => {
                    placed.passes_unbound = (placed.passes_unbound + 1).min(2);
                    ask |=
                        placed.passes_unbound == 2 && !placed.token_held && backing.is_referred();
                }
            }
            true
        });
        ask
    }

    /// Tokens in descriptor memory name `parked`.
    pub(super) fn note_tokens(
        &self,
        parked: &HashSet<TextureViewId>,
        views: &DeferredTextureReaper,
    ) {
        for (&texture, placed) in self.lock().iter_mut() {
            if placed.passes_unbound == 0 {
                continue;
            }
            let Some(backing) = placed.backing.upgrade() else {
                continue;
            };
            match views.child_view_in(texture, parked) {
                Some(true) => {
                    placed.token_held = true;
                    backing.found_referred();
                }
                Some(false) if placed.passes_unbound >= 2 && backing.is_referred() => {
                    LEFT.fetch_add(1, Ordering::Relaxed);
                    backing.set_referred(false);
                }
                _ => {}
            }
        }
    }

    /// A view was made over `texture`. Returns it if it had been left alone, to be compared
    /// before the view is used.
    pub(super) fn viewed(&self, texture: TextureId) -> Option<Arc<XboxTextureGuestBacking>> {
        let mut textures = self.lock();
        let placed = textures.get_mut(&texture)?;
        placed.passes_unbound = 0;
        placed.token_held = false;
        let backing = placed.backing.upgrade()?;
        if backing.is_referred() {
            return None;
        }
        backing.set_referred(true);
        Some(backing)
    }
}
