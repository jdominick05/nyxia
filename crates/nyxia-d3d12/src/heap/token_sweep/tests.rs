use std::sync::Arc;
use std::sync::mpsc;

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::Descriptor;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};

use super::*;
use crate::heap::{HeapEntry, new_test_heap_entry};

struct Sweep {
    host: Arc<dyn HostGpu>,
    registry: Arc<DescriptorRegistry>,
    heap: Arc<HeapEntry>,
}

impl Sweep {
    fn new() -> Self {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let registry = Arc::new(DescriptorRegistry::new());
        let heap = new_test_heap_entry(&host, 16);
        registry.try_insert(Arc::clone(&heap)).expect("insert");
        Self {
            host,
            registry,
            heap,
        }
    }

    fn view(&self) -> TextureViewId {
        let usage = TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        };
        let desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, usage);
        let texture = self.host.create_texture(&desc).expect("texture");
        let desc = TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm);
        self.host.create_texture_view(&desc).expect("view")
    }

    fn token(registry: &DescriptorRegistry, view: TextureViewId) -> [u64; 4] {
        registry
            .intern_xbox_token_with_meta(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(view),
                None,
                None,
            )
            .expect("token")
    }

    /// As the title does it, past every lock of the layer.
    fn write(&self, slot: usize, words: [u64; 4]) {
        let HeapCpuBacking::Owned(storage) = &self.heap.cpu_backing else {
            unreachable!("the heap owns its slots");
        };
        storage.get(slot).expect("slot").write_words(words);
    }
}

#[test]
fn a_thread_makes_a_view_while_the_sweep_is_between_two_batches() {
    let sweep = Sweep::new();
    let views = [sweep.view(), sweep.view(), sweep.view()];
    for (slot, &view) in views.iter().enumerate() {
        sweep.write(slot, Sweep::token(&sweep.registry, view));
    }
    let mut new_views = vec![sweep.view(), sweep.view(), sweep.view()];
    let mut makers = Vec::new();
    let mut made_in_time = Vec::new();
    let held = sweep.registry.views_of_tokens(1, || {
        let (registry, view) = (Arc::clone(&sweep.registry), new_views.pop().expect("one"));
        let (done, made) = mpsc::channel();
        makers.push(std::thread::spawn(move || {
            Sweep::token(&registry, view);
            let _ = done.send(());
        }));
        // Only a lock held across the batches keeps it from finishing.
        made_in_time.push(
            made.recv_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT)
                .is_ok(),
        );
    });
    for maker in makers {
        maker.join().expect("maker");
    }
    assert_eq!(made_in_time, [true; 3]);
    assert_eq!(held, HashSet::from(views));
}

#[test]
fn what_changes_between_two_batches_does_not_hide_a_view_or_name_another() {
    let sweep = Sweep::new();
    let (first, second, later) = (sweep.view(), sweep.view(), sweep.view());
    sweep.write(0, Sweep::token(&sweep.registry, first));
    sweep.write(1, Sweep::token(&sweep.registry, second));
    let mut change = Some(Arc::clone(&sweep.registry));
    let mut changing = None;
    let mut changed_in_time = false;
    let held = sweep.registry.views_of_tokens(1, || {
        let Some(registry) = change.take() else {
            return;
        };
        // The first is resolved. Its slot goes, the second view is invalidated, and a new
        // token is made: it takes a row of its own.
        sweep.write(0, [0; 4]);
        let (done, made) = mpsc::channel();
        changing = Some(std::thread::spawn(move || {
            let retired = registry.retire_unbound_texture_views(&[vec![second]]);
            let token = Sweep::token(&registry, later);
            let _ = done.send(());
            (retired, token)
        }));
        changed_in_time = made
            .recv_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT)
            .is_ok();
    });
    let (retired, token) = changing.expect("changed").join().expect("changer");
    sweep.write(2, token);
    assert!(changed_in_time);
    assert_eq!(retired, [true]);
    // `later` got its row after the slots had been read; the next pass finds it.
    assert_eq!(held, HashSet::from([first]));
    assert_eq!(
        sweep.registry.texture_views_held_by_tokens(),
        HashSet::from([later])
    );
}
