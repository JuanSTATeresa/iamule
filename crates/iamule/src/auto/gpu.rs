//! The GPU of an automatic node (design 5.2 and 5.3): where the first layers of its
//! trunk run, and the memory there it follows apart from the RAM's.

use std::ops::Range;
use std::sync::Arc;

use candle_core::Device;
use iamule_model::{Layout, ModelConfig, PieceId};
use iamule_net::{Holdings, Tramo};

use super::{Change, Situation, apart, with_disk};
use crate::choose;
use crate::ladder::Rung;
use crate::memory::{self, Adjust, Footprint, Hysteresis, Meter, Unreadable};
use crate::node::CacheNeed;
use iamule_model::kv::MAX_MARKS;
use tracing::info;

/// The GPU an automatic node may put its first layers on (design 5.3): where they run,
/// and its memory (`memory::Gpu`; a test's numbers in tests, where `device` is the CPU).
#[derive(Clone)]
pub struct GpuSide {
    /// candle's device for those layers: the GPU's with CUDA, the CPU for ggml's device,
    /// where the stage runs a dense trunk whatever its candle device is.
    pub device: Device,
    pub meter: Arc<dyn Meter>,
    /// Only a dense trunk runs on it (ggml's device): a model of another kind keeps
    /// every layer in RAM.
    pub dense_only: bool,
}

/// Where the layers of a node's trunk run (design 5.3): the first ones on its GPU,
/// with or without their experts, the rest on the CPU, in three contiguous runs;
/// any of them may be empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Placement {
    /// Layers on the GPU with their experts (the first ones).
    pub gpu: Range<u32>,
    /// Layers on the GPU whose experts stay in RAM (`Held::extra`).
    pub gpu_trunk: Range<u32>,
    /// Layers on the CPU.
    pub cpu: Range<u32>,
}

impl Placement {
    /// Where the trunk of `h` runs with `room` piece bytes on the GPU: first the
    /// longest prefix whose trunk pieces fit, then the experts the trunk holds of
    /// the first layers of that prefix. Without a trunk, nowhere.
    pub fn of(layout: &Layout, h: &Holdings, room: u64) -> Self {
        let Some(trunk) = h.tramos.iter().find(|t| t.trunk) else {
            return Self::default();
        };
        let (start, end) = (trunk.layers.start, trunk.layers.end);
        if layout.is_loop() {
            // An indivisible trunk runs whole on one device; its experts stay in the
            // host's memory, so it never counts as a GPU layer with experts. It goes
            // to the GPU if all its trunk pieces fit there, else to the CPU.
            let fits = trunk_bytes_of(layout, trunk, start..end) <= room;
            return if fits {
                Self {
                    gpu: start..start,
                    gpu_trunk: start..end,
                    cpu: end..end,
                }
            } else {
                Self {
                    gpu: start..start,
                    gpu_trunk: start..start,
                    cpu: start..end,
                }
            };
        }
        let mut trunk_end = start;
        let mut taken = 0;
        while trunk_end < end {
            let layer = trunk_bytes_of(layout, trunk, trunk_end..trunk_end + 1);
            if taken + layer > room {
                break;
            }
            taken += layer;
            trunk_end += 1;
        }
        let mut experts_end = start;
        while experts_end < trunk_end {
            let layer = experts_bytes_of(layout, trunk, experts_end..experts_end + 1);
            if taken + layer > room {
                break;
            }
            taken += layer;
            experts_end += 1;
        }
        Self {
            gpu: start..experts_end,
            gpu_trunk: experts_end..trunk_end,
            cpu: trunk_end..end,
        }
    }

    /// Whether some layer runs on another device here than in `before`.
    pub fn moves_layers_from(&self, before: &Placement) -> bool {
        let on_gpu = |p: &Placement| {
            (
                (!p.gpu.is_empty()).then(|| p.gpu.clone()),
                (!p.gpu_trunk.is_empty()).then(|| p.gpu_trunk.clone()),
            )
        };
        on_gpu(self) != on_gpu(before)
    }

    /// Whether more of `h` runs on the GPU here than in `before`.
    pub fn goes_up_from(&self, before: &Placement, layout: &Layout, h: &Holdings) -> bool {
        self.gpu_bytes(layout, h) > before.gpu_bytes(layout, h)
    }

    /// How many layers run on the GPU.
    pub fn gpu_layers(&self) -> u32 {
        (self.gpu.len() + self.gpu_trunk.len()) as u32
    }

    /// The same with its last `layers` GPU layers on the CPU: first those whose
    /// experts are in RAM, then those with experts. An indivisible trunk of `layout`
    /// is all or nothing: lent from, it runs whole on the CPU.
    pub fn lending(&self, layout: &Layout, layers: u32) -> Self {
        let layers = if layers > 0 && layout.is_loop() {
            self.gpu_layers()
        } else {
            layers.min(self.gpu_layers())
        };
        let on_gpu_end = self.cpu.start - layers;
        let experts_end = self.gpu.end.min(on_gpu_end);
        Self {
            gpu: self.gpu.start..experts_end,
            gpu_trunk: experts_end..on_gpu_end,
            cpu: on_gpu_end..self.cpu.end,
        }
    }

    /// The piece bytes the layers on the GPU take of `h`: their trunk pieces and
    /// the experts of those that have them there.
    pub fn gpu_bytes(&self, layout: &Layout, h: &Holdings) -> u64 {
        (h.tramos.iter().find(|t| t.trunk)).map_or(0, |trunk| {
            layer_bytes_of(layout, trunk, self.gpu.clone())
                + trunk_bytes_of(layout, trunk, self.gpu_trunk.clone())
        })
    }
}

/// The piece bytes `tramo` holds of `layers`, trunk and experts.
fn layer_bytes_of(layout: &Layout, tramo: &Tramo, layers: Range<u32>) -> u64 {
    bytes_of(layout, tramo, layers, false, false)
}

/// The piece bytes of the trunk pieces of `layers` in `tramo`.
pub(super) fn trunk_bytes_of(layout: &Layout, tramo: &Tramo, layers: Range<u32>) -> u64 {
    bytes_of(layout, tramo, layers, false, true)
}

/// The piece bytes of the experts of `layers` in `tramo`.
fn experts_bytes_of(layout: &Layout, tramo: &Tramo, layers: Range<u32>) -> u64 {
    bytes_of(layout, tramo, layers, true, false)
}

/// The piece bytes of `layers` in `tramo`, leaving out the half given by `no_trunk`
/// or `no_experts`.
fn bytes_of(
    layout: &Layout,
    tramo: &Tramo,
    layers: Range<u32>,
    no_trunk: bool,
    no_experts: bool,
) -> u64 {
    let part = Holdings {
        tramos: vec![Tramo {
            layers,
            trunk: tramo.trunk && !no_trunk,
            experts: if no_experts {
                0..0
            } else {
                tramo.experts.clone()
            },
        }],
        ..Default::default()
    };
    choose::bytes(layout, &part)
}

/// What the hysteresis of the RAM and the GPU's call for together ([`combine`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Combined {
    /// The change to weigh.
    pub adjust: Adjust,
    /// The GPU called for it.
    pub by_gpu: bool,
    /// The GPU short of memory went before a grow the RAM called for, or one that was
    /// due: that grow is due once this sample is done, not after another wait.
    pub ram_grow_postponed: bool,
}

/// What the hysteresis of the RAM (`ram`) and the GPU's (`on_gpu`) call for together,
/// the RAM's target `target`, a grow `due` or not. The RAM goes first, but for the GPU
/// short of memory: its memory goes before the RAM takes more (its caches trimmed, a
/// grow too big for it stopped), and the RAM's grow is postponed. The GPU alone moving,
/// the node decides on the RAM's target.
pub(super) fn combine(ram: Adjust, on_gpu: Adjust, target: u64, due: bool) -> Combined {
    let (adjust, by_gpu) = match (ram, on_gpu) {
        (Adjust::Hold, Adjust::Hold) if due => (Adjust::Grow(target), false),
        (Adjust::Hold, Adjust::Grow(_)) => (Adjust::Grow(target), true),
        (Adjust::Hold | Adjust::Grow(_), Adjust::Shrink(_)) => (Adjust::Shrink(target), true),
        (ram, _) => (ram, false),
    };
    Combined {
        adjust,
        by_gpu,
        ram_grow_postponed: matches!(adjust, Adjust::Shrink(_))
            && by_gpu
            && (matches!(ram, Adjust::Grow(_)) || due),
    }
}

/// The fewest of the last GPU layers that must go to the RAM for `need` to fit:
/// `per_layer[i]` the cache bytes one position takes in GPU layer `i` (in order),
/// `freed(k)` the real bytes the last `k` layers give back there. `per_layer.len()`
/// when only a trunk wholly in RAM fits; 0 when it fits as it is.
pub(super) fn layers_to_ram(
    need: &CacheNeed,
    per_layer: &[u64],
    freed: impl Fn(u32) -> u64,
) -> u32 {
    let layers = per_layer.len() as u32;
    (0..layers)
        .find(|&k| {
            let kept: u64 = per_layer[..(layers - k) as usize].iter().sum();
            need.positions.saturating_mul(kept) <= need.room_after(freed(k))
        })
        .unwrap_or(layers)
}

/// What to do when the GPU's room shrank (to `s.gpu`) while the RAM holds still, its
/// target now `target` (design 5.3): the layers that leave the GPU go to the RAM if
/// they fit there next to what it holds and its caches, and nothing changes but where
/// they run (`Placement`): `Hold`. What does not fit goes, as `choose::shed` picks
/// it, only copies too: `Shrink`. A disk tramo goes first if that saves RAM pieces
/// (`true`, as `decide_with_disk`).
pub fn decide_gpu_shrink(target: u64, s: &Situation) -> (Change, bool) {
    with_disk(s, |s| {
        apart(s, |s| {
            let target = target.saturating_sub(s.disk_work);
            let budget = s.footprint.piece_budget(target, s.caches) + s.gpu;
            if choose::bytes(s.layout, s.mine) <= budget {
                Change::Hold
            } else {
                Change::Shrink(choose::shed(s.layout, s.coverage, s.model, s.mine, budget))
            }
        })
    })
}

/// What the weights of a model leave free on the GPU, each thing counted byte for
/// byte.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Beside {
    /// What coordinating takes there, or will.
    pub coordinator: u64,
    /// One reserved conversation: its cache and the state kept to roll back a call.
    pub conversation: u64,
    /// What a call works in.
    pub work: u64,
}

impl Beside {
    pub fn total(&self) -> u64 {
        self.coordinator + self.conversation + self.work
    }
}

/// The state copies, of the [`MAX_MARKS`] a short call may keep, left room for on
/// the GPU: Qwen3.5-9B's measured caches and work peaked well under half of them.
const MARKS_ROOM: u64 = MAX_MARKS as u64 / 2;

/// [`Beside`] for `model`, with the `coordinator` this node may hold (none on a GPU
/// that runs no ends, `dense_only`). Nothing for a model that is not built in: its
/// sizes are unknown. `ggml_state` is the fixed state of its linear blocks when a
/// ggml trunk runs them.
pub(super) fn beside_weights(
    model: &str,
    coordinator: u64,
    dense_only: bool,
    ggml_state: Option<u64>,
) -> Beside {
    Rung::builtin_named(model).map_or_else(Beside::default, |rung| {
        // The reserve counts one copy of candle's state.
        let cache = rung.cache_reserve / memory::RESERVED_CONVERSATIONS;
        let state = rung.id.fixed_state_bytes();
        Beside {
            coordinator: if dense_only { 0 } else { coordinator },
            conversation: match ggml_state {
                // ggml keeps one state, pending inputs included.
                Some(ggml) => cache - state + ggml,
                // candle keeps a copy of its state per position of a short call.
                None => cache + MARKS_ROOM * state,
            },
            work: memory::GPU_WORK,
        }
    })
}

/// The coordinator's room to leave on the GPU: the most it has been so far, by the
/// node's role (`role`) or by what coordinating takes there now (`taken`, which also
/// counts a model whole in llama.cpp: no more than the coordinator's size, `full`,
/// and a quarter). A role lost moves no layer up to fall again once it is back.
pub(super) fn coordinator_room(before: u64, role: u64, taken: u64, full: u64) -> u64 {
    before.max(role).max(taken.min(full + full / 4))
}

/// The memory of the GPU a node puts its first layers on (design 5.2): followed apart
/// from the RAM's, with its own hysteresis (the same waits, and a valve of 500 MB free
/// on the GPU), and turned into the piece bytes the GPU may take, its `room`. Its
/// caches have a memory of their own there: what the target leaves next to the rest.
pub(super) struct GpuMemory {
    pub device: Device,
    meter: Arc<dyn Meter>,
    dense_only: bool,
    /// What the weights leave free on it ([`beside_weights`]).
    pub beside: Beside,
    pub hysteresis: Hysteresis,
    /// Its factor turns real bytes of the GPU into piece bytes (`Footprint::room`).
    pub footprint: Footprint,
    unreadable: Unreadable,
    /// The piece bytes the layers on the GPU may take, as the GPU's memory last settled
    /// them: when it grew or shrank, or when a grow was due. 0 until then.
    pub room: u64,
    /// The bytes the caches on the GPU took, as the work loop last said.
    pub caches: u64,
    /// The most layers that may run on the GPU while the last ones are lent to the
    /// caches of a long turn (issue #196): the room changing meanwhile moves no layer
    /// those caches took. `None` while no conversation needs them.
    pub layer_cap: Option<u32>,
}

impl GpuMemory {
    pub fn new(side: GpuSide, hysteresis: &Hysteresis) -> Self {
        Self {
            device: side.device,
            meter: side.meter,
            dense_only: side.dense_only,
            beside: Beside::default(),
            hysteresis: hysteresis.for_gpu(),
            footprint: Footprint::on_gpu(0),
            unreadable: Unreadable::default(),
            room: 0,
            caches: 0,
            layer_cap: None,
        }
    }

    /// The room the layers of `layout`'s model have on the GPU: none if they cannot
    /// run there.
    pub fn room_for(&self, layout: &Layout) -> u64 {
        if self.runs(layout) { self.room } else { 0 }
    }

    /// Whether the layers of `layout`'s model can run there.
    fn runs(&self, layout: &Layout) -> bool {
        !self.dense_only
            || ModelConfig::from_metadata(&layout.metadata).is_ok_and(|c| c.ggml_admits())
    }

    /// Where the trunk of `h` runs: its first layers that fit in the room, up to
    /// `layer_cap`. An indivisible trunk capped below itself runs whole on the CPU.
    pub fn placement(&self, layout: &Layout, h: &Holdings) -> Placement {
        self.placement_in(layout, h, self.room)
    }

    /// [`GpuMemory::placement`] with a room of `room` piece bytes.
    fn placement_in(&self, layout: &Layout, h: &Holdings, room: u64) -> Placement {
        let room = if self.runs(layout) { room } else { 0 };
        let fits = Placement::of(layout, h, room);
        match self.layer_cap {
            Some(cap) => fits.lending(layout, fits.gpu_layers().saturating_sub(cap)),
            None => fits,
        }
    }

    /// The piece bytes of `h` or more the GPU may take. While layers are lent to the
    /// caches, only what the layers on it take: there is no room to grow into.
    pub fn room_to_fill(&self, layout: &Layout, h: &Holdings) -> u64 {
        match self.layer_cap {
            Some(_) => self.placement(layout, h).gpu_bytes(layout, h),
            None => self.room_for(layout),
        }
    }

    /// Whether a room of `room` piece bytes would be any use to `h`, running at `now`:
    /// more of it on the GPU, or, when pieces of the model are not held, a layer more
    /// of room to take some.
    pub fn gains(&self, layout: &Layout, h: &Holdings, now: &Placement, room: u64) -> bool {
        let there = self.placement_in(layout, h, room);
        let every_piece = (layout.pieces.keys())
            .filter(|piece| matches!(piece, PieceId::Trunk(_) | PieceId::Expert { .. }))
            .count();
        let layer = choose::largest_trunk_bytes(layout);
        there.gpu_bytes(layout, h) > now.gpu_bytes(layout, h)
            || (choose::pieces(layout, h).len() < every_piece
                && self.runs(layout)
                && room >= self.room.saturating_add(layer))
    }

    /// Free memory of the GPU and what the node takes there, `held` piece bytes on it;
    /// or `None` (said once until they come back). What it takes is no less than what
    /// those and its caches take: the GPU may have more free than when the node started
    /// (a game closed since), and then the meter says less. With a reservation beside
    /// them the weights are counted byte for byte, as they are placed: a factor would
    /// add memory the GPU does not have, and move layers that were just placed.
    pub fn readings(&mut self, held: u64) -> Option<(u64, u64)> {
        let readings = (self.meter.free_ram()).and_then(|free| Ok((free, self.meter.own_ram()?)));
        let (free, own) = (self.unreadable).check(readings, "the layers on the GPU hold still")?;
        let weights = match self.beside.total() {
            0 => self.footprint.real(held),
            _ => held,
        };
        Some((free, own.max(weights + self.caches)))
    }

    /// The real bytes the node may take on the GPU with `free` and `own` read there.
    pub fn target(&self, (free, own): (u64, u64)) -> u64 {
        self.hysteresis.target(free, own)
    }

    /// Sets what the weights leave free for `model`, with the `coordinator` this
    /// node hosts and the `ggml_state` of [`beside_weights`].
    pub fn leave_beside(&mut self, model: &str, coordinator: u64, ggml_state: Option<u64>) {
        self.beside = beside_weights(model, coordinator, self.dense_only, ggml_state);
    }

    /// Says what the GPU's memory goes to with `weights` piece bytes placed there.
    pub fn say_placed(&self, weights: u64) {
        info!(
            weights_mb = weights >> 20,
            coordinator_mb = self.beside.coordinator >> 20,
            conversation_mb = self.beside.conversation >> 20,
            work_mb = self.beside.work >> 20,
            free_mb = self.meter.free_ram().unwrap_or(0) >> 20,
            "GPU memory as placed"
        );
    }

    /// Gives back what its meter holds unused.
    pub fn release(&self) {
        self.meter.release();
    }

    /// Whether giving back what its meter holds unused leaves it over the valve.
    pub fn release_clears_valve(&mut self) -> bool {
        self.meter.release();
        (self.meter.free_ram()).is_ok_and(|free| !self.hysteresis.short(free))
    }

    /// The piece bytes the GPU may take with `read` there (free and own memory), `held`
    /// of them on it now: the one figure that places layers and moves them. With a
    /// reservation (`beside`) it is the target less that, and less what is there beyond
    /// the weights and caches past the work memory (another program's): with memory
    /// still, the same before and after placing. The caches do not count against the
    /// weights: what they take over their memory is trimmed, no layer goes for it.
    /// Without one, what is held and what of the target its weights may take, leaving
    /// `CACHE_RESERVE` of it to the caches.
    pub fn room_of(&self, read: (u64, u64), held: u64) -> u64 {
        let target = self.target(read);
        match self.beside.total() {
            0 => {
                let weights = (target as f64 * (1.0 - memory::CACHE_RESERVE)) as u64;
                let own = read.1.saturating_sub(self.caches);
                self.footprint.room(weights, own, held)
            }
            beside => {
                let outside = read.1.saturating_sub(self.caches + held);
                target.saturating_sub(beside + outside.saturating_sub(self.beside.work))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use candle_core::quantized::gguf_file;
    use iamule_net::PeerId;

    use super::*;
    use crate::node::{Call, Costs, GpuCacheMemory, Sessions};
    use std::time::Instant;

    fn placed(gpu: Range<u32>, gpu_trunk: Range<u32>, cpu: Range<u32>) -> Placement {
        Placement {
            gpu,
            gpu_trunk,
            cpu,
        }
    }

    /// Qwen3.5-9B: candle keeps room for 8 copies of its state beside the reserved
    /// one; ggml only its own, pending inputs included, 380 MiB less.
    #[test]
    fn ggml_keeps_one_state_where_candle_keeps_copies() {
        // 24 linear blocks of 3_117_056 bytes (`LinearDims::ggml_state_bytes`).
        let state = 24 * 3_117_056;
        let beside = |ggml| beside_weights("Qwen3.5-9B-Q4_K_M.gguf", 0, false, ggml);
        let saved = beside(None).conversation - beside(Some(state)).conversation;
        assert_eq!(saved >> 20, 380);
    }

    #[test]
    fn lending_moves_the_last_gpu_layers_to_the_cpu() {
        let bytes = iamule_model::testing::tiny_dense_gguf_of(4);
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        let all = placed(0..0, 0..36, 36..36);
        assert_eq!(all.lending(&layout, 0), all);
        assert_eq!(all.lending(&layout, 5), placed(0..0, 0..31, 31..36));
        assert_eq!(all.lending(&layout, 99), placed(0..0, 0..0, 0..36));
        // Layers with their experts on the GPU go after those without.
        let mixed = placed(2..6, 6..10, 10..12);
        assert_eq!(mixed.lending(&layout, 3), placed(2..6, 6..7, 7..12));
        assert_eq!(mixed.lending(&layout, 6), placed(2..4, 4..4, 4..12));
        assert_eq!(mixed.gpu_layers(), 8);
    }

    #[test]
    fn a_turn_that_does_not_fit_moves_just_enough_layers() {
        // 4 layers, 10 bytes of cache per position each, 100 bytes of weights each.
        let per_layer = [10, 10, 10, 10];
        let freed = |k: u32| 100 * u64::from(k);
        // `room` bytes free for the turn, far from the floor: every byte freed adds one.
        let need = |positions, room| CacheNeed {
            ask: 0,
            asker: PeerId::random(),
            layers: 0..4,
            positions,
            memory: GpuCacheMemory {
                target: room,
                own: 1 << 40,
                trim: false,
            },
            caches: 1 << 40,
            coordinating: 0,
            ram_per_position: 0,
            in_turn: 0,
        };
        assert_eq!(layers_to_ram(&need(10, 400), &per_layer, freed), 0); // fits as it is
        assert_eq!(layers_to_ram(&need(10, 399), &per_layer, freed), 1); // 300 <= 499
        // 3000 > 100, 2000 > 200, 1000 > 300.
        assert_eq!(layers_to_ram(&need(100, 0), &per_layer, freed), 4);
        // 800 > 100, 600 > 200, 400 > 300, 200 <= 400.
        assert_eq!(layers_to_ram(&need(20, 100), &per_layer, freed), 3);
        // Layers of unequal caches: 500 > 250, 400 > 300, 300 <= 350.
        assert_eq!(
            layers_to_ram(&need(10, 250), &[30, 10, 10], |k| 50 * u64::from(k)),
            2
        );
    }

    /// Issue #196: with the GPU's cache memory on its floor (the node takes there more
    /// than its target), the first bytes freed raise nothing: the layers chosen must
    /// still be enough once that memory is worked out again.
    #[test]
    fn the_layers_moved_suffice_when_the_gpu_cache_memory_is_on_its_floor() {
        let (target, own, weights) = (400_000, 600_000, 200_000);
        let freed = |k: u32| weights * u64::from(k);
        let call = |gpu_layers: u64| Call {
            key: (PeerId::random(), 1, 0),
            offset: 0,
            rows: 5,
            until: 2_000,
            costs: Costs {
                per_position: 400,
                gpu_per_position: 100 * gpu_layers,
                ..Default::default()
            },
            max_positions: 4096,
        };
        let now = Instant::now();
        let set = |own| GpuCacheMemory {
            target,
            own,
            trim: false,
        };
        let mut sessions = Sessions::default();
        sessions.set_on_gpu(vec![true]);
        sessions.trim_gpu(set(own), now);
        let need = sessions.gpu_need(&call(4), 0..4).unwrap();
        let layers = layers_to_ram(&need, &[100; 4], freed);
        assert_eq!(layers, 3);
        for (moved, fits) in [(layers - 1, false), (layers, true)] {
            sessions.trim_gpu(set(own - freed(moved)), now);
            let turn = call(u64::from(4 - moved));
            let admitted = sessions.admit(&turn, Some(u64::MAX), now);
            assert_eq!(admitted.is_ok(), fits, "{moved} layers moved");
        }
    }
}
