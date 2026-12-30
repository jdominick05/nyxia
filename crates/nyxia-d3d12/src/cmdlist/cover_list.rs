//! A list of ranges that may lie over one another, searched by an address instead of walked.

/// What a range in a [`CoverList`] covers.
pub(super) trait Covered {
    /// Its first address and its length, which is not 0.
    fn span(&self) -> (u64, u64);
}

/// Ranges in the order they were added, with a tree over them in the order of their bases. Each
/// node of the tree holds the highest last address below it, so that a search leaves out every
/// part that ends before the address, and one range over everything does not make it walk the
/// rest. A change builds the tree anew: the ranges change far less often than they are searched.
pub(super) struct CoverList<T> {
    items: Vec<T>,
    /// `(base, last address, position in items)`, by base.
    sorted: Vec<(u64, u64, u32)>,
    /// Node 1 is the root, the two below node `n` are `2n` and `2n + 1`, and the leaves, one for
    /// each of `sorted` and zeros after them, start in the middle.
    highest: Vec<u64>,
}

impl<T> Default for CoverList<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            sorted: Vec::new(),
            highest: Vec::new(),
        }
    }
}

fn place<T: Covered>(item: &T, position: usize) -> (u64, u64, u32) {
    let (base, size) = item.span();
    (base, base.saturating_add(size - 1), position as u32)
}

impl<T: Covered> CoverList<T> {
    pub(super) fn push(&mut self, item: T) {
        let placed = place(&item, self.items.len());
        self.items.push(item);
        let at = self.sorted.partition_point(|&(base, ..)| base <= placed.0);
        self.sorted.insert(at, placed);
        self.build();
    }

    pub(super) fn retain(&mut self, keep: impl FnMut(&T) -> bool) {
        let before = self.items.len();
        self.items.retain(keep);
        if self.items.len() == before {
            return;
        }
        self.sorted.clear();
        let placed = self.items.iter().enumerate();
        self.sorted.extend(placed.map(|(at, item)| place(item, at)));
        self.sorted.sort_unstable();
        self.build();
    }

    fn build(&mut self) {
        let leaves = self.sorted.len().next_power_of_two();
        self.highest.clear();
        self.highest.resize(2 * leaves, 0);
        for (leaf, &(_, last, _)) in self.sorted.iter().enumerate() {
            self.highest[leaves + leaf] = last;
        }
        for node in (1..leaves).rev() {
            self.highest[node] = self.highest[2 * node].max(self.highest[2 * node + 1]);
        }
    }

    pub(super) fn len(&self) -> usize {
        self.items.len()
    }

    /// The ranges in the order they were added.
    pub(super) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.items.iter()
    }

    /// Call `found` for every range that holds `address`, in no particular order.
    pub(super) fn covering(&self, address: u64, mut found: impl FnMut(&T)) {
        // Only those that start at or before the address can hold it.
        let started = self.sorted.partition_point(|&(base, ..)| base <= address);
        if started > 0 {
            self.search(1, 0, self.highest.len() / 2, started, address, &mut found);
        }
    }

    /// Search `node`, which stands over the `width` leaves from `first` on.
    fn search(
        &self,
        node: usize,
        first: usize,
        width: usize,
        started: usize,
        address: u64,
        found: &mut impl FnMut(&T),
    ) {
        if first >= started || self.highest[node] < address {
            return;
        }
        if width == 1 {
            found(&self.items[self.sorted[first].2 as usize]);
            return;
        }
        let half = width / 2;
        self.search(2 * node, first, half, started, address, found);
        self.search(2 * node + 1, first + half, half, started, address, found);
    }
}

impl<'a, T: Covered> IntoIterator for &'a CoverList<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
