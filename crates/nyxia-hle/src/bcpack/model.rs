//! Static parametric rANS probability models for BCPack (`q = 0..=15`, widths `1..=8`).
//!
//! Each table partitions the 16-bit probability space `M = 65536` into:
//! - Slot `0` (frequency `1`): reserved `FIN` sentinel owned by no real symbol.
//! - Buckets `{0}, {1}, {2,3}, {4..7}, ..., {2^(w'-1)..2^w'-1}` (`w' + 1` buckets total),
//!   where every symbol within a bucket shares one integer frequency and all frequencies plus
//!   the `FIN` slot sum to `65536`.
//!
//! For `q = 0`, the distribution is uniform across symbols `1..2^w'` with frequency `2^(16-w')`
//! and symbol `0` with frequency `2^(16-w') - 1` (due to slot `0` being reserved for `FIN`).
//!
//! For `q = 1..=15`, bucket boundaries follow the truncated geometric CDF
//! `F(v) = (1 - rho^v) / (1 - rho^n)` with `rho = exp(-lambda_q / n)` and top-down
//! `round_ties_even` quantization, matching all 128 tables (`w' = 1..=8`, `q = 0..=15`) of
//! Microsoft's MIT-licensed `microsoft/silicon-rans` (`mdu_minirans.v`, revision
//! `2f6827d8a4e6a78029c372f20d8b61f7cd408fc5`).

use std::sync::OnceLock;

use super::BcPackError;

/// Probability precision in bits (`M = 2^16 = 65536`).
pub const PROB_BITS: u32 = 16;

/// Total probability mass (`65536`), including 1 slot reserved for `FIN`.
pub const PROB_SCALE: u32 = 1 << PROB_BITS;

/// Lower bound `L = 2^24` of the normalized byte-wise rANS state interval `[L, 256 * L)`.
pub const RANS_LOWER_BOUND: u32 = 1 << 24;

/// Number of static probability models signalled by the 4-bit header field `q` (`0..=15`).
pub const NUM_MODELS: usize = 16;

/// Minimum supported effective symbol width in bits.
pub const MIN_WIDTH: u8 = 1;

/// Maximum supported effective symbol width in bits.
pub const MAX_WIDTH: u8 = 8;

/// Maximum number of frequency buckets (`MAX_WIDTH + 1 = 9`).
pub const MAX_BUCKETS: usize = (MAX_WIDTH as usize) + 1;

/// Fitted decay parameters `lambda_q` for `q = 1..=15` (index `0` is unused; `q = 0` is
/// uniform-with-FIN).
///
/// Derived from the public MIT `Tim0219800/bcpack-decoder` specification (`docs/SPEC.md` @
/// `d2cb8f345f628b6dd28f9af31cd9070f80f178b3`) and cross-verified across all 128 `(width, q)`
/// combinations against `microsoft/silicon-rans` (`mdu_minirans.v` @
/// `2f6827d8a4e6a78029c372f20d8b61f7cd408fc5`).
const LAMBDAS: [f64; NUM_MODELS] = [
    0.0,        // q = 0: uniform with FIN
    0.7399434,  // q = 1
    1.4962494,  // q = 2
    2.30715745, // q = 3
    3.22101565, // q = 4
    4.3073742,  // q = 5
    5.6759508,  // q = 6
    7.50811,    // q = 7
    10.1124375, // q = 8
    14.03737,   // q = 9
    20.35237,   // q = 10
    31.4462,    // q = 11
    53.67977,   // q = 12
    109.2579,   // q = 13
    328.076,    // q = 14
    3000.0,     // q = 15 (saturated)
];

/// Precomputed bucketed rANS probability table for one `(width, q)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbabilityTable {
    width: u8,
    q: u8,
    /// Bucket cumulative start slots: `bucket_starts[0] = 1` (skipping FIN slot 0) and
    /// `bucket_starts[width + 1] = PROB_SCALE`.
    bucket_starts: [u32; MAX_BUCKETS + 1],
    /// Per-symbol frequency within each bucket (`0..=width`).
    bucket_freqs: [u32; MAX_BUCKETS],
}

impl ProbabilityTable {
    /// Generates the static rANS probability table for effective symbol `width` (`1..=8`) and
    /// model index `q` (`0..=15`).
    pub fn generate(width: u8, q: u8) -> Result<Self, BcPackError> {
        if !(MIN_WIDTH..=MAX_WIDTH).contains(&width) || usize::from(q) >= NUM_MODELS {
            return Err(BcPackError::InvalidHeader);
        }

        let num_buckets = usize::from(width) + 1;
        let mut bucket_starts = [0u32; MAX_BUCKETS + 1];
        let mut bucket_freqs = [0u32; MAX_BUCKETS];

        if q == 0 {
            let step = PROB_SCALE >> width;
            bucket_starts[0] = 1;
            bucket_freqs[0] = step - 1;
            for k in 1..num_buckets {
                let start_sym = 1u32 << (k - 1);
                bucket_starts[k] = start_sym * step;
                bucket_freqs[k] = step;
            }
            bucket_starts[num_buckets] = PROB_SCALE;
        } else {
            let n = 1u32 << width;
            let rho = (-LAMBDAS[usize::from(q)] / f64::from(n)).exp();
            let denom = 1.0 - rho.powi(n as i32);

            bucket_starts[0] = 1;
            for (k, slot) in bucket_starts
                .iter_mut()
                .enumerate()
                .take(num_buckets)
                .skip(1)
            {
                let start_sym = 1i32 << (k - 1);
                let cdf = (1.0 - rho.powi(start_sym)) / denom;
                *slot = (f64::from(PROB_SCALE) * cdf).round_ties_even() as u32;
            }
            bucket_starts[num_buckets] = PROB_SCALE;

            for k in (1..num_buckets).rev() {
                let size_k = 1u32 << (k - 1);
                let upper = bucket_starts[k + 1];
                let clamped = bucket_starts[k].min(upper.saturating_sub(size_k));
                let freq = (f64::from(upper - clamped) / f64::from(size_k))
                    .round_ties_even()
                    .max(1.0) as u32;
                bucket_starts[k] = upper - freq * size_k;
                bucket_freqs[k] = freq;
            }
            bucket_freqs[0] = bucket_starts[1] - bucket_starts[0];
        }

        Ok(Self {
            width,
            q,
            bucket_starts,
            bucket_freqs,
        })
    }

    /// Effective symbol width in bits (`1..=8`).
    pub const fn width(&self) -> u8 {
        self.width
    }

    /// Static model index (`0..=15`).
    pub const fn model_index(&self) -> u8 {
        self.q
    }

    /// Alphabet size `2^width` (`2..=256`).
    pub const fn alphabet_size(&self) -> usize {
        1usize << self.width
    }

    /// Number of frequency buckets (`width + 1`, in `2..=9`).
    pub const fn num_buckets(&self) -> usize {
        (self.width as usize) + 1
    }

    /// Cumulative bucket boundary slots of length `num_buckets() + 1`
    /// (`[1, B_1, ..., B_w, 65536]`).
    pub fn bucket_starts(&self) -> &[u32] {
        &self.bucket_starts[..=self.num_buckets()]
    }

    /// Per-symbol frequencies by bucket of length `num_buckets()`.
    pub fn bucket_freqs(&self) -> &[u32] {
        &self.bucket_freqs[..self.num_buckets()]
    }

    /// Returns `(cum_start, freq)` for `symbol`, or `None` if `symbol >= 2^width`.
    pub fn symbol_range(&self, symbol: u8) -> Option<(u32, u32)> {
        if usize::from(symbol) >= self.alphabet_size() {
            return None;
        }
        if symbol == 0 {
            return Some((self.bucket_starts[0], self.bucket_freqs[0]));
        }
        let bucket = (8 - symbol.leading_zeros()) as usize;
        let start_sym = 1u8 << (bucket - 1);
        let step = u32::from(symbol - start_sym);
        let freq = self.bucket_freqs[bucket];
        let cum_start = self.bucket_starts[bucket] + step * freq;
        Some((cum_start, freq))
    }

    /// Materializes the full cumulative frequency array `cum[0..=2^width]` where `cum[0] = 1`
    /// (excluding `FIN` slot `0`) and `cum[2^width] = 65536`.
    pub fn cumulative_frequencies(&self) -> Vec<u32> {
        let n = self.alphabet_size();
        let mut cum = Vec::with_capacity(n + 1);
        let mut acc = 1u32;
        cum.push(acc);
        acc += self.bucket_freqs[0];
        cum.push(acc);
        for (k, &freq) in self
            .bucket_freqs
            .iter()
            .enumerate()
            .take(self.num_buckets())
            .skip(1)
        {
            let size_k = 1usize << (k - 1);
            for _ in 0..size_k {
                acc += freq;
                cum.push(acc);
            }
        }
        cum
    }

    /// Looks up `slot` (`x & 0xFFFF`) in this table, returning `Some((symbol, cum_start, freq))`
    /// or `None` when `slot == 0` (the reserved `FIN` sentinel).
    pub fn decode_slot(&self, slot: u16) -> Option<(u8, u32, u32)> {
        if slot == 0 {
            return None;
        }
        let slot_u32 = u32::from(slot);
        let num_buckets = self.num_buckets();

        if slot_u32 < self.bucket_starts[1] {
            return Some((0, self.bucket_starts[0], self.bucket_freqs[0]));
        }

        for k in 1..num_buckets {
            if slot_u32 < self.bucket_starts[k + 1] {
                let base = self.bucket_starts[k];
                let freq = self.bucket_freqs[k];
                let offset = slot_u32 - base;
                let step = offset / freq;
                let sym = (1u8 << (k - 1)) + (step as u8);
                let cum_start = base + step * freq;
                return Some((sym, cum_start, freq));
            }
        }

        None
    }

    /// Executes one rANS decode step on a normalized state `state >= RANS_LOWER_BOUND`.
    ///
    /// Returns `(symbol, next_state)` or [`BcPackError::InvalidFinState`] if `state & 0xFFFF == 0`.
    pub fn step_decode(&self, state: u32) -> Result<(u8, u32), BcPackError> {
        if state < RANS_LOWER_BOUND {
            return Err(BcPackError::CorruptStream);
        }
        let slot = (state & 0xFFFF) as u16;
        let Some((sym, cum_start, freq)) = self.decode_slot(slot) else {
            return Err(BcPackError::InvalidFinState);
        };
        let high = u64::from(state >> PROB_BITS);
        let rem = u64::from(u32::from(slot) - cum_start);
        let next = u64::from(freq)
            .checked_mul(high)
            .and_then(|v| v.checked_add(rem))
            .ok_or(BcPackError::CorruptStream)?;
        let next_u32 = u32::try_from(next).map_err(|_| BcPackError::CorruptStream)?;
        Ok((sym, next_u32))
    }
}

static TABLES: OnceLock<[[ProbabilityTable; NUM_MODELS]; MAX_WIDTH as usize]> = OnceLock::new();

fn all_tables() -> &'static [[ProbabilityTable; NUM_MODELS]; MAX_WIDTH as usize] {
    TABLES.get_or_init(|| {
        std::array::from_fn(|w_idx| {
            let width = (w_idx as u8) + 1;
            std::array::from_fn(|q_idx| {
                // `width` is in `1..=8` and `q_idx` is in `0..16`, so generation is infallible.
                ProbabilityTable::generate(width, q_idx as u8)
                    .expect("static rANS model parameters are within 1..=8 and 0..16")
            })
        })
    })
}

/// Returns a reference to the cached static [`ProbabilityTable`] for `(width, q)`.
pub fn table(width: u8, q: u8) -> Result<&'static ProbabilityTable, BcPackError> {
    if !(MIN_WIDTH..=MAX_WIDTH).contains(&width) || usize::from(q) >= NUM_MODELS {
        return Err(BcPackError::InvalidHeader);
    }
    Ok(&all_tables()[usize::from(width - 1)][usize::from(q)])
}
