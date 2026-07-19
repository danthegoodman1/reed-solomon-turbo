//! `reed-solomon-turbo` side of the self-contained comparison benchmark.
//!
//! The protocol here mirrors the Go `klauspost/reedsolomon` runner
//! (`compare/go/main.go`) exactly so the two are directly comparable:
//! identical configs, identical shard-buffer layout policy (`BENCH_LAYOUT`),
//! identical per-process sectioning (`BENCH_SECTION`), and an identical
//! ~300 ms clock warmup + ~100 ms serial warmup tail. It is deliberately
//! self-contained (no shared harness crate) so `compare/` works straight from
//! a clone of the published crate.
//!
//! Output format (one line per measured op) is parsed by
//! `compare/merge_table.py`:
//! `  <name>   min <t>  med <t>  <GB/s> GB/s`.

use std::time::Instant;

use reed_solomon_turbo::ReedSolomon;

struct Cfg {
    data: usize,
    parity: usize,
    shard_size: usize,
    iters: usize,
}

// The five configs, identical to the Go runner and the project gate.
const CONFIGS: &[Cfg] = &[
    Cfg { data: 4, parity: 2, shard_size: 4 << 10, iters: 8000 },
    Cfg { data: 4, parity: 2, shard_size: 16 << 20, iters: 10 },
    Cfg { data: 10, parity: 4, shard_size: 1 << 20, iters: 60 },
    Cfg { data: 10, parity: 30, shard_size: 1 << 20, iters: 20 },
    Cfg { data: 50, parity: 20, shard_size: 256 << 10, iters: 30 },
];

fn size(n: usize) -> String {
    if n >= 1 << 20 {
        format!("{}MB", n >> 20)
    } else {
        format!("{}KB", n >> 10)
    }
}

/// 3 warmup iterations, then `iters` timed iterations; reports min + median
/// and GB/s over the median (data bytes = data shards x shard size).
fn bench(name: &str, data_bytes: usize, iters: usize, mut f: impl FnMut()) {
    for _ in 0..3 {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f();
        times.push(t.elapsed());
    }
    times.sort();
    let min = times[0];
    let med = times[times.len() / 2];
    let gbs = data_bytes as f64 / med.as_secs_f64() / 1e9;
    println!("  {name:<34} min {min:>12.3?}  med {med:>12.3?}  {gbs:>8.2} GB/s");
}

// ---- shard-buffer layout (BENCH_LAYOUT), identical to the Go runner --------

/// Per-shard gap inside a pooled allocation: one page plus one cache line, so
/// consecutive shards differ in page offset by 64 bytes. Shard sizes are 4 KB
/// multiples, so naively allocated shards otherwise share identical
/// page-offset bits and collide on the same L1/L2 cache sets — an allocator
/// artifact, removed equally from both languages by the staggered layout.
const STAGGER: usize = 4096 + 64;

fn pool_stride(shard_len: usize) -> usize {
    shard_len.div_ceil(64) * 64 + STAGGER
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Staggered,
    Naive,
}

fn layout() -> Layout {
    match std::env::var("BENCH_LAYOUT").as_deref() {
        Err(_) | Ok("staggered") => Layout::Staggered,
        Ok("naive") => Layout::Naive,
        Ok(other) => panic!("BENCH_LAYOUT={other:?} (expected \"staggered\" or \"naive\")"),
    }
}

/// Owns one shard set's backing memory under the active layout. Sets are
/// allocated up front and kept alive for the whole process: freeing a large
/// allocation would raise glibc's dynamic mmap threshold and silently move
/// later configs' shards off mmap (the naive layout's defining property).
struct ShardSet {
    n: usize,
    len: usize,
    pool: Vec<u8>,
    bufs: Vec<Vec<u8>>,
}

impl ShardSet {
    fn new(n: usize, len: usize) -> ShardSet {
        match layout() {
            Layout::Staggered => ShardSet {
                n,
                len,
                pool: vec![0u8; n * pool_stride(len)],
                bufs: Vec::new(),
            },
            Layout::Naive => ShardSet {
                n,
                len,
                pool: Vec::new(),
                bufs: (0..n).map(|_| vec![0u8; len]).collect(),
            },
        }
    }

    fn shards(&mut self) -> Vec<&mut [u8]> {
        if self.bufs.is_empty() {
            let (n, len) = (self.n, self.len);
            let skip = pool_stride(len) - len;
            let mut pool = &mut self.pool[..];
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let (shard, rest) = pool.split_at_mut(len);
                out.push(shard);
                let (_, rest) = rest.split_at_mut(if i + 1 < n { skip } else { 0 });
                pool = rest;
            }
            out
        } else {
            self.bufs.iter_mut().map(|b| &mut b[..]).collect()
        }
    }
}

// ---- section selection (BENCH_SECTION), identical to the Go runner ---------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    All,
    Default,
    Single,
}

fn section() -> Section {
    match std::env::var("BENCH_SECTION").as_deref() {
        Err(_) => Section::All,
        Ok("default") => Section::Default,
        Ok("single") => Section::Single,
        Ok(other) => panic!("BENCH_SECTION={other:?} (expected \"default\" or \"single\")"),
    }
}

/// ~300 ms of unmeasured real work so the CPU reaches steady-state frequency
/// before the first configs are measured (identical warmup in the Go runner).
fn clock_warmup(mut f: impl FnMut()) {
    let t0 = Instant::now();
    while t0.elapsed().as_millis() < 300 {
        f();
    }
}

/// Deterministic non-trivial fill (a tiny SplitMix64), so the codec does real
/// work and both languages see equivalent data without an RNG dependency.
/// Data content does not affect GF(2^8) kernel throughput.
fn fill(buf: &mut [u8], seed: u64) {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for chunk in buf.chunks_mut(8) {
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        for (i, b) in chunk.iter_mut().enumerate() {
            *b = (z >> (8 * i)) as u8;
        }
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    }
}

fn main() {
    // Allocate every shard set up front under the active layout.
    let mut sets: Vec<(ShardSet, ShardSet)> = CONFIGS
        .iter()
        .map(|c| {
            let n = c.data + c.parity;
            (ShardSet::new(n, c.shard_size), ShardSet::new(n, c.shard_size))
        })
        .collect();

    {
        // Warm up with the DEFAULT (auto-thread) codec at 10+4 @ 1MB, mirroring
        // the Go runner, which also spawns the worker pool before anything is
        // measured; then a ~100 ms single-thread serial tail so the scheduler's
        // placement of the main thread converges before the nanosecond-scale
        // 4 KB rows are measured.
        let c = &CONFIGS[2];
        let r = ReedSolomon::new(c.data, c.parity).unwrap();
        let mut shards = sets[2].0.shards();
        for (i, s) in shards.iter_mut().enumerate().take(c.data) {
            fill(s, 0x1000 + i as u64);
        }
        clock_warmup(|| r.encode(&mut shards).unwrap());
        let r1 = ReedSolomon::new(c.data, c.parity).unwrap().with_max_threads(1);
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 100 {
            r1.encode(&mut shards).unwrap();
        }
    }

    let section = section();
    if section != Section::Single {
        run_section("== reed-solomon-turbo default ==", &mut sets, |k, m| {
            ReedSolomon::new(k, m).unwrap()
        });
    }
    if section != Section::Default {
        run_section("== reed-solomon-turbo single-thread ==", &mut sets, |k, m| {
            ReedSolomon::new(k, m).unwrap().with_max_threads(1)
        });
    }
}

fn run_section(
    header: &str,
    sets: &mut [(ShardSet, ShardSet)],
    codec: impl Fn(usize, usize) -> ReedSolomon,
) {
    println!("{header}");
    for (c, (shard_set, rec_set)) in CONFIGS.iter().zip(sets.iter_mut()) {
        let r = codec(c.data, c.parity);
        let mut shards = shard_set.shards();
        for (i, s) in shards.iter_mut().enumerate().take(c.data) {
            fill(s, i as u64);
        }
        let data_bytes = c.data * c.shard_size;
        let name = format!("{}+{} shard={}", c.data, c.parity, size(c.shard_size));

        bench(&format!("{name} encode"), data_bytes, c.iters, || {
            r.encode(&mut shards).unwrap();
        });
        assert!(r.verify(&shards).unwrap());

        // Reconstruct: lose 1 data + 1 parity shard per iteration; buffers stay
        // allocated (`shards` is untouched and holds the expected bytes).
        let mut rec: Vec<(&mut [u8], bool)> =
            rec_set.shards().into_iter().map(|s| (s, true)).collect();
        for (dst, src) in rec.iter_mut().zip(shards.iter()) {
            dst.0.copy_from_slice(src);
            dst.1 = true;
        }
        bench(&format!("{name} reconstruct"), data_bytes, c.iters, || {
            rec[0].1 = false;
            rec[c.data].1 = false;
            r.reconstruct(&mut rec).unwrap();
        });
        assert_eq!(rec[0].0, shards[0]);
        assert_eq!(rec[c.data].0, shards[c.data]);
    }
}
