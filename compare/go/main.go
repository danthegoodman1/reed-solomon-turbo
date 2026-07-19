// Go klauspost/reedsolomon side of the self-contained comparison benchmark.
//
// The protocol here is identical to the Rust turbo runner
// (compare/rust/src/main.rs): the same five configs, the same shard-buffer
// layout policy (BENCH_LAYOUT), the same per-process sectioning
// (BENCH_SECTION), and the same ~300ms clock warmup + ~100ms serial warmup
// tail, so the two outputs are directly comparable.
package main

import (
	"fmt"
	"os"
	"sort"
	"time"

	"github.com/klauspost/reedsolomon"
)

type cfg struct {
	data, parity, shardSize, iters int
}

var configs = []cfg{
	{4, 2, 4 << 10, 8000},
	{4, 2, 16 << 20, 10},
	{10, 4, 1 << 20, 60},
	{10, 30, 1 << 20, 20},
	{50, 20, 256 << 10, 30},
}

func size(n int) string {
	if n >= 1<<20 {
		return fmt.Sprintf("%dMB", n>>20)
	}
	return fmt.Sprintf("%dKB", n>>10)
}

// 3 warmup iterations, then iters timed iterations; reports min + median and
// GB/s over the median. Output format matches the Rust runner and is parsed
// by compare/merge_table.py.
func bench(name string, dataBytes, iters int, f func()) {
	for i := 0; i < 3; i++ {
		f()
	}
	times := make([]time.Duration, 0, iters)
	for i := 0; i < iters; i++ {
		t := time.Now()
		f()
		times = append(times, time.Since(t))
	}
	sort.Slice(times, func(a, b int) bool { return times[a] < times[b] })
	med := times[len(times)/2]
	gbs := float64(dataBytes) / med.Seconds() / 1e9
	fmt.Printf("  %-34s min %12v  med %12v  %8.2f GB/s\n", name, times[0], med, gbs)
}

// Per-shard gap inside a pooled allocation: one page plus one cache line, so
// consecutive shards differ in page offset by 64 bytes (see the Rust runner
// for the full rationale).
const stagger = 4096 + 64

func layoutNaive() bool {
	switch os.Getenv("BENCH_LAYOUT") {
	case "", "staggered":
		return false
	case "naive":
		return true
	default:
		panic(fmt.Sprintf("BENCH_LAYOUT=%q (expected \"staggered\" or \"naive\")", os.Getenv("BENCH_LAYOUT")))
	}
}

func carve(n, shardSize int) [][]byte {
	shards := make([][]byte, n)
	if layoutNaive() {
		for i := range shards {
			shards[i] = make([]byte, shardSize)
		}
		return shards
	}
	stride := (shardSize+63)/64*64 + stagger
	pool := make([]byte, n*stride)
	for i := range shards {
		off := i * stride
		shards[i] = pool[off : off+shardSize : off+shardSize]
	}
	return shards
}

// Deterministic non-trivial fill (a tiny SplitMix64), matching the Rust
// runner. Data content does not affect GF(2^8) throughput.
func fill(buf []byte, seed uint64) {
	x := seed + 0x9E3779B97F4A7C15
	for i := 0; i < len(buf); i += 8 {
		z := x
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		z ^= z >> 31
		for j := 0; j < 8 && i+j < len(buf); j++ {
			buf[i+j] = byte(z >> (8 * j))
		}
		x += 0x9E3779B97F4A7C15
	}
}

// ~300ms of unmeasured real work so the CPU reaches steady-state frequency,
// then a ~100ms single-goroutine tail so the scheduler's placement of the
// main thread converges (identical in the Rust runner).
func warmup() {
	enc, err := reedsolomon.New(10, 4)
	if err != nil {
		panic(err)
	}
	shards := carve(14, 1<<20)
	for i := 0; i < 10; i++ {
		fill(shards[i], uint64(0x1000+i))
	}
	t0 := time.Now()
	for time.Since(t0) < 300*time.Millisecond {
		if err := enc.Encode(shards); err != nil {
			panic(err)
		}
	}
	enc1, err := reedsolomon.New(10, 4, reedsolomon.WithMaxGoroutines(1))
	if err != nil {
		panic(err)
	}
	t0 = time.Now()
	for time.Since(t0) < 100*time.Millisecond {
		if err := enc1.Encode(shards); err != nil {
			panic(err)
		}
	}
}

func runCfg(c cfg, opts []reedsolomon.Option) {
	enc, err := reedsolomon.New(c.data, c.parity, opts...)
	if err != nil {
		panic(err)
	}
	shards := carve(c.data+c.parity, c.shardSize)
	for i := 0; i < c.data; i++ {
		fill(shards[i], uint64(i))
	}
	dataBytes := c.data * c.shardSize
	name := fmt.Sprintf("%d+%d shard=%s", c.data, c.parity, size(c.shardSize))

	bench(name+" encode", dataBytes, c.iters, func() {
		if err := enc.Encode(shards); err != nil {
			panic(err)
		}
	})

	ok, err := enc.Verify(shards)
	if err != nil || !ok {
		panic("verify failed")
	}

	// Reconstruct: lose 1 data + 1 parity shard each iteration. Zero-length
	// slices with retained capacity are reused by klauspost (no realloc).
	bench(name+" reconstruct", dataBytes, c.iters, func() {
		shards[0] = shards[0][:0]
		shards[c.data] = shards[c.data][:0]
		if err := enc.Reconstruct(shards); err != nil {
			panic(err)
		}
	})
}

func main() {
	// BENCH_SECTION selects which section runs in this process (its own
	// warmup), so the nanosecond-scale 4KB rows of every section and language
	// start from the same fresh hot state. Unset runs both back-to-back.
	var sections []bool
	switch os.Getenv("BENCH_SECTION") {
	case "":
		sections = []bool{false, true}
	case "default":
		sections = []bool{false}
	case "single":
		sections = []bool{true}
	default:
		panic(fmt.Sprintf("BENCH_SECTION=%q (expected \"default\" or \"single\")", os.Getenv("BENCH_SECTION")))
	}
	warmup()
	for _, single := range sections {
		label := "default (auto goroutines)"
		var opts []reedsolomon.Option
		if single {
			label = "single goroutine"
			opts = []reedsolomon.Option{reedsolomon.WithMaxGoroutines(1)}
		}
		fmt.Printf("== klauspost/reedsolomon %s ==\n", label)
		for _, c := range configs {
			runCfg(c, opts)
		}
	}
}
