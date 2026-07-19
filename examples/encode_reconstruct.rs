//! End-to-end example: encode data + parity shards, simulate the loss of some
//! shards, and reconstruct them.
//!
//! Run with:
//!
//! ```console
//! cargo run --example encode_reconstruct
//! ```

use reed_solomon_turbo::ReedSolomon;

fn main() -> Result<(), reed_solomon_turbo::Error> {
    // 10 data shards + 4 parity shards: tolerates the loss of any 4 shards.
    let data_shards = 10;
    let parity_shards = 4;
    let shard_len = 64 * 1024;

    let rs = ReedSolomon::new(data_shards, parity_shards)?;

    // Build the shard set: `data + parity` equal-length buffers. The first
    // `data` shards hold the payload; the parity buffers start zeroed and are
    // filled by `encode`.
    let mut shards: Vec<Vec<u8>> = Vec::with_capacity(rs.total_shards());
    for i in 0..data_shards {
        // Some deterministic, non-trivial payload per data shard.
        shards.push((0..shard_len).map(|b| (i * 31 + b * 7 + 3) as u8).collect());
    }
    for _ in 0..parity_shards {
        shards.push(vec![0u8; shard_len]);
    }

    // Compute parity in place, then confirm the parity is consistent.
    rs.encode(&mut shards)?;
    assert!(rs.verify(&shards)?);
    println!("encoded {data_shards}+{parity_shards} shards of {shard_len} bytes; parity verified");

    // Keep a pristine copy so we can check the reconstruction was exact.
    let original = shards.clone();

    // Move into the (buffer, present) form reconstruction consumes, then drop
    // 4 shards (the maximum recoverable): 2 data + 2 parity. Missing buffers
    // must stay at the shard length; they are overwritten in place.
    let mut received: Vec<(Vec<u8>, bool)> = shards.into_iter().map(|s| (s, true)).collect();
    for &lost in &[0usize, 3, 10, 13] {
        received[lost].0.fill(0);
        received[lost].1 = false;
    }
    println!("dropped shards 0, 3, 10, 13; reconstructing...");

    rs.reconstruct(&mut received)?;

    // Every shard is back and byte-identical to the original.
    assert!(received.iter().all(|(_, present)| *present));
    for (i, (shard, _)) in received.iter().enumerate() {
        assert_eq!(shard, &original[i], "shard {i} did not reconstruct exactly");
    }
    println!("all shards reconstructed exactly");

    Ok(())
}
