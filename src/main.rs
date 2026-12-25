use std::thread;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

fn sw_diag_left_scalar_predecoded(
    q: &[u32],
    t: &[u32],
    prev: &mut Vec<i32>,
    curr: &mut Vec<i32>,
) -> i32 {
    if q.is_empty() || t.is_empty() {
        return 0;
    }
    let n = t.len() + 1;
    prev.clear();
    prev.resize(n, 0);
    curr.clear();
    curr.resize(n, 0);

    let mut best = 0;
    for &qc in q {
        let mut left = 0i32;
        for (j, &tc) in t.iter().enumerate() {
            let s = if qc == tc { 16 } else { -1 };
            let diag = prev[j] + s;
            left = diag.max(left - 1).max(0);
            curr[j + 1] = left;
            if left > best {
                best = left;
            }
        }
        std::mem::swap(prev, curr);
    }
    best
}

/// Scores a batch of 8 targets against one pre-decoded query using AVX2.
/// Empty/unused lanes should be passed as `&[]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sw_diag_left_avx2_batch8(
    q: &[u32],
    targets: &[&[u32]; 8],
    out_scores: &mut [i32; 8],
) {
    let max_len = targets.iter().map(|t| t.len()).max().unwrap_or(0);
    if q.is_empty() || max_len == 0 {
        *out_scores = [0; 8];
        return;
    }

    let cols = max_len + 1;
    let mut prev = vec![[0i32; 8]; cols];
    let mut curr = vec![[0i32; 8]; cols];
    let mut best_v = _mm256_setzero_si256();

    let v_match = _mm256_set1_epi32(16);
    let v_mis = _mm256_set1_epi32(-1);
    let v_gap = _mm256_set1_epi32(1);
    let v_zero = _mm256_setzero_si256();

    for &qc in q {
        let v_qc = _mm256_set1_epi32(qc as i32);
        let mut v_left = _mm256_setzero_si256();

        for j in 0..max_len {
            let mut t_lanes = [u32::MAX; 8];
            let mut active_mask = [0i32; 8];
            for k in 0..8 {
                if j < targets[k].len() {
                    t_lanes[k] = targets[k][j];
                    active_mask[k] = -1;
                }
            }

            let v_tc = unsafe { _mm256_loadu_si256(t_lanes.as_ptr() as *const __m256i) };
            let v_active = unsafe { _mm256_loadu_si256(active_mask.as_ptr() as *const __m256i) };

            let eq = _mm256_cmpeq_epi32(v_qc, v_tc);
            let sub = _mm256_blendv_epi8(v_mis, v_match, eq);

            let v_prev_diag = unsafe { _mm256_loadu_si256(prev[j].as_ptr() as *const __m256i) };
            let diag = _mm256_add_epi32(v_prev_diag, sub);

            let left_minus_gap = _mm256_sub_epi32(v_left, v_gap);
            v_left = _mm256_max_epi32(_mm256_max_epi32(diag, left_minus_gap), v_zero);

            let v_masked = _mm256_and_si256(v_left, v_active);
            unsafe { _mm256_storeu_si256(curr[j + 1].as_mut_ptr() as *mut __m256i, v_masked) };
            best_v = _mm256_max_epi32(best_v, v_masked);
        }

        std::mem::swap(&mut prev, &mut curr);
    }

    unsafe { _mm256_storeu_si256(out_scores.as_mut_ptr() as *mut __m256i, best_v) };
}

struct TargetEntry {
    raw: String,
    chars: Vec<u32>,
}

fn generate_mixed_100k_filenames() -> Vec<String> {
    let prefixes = [
        "", "lib", "mod_", "test_", "bench_", "core_", "sys_", "async_", "fast_", "old_",
    ];
    let domains = [
        "smith_waterman", "myers_diff", "file_indexer", "mmap_reader", "simd_kernel",
        "utf8_parser", "query_engine", "cache_arena", "wal_segment", "net_socket",
        "dir_walker", "hash_table", "ring_buffer", "thread_pool", "cli_config",
        "log_rotator", "metrics_agg", "auth_token", "storage_page", "btree_node",
        "event_loop", "ipc_channel", "regex_dfa", "bloom_filter", "trie_index",
    ];
    let modifiers = [
        "", "_v1", "_v2", "_avx2", "_scalar", "_impl", "_utils", "_types", "_error", "_linux",
        "_2026", "_backup", "_final", "_draft", "_prod", "_debug", "_min", "_helper", "_spec", "_bench",
    ];
    let extensions = [
        "rs", "toml", "json", "md", "lock", "sh", "py", "cpp", "h", "yaml",
        "txt", "log", "csv", "sql", "wasm", "tar.gz", "svg", "png", "pdf", "conf",
    ];

    let mut dataset = Vec::with_capacity(100_000);
    for (p_idx, prefix) in prefixes.iter().enumerate() {
        for (d_idx, domain) in domains.iter().enumerate() {
            for (m_idx, modifier) in modifiers.iter().enumerate() {
                for (e_idx, ext) in extensions.iter().enumerate() {
                    let hash = p_idx + d_idx + m_idx + e_idx;
                    let name = match hash % 4 {
                        0 => format!(
                            "org.apache.hadoop.hbase.regionserver.wal.{prefix}{domain}{modifier}_partition_{d_idx:04}_sha256_9f86d081884c7d659a2feaa0c55ad015.{ext}"
                        ),
                        1 => format!("{prefix}{domain}{modifier}-{p_idx}.{ext}").replace('_', "-"),
                        _ => format!("{prefix}{domain}{modifier}_{d_idx}.{ext}"),
                    };
                    dataset.push(name);
                }
            }
        }
    }
    dataset
}

fn generate_queries_1000() -> Vec<String> {
    let prefixes = [
        "", "lib", "mod_", "test_", "bench_", "core_", "sys_", "async_", "fast_", "old_",
    ];
    let domains = [
        "smith_waterman", "myers_diff", "file_indexer", "mmap_reader", "simd_kernel",
        "utf8_parser", "query_engine", "cache_arena", "wal_segment", "net_socket",
        "dir_walker", "hash_table", "ring_buffer", "thread_pool", "cli_config",
        "log_rotator", "metrics_agg", "auth_token", "storage_page", "btree_node",
        "event_loop", "ipc_channel", "regex_dfa", "bloom_filter", "trie_index",
    ];
    let modifiers = [
        "", "_v1", "_v2", "_avx2", "_scalar", "_impl", "_utils", "_types", "_error", "_linux",
        "_2026", "_backup", "_final", "_draft", "_prod", "_debug", "_min", "_helper", "_spec", "_bench",
    ];
    let extensions = [
        "rs", "toml", "json", "md", "lock", "sh", "py", "cpp", "h", "yaml",
        "txt", "log", "csv", "sql", "wasm", "tar.gz", "svg", "png", "pdf", "conf",
    ];

    let mut queries = Vec::with_capacity(1000);

    let short_seeds = [
        "s", "sm", "smi", "smit", "smith", "smith_", "smitwaman_avx2",
        "avx2", "wal", "mmap", "simd", "utf8", "trie", "btree", "sha256",
    ];
    for i in 0..100 {
        let base = short_seeds[i % short_seeds.len()];
        let q = match i % 5 {
            0 => base.to_string(),
            1 => format!("{base}_{}", i % 20),
            2 => base.replace('_', "-"),
            3 => format!("{base}.{}", extensions[i % extensions.len()]),
            _ => format!("{}{}", prefixes[i % prefixes.len()], base),
        };
        queries.push(q);
    }

    for i in 0..450 {
        let p = prefixes[i % prefixes.len()];
        let d = domains[(i * 7) % domains.len()];
        let m = modifiers[(i * 3) % modifiers.len()];
        let e = extensions[(i * 5) % extensions.len()];
        let q = match i % 4 {
            0 => format!("{d}{m}"),
            1 => format!("{p}{d}{m}.{e}"),
            2 => format!("{d}_{}", i % 25),
            _ => format!("{p}{d}-{}.{}", i % 10, e).replace('_', "-"),
        };
        queries.push(q);
    }

    for i in 0..350 {
        let p = prefixes[i % prefixes.len()];
        let d = domains[(i * 11) % domains.len()];
        let m = modifiers[(i * 13) % modifiers.len()];
        let e = extensions[(i * 17) % extensions.len()];
        let part = i % 25;
        let q = if i % 2 == 0 {
            format!(
                "org.apache.hadoop.hbase.regionserver.wal.{p}{d}{m}_partition_{part:04}_sha256.{e}"
            )
        } else {
            format!("regionserver.wal.{p}{d}{m}_partition_{part:04}")
        };
        queries.push(q);
    }

    let misses = [
        "zzzz_nonexistent_file",
        "xxxxxxxxx.bin",
        "qqq_99999_missing",
        "no_match_here_at_all",
    ];
    for i in 0..100 {
        queries.push(format!("{}_{i}", misses[i % misses.len()]));
    }

    queries.truncate(1000);
    queries
}

fn score_slice_parallel(
    q: &[u32],
    entries: &[TargetEntry],
    use_avx2: bool,
    num_threads: usize,
) -> (i32, usize) {
    if entries.is_empty() || q.is_empty() {
        return (0, 0);
    }

    let threads = num_threads.max(1).min(entries.len());
    let raw_chunk = entries.len().div_ceil(threads);
    let chunk_size = raw_chunk.div_ceil(8).max(1) * 8;

    let mut best_scores = vec![(0i32, usize::MAX); threads];

    thread::scope(|s| {
        for (t_idx, (chunk, out)) in entries
            .chunks(chunk_size)
            .zip(best_scores.iter_mut())
            .enumerate()
        {
            let base_idx = t_idx * chunk_size;
            s.spawn(move || {
                let mut local_best = 0i32;
                let mut local_idx = usize::MAX;
                let mut i = 0;

                if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let empty: &[u32] = &[];
                        while i < chunk.len() {
                            let rem = (chunk.len() - i).min(8);
                            let batch: [&[u32]; 8] = std::array::from_fn(|k| {
                                if k < rem {
                                    &chunk[i + k].chars
                                } else {
                                    empty
                                }
                            });
                            let mut scores = [0i32; 8];
                            // SAFETY: guarded by `is_x86_feature_detected!("avx2")`.
                            unsafe { sw_diag_left_avx2_batch8(q, &batch, &mut scores) };

                            for k in 0..rem {
                                let score = scores[k];
                                let global_idx = base_idx + i + k;
                                if score > local_best
                                    || (score == local_best && score > 0 && global_idx < local_idx)
                                {
                                    local_best = score;
                                    local_idx = global_idx;
                                }
                            }
                            i += rem;
                        }
                    }
                } else {
                    let mut prev = Vec::new();
                    let mut curr = Vec::new();
                    while i < chunk.len() {
                        let score =
                            sw_diag_left_scalar_predecoded(q, &chunk[i].chars, &mut prev, &mut curr);
                        let global_idx = base_idx + i;
                        if score > local_best
                            || (score == local_best && score > 0 && global_idx < local_idx)
                        {
                            local_best = score;
                            local_idx = global_idx;
                        }
                        i += 1;
                    }
                }

                *out = (local_best, local_idx);
            });
        }
    });

    let mut best_score = 0;
    let mut best_idx = 0;
    for (score, idx) in best_scores {
        if score > best_score || (score == best_score && score > 0 && idx < best_idx) {
            best_score = score;
            best_idx = idx;
        }
    }
    (best_score, best_idx)
}

fn main() {
    let dataset = generate_mixed_100k_filenames();
    let total_bytes: usize = dataset.iter().map(|s| s.len()).sum();

    let mut entries: Vec<TargetEntry> = dataset
        .into_iter()
        .map(|raw| {
            let chars = raw.chars().map(|c| c as u32).collect();
            TargetEntry { raw, chars }
        })
        .collect();
    entries.sort_by_key(|e| e.chars.len());

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let max_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let threads: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(max_threads)
        .max(1);

    let query_limit: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000)
        .clamp(1, 1000);

    let queries = generate_queries_1000();
    let predecoded_queries: Vec<(String, Vec<u32>)> = queries
        .into_iter()
        .take(query_limit)
        .map(|q| {
            let chars = q.chars().map(|c| c as u32).collect();
            (q, chars)
        })
        .collect();

    println!(
        "Dataset: {} targets ({:.2} MB) | Queries: {} | Threads: {} | AVX2: {}",
        entries.len(),
        total_bytes as f64 / 1_048_576.0,
        predecoded_queries.len(),
        threads,
        use_avx2
    );

    let mut total_elapsed = 0.0f64;
    let mut min_ms = f64::INFINITY;
    let mut max_ms = 0.0f64;
    let mut top_score = 0;
    let mut top_match = "";

    let bench_start = Instant::now();
    for (idx, (raw_q, q_chars)) in predecoded_queries.iter().enumerate() {
        let q_start = Instant::now();
        let (best_score, best_idx) = score_slice_parallel(q_chars, &entries, use_avx2, threads);
        let q_elapsed = q_start.elapsed().as_secs_f64();
        let ms = q_elapsed * 1000.0;

        total_elapsed += q_elapsed;
        min_ms = min_ms.min(ms);
        max_ms = max_ms.max(ms);

        if best_score > top_score {
            top_score = best_score;
            top_match = if best_score > 0 {
                entries[best_idx].raw.as_str()
            } else {
                raw_q.as_str()
            };
        }

        if (idx + 1) % 100 == 0 || idx + 1 == predecoded_queries.len() {
            eprintln!(
                "Threads {threads} | progress {}/{}",
                idx + 1,
                predecoded_queries.len()
            );
        }
    }

    let wall_sec = bench_start.elapsed().as_secs_f64();
    let total_dataset_mb = (total_bytes as f64 / 1_048_576.0) * predecoded_queries.len() as f64;
    let agg_mb_per_sec = total_dataset_mb / wall_sec;

    println!(
        "Threads {:2} | Wall: {:7.2} ms | Avg/q: {:6.2} ms (min {:5.2}, max {:6.2}) | Agg: {:8.2} MB/s | Top: {} ({})",
        threads,
        wall_sec * 1000.0,
        (total_elapsed * 1000.0) / predecoded_queries.len() as f64,
        min_ms,
        max_ms,
        agg_mb_per_sec,
        top_score,
        top_match
    );
}