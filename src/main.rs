use std::io::{self, Read, Write};
use std::process::Command;
use std::thread;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const TOP_K: usize = 15;

struct RawTermiosGuard {
    saved_state: String,
    active: bool,
}

impl RawTermiosGuard {
    fn enter() -> io::Result<Self> {
        let out = Command::new("stty").arg("-g").output()?;
        let saved_state = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let status = Command::new("stty")
            .args(["-icanon", "-echo", "min", "0", "time", "1"])
            .status()?;
        if !status.success() {
            return Err(io::Error::other("stty raw mode failed"));
        }
        Ok(Self {
            saved_state,
            active: true,
        })
    }
}

impl Drop for RawTermiosGuard {
    fn drop(&mut self) {
        if self.active && !self.saved_state.is_empty() {
            let _ = Command::new("stty").arg(&self.saved_state).status();
            let _ = Command::new("stty").arg("echo").status();
        }
    }
}

struct SwWorkspace {
    prev: Vec<[i32; 8]>,
    curr: Vec<[i32; 8]>,
    scalar_prev: Vec<i32>,
    scalar_curr: Vec<i32>,
}

impl SwWorkspace {
    fn new() -> Self {
        Self {
            prev: Vec::new(),
            curr: Vec::new(),
            scalar_prev: Vec::new(),
            scalar_curr: Vec::new(),
        }
    }
}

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sw_diag_left_avx2_batch8(
    q: &[u32],
    targets: &[&[u32]; 8],
    ws: &mut SwWorkspace,
    out_scores: &mut [i32; 8],
) {
    let max_len = targets.iter().map(|t| t.len()).max().unwrap_or(0);
    if q.is_empty() || max_len == 0 {
        *out_scores = [0; 8];
        return;
    }

    let cols = max_len + 1;
    ws.prev.resize(cols, [0i32; 8]);
    ws.curr.resize(cols, [0i32; 8]);
    ws.prev.fill([0i32; 8]);
    ws.curr.fill([0i32; 8]);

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

            let v_prev_diag = unsafe { _mm256_loadu_si256(ws.prev[j].as_ptr() as *const __m256i) };
            let diag = _mm256_add_epi32(v_prev_diag, sub);

            let left_minus_gap = _mm256_sub_epi32(v_left, v_gap);
            v_left = _mm256_max_epi32(_mm256_max_epi32(diag, left_minus_gap), v_zero);

            let v_masked = _mm256_and_si256(v_left, v_active);
            unsafe {
                _mm256_storeu_si256(ws.curr[j + 1].as_mut_ptr() as *mut __m256i, v_masked)
            };
            best_v = _mm256_max_epi32(best_v, v_masked);
        }

        std::mem::swap(&mut ws.prev, &mut ws.curr);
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

#[inline]
fn cmp_candidate(a: (i32, usize), b: (i32, usize)) -> std::cmp::Ordering {
    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

fn push_top_k(top: &mut Vec<(i32, usize)>, cand: (i32, usize), k: usize) {
    if cand.0 <= 0 {
        return;
    }
    if top.len() < k {
        top.push(cand);
        top.sort_unstable_by(|a, b| cmp_candidate(*a, *b));
        return;
    }
    if cmp_candidate(cand, top[k - 1]).is_lt() {
        top[k - 1] = cand;
        top.sort_unstable_by(|a, b| cmp_candidate(*a, *b));
    }
}

fn score_slice_parallel_top_k(
    q: &[u32],
    entries: &[TargetEntry],
    use_avx2: bool,
    num_threads: usize,
    k: usize,
) -> Vec<(i32, usize)> {
    if entries.is_empty() || q.is_empty() || k == 0 {
        return Vec::new();
    }

    let threads = num_threads.max(1).min(entries.len());
    let raw_chunk = entries.len().div_ceil(threads);
    let chunk_size = raw_chunk.div_ceil(8).max(1) * 8;

    let mut per_thread: Vec<Vec<(i32, usize)>> = (0..threads).map(|_| Vec::new()).collect();

    thread::scope(|s| {
        for (t_idx, (chunk, out)) in entries
            .chunks(chunk_size)
            .zip(per_thread.iter_mut())
            .enumerate()
        {
            let base_idx = t_idx * chunk_size;
            s.spawn(move || {
                let mut local_top: Vec<(i32, usize)> = Vec::with_capacity(k + 1);
                let mut ws = SwWorkspace::new();
                let mut i = 0;

                if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let empty: &[u32] = &[];
                        while i < chunk.len() {
                            let rem = (chunk.len() - i).min(8);
                            let batch: [&[u32]; 8] = std::array::from_fn(|lane| {
                                if lane < rem {
                                    &chunk[i + lane].chars
                                } else {
                                    empty
                                }
                            });
                            let mut scores = [0i32; 8];
                            // SAFETY: guarded by `is_x86_feature_detected!("avx2")`.
                            unsafe {
                                sw_diag_left_avx2_batch8(q, &batch, &mut ws, &mut scores)
                            };

                            for lane in 0..rem {
                                let score = scores[lane];
                                let global_idx = base_idx + i + lane;
                                push_top_k(&mut local_top, (score, global_idx), k);
                            }
                            i += rem;
                        }
                    }
                } else {
                    while i < chunk.len() {
                        let score = sw_diag_left_scalar_predecoded(
                            q,
                            &chunk[i].chars,
                            &mut ws.scalar_prev,
                            &mut ws.scalar_curr,
                        );
                        let global_idx = base_idx + i;
                        push_top_k(&mut local_top, (score, global_idx), k);
                        i += 1;
                    }
                }

                *out = local_top;
            });
        }
    });

    let mut merged: Vec<(i32, usize)> = per_thread.into_iter().flatten().collect();
    merged.sort_unstable_by(|a, b| cmp_candidate(*a, *b));
    merged.truncate(k);
    merged
}

fn render_screen(
    stdout: &mut io::Stdout,
    query: &str,
    threads: usize,
    use_avx2: bool,
    elapsed_ms: Option<f64>,
    mb_per_sec: Option<f64>,
    hits: &[(i32, usize)],
    entries: &[TargetEntry],
) {
    let _ = write!(stdout, "\x1b[2J\x1b[H");
    let _ = writeln!(
        stdout,
        "Live SW Search | Threads: {threads} | AVX2: {use_avx2} | Esc/Ctrl+C to quit"
    );
    let _ = writeln!(stdout, "query> {query}");
    match (elapsed_ms, mb_per_sec) {
        (Some(ms), Some(bw)) => {
            let _ = writeln!(stdout, "Last pass: {ms:.2} ms ({bw:.2} MB/s) | Top {TOP_K}:");
        }
        _ => {
            let _ = writeln!(stdout, "Type to search...");
        }
    }
    for (rank, (score, idx)) in hits.iter().enumerate() {
        let _ = writeln!(stdout, "{:2}. [{:4}] {}", rank + 1, score, entries[*idx].raw);
    }
    let _ = stdout.flush();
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

    let _raw_guard = match RawTermiosGuard::enter() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Failed to enable raw terminal mode: {e}");
            return;
        }
    };

    let mut stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut query = String::new();
    let mut hits: Vec<(i32, usize)> = Vec::new();
    let mut last_ms: Option<f64> = None;
    let mut last_bw: Option<f64> = None;

    render_screen(&mut stdout, &query, threads, use_avx2, None, None, &hits, &entries);

    let mut buf = [0u8; 64];
    loop {
        let n = match stdin.read(&mut buf) {
            Ok(0) => continue,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::TimedOut => continue,
            Err(_) => break,
        };

        let mut changed = false;
        let mut quit = false;

        // Drain all currently queued keystrokes so fast typing runs on the latest string.
        let mut pending = Vec::with_capacity(n);
        pending.extend_from_slice(&buf[..n]);
        while let Ok(m) = stdin.read(&mut buf) {
            if m == 0 {
                break;
            }
            pending.extend_from_slice(&buf[..m]);
        }

        let mut i = 0;
        while i < pending.len() {
            let b = pending[i];
            if b == 3 || b == 27 {
                quit = true;
                break;
            } else if b == 8 || b == 127 {
                query.pop();
                changed = true;
                i += 1;
            } else if b == b'\r' || b == b'\n' {
                i += 1;
            } else if b >= 0x20 {
                if let Ok(s) = std::str::from_utf8(&pending[i..]) {
                    if let Some(ch) = s.chars().next() {
                        query.push(ch);
                        changed = true;
                        i += ch.len_utf8();
                        continue;
                    }
                }
                i += 1;
            } else {
                i += 1;
            }
        }

        if quit {
            break;
        }

        if changed {
            if query.is_empty() {
                hits.clear();
                last_ms = None;
                last_bw = None;
            } else {
                let q_chars: Vec<u32> = query.chars().map(|c| c as u32).collect();
                let start = Instant::now();
                hits = score_slice_parallel_top_k(&q_chars, &entries, use_avx2, threads, TOP_K);
                let sec = start.elapsed().as_secs_f64();
                last_ms = Some(sec * 1000.0);
                last_bw = Some((total_bytes as f64 / 1_048_576.0) / sec);
            }
            render_screen(
                &mut stdout,
                &query,
                threads,
                use_avx2,
                last_ms,
                last_bw,
                &hits,
                &entries,
            );
        }
    }
}