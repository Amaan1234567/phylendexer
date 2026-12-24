use std::{cmp::max, time::Instant};


fn smith_waterman_algorithm(query: String, target: String) -> i32{
    let K = target.len()as i32/2;

    let query_chars = query.chars().collect::<Vec<char>>();
    let target_chars = target.chars().collect::<Vec<char>>();

    let mut dp: Vec<Vec<i32>> = vec![vec![0;target.len()+1];query.len()+1];
    let mut score = 0;
    for i in 1..query.len()+1 {
        for j in 1..target.len()+1 {
            let s;
            if query_chars[i-1] == target_chars[j-1] {
                s = 16;
            } else {
                s = -1;
            }
            let hij:i32  = dp[i-1][j-1]+s;
            // if dp[i-1][j] > K || dp[i][j-1] > K {
            //     return 0;
            // }
            dp[i][j] = hij.max(dp[i][j-1]-1).max(0);
            score = max(dp[i][j], score);
        }
    }

    return score;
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

    // 10 * 25 * 20 * 20 = 100,000 unique filenames
    let mut dataset = Vec::with_capacity(100_000);

    for (p_idx, prefix) in prefixes.iter().enumerate() {
        for (d_idx, domain) in domains.iter().enumerate() {
            for (m_idx, modifier) in modifiers.iter().enumerate() {
                for (e_idx, ext) in extensions.iter().enumerate() {
                    let hash = p_idx + d_idx + m_idx + e_idx;
                    
                    let name = match hash % 4 {
                        // 25%: Very long Java/enterprise or timestamped build artifact filenames (~85–155 chars)
                        0 => format!(
                            "org.apache.hadoop.hbase.regionserver.wal.{prefix}{domain}{modifier}_partition_{d_idx:04}_sha256_9f86d081884c7d659a2feaa0c55ad015.{ext}"
                        ),
                        // 25%: Standard kebab-case filenames (~20–35 chars)
                        1 => format!("{prefix}{domain}{modifier}-{p_idx}.{ext}").replace('_', "-"),
                        // 50%: Standard snake_case filenames (~18–32 chars)
                        _ => format!("{prefix}{domain}{modifier}_{d_idx}.{ext}"),
                    };
                    dataset.push(name);
                }
            }
        }
    }

    dataset
}


fn main(){
    let dataset = generate_mixed_100k_filenames();

    let queries = [
        "s",
        "sm",
        "smi",
        "smit",
        "smith",
        "smith_",
        "smith_waterman_sim", // Medium (32 chars)
        "org.apache.hadoop.hbase.regionserver.wal.async_smith_waterman_avx2_partition_0000_sha256.rs", // Long (91 chars - exceeds 64-byte lanes)
        "smitwaman_avx2", // Short (7 chars)
    ];

    for query in queries {
        let start = Instant::now();
        let mut best_score = 0;
        let total_bytes: usize = dataset.iter().map(|s| s.len()).sum();
        let mut best_match=&"".to_string();
        for target in &dataset {
            // Replace with your Smith-Waterman function call:
            let score = smith_waterman_algorithm(query.to_string(), target.to_string());
            if score > best_score {
                best_score = score;
                best_match = target;
            }
        }

        let elapsed = start.elapsed();
        let mb_per_sec = (total_bytes as f64 / 1_048_576.0) / elapsed.as_secs_f64();
        println!(
            "Query len {:2} | Time: {:6.2} ms | Throughput: {:7.2} MB/s | Best: {} Best Match {}",
            query.len(),
            elapsed.as_secs_f64() * 1000.0,
            mb_per_sec,
            best_score,
            best_match
        );
    }

}
