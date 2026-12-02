//! Benchmark 2-fuzzy vs 8-fuzzy latency across Stage-1 decoder and full `ChimeEngine`.

#![allow(
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::field_reassign_with_default
)]

use std::{path::Path, time::Instant};

use chime_core::{ChimeConfig, ChimeEngine, KeyEvent};
use chime_decoder::{DecodeContext, IncrementalDecodeCache, LatticeDecoder};
use chime_lexicon::{CompiledDict, Lexicon, UserStore};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};

#[test]
#[ignore = "benchmarks real dist/Chime.app resources for 2-fuzzy vs 8-fuzzy latency"]
fn bench_2_fuzzy_vs_8_fuzzy_latency() {
    let bundle_res =
        Path::new("/Users/tchen/projects/mycode/rust/chime/dist/Chime.app/Contents/Resources");
    assert!(
        bundle_res.join("core.imedict").is_file(),
        "run make build-macos first"
    );

    let queries = [
        "zhongguorenmingongheguo",
        "zhengzaishengchengshuangpin",
        "shuangpinshurufadejingdu",
        "zhegeshengyinshibiemoxing",
        "changjiangchuanchengwenhua",
        "woshizhongguorenzhuzaishenzhen",
        "jintianxiawusandianbankaihui",
        "qingshangchuanzuixindebanben",
    ];

    let configs = [
        (
            "2-fuzzy (M5 Pro)",
            FuzzyConfig {
                en_eng: true,
                in_ing: true,
                ..FuzzyConfig::default()
            },
        ),
        (
            "8-fuzzy (M4 Max)",
            FuzzyConfig {
                z_zh: true,
                c_ch: true,
                s_sh: true,
                an_ang: true,
                en_eng: true,
                in_ing: true,
                ian_iang: true,
                uan_uang: true,
                ..FuzzyConfig::default()
            },
        ),
    ];

    // 1) Pure Stage-1 CPU decoder timing
    let mut lex = Lexicon::new();
    let cdict = CompiledDict::open_mmap(&bundle_res.join("core.imedict")).unwrap();
    lex.mount_compiled_dict(cdict);
    let user_store = UserStore::new();
    let dec = LatticeDecoder::new();

    for (label, fuzzy) in configs {
        let mut s1_us = Vec::new();
        let mut worst = ("", 0u128);
        for q in queries {
            let mut cache = IncrementalDecodeCache::default();
            let ctx = DecodeContext {
                app_bundle_id: "com.apple.TextEdit",
                left_context: "",
                scheme: ShuangpinScheme::Full,
                fuzzy,
                pangu_spacing: true,
                uppercase_triggers_english: true,
                english_auto_correct: true,
                now_epoch_secs: 1_700_000_000,
                touch_hints: &[],
            };
            for len in 1..=q.len() {
                let prefix = &q[..len];
                let t0 = Instant::now();
                let _ = dec.decode_incremental(prefix, &lex, &user_store, &ctx, &mut cache);
                let dt = t0.elapsed().as_micros();
                s1_us.push(dt);
                if dt > worst.1 {
                    worst = (prefix, dt);
                }
            }
        }
        s1_us.sort_unstable();
        println!(
            "STAGE-1 ONLY [{label}]: mean={:.2}ms p50={:.2}ms p95={:.2}ms max={:.2}ms (worst='{}')",
            (s1_us.iter().sum::<u128>() as f64 / s1_us.len() as f64) / 1000.0,
            s1_us[s1_us.len() / 2] as f64 / 1000.0,
            s1_us[(s1_us.len() * 95) / 100] as f64 / 1000.0,
            *s1_us.last().unwrap_or(&0) as f64 / 1000.0,
            worst.0,
        );
    }

    // 2) Full ChimeEngine (Stage-1 + Metal GPU worker)
    let support = tempfile::tempdir().unwrap();
    let mut engine = ChimeEngine::with_data_dir(support.path(), Some(bundle_res)).unwrap();
    let sid = engine.create_session("com.apple.TextEdit");

    for (label, fuzzy) in configs {
        let mut cfg = ChimeConfig::default();
        cfg.fuzzy = fuzzy;
        engine.update_config(cfg).unwrap();

        let mut total_keystrokes = 0usize;
        let mut key_times_us = Vec::new();
        let mut worst_full = (String::new(), 0u128);

        for q in queries {
            engine.reset_session(sid);
            for (i, ch) in q.bytes().enumerate() {
                let t0 = Instant::now();
                let ev = KeyEvent {
                    ascii_char: ch,
                    key_code: 0,
                    shift: false,
                    has_command_or_ctrl: false,
                    secure_input: false,
                };
                let resp = engine.process_key(sid, ev, 1_700_000_000);
                let dt = t0.elapsed().as_micros();
                key_times_us.push(dt);
                total_keystrokes += 1;
                if dt > worst_full.1 {
                    worst_full = (q[..=i].to_string(), dt);
                }
                if resp.candidates.is_empty() {
                    let _ = resp.preedit_text;
                }
            }
            engine.reset_session(sid);
        }

        key_times_us.sort_unstable();
        let p50 = key_times_us[key_times_us.len() / 2];
        let p95 = key_times_us[(key_times_us.len() * 95) / 100];
        let max = *key_times_us.last().unwrap_or(&0);
        let mean: u128 = key_times_us.iter().sum::<u128>() / (total_keystrokes as u128);
        println!(
            "FULL ENGINE  [{label}] ({total_keystrokes} keys): mean={:.2}ms p50={:.2}ms \
             p95={:.2}ms max={:.2}ms (worst='{}')",
            mean as f64 / 1000.0,
            p50 as f64 / 1000.0,
            p95 as f64 / 1000.0,
            max as f64 / 1000.0,
            worst_full.0,
        );
    }

    // 3) Verify real lexicon + BI-12L voice homophone rescue (`受精体 -> 瘦金体`, `一体字 ->
    //    异体字`)
    std::thread::sleep(std::time::Duration::from_millis(120));
    let mut vcfg = ChimeConfig::default();
    vcfg.voice.output_style = "written_polish".to_string();
    engine.update_config(vcfg).unwrap();
    for raw in [
        "这是北宋徽宗皇帝的那个受精体。",
        "古籍文献里的一体字会自动触发字体回退。",
        "我非常喜欢那个架构设计，没有任何问题。",
    ] {
        let t0 = Instant::now();
        let out = engine.polish_voice_transcript(sid, raw);
        println!(
            "VOICE_HOMOPHONE ({:.1}ms): '{}' -> '{}'",
            t0.elapsed().as_secs_f64() * 1000.0,
            raw,
            out
        );
    }
}
