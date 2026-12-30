// tinyasr-cli: transcribe an audio file to text using Telegram's tinyasr models.
//
// Usage: tinyasr-cli [options] <audio-file>
//
// Options:
//   --models-dir <dir>  directory with *.tzf packs, silero_vad.onnx, tinylid.bin, tinypar.tpar
//                       (default: $TINYASR_MODELS or ~/tools/tinyasr-models)
//   --lang <code>       force one language (e.g. hu, en); default: auto-detect with tinylid
//   --beam <n>          beam width (default 4; 1 = greedy, fastest)
//   --threads <n>       inference threads (default: Apple performance cores, else all)
//   --json              emit {"lang","text","words":[{text,start,end}]} instead of plain text
//   --timestamps        prefix plain text with [start-end] per sentence piece
//
// Any format ffmpeg understands (m4a, mp3, wav, ogg, opus, flac, ...); audio is decoded
// to mono 16 kHz float via ffmpeg. Exit 0 on success, non-zero with a message on stderr.

use std::process::{Command, Stdio};

fn help_text() -> &'static str {
    concat!(
        "tinyasr-cli — offline speech-to-text (Telegram TinyASR, Apache-2.0)\n",
        "\n",
        "USAGE:\n",
        "  tinyasr-cli [OPTIONS] <audio-file>\n",
        "\n",
        "OPTIONS:\n",
        "  -h, --help          Show this help and exit\n",
        "  --models-dir <dir>  Model directory (default: $TINYASR_MODELS or ~/tools/tinyasr-models)\n",
        "  --lang <code>       Force language (e.g. hu, en); default: auto-detect via tinylid\n",
        "  --beam <n>          Beam width (default 4; 1 = greedy, fastest)\n",
        "  --threads <n>       Inference threads (default: Apple performance cores)\n",
        "  --json              Output {\"lang\",\"file\",\"text\",\"words\":[{text,start,end}]}\n",
        "  --timestamps        Prefix each sentence piece with [start-seconds]\n",
        "\n",
        "INPUT:\n",
        "  Any format ffmpeg understands: m4a, mp3, wav, ogg, opus, flac, aiff, ...\n",
        "  Audio is decoded to mono 16 kHz float internally.\n",
        "\n",
        "EXAMPLES:\n",
        "  tinyasr-cli memo.m4a\n",
        "  tinyasr-cli --lang hu --timestamps interview.mp3\n",
        "  tinyasr-cli --json voice-note.wav > out.json\n",
        "\n",
        "EXIT STATUS:\n",
        "  0  success\n",
        "  1  runtime error (bad file, no models, no speech detected)\n",
        "  2  usage error (bad options, missing file)\n",
        "\n",
        "NOTES:\n",
        "  One language per recognition. Models: ~/tools/tinyasr-models (hu-fi-et,\n",
        "  en-es-it-pt packs). Full docs: ~/tools/tinyasr-cli/README.md and\n",
        "  man page ~/tools/share/man/man1/tinyasr-cli.1\n",
        "  (man -M ~/tools/share/man tinyasr-cli)\n",
    )
}

fn perf_cores() -> usize {
    // Apple: performance cores only (mixing clusters is often slower, per tinyasr docs).
    if let Ok(out) = Command::new("sysctl")
        .args(["-n", "hw.perflevel0.physicalcpu"])
        .output()
    {
        if let Ok(s) = String::from_utf8(out.stdout) {
            if let Ok(n) = s.trim().parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn decode_ffmpeg(path: &str) -> Result<Vec<f32>, String> {
    let child = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    let out = child.wait_with_output().map_err(|e| format!("ffmpeg wait failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    if out.stdout.is_empty() {
        return Err("ffmpeg produced no audio (empty or silent-decode failure)".into());
    }
    Ok(out.stdout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn main() {
    let mut models_dir: Option<String> = None;
    let mut lang: Option<String> = None;
    let mut beam: usize = 4;
    let mut threads: Option<usize> = None;
    let mut json = false;
    let mut timestamps = false;
    let mut audio: Option<String> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{}", help_text());
                std::process::exit(0);
            }
            "--models-dir" => {
                models_dir = args.get(i + 1).cloned();
                i += 1;
            }
            "--lang" => {
                lang = args.get(i + 1).cloned();
                i += 1;
            }
            "--beam" => {
                beam = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(4);
                i += 1;
            }
            "--threads" => {
                threads = args.get(i + 1).and_then(|s| s.parse().ok());
                i += 1;
            }
            "--json" => json = true,
            "--timestamps" => timestamps = true,
            other if other.starts_with('-') => {
                eprintln!("unknown option: {other}");
                std::process::exit(2);
            }
            other => {
                if audio.is_none() {
                    audio = Some(other.to_string());
                }
            }
        }
        i += 1;
    }

    let Some(audio) = audio else {
        eprintln!("usage: tinyasr-cli [--models-dir DIR] [--lang CODE] [--beam N] [--json] <audio-file>");
        std::process::exit(2);
    };
    let models_dir = models_dir.or_else(|| std::env::var("TINYASR_MODELS").ok()).unwrap_or_else(|| {
        let mut home = match std::env::var("HOME") {
            Ok(h) => h,
            Err(_) => {
                eprintln!("error: $HOME is not set — pass --models-dir <dir> or set $TINYASR_MODELS");
                std::process::exit(2);
            }
        };
        home.push_str("/tools/tinyasr-models");
        home
    });

    // 1. Decode audio.
    let pcm = match decode_ffmpeg(&audio) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    // 2. Collect model packs.
    let entries = match std::fs::read_dir(&models_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: cannot read models dir {models_dir}: {e}");
            std::process::exit(1);
        }
    };
    let mut packs: Vec<(String, tinyasr::Models)> = Vec::new(); // (tzf path, models)
    let vad_path = format!("{models_dir}/silero_vad.onnx");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("tzf") {
            match tinyasr::Models::load_file(&path, &vad_path) {
                Ok(mut m) => {
                    let para = format!("{models_dir}/tinypar.tpar");
                    if std::path::Path::new(&para).exists() {
                        let _ = m.set_para_file(Some(std::path::Path::new(&para)));
                    }
                    m.set_threads(threads.unwrap_or_else(perf_cores));
                    packs.push((path.to_string_lossy().into_owned(), m));
                }
                Err(e) => eprintln!("warning: skipping {}: {e}", path.display()),
            }
        }
    }
    if packs.is_empty() {
        eprintln!("error: no .tzf model packs found in {models_dir}");
        std::process::exit(1);
    }

    // 3. Language: explicit, or tinylid among all pack languages.
    let mut lang_map: Vec<(&str, usize)> = Vec::new(); // (lang, pack index)
    for (pi, (_, m)) in packs.iter().enumerate() {
        for l in m.langs() {
            lang_map.push((l, pi));
        }
    }
    let chosen: (String, usize) = match &lang {
        Some(code) => {
            let lower = code.to_lowercase();
            match lang_map.iter().find(|(l, _)| l.eq_ignore_ascii_case(&lower)) {
                Some((l, pi)) => (l.to_string(), *pi),
                None => {
                    let all: Vec<&str> = lang_map.iter().map(|(l, _)| *l).collect();
                    eprintln!(
                        "error: language '{code}' not in loaded packs (available: {})",
                        all.join(", ")
                    );
                    std::process::exit(1);
                }
            }
        }
        None => {
            let lid_path = format!("{models_dir}/tinylid.bin");
            if !std::path::Path::new(&lid_path).exists() {
                eprintln!("error: auto language detection needs {lid_path}; pass --lang instead");
                std::process::exit(1);
            }
            let lid = match tinyasr::lid::Model::from_file(&lid_path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: tinylid load failed: {e}");
                    std::process::exit(1);
                }
            };
            let candidates: Vec<&str> = lang_map.iter().map(|(l, _)| *l).collect();
            match lid.detect(&pcm, &candidates) {
                Some((l, p)) => {
                    let pi = lang_map.iter().find(|(cl, _)| cl.eq_ignore_ascii_case(&l)).unwrap().1;
                    (l, pi)
                }
                None => {
                    eprintln!("error: tinylid detected no speech in the audio");
                    std::process::exit(1);
                }
            }
        }
    };
    let (det_lang, pack_idx) = chosen;

    // 4. Transcribe.
    let (path, models) = &packs[pack_idx];
    let mut t = match tinyasr::Transcription::new(models, &det_lang, beam) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    t.push(&pcm);
    t.finish();

    let mut text = String::new();
    let mut words_out: Vec<WordJson> = Vec::new();
    let mut piece_lines: Vec<(f32, String)> = Vec::new(); // (first word start, piece text) for --timestamps
    for piece in t {
        let mut piece_text = String::new();
        let mut piece_start = f32::MAX;
        for w in &piece {
            if !w.join && !text.is_empty() && !text.ends_with('\n') {
                text.push(' ');
            }
            text.push_str(&w.text);
            if !w.join && piece_start == f32::MAX {
                piece_start = w.start;
            }
            if json {
                words_out.push(WordJson {
                    text: w.text.clone(),
                    start: w.start,
                    end: w.end,
                });
            }
        }
        piece_text = {
            let mut s = String::new();
            for w in &piece {
                if !w.join && !s.is_empty() && !s.ends_with('\n') {
                    s.push(' ');
                }
                s.push_str(&w.text);
            }
            s
        };
        if !piece_text.trim().is_empty() {
            piece_lines.push((if piece_start == f32::MAX { 0.0 } else { piece_start }, piece_text));
        }
    }

    if json {
        // Minimal hand-rolled JSON (no serde dependency).
        let esc = |s: &str| {
            let mut o = String::new();
            for c in s.chars() {
                match c {
                    '"' => o.push_str("\\\""),
                    '\\' => o.push_str("\\\\"),
                    '\n' => o.push_str("\\n"),
                    '\r' => o.push_str("\\r"),
                    '\t' => o.push_str("\\t"),
                    c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                    c => o.push(c),
                }
            }
            o
        };
        let mut o = String::new();
        o.push_str(&format!("{{\"lang\":\"{}\",\"file\":\"{}\",\"text\":\"{}\",\"words\":[", esc(&det_lang), esc(&audio), esc(&text)));
        for (i, w) in words_out.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push_str(&format!(
                "{{\"text\":\"{}\",\"start\":{:.3},\"end\":{:.3}}}",
                esc(&w.text),
                w.start,
                w.end
            ));
        }
        o.push_str("]}");
        println!("{o}");
    } else if timestamps {
        for (start, line) in &piece_lines {
            println!("[{start:.1}] {line}");
        }
    } else {
        println!("{text}");
    }
    let _ = path; // silence unused warning in non-json path
}

struct WordJson {
    text: String,
    start: f32,
    end: f32,
}