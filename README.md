# tinyasr-cli

Offline speech-to-text for any audio file, built on [Telegram's TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0, INT4 Zipformer, 75 languages). Everything runs locally — **no network, no API keys, audio never leaves your machine**.

~120× realtime on Apple Silicon: a 5-second voice memo transcribes in well under a second.

## Install

Requires [Rust](https://rustup.rs) (edition 2024) and `ffmpeg` on your PATH.

```bash
# install from the repo
cargo install --git https://github.com/skillsharer/tinyasr-cli

# …or build from source
git clone https://github.com/skillsharer/tinyasr-cli
cd tinyasr-cli
cargo build --release    # binary: target/release/tinyasr-cli
```

## Models

tinyasr-cli needs model packs (~30–38 MiB each) in a models directory, pointed to via `--models-dir` or `$TINYASR_MODELS` (if unset, it falls back to `~/tools/tinyasr-models`).

Download a pack from the [HF models dir](https://huggingface.co/TelegramMessenger/TinyASR/tree/main/models) — plus `silero_vad.onnx` (voice activity detection), `tinylid.bin` (language ID) and `tinypar.tpar` (paragraphing) from the same repo:

```bash
mkdir -p ~/asr-models && cd ~/asr-models
curl -sL --retry 3 -o pack.tzf.gz \
  "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/<pack>.tzf.gz"
gunzip pack.tzf.gz && mv <name> <name>.tzf   # keep the .tzf extension!
export TINYASR_MODELS=~/asr-models
```

Each loaded pack costs ~100 MiB RAM — keep only the languages you need.

## Usage

```bash
tinyasr-cli memo.m4a            # auto language detection
tinyasr-cli --lang hu memo.m4a  # force Hungarian
tinyasr-cli --help              # full usage
```

Any format `ffmpeg` understands works: m4a, mp3, wav, ogg, opus, flac, aiff, … (audio is decoded to mono 16 kHz float internally).

### Options

| Option | Meaning |
|---|---|
| `-h`, `--help` | Usage summary, exit 0 |
| `--models-dir <dir>` | Model directory (default: `$TINYASR_MODELS`, else `~/tools/tinyasr-models`) |
| `--lang <code>` | Force a language (`hu`, `en`, …); default auto-detect via tinylid |
| `--beam <n>` | Beam width, default 4; `1` = greedy (fastest) |
| `--threads <n>` | Inference threads, default = Apple performance cores |
| `--json` | JSON output with per-word timestamps |
| `--timestamps` | Plain text with `[start-seconds]` per sentence piece |

Exit codes: `0` success, `1` runtime error (reason on stderr), `2` usage error.

### Output formats

Plain (default):

```bash
$ tinyasr-cli memo.m4a
Hello, this is a test of the tiny speech recognition system.
```

JSON (`--json`): `{"lang", "file", "text", "words":[{"text","start","end"}]}` — times in seconds.

Timestamps (`--timestamps`): one line per sentence piece, prefixed with its start time.

## Language handling

- **Auto**: tinylid detects the language among all languages in the loaded packs.
- **One language per run** — no mixed-language recognition. For multi-language audio, split the file or pass `--lang`.
- **More languages**: download another pack (see Models above); tinylid auto-detects among all loaded packs.

## Man page

A roff man page is included — read it with:

```bash
man ./tinyasr-cli.1
```

## Tested (Apple Silicon, macOS)

- English, Hungarian (accents + proper nouns), Spanish: perfect transcriptions of TTS audio, auto-detected.
- ~25 s recording: sentence timestamps + paragraph splits, 0.94 s total.
- Error paths: bad file and unsupported language produce clean stderr messages and non-zero exit.

## Notes & limitations

- tinyasr is a Rust library with a C API — there is no official CLI, which is why this wrapper exists.
- The CLI is one-shot per invocation, so expect a model load (~0.3 s) each call.
- Upstream library: [github.com/dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) · [model card](https://huggingface.co/TelegramMessenger/TinyASR)

## License

Apache-2.0 — see [LICENSE](LICENSE).