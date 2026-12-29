# dettato

<p>
  <a href="https://huggingface.co/collections/kobimusic/dettato"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md-dark.svg">
    <img alt="Model on Hugging Face" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg">
  </picture></a>
  <a href="https://huggingface.co/kobimusic"><img alt="Hugging Face: kobimusic" src="https://img.shields.io/badge/Hugging%20Face-kobimusic-FFD21E?logo=huggingface&logoColor=000"></a>
  <a href="https://kobi.music"><img alt="kobi.music" src="https://img.shields.io/badge/web-kobi.music-B73E6A"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=fff">
</p>

KobiMusic's **dettato** is an audio to MIDI transcriber. You give it a recording and it writes a MIDI file, with one track for
each instrument and a drum track. On nine public benchmark sets it beats MuScriptor 1.3B, which is the next best open model. It
scores 59.2 composite F1 and MuScriptor scores 45.1. On the three sets that Mirelo publishes, it also scores a bit higher than
Mirelo A2M v1.1 Pro, which is a closed model (60.8 to 56.1). The part I benchmarked is 20M parameters, and MuScriptor is about 65
times bigger.

dettato is four models in a chain. The transcriber (15.3M parameters) finds the notes. The evidence repairer (4.9M) fixes
them using the transcriber's evidence. The grouper (2.9M) puts the notes into instrument tracks, and the drum model (5.0M) writes
the drums. The code and the weights are under Apache-2.0, so commercial use is fine.

**No copyrighted recordings.** dettato was trained on a mix of synthetic instrument recordings and CC solo instruments from the
URMP dataset. The rest of the instruments morph together around 20 soundfonts, using the
[soundfont babies](https://kobi.music/research/making-soundfont-babies) technique I published. The vocals and the other
augmentation are CC data too, and the grouper and drum model cards list the CC research datasets they use. No benchmark recording
was used for training.

**What to expect.** It is hard to know how well it will work for your music from benchmarks alone, so I would try it first. The
weakest step is putting the notes into the instrument tracks they belong in. For instance, on jazz recordings a quarter of the saxophone
notes can land in the piano track. It also writes performance MIDI. This means the notes keep the timing of the recording, and
they are not quantized to a beat. If you want something you can play from, like sheet music, I would recommend
[Songscription](https://www.songscription.ai) or [Klangio](https://klang.io). They are both great tools.

![Composite F1 on all nine benchmark sets, and each system on each set it reports](https://raw.githubusercontent.com/kobimusic/dettato/main/docs/figures/bench_all_sets.png)

The benchmark is the eight sets from Table 2 of the MuScriptor paper, plus the Slakh2100 test set. The eight sets are Bach10,
Dagstuhl ChoirSet, PHENICX-Anechoic, RWC Popular, RWC Classical, RWC Genre, RWC Jazz and RWC Royalty-Free. I scored them with the
rules from that paper. The composite is the mean of the note onset, note frame, note offset and drum F1.

| system | parameters | composite | onset | frame | offset | drums |
|---|---|---|---|---|---|---|
| **dettato transcriber + drums** | 20.3M | **59.2** (95% 57.9-60.6) | **67.2** | **77.9** | **44.8** | **47.1** |
| MuScriptor | 1.3B | 45.1 | 48.6 | 70.2 | 27.8 | 34.0 |

Mirelo A2M v1.1 Pro reports three of the sets: PHENICX-Anechoic, RWC Classical and RWC Royalty-Free. On those three, dettato
scores 60.8. Mirelo A2M scores 56.1 (Mirelo published that number), MuScriptor scores 47.4 and YourMT3+ scores 45.7.

![The three sets Mirelo A2M reports: composite and each measure for dettato, Mirelo A2M, MuScriptor and YourMT3+](https://raw.githubusercontent.com/kobimusic/dettato/main/docs/figures/bench_mirelo_sets.png)

On the eight MuScriptor sets alone, dettato scores 58.4. MuScriptor scores 44.6 and YourMT3+ scores 41.1, which are the numbers
from the paper. The tables for each set are on the [dettato](https://huggingface.co/kobimusic/dettato) and
[dettato-drums](https://huggingface.co/kobimusic/dettato-drums) cards.

The table scores the notes from the transcriber and the hits from the drum model. I measured the evidence repairer alone
(+0.30 composite with the base network of the transcriber in front). The grouper was measured on my own track benchmark, and their
cards have the details. I have not scored the four models as one chain yet, the way this package runs them.

## Install

```bash
pip install dettato
dettato song.mp3 -o out/        # -> out/song.mid + out/song.json
```

The weights download from the Hugging Face Hub on first use ([the dettato collection](https://huggingface.co/collections/kobimusic/dettato)) - once they are in the local cache they are read straight from it: a second start never contacts the Hub (set an `HF_TOKEN` if you want faster first downloads anyway).

To run it from a checkout instead of installing it:

```bash
./gui.py                                          # the window (it picks the .venv sitting next to it, if there is one)
.venv/bin/python -m dettato.cli song.mp3 -o out/  # the command line the same way
```

`pip install -e .` turns the checkout into a real install with the `dettato` and `dettato-gui` commands - rerun it after
pulling, entry points are only written when a package is installed.

![Beethoven, Symphony No. 5, i.: dettato's MIDI, one lane per instrument track plus timpani](https://raw.githubusercontent.com/kobimusic/dettato/main/docs/figures/example_tracks.png)

## Models

Four models, 28.1M parameters in all, collected in the [dettato collection](https://huggingface.co/collections/kobimusic/dettato). Each has its own model card:

| stage | model | parameters | what it does |
|---|---|---|---|
| 1 | [kobimusic/dettato](https://huggingface.co/kobimusic/dettato) | 15.3M | notes from audio: onset, end and pitch on 88 keys, two voices per key |
| 2 | [kobimusic/dettato-evidence](https://huggingface.co/kobimusic/dettato-evidence) | 4.9M | repairs the notes using the transcriber's own evidence: drops wrong notes, fixes onsets and ends, adds missed notes |
| 3 | [kobimusic/dettato-grouper](https://huggingface.co/kobimusic/dettato-grouper) | 2.9M | puts every note in an instrument track and names the instrument |
| 4 | [kobimusic/dettato-drums](https://huggingface.co/kobimusic/dettato-drums) | 5.0M | drum hits on General MIDI drum keys, drum kits and orchestral percussion |

## Use

### Command line

```bash
dettato song.mp3 other.wav folder/ -o out/
```

- Takes any number of files and folders. Folders are searched recursively, and the folder structure is kept under `out/`.
- Writes `out/<name>.mid` and `out/<name>.json` (the tracks, note counts, the tuning estimate, which drum model ran,
  the thresholds the run used, the tempo and meter the MIDI carries).
- Uses the GPU when there is one: CUDA, else Apple silicon's MPS (`--device cpu` to force the CPU).

### Fine-tuning

Six flags retune the thresholds the stages decode with. The models and their weights are untouched, so nothing has to be
re-downloaded and results stay comparable.

```bash
dettato song.mp3 -o out --profile clean                      # fewer notes, only the sure ones
dettato live.mp3 -o out --profile noisy --stem-separation high
dettato song.mp3 -o out --notes less --min-confidence 0.3
dettato song.mp3 -o out --drum-detail dense                  # fast drum passages and rolls keep their strokes
dettato song.mp3 -o out --drum-dynamics wide                  # the drum track's soft hits softer, its hard hits harder
```

| flag | choices | what it does |
| --- | --- | --- |
| `--profile` | `clean`, `normal`, `catch`, `noisy` | one knob for a whole situation: `clean` fewer, safer notes - `catch` keeps as much as possible - `noisy` live or noisy recordings - `normal` the shipped values (default) |
| `--notes` | `less`, `normal`, `more` | how many notes to gather; overrides the profile |
| `--min-confidence` | `0..1` | how sure the transcriber must be about an onset for it to count (default 0.25). The MIDI velocities follow this anchor, so a stricter value does not make everything louder |
| `--stem-separation` | `low`, `normal`, `high` | `high` keeps instruments apart, `low` merges them into fewer tracks; overrides the profile |
| `--drum-detail` | `normal`, `dense`, `max` | how many single strokes a drum track may keep: shipped, two hits on one drum are at least 60 ms apart - `dense` takes them from 40 ms, `max` from 20 ms (fast passages, snare rolls). Each step also lowers the hit threshold a little, so more ghost hits appear |
| `--drum-dynamics` | `normal`, `wide`, `wide+`, `maxi` | how wide the drum track's dynamic range is written: the model crowds its velocities into the middle-high (measured: most land in MIDI 90..118) - `wide` spreads them around the track's own mean by x1.5, `wide+` by x1.9, `maxi` by x2.3. Soft hits get softer, hard hits harder, the average loudness stays exactly (`maxi` can pin a few of the hardest hits at 127) |

The thresholds each flag sets, and every other threshold, are listed in `docs/feintuning-parameter.txt`; the tables mapping the
flags to them are in `dettato/tuning.py`. In Python they are one dict:

```python
from dettato import Dettato
from dettato import tuning as T

model = Dettato.from_pretrained("cuda", T.resolve(profile="clean", min_confidence=0.3, drum_detail="dense"))
model.transcribe("song.mp3").save_midi("song.mid")
```

### Tempo and meter

The written MIDI declares a tempo and a meter, which is what a DAW uses to line the notes up against bar lines.
The shipped default is 120 BPM in 4/4.

```bash
dettato take_168_4-4.mp3 -o out/                    # 168 BPM in 4/4, read from the file name
dettato song.mp3 -o out --bpm 168 --time-sig 6/8    # or say it with flags
```

- When the file name says an unambiguous tempo and meter (`take_168_4-4.mp3`, `song_130bpm.wav`), those are used.
  `--bpm` (20 to 300) and `--time-sig N/D` beat what the name says, and the name beats the default.
- The pair is written into the MIDI (tempo and time-signature metas), and shown in the JSON (`bpm`, `time_signature`,
  each with where it came from) and in the output line. A MIDI tempo map only says where the beats and bar lines fall -
  it moves no note - and neither flag touches the thresholds of the Fine-tuning section.
- Every MIDI item is exactly as long as its source: the last beat of the audio is its last bar line. Tracks that end
  short are extended there (an inaudible final event, and an `End` marker on the conductor track); notes that ring a
  moment past it - the models sometimes let the last ones do that - are cut, with their note off placed exactly on
  the boundary, and notes that would start behind it fall away. This applies to every track, drums included; the JSON
  still counts the notes as transcribed.

### Window

```bash
pip install "dettato[gui]"     # PySide6 is an optional extra
```

```bash
dettato                        # no arguments -> the window
dettato-gui                    # the same
```

Add files or a folder - or drag songs and folders straight onto the list - pick the output directory, press `transcribe`.
The window is dark, carries a little keyboard icon, and its status line names the device used and how long a batch took.
It carries the controls above as widgets: the device (`auto` / `cpu` / `cuda` / `mps`), a profile and the five
fine-tuning knobs. Save a knob combination under a name (`save`) and pick it back later (`preset`), delete it with
`delete`; a preset carries the device and the output folder too, never the file list. Tick `use at startup` to have the
picked preset fill everything the moment the window opens - untick it to start with the window's standard settings
again (device `auto`, profile `normal`, notes `more`, min confidence `0.8`, stem separation `high`, drum detail
`max`, drum dynamics `maxi`, output `./dettato_out` - the web page opens with the same). During a batch a progress bar shows the songs done and the
stage that runs now, and `cancel` stops even a
long song mid-way - files already written stay. It logs what every run did - each song reports the `.mid` + `.json` pair it wrote, and `open` shows the output
folder in your file manager. The models stay loaded, so a second batch downloads nothing and warms up nothing again.
Files land as `<name>.mid` + `<name>.json` side by side, and nothing is ever overwritten - a repeat becomes `song (1).mid`.

No GPU is fine: when no device is found the CPU is used and the status line says so (slower, same result).

### Web interface

```bash
pip install "dettato[web]"     # Gradio is an optional extra too
```

```bash
dettato --web                  # or: dettato-web   ->  http://127.0.0.1:7860
```

The same controls in the browser: pick one or many songs at once - or a `.zip` full of them. The song dialog IS the
folder picker: it shows only the audio files (and zips) of every folder it opens, so you open the folder on your own
computer and select them all - what is inside is visible before anything is picked, unmatchable files stay hidden and
never cause an error, and no server path is typed anywhere. (Songs in deeper subfolders are picked along by zipping
the folder: the zip opens up to its songs and keeps its subfolders.) The last song you picked plays right away in
the player below with its own play, pause and seek controls, always starting from second zero; the label of the
player names the song it holds, and a click on a song in the list of loaded songs plays that one; a `clear` button
empties the songs, the status and
the results in one click.
Pick the device, the
profile and the fine-tuning knobs (the same as in the window, `drum detail` and `drum dynamics` included), press
`transcribe`, and
download the `.mid` and the `.json` of every song or
the whole stack as one `results.zip`. A stack runs one song after the other, the models are loaded once for the whole
stack, and one unreadable file only counts - the rest keeps going. The models stay loaded on the server between songs,
and the same naming applies: nothing is ever overwritten, a repeat becomes `song(1).mid` and a second stack gets
`results(1).zip`.
Knob combinations save under a name too: type a name and press `save`, pick the name back from `preset`, delete it
with `delete`, and tick `use at startup` to have the picked preset fill device, knobs and output folder every time
the page opens. The presets are one shared file (`presets.json` under `~/.config/dettato`, Windows AppData or macOS
Application Support) that the window reads and writes as well - a name saved in one appears in the other.
`--root` limits which files of the server the page is allowed to serve - previews and downloads (default: the home of
the machine serving the page): Gradio is started with `allowed_paths=[root]`, so nothing else on the machine is
reachable.
`--host 0.0.0.0` serves the whole LAN, `--port` picks another port, `--share` publishes a public gradio.live link
(off by default - the server listens on localhost only).

### Python

```python
import dettato

result = dettato.transcribe("song.mp3")       # loads the models once, then reuses them
result.save_midi("song.mid")
for track in result.tracks:
    print(track.name, track.program, track.is_drum, len(track.notes))   # notes: (N, 4) onset s, end s, pitch, velocity
```

For many files, load once and keep the object:

```python
from dettato import Dettato

model = Dettato.from_pretrained("cuda")
for path in paths:
    model.transcribe(path).save_midi(path + ".mid")
```

Each stage can also be used on its own (`dettato.transcriber`, `dettato.evidence`, `dettato.grouper`, `dettato.drums`). The model
cards show how.

### Weights offline

Set `DETTATO_WEIGHTS` to a folder holding the four model repos (`dettato/`, `dettato-evidence/`, `dettato-grouper/`,
`dettato-drums/`, each with its `config.json` and `model.safetensors`) to load them from disk instead of the Hub.

### Executable files

For a double-clickable app instead of `pip install`, build Linux natively. Build Windows either on Windows or directly
on Linux with the Wine helper below (it runs Windows Python and Windows PyInstaller - PyInstaller itself does not
cross-compile).

```bash
packaging/build.sh              # Linux: packaging/dist/dettato/dettato
packaging/build.sh --offline    # ... carrying the ~110 MB of weights inside the bundle: no download, no network

packaging/build-linux-docker.sh --offline        # same, but built in a Debian 11 container for ALL common Distros
packaging/build-linux-docker.sh --offline --gpu  # ... the NVIDIA CUDA variant likewise
```

```powershell
.\packaging\build.ps1           # Windows: packaging\dist\dettato\dettato.exe (CLI) + dettato-gui.exe (window)
.\packaging\build.ps1 -Offline  # ... carrying the weights inside the bundle
```

On Linux with `wine`, `curl`, `zip` and `xvfb-run` installed, the same Windows build is one command. Its first run
installs Windows Python and Microsoft's official VC++ x64 runtime into the isolated `.wine-pack/` prefix; nothing in
the normal Wine prefix or `.venv` changes. The runtime DLLs are copied beside PyTorch into the distributable bundle.

```bash
packaging/build-windows-wine.sh --offline
# packaging/dist-windows/dettato/ plus dettato-windows.zip; packaging/dist/ (Linux) stays untouched
```

Both Windows build paths create the console and windowed executables, smoke-test them with a short CPU transcription,
and zip the complete folder. The Wine build executes the CLI/CPU test under Wine. Wine 11 lacks Windows' system
`icuuc.dll`, so the Qt window itself cannot be launched there; a release still needs a GUI launch on native Windows
10/11, where this system component is present.

A native Linux build collects system libraries with the build host's glibc symbols, so on a very new host the bundle
can stop loading on older targets with a misleading "install PySide6" message. `build-linux-docker.sh` therefore runs
the very same `build.sh` inside a Debian 11 Docker container (glibc 2.31): the bundle then runs on every Linux with
glibc ≥ 2.30 - Ubuntu 22.04 and 24.04, Debian 12, current Fedoras - and the build aborts if any bundled library asks
for a newer glibc. Windows bundles are unaffected by all of this.

The native scripts build in `.venv-pack/`; the Wine helper uses its own `.wine-pack/` prefix. The default builds install a
**CPU-only** PyTorch there, so a CUDA or ROCm install on the build machine never ends up in the file that gets distributed
and those bundles run on CPU. Add `--gpu` (PowerShell: `-Gpu`) for the **NVIDIA variant**: the scripts then install CUDA
PyTorch in a second environment (`.venv-pack-gpu/`) and place the bundle in `packaging/dist-gpu/` or
`packaging/dist-windows-gpu/`. Such a bundle picks the NVIDIA GPU by itself on every machine with a current driver and
still runs on CPU everywhere else; the build stops if PyTorch's GPU libraries are missing from the bundle.
ROCm is never bundled - for AMD GPUs use a source installation with the matching ROCm PyTorch. The result is a folder, not a single file
- a one-file bundle would unpack PyTorch at every start. Without
`--offline` the weights download into the usual Hugging Face cache on first start. A CPU bundle measures about
1 GB on Linux and 750 MB on Windows; the CUDA variant is heavier (roughly 4 GB on Linux, 3.5 GB on Windows -
PyTorch's GPU library and cuDNN are that big) and the spec drops what an app never loads - torch's test fixtures, its
helper binaries, triton, and Qt's Qml/Quick/Multimedia libraries. On Linux the bundle also carries
`dettato.desktop`: copy it to `~/.local/share/applications` for a menu entry. On Windows an unsigned build shows the
SmartScreen warning once - "More info" then "Run anyway" (signing is up to whoever distributes it).

## How it works

![The pipeline: transcriber, evidence repairer, grouper and drum model](https://raw.githubusercontent.com/kobimusic/dettato/main/docs/figures/pipeline.png)

1. **Transcriber.** A pitch-equivariant lane network reads a harmonic log-frequency spectrogram and gives onset, frame and offset
   probabilities for every key, for two voices per key, at 20 ms. The song is processed in overlapping 8 s windows (one every
   2 s, averaged with a Hann taper), and notes come from peak picking. The network runs once per recording: that one pass feeds
   the repairer and the grouper (below). The recording's tuning is estimated first, and the pass runs on the retuned audio when
   it sits clearly off A440.
2. **Evidence repairer.** A note-level transformer reads each note together with the transcriber's evidence for it (its probability
   maps around the note and its last hidden state) and decides which notes to keep, where they start and end, and which notes are
   missing.
3. **Grouper.** The transcriber's internal features (the same pass, averaged over every other window) are gathered at every
   repaired note, and a note-level transformer gives each note an instrument and a track embedding. Notes are clustered into
   tracks. A track is kept only when it is clearly its own instrument, and tracks with the same instrument are merged.
4. **Drums.** A small drum-kit model and an orchestral-percussion model. A router listens to the whole recording and picks one.
   The drum model needs audio recorded at 40 kHz or more and is skipped for lower-rate sources.

## Requirements

- Python 3.10+, PyTorch 2.2+. A CUDA GPU is recommended: on an RTX 5060 (8 GB) a 4-minute song takes about 15 s and a 6-minute song
  about 25 s, and both peak under 4 GB of GPU memory (above 250 s the transcriber's feature buffers are kept in host memory,
  about 10 MB per second of audio, so GPU memory stops growing with the song's length). On Apple silicon it runs on MPS: on an M1 Ultra
  a 30 s clip takes about 10 s (the drum model about half of it). The CPU works but is slow (a 15 s clip took 87 s on a laptop CPU,
  model loading included).
- Audio is read with `soundfile`. Formats it cannot read (m4a / aac, some mp3s) go through `ffmpeg`, which must then be on the PATH.

## Limits

- Pitched notes cover the 88 piano keys, with at most two notes on the same key at once.
- Instrument names are only roughly right: on real jazz about a quarter of a saxophone's or lead guitar's
  notes can land in the piano's track, synth-heavy music is named less reliably, and a concert band gets rough names.
- No drums for sources recorded below 40 kHz.

The example recordings in the figures are in the public domain: Beethoven's Symphony No. 5 and Grieg's Piano Concerto by Musopen
(via Wikimedia Commons) and *The Stars and Stripes Forever* by the United States Marine Band.

## Licence

Code and model weights: Apache-2.0 (see [LICENSE](https://github.com/kobimusic/dettato/blob/main/LICENSE) and [NOTICE](https://github.com/kobimusic/dettato/blob/main/NOTICE)). The model cards list the datasets each model was
trained with and their licences. Some of the grouper's and the drum model's training datasets carry non-commercial terms.

## Citation

```bibtex
@software{dettato2026,
  title  = {Dettato: multi-instrument audio-to-MIDI transcription},
  author = {Mills, Nathan},
  year   = {2026},
  url    = {https://github.com/kobimusic/dettato}
}
```
