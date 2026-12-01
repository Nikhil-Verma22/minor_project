# STTran baseline: reproduced on an RTX 5050 laptop (Windows)

STTran (Cong et al., *Spatial-Temporal Transformer for Dynamic Scene Graph Generation*, ICCV 2021) is the
reference temporal SGG model in our literature study. Its official code targets Python 3.6, PyTorch 1.1,
CUDA 10 and Linux-only compiled extensions, none of which run on a 2026 Windows laptop with an RTX 5050
(compute capability 12.0, needs CUDA 12.8+). We ported it and ran the authors' trained SGDet checkpoint.

## Setup that was used

| Item | Version / source |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop, 8 GB, driver 610.88 |
| Python | 3.12.10 (venv at `D:\sttran\venv`) |
| PyTorch | 2.11.0+cu128, torchvision 0.26.0+cu128 |
| Code | github.com/yrcong/STTran @ `6b559e1` (2021-11-30), cloned to `D:\sttran\STTran` |
| Detector weights | `faster_rcnn_ag.pth`, 362.7 MB, authors' Google Drive link in the STTran README |
| STTran weights | SGDet checkpoint, 416.8 MB, authors' Google Drive link (saved as `sttran_sgdet.tar`) |
| Not downloaded | GloVe (822 MB, only initialises embeddings that the checkpoint overwrites), Action Genome dataset |

## What had to change (`sttran_port.patch` + `port_files/`)

| Original | Problem in 2026 | Replacement | Verified |
|---|---|---|---|
| `roi_layers/nms.py` (`_C.nms`, Linux CUDA .so) | cannot load on Windows / new GPUs | `torchvision.ops.nms` with x2,y2 += 1 to keep the legacy "+1 pixel" convention | identical keep-lists vs a transcription of `nms_cpu.cpp`, CPU and CUDA, 4 thresholds |
| `roi_layers/roi_align.py` (`_C.roi_align_*`) | same | `torchvision.ops.roi_align(..., aligned=False)` (legacy unaligned kernel) | bin-centre value matches the legacy formula |
| `roi_layers/roi_pool.py` (`_C.roi_pool_*`) | same | `torchvision.ops.roi_pool` | shape check |
| `lib/draw_rectangles/*.pyx` (Cython) | needs a C compiler | numpy `draw_rectangles.py` | max abs diff 0.0 vs transcription of the .pyx |
| `lib/fpn/box_intersections_cpu/bbox.pyx` (Cython) | needs a C compiler | numpy `bbox.py` | max abs diff 0.0 vs transcription |
| `lib/word_vectors.py` | downloads 822 MB GloVe | placeholder vectors when GloVe is absent | embeddings come from the checkpoint |
| `dataloader/action_genome.py` | `scipy.misc.imread` removed | OpenCV, same RGB array | - |
| `fasterRCNN/.../rpn.py` | `.view` on non-contiguous tensor | `.reshape` | - |
| `lib/sttran.py`, `lib/transformer.py` | CPU index tensors used on GPU; `uint8` attention mask | same-device `arange`; `bool` mask | - |

Run `python port_tests.py` inside the STTran folder: `ALL PORT CHECKS PASSED`.

**Checkpoint vs. published code.** The released SGDet checkpoint was saved from a slightly different code
version: `object_classifier.decoder_lin` has a different shape and the checkpoint contains unused
`glocal_transformer.object_embedding` / `sim_layer1` weights. The official `test.py` loads with
`strict=False`, which hides this. We checked: in SGDet *inference* `decoder_lin` is never called (it is
only used for SGCls and training), and the extra weights are not referenced by the code, so SGDet results
are unaffected. `run_frames.py` prints the missing/unexpected keys instead of hiding them.

## Running it on our own clips (no dataset needed)

```
cd D:\sttran\STTran
D:\sttran\venv\Scripts\python.exe extract_frames.py <video.mp4> <frames_dir> --fps 2
D:\sttran\venv\Scripts\python.exe run_frames.py --frames <frames_dir> --model_path D:\sttran\checkpoints\sttran_sgdet.tar --out result.json
D:\sttran\venv\Scripts\python.exe make_timeline_svg.py result.json <frames_dir> timeline.svg
```

Test clips: two free Mixkit stock videos (Mixkit Stock Video Free License), a close-up of a developer
drinking coffee (40 frames) and an overhead fixed camera on a desk where a man picks up his phone (32 frames).

| Clip | Frames | Detector (Faster R-CNN R101) | STTran | Per frame |
|---|---:|---:|---:|---:|
| Overhead desk, phone | 32 | 3.69 s | 1.75 s | ~170 ms |
| Close-up, coffee | 40 | 4.36 s | 1.63 s | ~150 ms |

(single run, includes CUDA warm-up; whole sequence processed at once so the temporal decoder sees all frames)

What it gets right (checked against the frames): `person sitting_on chair`, `chair/floor beneath person`,
`laptop in_front_of person` throughout; `phone in_front_of person` appears when he picks up the phone;
in the close-up, `touching laptop` / `looking_at laptop` while typing, **no person while the mug is lifted
out of view**, and **`holding cup` when the hand brings the mug back** (frames 456-ish). Noise: a few spurious
objects (sandwich, medicine, picture) and `floor` relations on the close-up.

![coffee](sttran_timeline_coffee.png)
![phone](sttran_timeline_phone.png)

## How it relates to our system

| | STTran (baseline) | Ours (REACT++ split + selective memory) |
|---|---|---|
| Relations | person to object only (AG vocabulary: attention / spatial / contacting) | any object to object (on, next to, in front of, ...) |
| Temporal modelling | learned, 2-frame sliding window inside the model | memory layer: validity intervals, held/missing objects, change-gated updates |
| Desk with nobody in it | no output | full graph |
| Object leaves view | forgotten | kept as "missing, last seen at ..." |
| Runtime | GPU Python, ~150-170 ms/frame, every frame | browser (WebGPU), model skipped on unchanged frames, relation head only on changed pairs |

They are complementary: STTran supplies *actions* (holding, touching, looking at) that our per-frame model
does not predict; our memory supplies *persistence* that STTran lacks. A natural next step is to feed
STTran's person-object actions into our memory as additional time-stamped edges.

Not done: Action Genome evaluation (needs the Charades videos, ~13 GB, plus frame extraction); published
STTran numbers on Action Genome can be cited instead.
