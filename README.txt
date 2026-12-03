Selective Scene-Graph Memory for Object Retrieval in Dynamic Workspaces - complete project package
==================================================================================================

Project_Report_Selective_Memory.pdf         13-page project report (all results, figures, tables)
Summary_Report_Selective_Memory.pdf         2-page summary

workspace-retrieval-web/        The browser application (React + TypeScript + ONNX Runtime Web)
  src/                          app source; key modules: memory/changeDetector.ts, memory/selectiveMemory.ts,
                                components/MemoryPanel.tsx, workers/reactpp.worker.ts (DETECT / RELATE)
  public/models/                REACT++ ONNX: published single graph + split detector / relation-head models
  public/samples/desk/          7-photo desk sequence used by "Play desk demo"
  scripts/                      benchmarks, ONNX split + verification, figure generation
  tests/                        9 test suites (npx tsx tests/runAllTests.ts)
  docs/results/                 raw benchmark outputs (JSON / Markdown)
  docs/report/                  report HTML sources + all figures
  docs/sttran/                  STTran write-up, port patch, timelines
  Run:  cd workspace-retrieval-web && npm install && npm run dev   -> http://localhost:5173, click "Play desk demo"

sttran_baseline/
  STTran/                       STTran (ICCV 2021) source, ported to PyTorch 2.11 / CUDA 12.8
                                (port_tests.py, run_frames.py, extract_frames.py, make_timeline_svg.py)
  videos/                       the two test clips (Mixkit Stock Video Free License, see SOURCES.txt)
  frames/                       frames sampled at 2 fps
  results_*.json, *.svg         STTran outputs
  Not included (large, re-downloadable): the two checkpoints (779 MB) - Google Drive links in STTran/README.md:
    faster_rcnn_ag.pth -> STTran/fasterRCNN/models/ ;  SGDet checkpoint -> any path, pass with --model_path
  Setup: Python 3.12, pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
         pip install numpy scipy opencv-python pandas h5py dill easydict tqdm pyyaml six
