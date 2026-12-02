# Kaggle script: run stages 1-3 and the lip-sync analyzer on one video, with the REAL SyncNet.
# Setup (Kaggle notebook, GPU optional, Internet ON for the clone):
#   1. Upload this project folder (without models/) as a private dataset, or add it via git, and
#      `pip install -e /kaggle/input/<project>` (or copy it to /kaggle/working and install).
#   2. Upload models/syncnet_finetuned_best.zip as a dataset and set CHECKPOINT below.
#   3. !git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git /kaggle/temp/Wav2Lip   (credit: Wav2Lip, research use)
#   4. Set VIDEO to any clip, e.g. from rashikasehgal/realitics-fakeavceleb-2000.
import json
from realitics.analyzers.context import AnalysisContext
from realitics.analyzers.lipsync import LipSyncAnalyzer, SyncNetScorer, load_config as load_ls
from realitics.faces import analyze_faces, build_detector, load_config as load_faces
from realitics.ingest import ingest, load_config as load_ingest
from realitics.preprocess import OpenCVFrameSource, load_config as load_pre, prepare

VIDEO = "/kaggle/input/realitics-fakeavceleb-2000/development_2000/videos/..."     # TODO: set
CHECKPOINT = "/kaggle/input/<your-model-dataset>/syncnet_finetuned_best.zip"      # TODO: set
WORK = "/kaggle/working/work"

ing = ingest(VIDEO, load_ingest()); assert ing.ok, ing
pre = prepare(ing, WORK, load_pre()); assert pre.ok, pre
fcfg = load_faces()
src = OpenCVFrameSource(VIDEO)
fr = analyze_faces(pre.prepared, src, build_detector(fcfg.detector), fcfg)
print("faces:", fr.ok, fr.error_code, fr.warnings)

lcfg = load_ls().model_copy(update={"checkpoint": CHECKPOINT})
analyzer = LipSyncAnalyzer(lcfg, SyncNetScorer(lcfg.checkpoint, lcfg.wav2lip_repo, lcfg.device), fcfg)
res = analyzer.analyze(AnalysisContext(prepared=pre.prepared, frame_source=src,
                                       faces=fr.analysis if fr.ok else None, face_error=fr.error_message))
print(res.status, res.status_reason, "raw_score:", res.raw_score, "reliability:", res.reliability)
print(json.dumps(res.details, indent=2)[:3000])
# Expected for a real, in-sync clip: best_offset_frames near 0 and a clearly positive confidence.
# Run it on RealVideo-RealAudio and on a FakeVideo-FakeAudio/wav2lip clip, then send me both outputs:
# they are what the mismatch threshold will be chosen from (never from the test split).
