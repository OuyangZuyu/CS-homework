import os, zipfile
from pathlib import Path
from pptx import Presentation

PROJECT = Path(__file__).resolve().parents[2]
BASE = r"C:\Users\seans\OneDrive - 西湖大学\通识教育\计算机\计算机和程序设计基础A\team project\期末汇报\Team07_SimTrans"
ZIP = os.path.join(BASE, "02_Source_Code", "Team07_Source_Code.zip")
PPT_SRC = r"C:\Users\seans\OneDrive - 西湖大学\通识教育\计算机\计算机和程序设计基础A\team project\期末汇报\期末汇报.pptx"
PPT_DST = os.path.join(BASE, "04_Presentation", "Team07_Presentation.pptx")

files = [
    "项目资料/README.md", "requirements.txt", "项目资料/translation_references.json",
    "源码/project_paths.py", "源码/asr_models.py", "源码/stage1_asr.py",
    "源码/stage2_translate.py", "源码/stage3_web.py",
    "源码/simtrans_lite.py", "源码/mock_server.py",
    "源码/verify_accuracy.py", "源码/verify_translation_accuracy.py",
    "源码/verify_integration.py", "源码/verify_web.py",
    "源码/web/index.html",
]
missing = [f for f in files if not (PROJECT / f).is_file()]
if missing:
    raise SystemExit("MISSING " + repr(missing))

names = []
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for rel in files:
        z.write(PROJECT / rel, rel)
        names.append(rel)
print("ZIP_BYTES", os.path.getsize(ZIP))
print("ZIP_FILES", len(names))

def replace_par(p, old, new):
    if old not in p.text:
        return False
    runs = p.runs
    if len(runs) == 1:
        runs[0].text = runs[0].text.replace(old, new)
        return True
    joined = "".join(r.text for r in runs)
    if old in joined:
        runs[0].text = joined.replace(old, new)
        for r in runs[1:]:
            r.text = ""
        return True
    return False

def replace_frame(tf, old, new):
    for p in tf.paragraphs:
        if replace_par(p, old, new):
            return True
    return False

prs = Presentation(PPT_SRC)
log = []
slides = list(prs.slides)

def edit_slide(idx, old, new):
    hit = False
    for sh in slides[idx].shapes:
        if sh.has_text_frame and replace_frame(sh.text_frame, old, new):
            hit = True
    log.append(["slide", idx + 1, old[:40], hit])
    return hit

def edit_notes(idx, old, new):
    hit = False
    tf = slides[idx].notes_slide.notes_text_frame
    for p in tf.paragraphs:
        if replace_par(p, old, new):
            hit = True
    log.append(["notes", idx + 1, old[:40], hit])
    return hit

edit_slide(0, "[Team name and members]", "Team 7  ·  Hanwen Shi, Zuyu Ouyang, Chuan Shan")
edit_slide(1, "The separate WebSocket browser demo uses simulated captions.",
                "The browser page receives the same captions over WebSocket.")
edit_slide(10, "Audio-to-terminal integration with simulated translation",
                 "Terminal and browser integration with simulated translation")
edit_notes(1, "The browser has a separate WebSocket demo with simulated captions.",
               "The integrated program also streams the same captions to a browser page over WebSocket.")
edit_notes(1, "Connecting live recognition to the browser is still pending.",
               "The text interface lets us test each stage independently.")
edit_notes(1, "Project files: stage1_asr.py, simtrans_lite.py, step8_ws_server.py.",
               "Project files: stage1_asr.py, stage2_translate.py, stage3_web.py.")
edit_notes(10, "plus an integrated terminal version",
                "plus an integrated terminal and browser version")

prs.save(PPT_DST)
print("PPT_BYTES", os.path.getsize(PPT_DST))

check = Presentation(PPT_DST)
texts = []
for s in check.slides:
    for sh in s.shapes:
        if sh.has_text_frame:
            texts.append(sh.text_frame.text)
    texts.append(s.notes_slide.notes_text_frame.text)
blob = "\n".join(texts)
for probe in ["Team 7", "The browser page receives the same captions over WebSocket.",
              "Terminal and browser integration", "stage3_web.py"]:
    print("FOUND", probe[:35], probe in blob)
print("OLD_PLACEHOLDER", "[Team name and members]" in blob)
print("PENDING_SLIDES", blob.count("[pending]"))
for row in log:
    print("EDIT", row)
