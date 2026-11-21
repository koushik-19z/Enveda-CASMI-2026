# casmi26 helios mirror: copies heliosli's six public demo datasets (as published, unchanged) into this kernel's output,
# so a submission notebook can mount them as a versioned kernel source. Licences and README files are copied with the data.
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

T0 = time.time()
SLUGS = ['casmi26-rr-v3', 'casmi26-frigid-e1', 'casmi26-joint-ranker', 'casmi26-m5-v2d', 'casmi26-pxv2-deploy', 'casmi26-rt-np']
INP, OUT = Path('/kaggle/input'), Path('/kaggle/working/helios_mirror')
OUT.mkdir(parents=True, exist_ok=True)
report = {}
for slug in SLUGS:
    cands = sorted([p for p in INP.rglob(slug) if p.is_dir()], key=lambda p: len(str(p)))
    assert cands, f'{slug} not mounted'
    src = cands[0]
    dst = OUT / slug
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    files = [p for p in dst.rglob('*') if p.is_file()]
    report[slug] = dict(src=str(src), files=len(files), bytes=sum(p.stat().st_size for p in files))
    print(slug, report[slug], f'{time.time() - T0:.0f}s', flush=True)
allf = [p for p in OUT.rglob('*') if p.is_file()]
report['_total'] = dict(files=len(allf), bytes=sum(p.stat().st_size for p in allf))
for name in ('frigid_runner.py', 'DLM.ckpt', 'm5_manifest.json', 'pxv2_30000.pt', 'rr3_config.json', 'rt_best.pt'):
    hits = [str(p) for p in allf if p.name == name]
    report['_check_' + name] = hits
    h = hashlib.sha256(open(hits[0], 'rb').read(1 << 24)).hexdigest()[:16] if hits else None
    print('check', name, len(hits), h, flush=True)
(Path('/kaggle/working') / 'mirror_report.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report['_total']), f'{time.time() - T0:.0f}s', flush=True)
