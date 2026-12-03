#!/usr/bin/env python3
"""Package reviewed personal ink with explicit, local notation primitives.

Copies originals; never edits or deletes existing project banks. Original iPad
trajectories stay archived; the capture bank is a documented derived outline.
No public writing bank, runtime fallback, training, or generated-style input.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hw_compose as hc
from hw_profiles import load_profile

DEST = ROOT / "handwriting/personal"
CAP, PEN = 2.944, .388
REJECTED_CAPTURE_LABELS = {r"\sqrt", r"\ge", r"\approx"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_source(src, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != target.resolve():
        shutil.copy2(src, target)
    if digest(src) != digest(target):
        raise ValueError("Source copy changed: %s" % src)
    return {"file": str(target.relative_to(DEST)), "sha256": digest(target),
            "bytes": target.stat().st_size, "original_file": str(src.relative_to(ROOT))}


def bank_inventory(path):
    with np.load(path, allow_pickle=False) as data:
        return list(map(str, data["labels"])), json.loads(str(data["meta"]))


def save_bank(path, samples, origin, provenance):
    labels, starts, counts, point_counts, points, sources = [], [], [], [], [], []
    for label, polygons, source in samples:
        polygons = [np.asarray(p, np.float32) for p in polygons if len(p) >= 3]
        if not polygons:
            continue
        labels.append(label); sources.append(source)
        starts.append(len(point_counts)); counts.append(len(polygons))
        for polygon in polygons:
            point_counts.append(len(polygon)); points.append(polygon)
    if not labels:
        raise ValueError("No valid samples for %s" % path)
    meta = {"profile_origin": origin, "natural_cap_mm": CAP, "pen_mm": PEN,
            "units": "cap heights, baseline-relative ink outlines",
            "trained": False, "provenance": provenance}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, labels=np.asarray(labels), sources=np.asarray(sources),
                        glyph_stroke_start=np.asarray(starts, np.int32),
                        glyph_stroke_n=np.asarray(counts, np.int32),
                        stroke_pt_n=np.asarray(point_counts, np.int32),
                        points=np.concatenate(points), scores=np.ones(len(labels), np.float32),
                        kind=np.asarray("outline_true"), meta=np.asarray(json.dumps(meta)))


def semantic_normalize(label, strokes):
    """Isotropic metric placement only; never changes stroke order or shape."""
    points = np.concatenate(strokes); low = points.min(0); high = points.max(0)
    width, height = np.maximum(high-low, 1e-6)
    if label in hc.OPERATOR or label in hc.ARROWS:
        scale = (hc.ARROW_LEN if label in hc.ARROWS else hc.OPERATOR_SIZE) / max(width, height)
        top = hc.MATH_AXIS-height*scale/2
    else:
        top, bottom = hc.metric(label)
        scale = (bottom-top)/height
    placed = [((stroke-low)*scale+np.array([0, top])).astype(np.float32) for stroke in strokes]
    return placed, {"source_bbox": [float(x) for x in (*low, *high)],
                    "isotropic_scale": float(scale), "normalized_top": float(top)}


def captures(zip_path, output):
    samples, provenance, approved = [], [], set()
    with zipfile.ZipFile(zip_path) as archive:
        for number, member in enumerate(sorted(archive.namelist())):
            if not member.endswith(".inkml"):
                continue
            raw = archive.read(member); node = ET.fromstring(raw)
            annotation = {e.get("type"): e.text for e in node if e.tag.rsplit("}",1)[-1]=="annotation"}
            original = (annotation.get("label") or "").strip()
            # Accept single characters or atomic control words, not expressions.
            if not (len(original)==1 or re.fullmatch(r"\\[A-Za-z]+", original) or original in {r"\{", r"\}", r"\sqrt{}"}):
                continue
            label = hc.ALIASES.get(original, original)
            strokes = []
            for trace in node.iter():
                if trace.tag.rsplit("}",1)[-1]=="trace":
                    pts = [[float(v) for v in item.split()[:2]] for item in (trace.text or "").split(",") if item.strip()]
                    if pts: strokes.append(np.asarray(pts, np.float32))
            if not strokes: continue
            placed, metric = semantic_normalize(label, strokes)
            polygons = hc.ink_shapes([(placed, False)], pen=PEN/CAP, seed=1000+number)
            if not polygons: continue
            samples.append((label, polygons, member))
            # Base alphabet already has reviewed true-size samples. These atomic
            # captures contribute symbols only; all captures stay in the archive.
            accepted = not label.isalnum() and label not in REJECTED_CAPTURE_LABELS
            if accepted: approved.add(label)
            provenance.append({"member":member, "source_sha256":hashlib.sha256(raw).hexdigest(),
                               "original_label":original, "label":label, "approved":accepted,
                               "captured_at":annotation.get("capturedAt"),
                               "input_type":annotation.get("inputType"),
                               "recorded_centerlines":True, "normalization":metric,
                               "outline_pen_em":PEN/CAP,
                               "review_note":"Unclear original mathematical shape; retained only as source reference, local notation used" if label in REJECTED_CAPTURE_LABELS else "Atomic symbol retained" if accepted else "Base alphabet remains primary",
                               "note":"Original stroke timing preserved in ZIP; outline width is a documented rendering choice."})
    save_bank(output, samples, "personal_real", provenance)
    return sorted(approved), provenance


def extra_shapes():
    """Local handwritten notation centerlines; explicit analytic provenance."""
    S = hc._Smooth
    oval = lambda cx,cy,rx,ry: np.stack([cx+rx*np.cos(np.linspace(0,2*np.pi,55)), cy+ry*np.sin(np.linspace(0,2*np.pi,55))],1)
    return {
        ")": [S([(.02,-1.05),(.19,-.68),(.21,-.35),(.12,.03),(.02,.24)])],
        "|": [[(.07,-1.05),(.07,.25)]], "/": [[(.02,.18),(.47,-1.02)]],
        ",": [S([(.15,-.06),(.17,.03),(.09,.18),(.03,.23)])],
        ":": [[(.06,-.46),(.08,-.44)],[(.06,-.10),(.08,-.08)]],
        ";": [[(.06,-.46),(.08,-.44)],S([(.10,-.05),(.13,.03),(.04,.19)])],
        "!": [[(.10,-.93),(.10,-.24)],[(.10,-.06),(.12,-.04)]],
        "%": [oval(.12,-.79,.09,.12),[(.05,.0),(.61,-1.0)],oval(.51,-.18,.09,.12)],
        r"\prime": [[(.04,-.45),(.19,-.82)]],
        r"\sqrt": [[(.0,-.15),(.16,-.05),(.30,.15),(.53,-1.05),(.83,-1.05)]],
        r"\pi": [S([(.02,-.54),(.23,-.60),(.47,-.55),(.64,-.58)]),S([(.21,-.55),(.16,-.25),(.12,.0)]),S([(.51,-.55),(.47,-.18),(.51,.02),(.66,-.05)])],
        r"\theta": [oval(.30,-.51,.22,.50),S([(.12,-.48),(.30,-.52),(.49,-.46)])],
        r"\beta": [S([(.07,.23),(.10,-.70),(.20,-.97),(.41,-.91),(.46,-.65),(.18,-.47),(.46,-.33),(.47,-.09),(.29,.04),(.13,-.01)])],
        r"\gamma": [S([(.01,-.48),(.17,-.42),(.28,-.17),(.35,.21),(.25,.30),(.24,.03),(.38,-.28),(.56,-.52)])],
        r"\delta": [oval(.28,-.28,.22,.27),S([(.43,-.54),(.17,-.80),(.10,-.96),(.26,-1.02),(.48,-.90)])],
        r"\eta": [S([(.04,-.51),(.05,.0),(.09,-.28),(.28,-.52),(.43,-.46),(.45,-.10),(.44,.32)])],
        r"\lambda": [S([(.04,-.97),(.25,-.61),(.35,-.30),(.49,.0)]),S([(.28,-.46),(.15,-.19),(.01,.0)])],
        r"\xi": [S([(.42,-1.0),(.15,-.91),(.09,-.73),(.39,-.64),(.12,-.43),(.10,-.21),(.39,-.08),(.46,.11),(.30,.27),(.10,.16)])],
        r"\phi": [oval(.28,-.31,.23,.28),S([(.32,-.88),(.28,-.34),(.25,.28)])],
        r"\psi": [S([(.04,-.51),(.08,-.18),(.26,-.04),(.46,-.17),(.51,-.51)]),S([(.31,-.90),(.28,-.19),(.26,.31)])],
        r"\zeta": [S([(.05,-.90),(.42,-.93),(.20,-.62),(.07,-.30),(.20,-.06),(.40,.05),(.34,.28),(.12,.23)])],
        r"\sigma": [oval(.26,-.28,.22,.27),S([(.30,-.52),(.51,-.55),(.65,-.50)])],
        r"\int": [S([(.49,-1.07),(.31,-1.13),(.21,-.91),(.18,-.37),(.14,.21),(.02,.30),(-.10,.23)])],
        r"\infty": [S([(.41,-.30),(.24,-.47),(.07,-.48),(.0,-.29),(.13,-.13),(.36,-.22),(.58,-.43),(.78,-.46),(.87,-.27),(.72,-.12),(.54,-.18),(.41,-.30)])],
        r"\circ": [oval(.15,-.58,.11,.11)],
        r"\angle": [[(.55,-.70),(.04,-.05),(.67,-.05)]],
        r"\perp": [[(.30,-.64),(.30,-.01)],[(.02,-.01),(.60,-.01)]],
        r"\parallel": [[(.15,-.85),(.11,.0)],[(.43,-.85),(.39,.0)]],
        r"\sum": [[(.69,-1.0),(.06,-1.0),(.43,-.50),(.04,.0),(.73,.0)]],
        r"\cup": [S([(.04,-.58),(.06,-.15),(.21,-.02),(.43,-.05),(.58,-.20),(.58,-.58)])],
        r"\subset": [S([(.57,-.60),(.25,-.60),(.06,-.41),(.08,-.18),(.30,-.03),(.60,-.03)])],
        r"\subseteq": [S([(.57,-.59),(.25,-.59),(.06,-.42),(.08,-.23),(.30,-.11),(.60,-.11)]),[(.05,.04),(.60,.04)]],
        r"\wedge": [[(.02,-.04),(.31,-.62),(.61,-.04)]],
        r"\cong": [S([(.02,-.53),(.18,-.59),(.39,-.46),(.59,-.52)]),[(.03,-.27),(.60,-.27)],[(.03,-.05),(.60,-.05)]],
        r"\simeq": [S([(.02,-.53),(.18,-.59),(.39,-.46),(.59,-.52)]),[(.03,-.12),(.60,-.12)]],
        r"\propto": [S([(.56,-.52),(.35,-.50),(.07,-.34),(.08,-.15),(.25,-.10),(.47,-.38),(.63,-.49),(.76,-.45)]),S([(.44,-.29),(.61,-.12),(.77,-.11)])],
        r"\ll": [[(.30,-.62),(.02,-.32),(.30,-.02)],[(.68,-.62),(.39,-.32),(.68,-.02)]],
        r"\gg": [[(.02,-.62),(.30,-.32),(.02,-.02)],[(.39,-.62),(.68,-.32),(.39,-.02)]],
    }


def primitives(output, existing):
    clean = hc.CleanSymbols(seed=1011); clean.variation=0
    shapes = {label:clean._instance(label) for label in clean.SHAPES if label not in existing}
    for label, paths in extra_shapes().items():
        if label not in existing:
            shapes[label] = [hc._catmull(np.asarray(path,float),.025) if isinstance(path,hc._Smooth) else np.asarray(path,float) for path in paths]
    samples = []
    for number,(label,strokes) in enumerate(sorted(shapes.items())):
        polygons = hc.ink_shapes([(strokes,False)],pen=PEN/CAP,seed=2000+number)
        x0 = min(float(p[:,0].min()) for p in polygons)
        polygons = [p-[x0,0] for p in polygons]
        samples.append((label,polygons,"local analytic notation; not observed personal ink"))
    save_bank(output,samples,"analytic_personal",{"method":"Explicit locally stored centerlines converted to filled outlines","only_missing_labels":True,"observed_personal_ink":False})
    return [label for label,_,_ in samples]


def review_sheet(profile):
    from PIL import Image, ImageDraw, ImageFont
    rows=[]
    for bank in profile.banks:
        if bank.path.name not in {"recorded_symbols.npz","notation_primitives.npz"}:continue
        rows.extend((label,samples[0],bank.origin) for label,samples in bank.load_glyphs().items())
    cols,width,height=8,154,150
    image=Image.new("RGB",(cols*width,((len(rows)+cols-1)//cols)*height),"white")
    draw=ImageDraw.Draw(image);font=ImageFont.load_default()
    for n,(label,polygons,origin) in enumerate(rows):
        x,y=(n%cols)*width,(n//cols)*height
        points=np.concatenate(polygons);low=points.min(0);span=points.max(0)-low
        scale=min(83/max(span[1],.02),115/max(span[0],.02))
        for polygon in polygons:
            points=(polygon-low)*scale+[x+20,y+18]
            draw.polygon([tuple(point) for point in points],fill=(22,22,22))
        draw.text((x+5,y+112),label,fill="black",font=font)
        draw.text((x+5,y+130),"recorded" if origin=="personal_real" else "local notation",fill="#666666",font=font)
    image.save(DEST/"symbol-review.png")


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    previous_path=DEST/"manifest.json"
    previous=json.loads(previous_path.read_text()) if previous_path.exists() else {}
    banks=[]; sources=[]; preserved={}
    def copied_bank(filename):
        original=ROOT/filename
        if not original.exists(): original=DEST/"banks"/filename
        target=DEST/"banks"/filename
        sources.append(copy_source(original,target))
        preserved[filename]=target
        return target
    def add(path,role,origin,labels,merge="append",indices=None):
        entry={"file":str(path.relative_to(DEST)),"sha256":digest(path),"role":role,
               "origin":origin,"approved_labels":sorted(labels),"merge":merge}
        if indices is not None:entry["approved_sample_indices"]=indices
        banks.append(entry)
    for filename,origin,merge in [("glyph_bank_own.npz","personal_real","base"),("glyph_bank_carved.npz","personal_real","replace"),("glyph_bank_curated.npz","personal_curated","replace")]:
        path=copied_bank(filename);labels,_=bank_inventory(path);add(path,"glyphs",origin,set(labels),merge)
    real=copied_bank("glyph_bank_hw4_personal.npz");labels,metadata=bank_inventory(real)
    approved=set(metadata["approved_labels"])
    atomic={label for label in approved if len(label)==1}
    add(real,"glyphs","personal_real",atomic,"append")
    funcs={label for label in approved if len(label)>1}
    add(real,"functions","personal_real",funcs,"replace")
    synthetic=copied_bank("glyph_bank_hw4_synthetic.npz");labels,metadata=bank_inventory(synthetic)
    synthetic_labels=set(metadata["approved_function_labels"])-funcs
    indices=[i for i in metadata["approved_function_indices"] if labels[i] in synthetic_labels]
    add(synthetic,"functions","personal_derived_synthetic",synthetic_labels,"append",indices)
    for filename in ["glyph_bank_own_E1.npz","hwgen_own_samples_76.zip"]:
        src=ROOT/filename
        if not src.exists():src=DEST/"sources"/filename
        sources.append(copy_source(src,DEST/"sources"/filename))
    for filename in ["own_handwriting/labels_E1.json","practice_prompts.json","quality/optimization-2026-10-11/personal-handwriting-reference.pdf","quality/optimization-2026-10-11/personal-real-ink-manifest.json","quality/optimization-2026-10-11/imagegen/function-alphabet-candidates.png","quality/optimization-2026-10-11/imagegen/prompt.txt","quality/optimization-2026-10-11/imagegen/synthetic-manifest.json"]:
        src=ROOT/filename
        target=DEST/"sources"/Path(filename).name
        if not src.exists():src=target
        sources.append(copy_source(src,target))
    capture_path=DEST/"banks/recorded_symbols.npz"
    captured_labels,capture_provenance=captures(DEST/"sources/hwgen_own_samples_76.zip",capture_path)
    add(capture_path,"glyphs","personal_real",captured_labels,"append")
    existing={label for bank in banks if bank["role"]=="glyphs" for label in bank["approved_labels"]}
    primitive_path=DEST/"banks/notation_primitives.npz"
    primitive_labels=primitives(primitive_path,existing)
    add(primitive_path,"glyphs","analytic_personal",primitive_labels,"append")
    # A rebuild must not silently re-enable samples rejected during visual QA.
    # Reviewed row indices are reusable only for the identical source bank.
    for bank in banks:
        old=next((entry for entry in previous.get("banks",[])
                  if entry["file"]==bank["file"] and entry["role"]==bank["role"]),None)
        if old and "approved_sample_indices" in old:
            if old["sha256"]!=bank["sha256"]:
                raise ValueError("Bank changed; review approved sample indices before rebuilding: "+bank["file"])
            bank["approved_sample_indices"]=old["approved_sample_indices"]
            bank["approved_labels"]=old["approved_labels"]
    retired={(entry['file'],entry['role']) for review,value in previous.items()
             if review.startswith('review_') and isinstance(value,dict)
             for entry in value.get('retired_bank_records',[])}
    banks=[entry for entry in banks if (entry['file'],entry['role']) not in retired]
    present={(entry['file'],entry['role']) for entry in banks}
    # Independently reviewed expansion banks live in this same profile. Keep
    # them and their exact approvals; rebuilding the original captures must
    # not discard them or reactivate the retired synthetic fallback.
    for old in previous.get('banks',[]):
        key=(old['file'],old['role'])
        if key in present or key in retired:continue
        path=(DEST/old['file']).resolve()
        path.relative_to(DEST.resolve())
        if not path.is_file() or digest(path)!=old['sha256']:
            raise ValueError('Reviewed expansion changed: '+old['file'])
        banks.append(dict(old));present.add(key)
    manifest={"schema_version":1,"profile":"personal","display_label":"我的筆跡",
              "config":{"natural_cap_mm":CAP,"pen_mm":PEN,"spacing":None,
                        "word_gap":[1.228,1.513,1.745],
                        "layout_profile":{"cap_mm":3.3,"row_gap_em":.75,"continuation_indent_pt":12,"function_argument_gap_em":.22}},
              "banks":banks,"source_archives":sources,
              "policy":"Only assets inside this folder; no MathWriting or cross-profile fallback. Analytic notation and personal-derived synthetic function words are explicitly identified, never presented as real observations."}
    manifest.update({key:value for key,value in previous.items() if key.startswith("review_")})
    if 'layout_profile' in previous.get('config',{}):
        manifest['config']['layout_profile'].update(previous['config']['layout_profile'])
    (DEST/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (DEST/"capture-provenance.json").write_text(json.dumps(capture_provenance,ensure_ascii=False,indent=2))
    profile=load_profile("personal")
    for bank in profile.banks:bank.load_glyphs()
    review_sheet(profile)
    (DEST/"README.md").write_text((DEST/"README.md").read_text() if (DEST/"README.md").exists() else """# 我的筆跡樣本庫

此資料夾與 `../generated/` 分開。引擎只按 `manifest.json` 的覆核清單
載入此處的樣本，不搜尋其他資料夾或 MathWriting。

- `banks/glyph_bank_own.npz`：原有完整親筆字庫；來源保留不變。
- carved、curated：從親筆輪廓選取／切出的覆核字母。
- HW4 personal：新增親筆 ln/sin/cos/cot、數字及變數；兩個零字候選未啟用。
- HW4 synthetic：以前參考個人筆跡生成的候選，僅缺少的 tan/sec 整字啟用。
  這部分標為 personal_derived_synthetic，不聲稱是真實親筆。
- `recorded_symbols.npz`：原 Apple Pencil InkML 軌跡轉成輪廓；原始時間、
  軌跡與標籤完整保存在 sources ZIP。線寬屬渲染設定。
- `notation_primitives.npz`：缺少符號的本地數學形狀，明確標為
  analytic_personal；沒有假稱使用者曾經寫過。

原 ZIP 的 sqrt、ge、approx 字樣可讀性不足，未批准使用；保留原始紀錄，
對應符號使用本地數學形狀。所有複合表達式原樣保留，沒有改名為單一符號。

`sources/` 包括原始 ZIP、含獨有樣本的 E1 字庫、親筆 HW4 PDF、
舊 ImageGen 圖片／提示詞及來源清單。它們不是自動載入的備用字庫。
重建：`python3 tools/build_personal_profile.py`。此工具只複製及建立資料，
不刪除原始資料。SHA-256、批准標籤、樣本索引及筆跡配置均在 manifest。
""",encoding="utf-8")
    print(json.dumps({"profile":str(DEST),"banks":len(profile.banks),"approved_labels":len(profile.approved_labels),"recorded_symbol_labels":captured_labels,"local_primitive_labels":primitive_labels,"public_fallback":False},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
