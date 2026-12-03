"""Reproducible, non-destructive review of approved personal handwriting rows.

Writes diagnostics and an approval proposal, never changes a bank or manifest.
Scores are label-relative review aids, not a handwriting-naturalness score.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hw_profiles import load_profile

DEFAULT_OUT=ROOT/'quality/naturalness-2026-10-27/inventory'


def raw_rows(record):
    with np.load(record.path,allow_pickle=False) as z:
        points=z['points'].astype(float)
        counts=z['stroke_pt_n'];starts=np.r_[0,np.cumsum(counts)[:-1]]
        labels=z['labels'];sources=z['sources'] if 'sources' in z else np.full(len(labels),'unspecified')
        scores=z['scores'] if 'scores' in z else np.ones(len(labels))
        rows=[]
        for i in record.approved_sample_indices:
            g0=int(z['glyph_stroke_start'][i]);gn=int(z['glyph_stroke_n'][i])
            polys=[points[starts[k]:starts[k]+counts[k]].copy() for k in range(g0,g0+gn)]
            rows.append(dict(file=str(record.path.relative_to(ROOT/'handwriting/personal')),
                             index=int(i),label=str(labels[i]),source=str(sources[i]),
                             role=record.role,origin=record.origin,merge=record.merge,
                             bank_sha256=record.sha256,source_score=float(scores[i]),polys=polys))
    return rows


def raster(polys,scale=140,pad=6):
    points=np.concatenate(polys);lo=points.min(0);extent=np.ptp(points,axis=0)
    width,height=np.ceil(extent*scale+2*pad+1).astype(int)
    # Nonzero winding rasterization reproduces the renderer's filled counters.
    winding=np.zeros((height,width),np.int16)
    for polygon in polys:
        p=(polygon-lo)*scale+pad
        inside=np.zeros((height,width),np.uint8)
        cv2.fillPoly(inside,[np.rint(p).astype(np.int32)],1)
        signed=float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))
        winding+=inside.astype(np.int16)*(1 if signed>=0 else -1)
    return (winding!=0).astype(np.uint8)*255


def features(row):
    polys=row['polys'];p=np.concatenate(polys);lo=p.min(0);hi=p.max(0);extent=hi-lo
    image=raster(polys)
    count,components,stats,_=cv2.connectedComponentsWithStats(image,8)
    stats=stats[1:];areas=stats[:,4] if len(stats) else np.array([0])
    contours,hierarchy=cv2.findContours(image,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    holes=0
    if hierarchy is not None:
        for k in range(len(contours)):
            depth=0;parent=int(hierarchy[0,k,3])
            while parent>=0:depth+=1;parent=int(hierarchy[0,parent,3])
            holes+=int(depth%2 and abs(cv2.contourArea(contours[k]))>8)
    dt=cv2.distanceTransform(image,cv2.DIST_L2,5)
    ridges=(dt==cv2.dilate(dt,np.ones((5,5),np.uint8)))&(dt>1.2)
    pen=2*float(np.median(dt[ridges]))/140 if ridges.any() else 0.
    # De-trended x/y covariance indicates a lean, not a character-class test.
    yy,xx=np.nonzero(image)
    lean=float(np.cov(xx,yy)[0,1]/max(np.var(yy),1e-8)) if len(xx)>3 else 0.
    row.update(width_em=float(extent[0]),height_em=float(extent[1]),
               top_em=float(lo[1]),bottom_em=float(hi[1]),pen_width_em=pen,
               component_count=int(count-1),hole_count=int(holes),
               largest_component_fraction=float(areas.max()/max(areas.sum(),1)),
               raster_ink_px=int(np.count_nonzero(image)),lean_covariance=lean)
    return row


def contacts(rows,path,title,cols=5,cell_w=245,cell_h=140):
    if not rows:return
    sheet=Image.new('RGB',(cols*cell_w,50+math.ceil(len(rows)/cols)*cell_h),'white');d=ImageDraw.Draw(sheet)
    d.text((12,12),title,fill='black')
    for n,r in enumerate(rows):
        x=(n%cols)*cell_w;y=50+(n//cols)*cell_h
        img=Image.fromarray(255-raster(r['polys'],scale=140)).convert('RGB')
        img.thumbnail((cell_w-20,83),Image.Resampling.LANCZOS)
        sheet.paste(img,(x+10,y+22))
        d.text((x+8,y+3),f"{Path(r['file']).stem.replace('glyph_bank_','')} #{r['index']} {r['label']}",fill='black')
        d.text((x+8,y+108),f"h {r['height_em']:.2f} pen {r['pen_width_em']:.3f} holes {r['hole_count']}",fill='#555555')
        if r.get('retire_reason'):d.text((x+8,y+122),r['retire_reason'][:40],fill='#9c2222')
    sheet.save(path)


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    profile=load_profile('personal');rows=[];effective=defaultdict(list)
    for bank in profile.banks:
        items=[features(r) for r in raw_rows(bank)]
        rows+=items
        for lab in bank.approved_labels:
            samples=[r for r in items if r['label']==lab]
            key=(bank.role,lab)
            if bank.merge in ('base','replace'):effective[key]=samples
            else:effective[key]+=samples
    effective_ids={id(r) for group in effective.values() for r in group}
    for r in rows:r['runtime_effective']=id(r) in effective_ids
    groups=defaultdict(list)
    for r in rows:groups[(r['role'],r['label'])].append(r)
    for group in groups.values():
        for field in ['width_em','height_em','pen_width_em']:
            values=np.array([max(r[field],1e-5) for r in group]);logs=np.log(values)
            median=float(np.median(logs));mad=float(np.median(np.abs(logs-median)))
            for r,v in zip(group,logs):
                r.setdefault('label_relative_deviation',{})[field]=float(abs(v-median)/max(.15,1.4826*mad))
        for r in group:r['review_priority']=max(r['label_relative_deviation'].values()) if len(group)>=4 else 0.
    # Explicit retirements are added only after inspection, never from the
    # distribution alone. Natural tails, loops, slant and size are not defects.
    manual={}
    seam_digits = (
        [264,265,267,269,271,272,273,274,276,277,278,279,280,282,283,284,286,288,
         289,290,291,292,293,294,295,296,299,301]
        +[302,304,305,307,309,310,312,314,315]
        +[316,317,318,319,320,321,323,324,325,326,327,328,329,330,331]
        +[333,335,337]+[338,339,340,341,343,344,347,348,349,350]
        +list(range(352,370))+[370,371,372,373,375,376,377,378,379])
    for index in seam_digits:
        manual[('banks/glyph_bank_own.npz',index)]='Visible white stroke seams/end-cap voids or malformed crop'
    for index in [4,7,22,23,38,40,47,48,63,70,73,74]:
        manual[('banks/glyph_bank_carved.npz',index)]='Neighbor/crop contamination changes the labelled letter'
    for index in [27,28,29]:
        manual[('banks/glyph_bank_hw4_personal.npz',index)]='Atomic crop uses word-size normalization; incompatible stem/body scale'
    for r in rows:
        reason=manual.get((r['file'],r['index']))
        if reason:r['retire_reason']=reason
    for group,title in [(lambda r:len(r['label'])==1 and r['label'].isalpha(),'letters'),
                        (lambda r:len(r['label'])==1 and r['label'].isdigit(),'digits'),
                        (lambda r:len(r['label'])>1 and not r['label'].startswith('\\'),'words')]:
        selected=[r for r in rows if r['runtime_effective'] and group(r)]
        for start in range(0,len(selected),65):
            contacts(selected[start:start+65],out/f'{title}-{start//65+1}.png',f'Active personal {title}; source contours, not synthetic variants')
    priority=sorted([r for r in rows if r['runtime_effective']],key=lambda r:r['review_priority'],reverse=True)[:65]
    contacts(priority,out/'review-priority.png','Highest label-relative deviations: inspect, do not automatically reject')
    retired=[r for r in rows if r.get('retire_reason')]
    for start in range(0,len(retired),60):
        contacts(retired[start:start+60],out/f'retire-proposal-{start//60+1}.png','Proposed retirement: preserved originals, remove only from active use')
    proposal=[]
    for bank in profile.banks:
        approved=[r['index'] for r in rows if r['file']==str(bank.path.relative_to(profile.directory)) and r['role']==bank.role and not r.get('retire_reason')]
        active_labels=sorted({r['label'] for r in rows if r['file']==str(bank.path.relative_to(profile.directory)) and r['role']==bank.role and r['index'] in approved})
        proposal.append(dict(file=str(bank.path.relative_to(profile.directory)),role=bank.role,sha256=bank.sha256,
                             approved_sample_indices=approved,approved_labels=active_labels))
    clean=[]
    for r in rows:
        clean.append({k:v for k,v in r.items() if k!='polys'})
    by_label=defaultdict(list)
    for r in rows:
        if r['runtime_effective'] and not r.get('retire_reason'):by_label[(r['role'],r['label'])].append(r)
    coverage=[dict(role=role,label=label,source_samples=len(samples),origins=sorted({r['origin'] for r in samples})) for (role,label),samples in sorted(by_label.items())]
    summary=dict(approved_records=len(rows),effective_records=len(effective_ids),
                 effective_labels=len(effective),retired_proposed=sum(bool(r.get('retire_reason')) for r in rows),
                 retained_approved_records=len(rows)-len(retired),
                 retired_by_file={file:sum(r['file']==file for r in retired) for file in sorted({r['file'] for r in retired})},
                 original_banks_modified=False,method='Label-relative log dimension/pen dispersion plus source/contour visual inspection; no naturalness classifier',
                 limitations=['Single-sample labels cannot establish within-writer distributions.','A different pen width is not alone a rejected handwriting sample.','Raw geometry is measured; runtime function/digit calibration changes final proportions.'])
    (out/'inventory-metrics.json').write_text(json.dumps(dict(summary=summary,rows=clean),indent=2))
    (out/'approval-proposal.json').write_text(json.dumps(proposal,indent=2))
    (out/'coverage-after-proposal.json').write_text(json.dumps(coverage,indent=2))
    conditional=[dict(file='banks/glyph_bank_hw4_synthetic.npz',role='functions',
                      indices=list(bank.approved_sample_indices),labels=list(bank.approved_labels),
                      condition='Retire entire old record only after replacement tan/sec words are reviewed and accepted',
                      reason='Old raster sec outlines have severe stair-step edges; tan/sec use a thin source pen and a distinct writing rhythm')
                 for bank in profile.banks if bank.path.name=='glyph_bank_hw4_synthetic.npz']
    (out/'conditional-replacements.json').write_text(json.dumps(conditional,indent=2))
    print(json.dumps(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    run(p.parse_args().out)
