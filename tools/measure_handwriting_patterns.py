"""Read-only measurements of authentic annotated HW4 and current handwriting.

Outputs JSON/PNG/Markdown, never modifies handwriting inventories or source PDFs.
The native reference is a two-pixel/point raster stamp. Upsampling permits
consistent geometry sampling, but does not create new observed pen detail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import hw_write as hw
import hw_compose as hc
from hw_vary import pen_path, resample

SOURCE=ROOT/'handwriting/personal/sources/personal-handwriting-reference.pdf'
PROVENANCE=ROOT/'handwriting/personal/sources/personal-real-ink-manifest.json'
SCALE=4.0
MM_PER_PT=25.4/72

# Manually inspected regions contain handwriting only after alpha extraction.
# Formula lines are kept together; crossed-out material remains an authentic
# observation but is explicitly not a target for legibility.
ROWS=[
 ('q1a',1,[51,208,201,246],r'f^{\prime}(u)=\frac{1(1+\ln u)-(1/u)u}{(1+\ln u)^2}',False),
 ('q1a',1,[76,246,169,285],r'=\frac{\ln u}{(1+\ln u)^2}',False),
 ('q1b',1,[25,489,308,536],None,False),
 ('q1b',1,[60,537,286,576],None,False),
 ('q1b',1,[77,576,203,614],r'=\frac{v}{v^2-1}+\frac{1}{v}',False),
 ('q1b',1,[60,615,201,654],r'=\frac{v^2+v^2-1}{v(v^2-1)}',False),
 ('q1b',1,[60,655,193,702],r'=\frac{2v^2-1}{v(v^2-1)}',False),
 ('q2a',1,[323,223,447,252],r'\ln y=\ln(\frac{x-1}{x^4-1})^{1/2}',False),
 ('q2a',1,[322,257,447,291],r'\ln y=\frac{1}{2}\ln(\frac{x-1}{x^4-1})',False),
 ('q2a',1,[303,292,592,351],None,False),
 ('q2a',1,[302,353,592,397],None,False),
 ('q2a',1,[302,399,592,446],None,False),
 ('q2b',1,[324,486,455,517],r'\ln y=\ln(\sin x)^{\ln x}',True),
 ('q2b',1,[324,531,466,574],r'\ln y=\ln(\ln\sin x)',True),
 ('q2b',1,[299,580,530,631],None,False),
 ('q2b',1,[298,636,440,690],None,False),
 ('q2b',1,[314,691,578,753],None,False),
 ('q3a',2,[18,105,176,165],r'\frac{ds}{dt}=80-32t',False),
 ('q3a',2,[52,168,136,210],r'\frac{ds}{dt}=0',False),
 ('q3a',2,[52,213,164,244],r'80-32t=0',True),
 ('q3a',2,[81,244,164,269],r'-32t=-80',True),
 ('q3a',2,[102,272,197,310],None,False),
 ('q3a',2,[104,310,166,342],r't=\frac{5}{2}',False),
 ('q3a',2,[101,344,178,374],r't=2.5\text{ s}',True),
 ('q3b',2,[25,500,162,548],r'\frac{ds}{dt}=v',False),
 ('q3b',2,[46,556,224,603],r'v=80-32t',True),
 ('q3b',2,[58,620,210,656],r's=80t-16t^2',True),
 ('q3b',2,[36,657,210,694],r'96=80t-16t^2',True),
 ('q3b',2,[36,695,227,734],r'16t^2-80t+96=0',True),
 ('q3b',2,[46,735,227,773],r't^2-5t+6=0',True),
 ('q3b',2,[54,775,260,815],r'(t-2)(t-3)=0',True),
 ('q4',2,[306,65,489,126],None,False),
 ('q4',2,[307,128,494,184],None,False),
 ('q4',2,[313,188,486,233],r'y^{\prime}=\frac{1-2\ln x}{x^3}',False),
 ('q4',2,[310,240,591,323],None,False),
 ('q4',2,[316,327,591,390],None,False),
 ('q4',2,[334,393,591,443],None,False),
 ('q4',2,[340,451,556,508],None,False),
 ('q4',2,[360,512,565,564],r'y^{\prime\prime}=\frac{-5+6\ln x}{x^4}',False),
]


def summary(values):
 a=np.asarray(values,dtype=float)
 a=a[np.isfinite(a)]
 if not len(a):return {'n':0}
 mean=float(np.mean(a))
 return dict(n=len(a),mean=float(mean),median=float(np.median(a)),
             sd=float(np.std(a)),cv=float(np.std(a)/abs(mean)) if abs(mean)>1e-9 else None,
             p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)),
             minimum=float(np.min(a)),maximum=float(np.max(a)))


def authentic_alpha(doc):
 images=[]
 for page in doc:
  native=2
  canvas=np.zeros((math.ceil(page.rect.height*native),math.ceil(page.rect.width*native)),np.uint8)
  for annotation in page.annots() or []:
   if annotation.type[1]!='Stamp':continue
   pm=annotation.get_pixmap(matrix=fitz.Matrix(native,native),alpha=True)
   pixels=np.frombuffer(pm.samples,np.uint8).reshape(pm.height,pm.width,4)
   canvas[pm.y:pm.y+pm.height,pm.x:pm.x+pm.width]=np.maximum(
    canvas[pm.y:pm.y+pm.height,pm.x:pm.x+pm.width],pixels[:,:,3])
  images.append(cv2.resize(canvas,(math.ceil(page.rect.width*SCALE),math.ceil(page.rect.height*SCALE)),interpolation=cv2.INTER_CUBIC))
 return images


def crop_mask(image,rect):
 x0,y0,x1,y1=np.rint(np.asarray(rect)*SCALE).astype(int)
 return (image[y0:y1,x0:x1]>=128).astype(np.uint8)


def mask_metrics(mask,cap_pt=15.):
 ys,xs=np.nonzero(mask)
 if not len(xs):return {'empty':True}
 bounds=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1])/SCALE
 dt=ndimage.distance_transform_edt(mask)
 ridge=(dt==ndimage.maximum_filter(dt,size=5))&(dt>1.2)
 widths=2*dt[ridge]/SCALE
 n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
 components=[]
 for stat,center in zip(stats[1:],centers[1:]):
  x,y,w,h,a=stat/SCALE
  # Area is in pixels squared, unlike the other component statistics.
  area=stat[4]/(SCALE*SCALE)
  if area<.3 or h<.22*cap_pt or w/max(h,.1)>8:continue
  components.append(dict(x=float(center[0]/SCALE),bottom=float(y+h),
                         y=float(center[1]/SCALE),w=float(w),h=float(h),area=float(area)))
 angle=None
 if len(components)>=4:
  pairs=[]
  width=bounds[2]-bounds[0]
  for i,a in enumerate(components):
   for b in components[i+1:]:
    dx=b['x']-a['x']
    if abs(dx)>.2*width:pairs.append((b['bottom']-a['bottom'])/dx)
  if pairs:angle=float(np.degrees(np.arctan(np.median(pairs))))
 comps=sorted(components,key=lambda c:c['x'])
 gaps=[b['x']-b['w']/2-a['x']-a['w']/2 for a,b in zip(comps,comps[1:])]
 gaps=[g for g in gaps if 0<g<cap_pt*2]
 return dict(ink_bounds_pt=bounds.tolist(),ink_width_pt=float(bounds[2]-bounds[0]),
             ink_height_pt=float(bounds[3]-bounds[1]),components=len(components),
             pen_width_pt=summary(widths),pen_width_mm=summary(widths*MM_PER_PT),
             component_bottom_angle_proxy_deg=angle,body_component_gaps_pt=summary(gaps),
             body_component_heights_pt=summary([c['h'] for c in comps]))


def render_expression(hand,expression,block=None,row_index=0):
 box=hand.measure(expression)
 cap=15.0
 plan=block.plan(expression,cap,row_index,8.) if block is not None else None
 polys=hand.line_ink(box,cap,plan=plan) if plan is not None else hand.draw(box,0,0,cap)
 pts=np.concatenate(polys);lo=pts.min(0)-3;hi=pts.max(0)+3
 with fitz.open() as d:
  page=d.new_page(width=float(hi[0]-lo[0]),height=float(hi[1]-lo[1]))
  shape=page.new_shape()
  for p in polys:shape.draw_polyline((p-lo).tolist()+[(p-lo)[0].tolist()])
  shape.finish(color=None,fill=(0,0,0),closePath=True);shape.commit()
  pm=page.get_pixmap(matrix=fitz.Matrix(SCALE,SCALE),colorspace=fitz.csGRAY)
  mask=(np.frombuffer(pm.samples,np.uint8).reshape(pm.height,pm.width)<128).astype(np.uint8)
 return mask,box.missing,plan.as_dict() if plan is not None else None


def observed_stem_slants():
 """Geometry proxy over repeated real forms, with no claimed stroke order."""
 path=ROOT/'handwriting/personal/banks/glyph_bank_hw4_personal.npz'
 z=np.load(path,allow_pickle=True);starts=np.r_[0,np.cumsum(z['stroke_pt_n'])[:-1]]
 rows=[]
 for i,(label,start,count) in enumerate(zip(z['labels'],z['glyph_stroke_start'],z['glyph_stroke_n'])):
  polys=[z['points'][starts[j]:starts[j]+z['stroke_pt_n'][j]] for j in range(start,start+count)]
  strokes=[]
  for a in pen_path(polys):
   length=float(np.linalg.norm(np.diff(a,axis=0),axis=1).sum())
   if length>.2:strokes.append(resample(a,max(4,int(length/.10))))
  angle=hc.estimate_slant(strokes)
  rows.append(dict(sample_index=i,label=str(label),
                   dominant_stem_slant_proxy_deg=None if angle is None else float(np.degrees(angle))))
 return dict(source=str(path.relative_to(ROOT)),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             method='Skeleton geometry resampled at approximately .10 cap, voting over near-vertical segments; not actual pen trajectories.',
             records=rows,limitations=[
              'Bent curves may dominate a word; repeated same-label forms are the relevant comparison.',
              'Raw raster contours have axis-aligned stair steps and are unsuitable for slant estimation.',
              'No population slant distribution or temporal writing order is inferred.'])


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--out',type=Path,default=ROOT/'quality/naturalness-2026-10-27/metrics')
 ap.add_argument('--report',type=Path,default=ROOT/'output/pdf/Calculus_I_HW6_Personal_Completed.report.json')
 ap.add_argument('--natural',action='store_true',help='Use the context-aware shared line gesture when rendering matched controls')
 args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 doc=fitz.open(SOURCE);images=authentic_alpha(doc);auth=[];matched=[]
 runtime_fingerprints={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [ROOT/'hw_compose.py',ROOT/'hw_write.py',ROOT/'hw_vary.py',ROOT/'handwriting/personal/manifest.json']}
 hand=hw.Hand(seed=1027,style='personal',variation=.4)
 matched_block=hand.rhythm.block('matched') if args.natural else None
 previews=[Image.fromarray(255-image).convert('RGB') for image in images]
 for idx,(group,page,rect,expression,flat) in enumerate(ROWS):
  mask=crop_mask(images[page-1],rect);m=mask_metrics(mask)
  if m.get('empty'):raise RuntimeError(f'Empty authentic row {idx}')
  actual=np.array(m['ink_bounds_pt'])+np.array(rect[:2]*2)
  record=dict(row_id=idx,group=group,page_1based=page,manual_region_pt=rect,
              actual_bounds_pt=actual.tolist(),expression=expression,
              relatively_flat_expression=flat,metrics=m)
  record['vertical_roi_clearance_pt']=[float(m['ink_bounds_pt'][1]),float(mask.shape[0]/SCALE-m['ink_bounds_pt'][3])]
  record['possible_vertical_crop_or_neighbor_ink']=min(record['vertical_roi_clearance_pt'])<.5
  auth.append(record)
  dr=ImageDraw.Draw(previews[page-1]);dr.rectangle([v*SCALE for v in rect],outline=(210,30,30),width=2)
  dr.text((rect[0]*SCALE+4,rect[1]*SCALE+3),f'{idx} {group}',fill=(30,60,220))
  if expression:
   rendered,missing,plan=render_expression(hand,expression,matched_block,len(matched))
   matched.append(dict(authentic_row_id=idx,expression=expression,
                       authentic=m,current=mask_metrics(rendered),missing=missing,
                       relatively_flat_expression=flat,line_plan=plan))
   original=Image.fromarray(255-mask*255).convert('RGB')
   current=Image.fromarray(255-rendered*255).convert('RGB')
   width=max(original.width,current.width)+30
   sheet=Image.new('RGB',(width,original.height+current.height+65),'white');dr=ImageDraw.Draw(sheet)
   dr.text((10,5),f'Authentic row {idx}: {expression}',fill='black');sheet.paste(original,(10,20))
   dr.text((10,original.height+30),'Current renderer, source cap 15 pt for scale comparison',fill='black')
   sheet.paste(current,(10,original.height+50));sheet.save(args.out/f'matched-row-{idx:02d}.png')
 for i,im in enumerate(previews):
  im.thumbnail((1190,1684));im.save(args.out/f'authentic-regions-{i+1}.png')
 groups=[]
 for group in dict.fromkeys(r['group'] for r in auth):
  rs=[r for r in auth if r['group']==group]
  heights=[r['metrics']['ink_height_pt'] for r in rs];scale=float(np.median(heights))
  gaps=[b['actual_bounds_pt'][1]-a['actual_bounds_pt'][3] for a,b in zip(rs,rs[1:])]
  starts=[r['actual_bounds_pt'][0] for r in rs]
  groups.append(dict(group=group,n=len(rs),median_ink_height_pt=scale,
                     ink_gaps_pt=summary(gaps),ink_gaps_over_median_ink_height=summary(np.array(gaps)/scale),
                     row_start_pt=summary(starts),adjacent_row_start_steps_pt=summary(np.diff(starts)),
                     adjacent_row_start_steps_over_height=summary(np.diff(starts)/scale)))
 current_report=json.loads(args.report.read_text())
 current_groups=[]
 for item in current_report['filled']:
  rs=item['rows'];gaps=[b['ink_bounds'][1]-a['ink_bounds'][3] for a,b in zip(rs,rs[1:])]
  current_groups.append(dict(id=item['id'],n=len(rs),ink_gaps_pt=summary(gaps),
                             starts_pt=summary([r['ink_bounds'][0] for r in rs])))
 flat_auth=[r['authentic']['component_bottom_angle_proxy_deg'] for r in matched if r['relatively_flat_expression'] and r['authentic']['component_bottom_angle_proxy_deg'] is not None]
 flat_current=[r['current']['component_bottom_angle_proxy_deg'] for r in matched if r['relatively_flat_expression'] and r['current']['component_bottom_angle_proxy_deg'] is not None]
 flat_algebra=[r for r in matched if r['relatively_flat_expression'] and r['authentic_row_id'] not in (12,13)]
 pos_gaps=[b['actual_bounds_pt'][1]-a['actual_bounds_pt'][3] for a,b in zip(auth,auth[1:]) if a['group']==b['group']]
 reliable_gaps=[b['actual_bounds_pt'][1]-a['actual_bounds_pt'][3] for a,b in zip(auth,auth[1:])
                if a['group']==b['group'] and not a['possible_vertical_crop_or_neighbor_ink']
                and not b['possible_vertical_crop_or_neighbor_ink']]
 report=dict(schema_version=1,source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
             authentic_pages=2,authentic_manual_row_regions=len(auth),content_matched_rows=len(matched),
             source_native_resolution_pixels_per_pt=2,measurement_sampling_pixels_per_pt=SCALE,
             runtime_fingerprints=runtime_fingerprints,
             current_render_mode='context-aware line gesture' if args.natural else 'legacy direct glyph layout',
             extraction='Stamp alpha only; printed questions excluded; manually inspected formula-line regions',
             authentic_rows=auth,authentic_groups=groups,current_hw6_groups=current_groups,
             matched_rows=matched,
             pooled=dict(authentic_clear_ink_gap_pt=summary(pos_gaps),
                         authentic_clear_ink_gap_excluding_edge_touching_regions_pt=summary(reliable_gaps),
                         authentic_flat_component_bottom_angle_proxy_deg=summary(flat_auth),
                         current_matched_flat_component_bottom_angle_proxy_deg=summary(flat_current)),
             limitations=[
              'One writer and two pages; not a population-level human-handwriting dataset.',
              'Authentic pages contain incorrect mathematics, crossed-out steps and a large marginal brace. These are never answer authority or legibility targets.',
              'Manual row regions contain whole mathematical lines; fractions and tall radicals change ink height, so gap statistics are content-conditioned, not universal leading.',
              'Component-bottom angle is an image-layout proxy, not recovered semantic baseline or pen trajectory.',
              'Raster widths are visible ink width, not physical pen pressure, force or a velocity measurement.',
              'Two-pixel/point native alpha quantizes very fine stroke structure. Upsampling provides consistent sampling but no new observed detail.',
              'HW6 row spacing comparison is different content; matched HW4 snippets separately control textual content.',
              'No naturalness score or human-indistinguishability claim is implied by these measurements.'
             ])
 report['pooled']['flat_algebra_control']={
  'n':len(flat_algebra),'authentic_row_ids':[r['authentic_row_id'] for r in flat_algebra],
  'current_to_authentic_ink_width_ratio':summary([r['current']['ink_width_pt']/r['authentic']['ink_width_pt'] for r in flat_algebra]),
  'current_to_authentic_ink_height_ratio':summary([r['current']['ink_height_pt']/r['authentic']['ink_height_pt'] for r in flat_algebra]),
  'authentic_bottom_angle_proxy_deg':summary([r['authentic']['component_bottom_angle_proxy_deg'] for r in flat_algebra]),
  'current_bottom_angle_proxy_deg':summary([r['current']['component_bottom_angle_proxy_deg'] for r in flat_algebra]),
  'authentic_region_median_visible_pen_mm':summary([r['authentic']['pen_width_mm']['median'] for r in flat_algebra]),
  'current_region_median_visible_pen_mm':summary([r['current']['pen_width_mm']['median'] for r in flat_algebra]),
 }
 (args.out/'pattern-measurements.json').write_text(json.dumps(report,indent=2))
 (args.out/'stem-slant-proxies.json').write_text(json.dumps(observed_stem_slants(),indent=2))
 print(json.dumps(dict(authentic_rows=len(auth),matched=len(matched),authentic_groups=groups,
                       current_hw6_groups=current_groups,pooled=report['pooled']),indent=2))


if __name__=='__main__':main()
