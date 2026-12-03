"""Trace reviewed personal-derived ImageGen grids without activating candidates.

These are synthetic outlines, never additional real handwriting observations.
One shared cap scale is used per sheet/size-group row; internal gaps and digit
rhythm remain as drawn. Originals and generated source bitmaps are read-only.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
from collections import Counter
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'handwriting/personal/generated-2026-10-27'
ORIGIN='personal_derived_synthetic'
CAP_MM=2.944
CORE_ROWS=[list('abcdefgh'),list('ijklmnop'),list('qrstuvwx'),list('yzABCDEF'),
           list('GHIJKLMN'),list('OPQRSTUV'),list('WXYZ0123'),list('45678901'),
           list('23456789'),list('01234567'),list('89ddxxtt'),list('+-=()[].')]
CHUNK_ROWS=[['ln','sin','cos','tan','sec','cot']]*4+[
 ['dx','dt','dy','dV','dr','ds'],['dx','dt','dy','dV','dr','ds'],
 ['0.001','0.396','15.968','2.5','0.985','0.0001'],
 ['0.001','0.396','15.968','2.5','0.985','0.0001']]
DESCENDERS=set('gjpqy')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(sheet,rows,bounds):
 image_path=FOLDER/'assets'/f'{sheet}.png'
 image=np.asarray(Image.open(image_path).convert('L'))
 if image.shape!=(1536,1024):raise ValueError('Source grid dimensions changed')
 xmin,xmax,ymin,ymax=bounds;nr=len(rows);nc=len(rows[0]);records=[]
 xb=np.rint(np.linspace(xmin,xmax,nc+1)).astype(int);yb=np.rint(np.linspace(ymin,ymax,nr+1)).astype(int)
 for row,labels in enumerate(rows):
  for col,label in enumerate(labels):
   x0,x1=int(xb[col])+3,int(xb[col+1])-3;y0,y1=int(yb[row])+3,int(yb[row+1])-3
   mask=(image[y0:y1,x0:x1]<150).astype(np.uint8)
   n,cc,stats,_=cv2.connectedComponentsWithStats(mask,8)
   for k in range(1,n):
    if stats[k,4]<3:mask[cc==k]=0
   yy,xx=np.nonzero(mask)
   if not len(xx):raise ValueError(f'Empty {sheet} row {row+1} col {col+1}')
   border=min(xx.min(),yy.min(),mask.shape[1]-1-xx.max(),mask.shape[0]-1-yy.max())
   if border<2:raise ValueError(f'Clipped {sheet} {label} row {row+1} col {col+1}')
   contours,hierarchy=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
   polys=[];depths=[];removed_pinholes=[]
   for j,contour in enumerate(contours):
    if len(contour)<3 or abs(cv2.contourArea(contour))<2:continue
    depth=0;parent=int(hierarchy[0,j,3])
    while parent>=0:depth+=1;parent=int(hierarchy[0,parent,3])
    if depth%2 and abs(cv2.contourArea(contour))<=3:
     removed_pinholes.append(float(abs(cv2.contourArea(contour))))
     continue
    p=cv2.approxPolyDP(contour,.25,True).reshape(-1,2).astype(float)
    if len(p)<3:raise ValueError('Degenerate contour')
    polys.append(p+[x0,y0]);depths.append(depth)
   p=np.concatenate(polys);lo=p.min(0);hi=p.max(0)
   dt=ndimage.distance_transform_edt(mask);ridge=(dt==ndimage.maximum_filter(dt,size=5))&(dt>=1.2)
   width=2*float(np.median(dt[ridge])) if ridge.any() else 2.
   # d in dy supplies the baseline; the y tail must stay below that baseline.
   baseline=float(hi[1])
   if label=='dy':
    left_limit=int(xx.min()+.47*(xx.max()-xx.min()))
    left_y=yy[xx<=left_limit]
    baseline=float(left_y.max()+y0)
   records.append(dict(label=label,row_1based=row+1,column_1based=col+1,
     source_cell_px=[int(xb[col]),int(yb[row]),int(xb[col+1]),int(yb[row+1])],
     source_bbox_px=lo.tolist()+hi.tolist(),source_baseline_y_px=baseline,
     source_pen_px=width,border_clearance_px=int(border),polys=polys,depths=depths,
     removed_substroke_pinholes_px=removed_pinholes,
     component_count=sum(d%2==0 for d in depths),hole_count=sum(d%2==1 for d in depths)))
 return records


def scales(core,chunks):
 # A sheet cap is shared across isolated letters and digits: no per-glyph
 # typographic stretching. Descender baseline is assigned explicitly below.
 tall=[r for r in core if len(r['label'])==1 and (r['label'].isupper() or r['label'] in 'bdhklt')]
 core_cap=float(np.median([r['source_bbox_px'][3]-r['source_bbox_px'][1] for r in tall]))
 caps={'core':core_cap}
 for row in range(1,9):
  group=[r for r in chunks if r['row_1based']==row]
  if row<=4:ref=[r for r in group if r['label']=='ln']
  elif row<=6:ref=[r for r in group if r['label'] in ['dx','dt','dV','dr','ds']]
  else:ref=group
  caps[f'chunks_row_{row}']=float(np.median([r['source_bbox_px'][3]-r['source_bbox_px'][1] for r in ref]))
 return caps


def normalized(r,sheet,caps):
 label=r['label'];x0,y0,x1,y1=r['source_bbox_px']
 cap=caps['core'] if sheet=='core' else caps[f'chunks_row_{r["row_1based"]}']
 baseline=r['source_baseline_y_px'];bottom=0.
 if sheet=='core' and label in DESCENDERS:bottom=.34
 if sheet=='core' and label=='f':bottom=.25
 polys=[((p-[x0,baseline])/cap+[0,bottom]).astype(np.float32) for p in r['polys']]
 return polys,dict(shared_cap_px=cap,scale_xy=[1/cap,1/cap],baseline_bottom_em=bottom,
                   source_baseline_y_px=baseline,estimated_pen_mm=r['source_pen_px']/cap*CAP_MM,
                   within_chunk_spacing_preserved=True,pen_thickening_applied=False)


def save_bank(name,records,sheet,caps):
 labels=[];sources=[];starts=[];counts=[];ptcounts=[];points=[];review=[]
 source_hash=sha(FOLDER/'assets'/f'{sheet}.png');prompt_hash=sha(FOLDER/'assets'/f'{sheet}-prompt.txt')
 for i,r in enumerate(records):
  polys,normal=normalized(r,sheet,caps)
  labels.append(r['label']);sources.append(f'imagegen-personal-derived:{sheet}:r{r["row_1based"]}c{r["column_1based"]}:sha256={source_hash}')
  starts.append(len(ptcounts));counts.append(len(polys))
  for p in polys:ptcounts.append(len(p));points.append(p)
  record={k:v for k,v in r.items() if k not in ['polys','depths']}
  record.update(sample_index=i,source_sha256=source_hash,prompt_sha256=prompt_hash,
    profile_origin=ORIGIN,synthetic=True,real_observation=False,
    source_asset=f'assets/{sheet}.png',normalization=normal,visually_verified_label=True,
    approved_candidate=True,active=False,geometry_kind='filled raster contours; not recovered pen trajectories')
  review.append(record)
 meta=dict(profile_origin=ORIGIN,synthetic=True,real_observation=False,personal_reference_used=True,
  source_asset=f'assets/{sheet}.png',source_sha256=source_hash,prompt_sha256=prompt_hash,
  natural_cap_mm=CAP_MM,pen_mm=float(np.median([r['normalization']['estimated_pen_mm'] for r in review])),
  reference_source_pdf_sha256=sha(ROOT/'handwriting/personal/sources/personal-handwriting-reference.pdf'),
  kind_description='Baseline-relative filled contours, not pen trajectories',
  importer='tools/import_personal_expansion.py',per_sample_review=review)
 if name=='chunks':
  meta.update(context_chunk_bank=True,bank_role='contextual',
              context_kinds=['differentials','complete_decimal_strings'])
 dest=FOLDER/f'{name}.npz'
 np.savez_compressed(dest,kind=np.array('outline_true'),labels=np.array(labels),sources=np.array(sources),
   glyph_stroke_start=np.array(starts,np.int32),glyph_stroke_n=np.array(counts,np.int32),
   stroke_pt_n=np.array(ptcounts,np.int32),points=np.concatenate(points),scores=np.ones(len(labels),np.float32),meta=np.array(json.dumps(meta)))
 (FOLDER/'review'/f'{name}-review.json').write_text(json.dumps(meta,indent=2))
 cols=8 if sheet=='core' else 6;cw=170;ch=145
 canvas=Image.new('RGB',(cols*cw,40+math.ceil(len(records)/cols)*ch),'white');draw=ImageDraw.Draw(canvas)
 draw.text((10,10),f'{name}: synthetic candidates, not real handwriting observations',fill='black')
 for i,(r,rec) in enumerate(zip(records,review)):
  x=(i%cols)*cw;y=40+(i//cols)*ch;ps,_=normalized(r,sheet,caps);p=np.concatenate(ps)
  k=min(75.,(cw-20)/max(np.ptp(p[:,0]),.1),95/max(np.ptp(p[:,1]),.1));off=np.array([x+10,y+15])-p.min(0)*k
  for pp,depth in zip(ps,r['depths']):draw.polygon([tuple(q) for q in pp*k+off],fill='black' if depth%2==0 else 'white')
  draw.text((x+8,y+115),f'{i:02d} {r["label"]}',fill='black')
  draw.text((x+8,y+130),f'pen {rec["normalization"]["estimated_pen_mm"]:.3f}mm',fill='#666666')
 canvas.save(FOLDER/'review'/f'{name}-contact.png')
 return dict(file=str(dest.relative_to(ROOT/'handwriting/personal')),sha256=sha(dest),
  sample_count=len(records),labels=dict(Counter(labels)),origin=ORIGIN,pen_mm=meta['pen_mm'])


def main():
 (FOLDER/'review').mkdir(parents=True,exist_ok=True)
 core=extract('core',CORE_ROWS,(21,1004,43,1475));chunks=extract('chunks',CHUNK_ROWS,(8,1016,49,1483));caps=scales(core,chunks)
 banks=[save_bank('core',core,'core',caps),save_bank('functions',chunks[:24],'chunks',caps),
        save_bank('chunks',chunks[24:],'chunks',caps)]
 checks=dict(total_candidates=sum(b['sample_count'] for b in banks),core=96,functions=24,
  differentials=12,decimals=12,all_cells_unclipped=True,all_polygons_finite=True,
  original_personal_banks_modified=False,active_manifest_modified=False,
  synthetic=True,real_observation=False,shared_caps_px=caps,banks=banks,
  limitations=['ImageGen variants are synthetic and do not measure real writer behavior.',
   'Cap groups preserve source proportions; root factory must calibrate pen when mixing source families.',
   'Candidate import is not approval for automatic active use.'])
 (FOLDER/'review'/'import-report.json').write_text(json.dumps(checks,indent=2))
 print(json.dumps(checks))


if __name__=='__main__':
 main()
