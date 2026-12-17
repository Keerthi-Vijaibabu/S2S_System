#!/usr/bin/env python3
"""Resumable English speech -> mHuBERT features -> K-means -> ordered units."""
import argparse
import csv
import hashlib
import json
import os
import random
import gc
from math import gcd
from scipy.signal import resample_poly
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npy(path, arr):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, arr); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_joblib(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def load_config():
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    from config import conf
    cfg = conf.copy()
    cfg['_config_path'] = str(project_root / 'config.py')
    for key in ('output_dir', 'audio_root', 'metadata_path'):
        path = Path(cfg[key]).expanduser()
        if not path.is_absolute():
            path = project_root / path
        cfg[key] = str(path.resolve())
    return cfg


def manifest(cfg):
    p = Path(cfg['metadata_path'])
    if p.suffix.lower() == '.csv':
        with p.open('r', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
    elif p.suffix.lower() == '.jsonl':
        rows = [json.loads(line) for line in p.read_text(encoding='utf8').splitlines() if line.strip()]
    else:
        data = json.loads(p.read_text(encoding='utf8'))
        if isinstance(data, list): rows = data
        elif isinstance(data, dict):
            key = cfg.get('records_key', 'samples')
            if key not in data or not isinstance(data[key], list):
                raise ValueError(f'JSON object must contain a list under {key!r}')
            rows = data[key]
        else: raise ValueError('Expected JSON array, JSONL, or JSON object with records_key')
    id_key = cfg.get('id_key', 'sample_id')
    audio_key = cfg.get('audio_key', 'english_audio_path')
    split_key = cfg.get('split_key', 'split')
    wanted = cfg.get('train_split', 'train')
    out = []; seen = set()
    for i, r in enumerate(rows):
        if split_key in r and r[split_key] != wanted: continue
        raw = str(r.get(id_key, f'row_{i:08d}'))
        # Stable safe filename, including when IDs contain separators.
        uid = hashlib.sha256(raw.encode()).hexdigest()[:20]
        if uid in seen: raise ValueError(f'Duplicate sample ID: {raw}')
        seen.add(uid)
        if audio_key not in r: raise ValueError(f'Missing {audio_key} in row {i}')
        wav = Path(r[audio_key].strip().replace('\\', '/')).expanduser()
        if not wav.is_absolute(): wav = Path(cfg['audio_root']) / wav
        out.append((uid, raw, wav.resolve(), r))
    if not out: raise ValueError('No training samples selected')
    return out


def paths(cfg):
    root = Path(cfg['output_dir'])
    for sub in ['features', 'samples', 'units', 'checkpoints']:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def valid_feature(path, expected_dim=None):
    try:
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        return a.ndim == 2 and a.shape[0] > 0 and (expected_dim is None or a.shape[1] == expected_dim)
    except (OSError, ValueError, EOFError): return False


def feature_signature(cfg):
    keys = ['model_id','revision','layer','sample_rate','max_audio_seconds','normalize_audio']
    return hashlib.sha256(json.dumps({k:cfg.get(k) for k in keys},sort_keys=True).encode()).hexdigest()[:16]


def extract(cfg):
    """One WAV at a time, fp16 CUDA autocast, resumable atomic files, OOM recovery.

    Mirrors the Tamil extractor's memory protections while retaining the full
    ordered features needed for English unit generation.
    """
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    root = paths(cfg)
    items = manifest(cfg)
    sig = feature_signature(cfg)
    state_path = root / 'feature_state.json'
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding='utf8'))
        if old['signature'] != sig:
            raise RuntimeError('Feature settings changed. Use a new output_dir.')
    else:
        atomic_json(state_path, {'signature': sig, 'config': cfg['_config_path']})

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Loading model:', cfg['model_id'], 'device:', device)
    processor = AutoFeatureExtractor.from_pretrained(cfg['model_id'], revision=cfg.get('revision'))
    model = AutoModel.from_pretrained(cfg['model_id'], revision=cfg.get('revision')).to(device).eval()
    layer = int(cfg['layer'])
    rng_seed = int(cfg.get('seed', 42))
    sr_target = int(cfg.get('sample_rate', 16000))
    max_sec = float(cfg.get('max_audio_seconds', 35))
    max_frames = int(cfg.get('sample_frames_per_utterance', 40))
    completed = skipped = 0

    for n, (uid, raw, wav, row) in enumerate(items, 1):
        fp = root / 'features' / f'{uid}.npy'
        sp = root / 'samples' / f'{uid}.npy'
        if valid_feature(fp) and valid_feature(sp):
            if n % 100 == 0: print(f'{n}/{len(items)} checked (resumed)')
            continue
        try:
            audio, sr = sf.read(wav, dtype='float32', always_2d=True)
            audio = audio.mean(axis=1)
            if not len(audio): raise ValueError('empty audio')
            if len(audio) / sr > max_sec:
                raise ValueError(f'audio exceeds {max_sec}s (not truncated)')
            if sr != sr_target:
                g = gcd(int(sr), sr_target)
                audio = resample_poly(audio, sr_target // g, int(sr) // g).astype(np.float32)
            if not np.isfinite(audio).all(): raise ValueError('nonfinite audio')
            if cfg.get('normalize_audio', False):
                peak = max(float(np.max(np.abs(audio))), 1e-8)
                audio = audio / peak * 0.95

            inputs = processor(audio, sampling_rate=sr_target, return_tensors='pt')
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                if device.type == 'cuda':
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = model(**inputs, output_hidden_states=True)
                else:
                    outputs = model(**inputs, output_hidden_states=True)
                # Transfer only the requested layer to CPU, not all hidden states.
                hidden = outputs.hidden_states[layer][0].float().cpu().numpy()
            del outputs, inputs
            if hidden.ndim != 2 or not np.isfinite(hidden).all():
                raise ValueError('invalid embeddings')

            seed = int(hashlib.sha256((uid + str(rng_seed)).encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(len(hidden), min(max_frames, len(hidden)), replace=False))
            atomic_npy(fp, hidden.astype(np.float16))
            atomic_npy(sp, hidden[indices].astype(np.float32))
            completed += 1
            if n % 25 == 0:
                peak = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == 'cuda' else 0
                print(f'[{n}/{len(items)}] new={completed} skipped={skipped} peak GPU={peak:.2f} GiB')
            del hidden
        except Exception as e:
            skipped += 1
            print(f'ERROR {raw} {wav}: {type(e).__name__}: {e}')
            with open(root / 'extraction_errors.jsonl', 'a', encoding='utf8') as f:
                f.write(json.dumps({'id': raw, 'audio': str(wav), 'error': repr(e)}, ensure_ascii=False) + '\n')
            if device.type == 'cuda' and ('out of memory' in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError)):
                print('CUDA OOM: skipping this utterance; next record will be attempted.')
        finally:
            # Drop per-record references, including tensors left by exceptions.
            if 'inputs' in locals():
                del inputs
            if 'outputs' in locals():
                del outputs
            if 'hidden' in locals():
                del hidden
            if 'audio' in locals():
                del audio
            gc.collect()
            if device.type == 'cuda' and n % 25 == 0:
                torch.cuda.empty_cache()
    print(f'Extraction finished: new={completed}, skipped={skipped}. Check extraction_errors.jsonl.')


def train(cfg):
    from sklearn.cluster import MiniBatchKMeans
    root = paths(cfg)
    samples = sorted((root/'samples').glob('*.npy'))
    if not samples: raise RuntimeError('Run extract first')
    # Deterministic file order and bounded training data; never load all samples at once.
    k = int(cfg.get('clusters',500)); batch = int(cfg.get('kmeans_batch_size',4096))
    ckpt = root/'checkpoints'/'kmeans_progress.joblib'
    final = root/'english_kmeans.joblib'
    sig = feature_signature(cfg)
    if final.exists():
        print('Final model already exists:',final); return
    if ckpt.exists():
        st = joblib.load(ckpt)
        if st['signature'] != sig or st['clusters'] != k or st['batch_size'] != batch or st['files'] != [p.name for p in samples]:
            raise RuntimeError('Checkpoint/config/sample set mismatch. Use a new output_dir or remove checkpoint intentionally.')
        model = st['model']; next_index = st['next_index']; carry = st['carry']
        print('Resuming from file',next_index)
    else:
        model = MiniBatchKMeans(n_clusters=k, batch_size=batch, random_state=int(cfg.get('seed',42)), n_init=3)
        next_index = 0; carry = None
    # Accumulate at least max(k,batch) frames before first partial_fit.
    buffer = [] if carry is None else [carry]
    count = sum(x.shape[0] for x in buffer)
    for i in range(next_index,len(samples)):
        arr = np.load(samples[i],allow_pickle=False).astype(np.float32)
        if arr.ndim != 2 or not np.isfinite(arr).all(): raise ValueError(f'Bad sample: {samples[i]}')
        buffer.append(arr); count += len(arr)
        if count >= max(k,batch):
            joined = np.concatenate(buffer,axis=0)
            model.partial_fit(joined)
            buffer=[]; count=0
        if (i+1) % int(cfg.get('checkpoint_every_files',100)) == 0:
            atomic_joblib(ckpt, {'signature':sig,'clusters':k,'batch_size':batch,'files':[p.name for p in samples],
                                 'model':model,'next_index':i+1,'carry':np.concatenate(buffer) if buffer else None})
            print(f'K-means checkpoint: {i+1}/{len(samples)} files')
    if buffer:
        joined = np.concatenate(buffer,axis=0)
        if not hasattr(model,'cluster_centers_') and len(joined)<k:
            raise ValueError(f'Only {len(joined)} frames, fewer than {k} clusters')
        if len(joined) >= k: model.partial_fit(joined)
        # A small tail is ignored if model was already fitted.
    atomic_joblib(final, {'model':model,'signature':sig,'clusters':k,'feature_dim':model.cluster_centers_.shape[1]})
    print('Saved:',final)


def units(cfg):
    root = paths(cfg)
    info = joblib.load(root/'english_kmeans.joblib')
    if info['signature'] != feature_signature(cfg): raise RuntimeError('Feature configuration mismatch')
    model = info['model']
    items = manifest(cfg)
    count=0
    for n,(uid,raw,wav,row) in enumerate(items,1):
        fp=root/'features'/f'{uid}.npy'; op=root/'units'/f'{uid}.json'
        if not fp.exists(): continue
        if op.exists():
            try:
                old=json.loads(op.read_text(encoding='utf8'))
                if old['sample_id']==raw and old['clusters']==info['clusters'] and len(old['units'])==old['frames']:
                    continue
            except (ValueError,KeyError,TypeError): pass
        arr=np.load(fp,allow_pickle=False).astype(np.float32)
        if arr.ndim!=2 or arr.shape[1]!=info['feature_dim']: raise ValueError(f'Bad feature shape: {fp}')
        pred=model.predict(arr).astype(int).tolist()
        dedup=[]; durations=[]
        for u in pred:
            if not dedup or dedup[-1]!=u: dedup.append(u); durations.append(1)
            else: durations[-1]+=1
        output={'sample_id':raw,'english_audio':str(wav),'clusters':info['clusters'],
                'frames':len(pred),'units':pred,'units_dedup':dedup,'unit_durations':durations}
        atomic_json(op,output)
        count+=1
        if n%100==0: print(f'{n}/{len(items)} processed')
    print('New unit files:',count,'Total metadata records:',len(items))


def status(cfg):
    root=paths(cfg); items=manifest(cfg)
    for sub,ext in [('features','.npy'),('samples','.npy'),('units','.json')]:
        print(sub,sum((root/sub/f'{uid}{ext}').exists() for uid,*_ in items),'/',len(items))
    print('K-means final:',(root/'english_kmeans.joblib').exists())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['extract','train','units','status'])
    args=ap.parse_args(); cfg=load_config()
    {'extract':extract,'train':train,'units':units,'status':status}[args.command](cfg)

if __name__=='__main__': main()
