"""
Run STTran (ICCV 2021) on an arbitrary ordered folder of frames, without the Action Genome
dataset. Added for the Object Retrieval minor project (2026 port).

The frames are fed as ONE sequence, so STTran's temporal decoder attends across them.
STTran is human-centric: it predicts (person -> object) relations only, so frames must contain a person.

Usage (from D:\\sttran\\STTran, with the venv):
  python run_frames.py --frames <folder> --model_path <sgdet.tar> --out result.json [--max_frames 60]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from fasterRCNN.lib.model.utils.blob import prep_im_for_blob, im_list_to_blob
from lib.object_detector import detector
from lib.sttran import STTran

# Action Genome vocabularies. Rebuilt from AG's object_classes.txt / relationship_classes.txt order;
# every index hard-coded in dataloader/action_genome.py (9, 11, 23, 24, 31 for objects;
# 0, 1, 5, 7, 10, 11, 13, 15-18 for relations) matches this order. The checkpoint shapes
# (37 object classes, 3/6/17 relation heads) are checked at load time.
OBJECT_CLASSES = ['__background__', 'person', 'bag', 'bed', 'blanket', 'book', 'box', 'broom', 'chair',
                  'closet/cabinet', 'clothes', 'cup/glass/bottle', 'dish', 'door', 'doorknob', 'doorway', 'floor',
                  'food', 'groceries', 'laptop', 'light', 'medicine', 'mirror', 'paper/notebook', 'phone/camera',
                  'picture', 'pillow', 'refrigerator', 'sandwich', 'shelf', 'shoe', 'sofa/couch', 'table',
                  'television', 'towel', 'vacuum', 'window']
RELATIONSHIP_CLASSES = ['looking_at', 'not_looking_at', 'unsure', 'above', 'beneath', 'in_front_of', 'behind',
                        'on_the_side_of', 'in', 'carrying', 'covered_by', 'drinking_from', 'eating',
                        'have_it_on_the_back', 'holding', 'leaning_on', 'lying_on', 'not_contacting',
                        'other_relationship', 'sitting_on', 'standing_on', 'touching', 'twisting', 'wearing',
                        'wiping', 'writing_on']
ATTENTION = RELATIONSHIP_CLASSES[0:3]
SPATIAL = RELATIONSHIP_CLASSES[3:9]
CONTACTING = RELATIONSHIP_CLASSES[9:]


def load_frames(folder, max_frames):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png')))[:max_frames]
    if not names:
        raise SystemExit('no frames found in ' + folder)
    ims, scales = [], []
    for n in names:
        im = cv2.imread(os.path.join(folder, n), cv2.IMREAD_COLOR)  # BGR, same as dataloader after its RGB->BGR flip
        im, s = prep_im_for_blob(im, [[[102.9801, 115.9465, 122.7717]]], 600, 1000)
        ims.append(im)
        scales.append(s)
    blob = im_list_to_blob(ims)
    im_info = torch.from_numpy(np.array([[blob.shape[1], blob.shape[2], scales[0]]], dtype=np.float32)).repeat(blob.shape[0], 1)
    im_data = torch.from_numpy(blob).permute(0, 3, 1, 2)
    return names, im_data, im_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--mode', default='sgdet')
    ap.add_argument('--out', default='sttran_result.json')
    ap.add_argument('--max_frames', type=int, default=60)
    ap.add_argument('--topk', type=int, default=8, help='relations printed per frame')
    args = ap.parse_args()

    dev = torch.device('cuda:0')
    print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0))

    names, im_data, im_info = load_frames(args.frames, args.max_frames)
    print('frames:', len(names), 'blob', tuple(im_data.shape))

    det = detector(train=False, object_classes=OBJECT_CLASSES, use_SUPPLY=True, mode=args.mode).to(dev)
    det.eval()
    model = STTran(mode=args.mode, attention_class_num=len(ATTENTION), spatial_class_num=len(SPATIAL),
                   contact_class_num=len(CONTACTING), obj_classes=OBJECT_CLASSES, enc_layer_num=1, dec_layer_num=3).to(dev)
    model.eval()
    ckpt = torch.load(args.model_path, map_location=dev, weights_only=False)
    res = model.load_state_dict(ckpt['state_dict'], strict=False)
    # strict=False is what the original test.py uses; report anything not loaded instead of hiding it
    missing = [k for k in res.missing_keys]
    unexpected = [k for k in res.unexpected_keys]
    print('checkpoint loaded | missing keys:', len(missing), missing[:8], '| unexpected keys:', len(unexpected), unexpected[:8])

    gt_boxes = torch.zeros([im_data.shape[0], 1, 5])
    num_boxes = torch.zeros([im_data.shape[0]], dtype=torch.int64)
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        entry = det(im_data.to(dev), im_info.to(dev), gt_boxes.to(dev), num_boxes.to(dev), None, im_all=None)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = model(entry)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

    boxes = pred['boxes'].cpu().numpy()  # [N, 5] (frame, x1, y1, x2, y2)
    labels = pred['pred_labels'].cpu().numpy()
    scores = pred['pred_scores'].cpu().numpy() if 'pred_scores' in pred else pred['scores'].cpu().numpy()
    pairs = pred['pair_idx'].cpu().numpy()
    im_idx = pred['im_idx'].cpu().numpy().astype(int)
    att = torch.softmax(pred['attention_distribution'], 1).cpu().numpy()
    spa = pred['spatial_distribution'].cpu().numpy()
    con = pred['contacting_distribution'].cpu().numpy()

    frames_out = []
    for f, name in enumerate(names):
        rels = []
        for p in np.where(im_idx == f)[0]:
            s, o = pairs[p]
            obj_name = OBJECT_CLASSES[labels[o]]
            obj_score = float(scores[o])
            for vocab, dist in ((ATTENTION, att[p]), (SPATIAL, spa[p]), (CONTACTING, con[p])):
                k = int(np.argmax(dist))
                rels.append({'subject': 'person', 'object': obj_name, 'object_box': boxes[o, 1:].round(1).tolist(),
                             'predicate': vocab[k], 'score': round(float(dist[k]) * obj_score, 4)})
        rels.sort(key=lambda r: -r['score'])
        frames_out.append({'frame': name, 'relations': rels})
        top = ', '.join('person-{}->{} ({:.2f})'.format(r['predicate'], r['object'], r['score']) for r in rels[:args.topk])
        print('[{}] {}'.format(name, top if top else '(no person/object pairs)'))

    out = {
        'model': 'STTran ({}), checkpoint {}'.format(args.mode, os.path.basename(args.model_path)),
        'device': torch.cuda.get_device_name(0),
        'frames': len(names),
        'detector_ms_total': round((t1 - t0) * 1000, 1),
        'sttran_ms_total': round((t2 - t1) * 1000, 1),
        'missing_keys': missing,
        'unexpected_keys': unexpected,
        'results': frames_out,
    }
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('detector {:.0f} ms, STTran {:.0f} ms for {} frames -> {}'.format(out['detector_ms_total'], out['sttran_ms_total'], len(names), args.out))


if __name__ == '__main__':
    main()
