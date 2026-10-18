"""Report COCO AP and per-class AP from saved predictions, without inference."""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large']
PAPER = 'https://arxiv.org/pdf/2106.02740v3'


def percent(value):
    return None if value < 0 else float(value) * 100


def score(annotation_path, prediction_path, *, allow_unbounded_scores=False, class_agnostic=False):
    gt = COCO(str(annotation_path))
    gt.dataset.setdefault('info', {})
    for index, ann in enumerate(gt.dataset['annotations'], 1):
        ann['id'] = index  # COCO uses 0 as the unmatched sentinel.
    gt.createIndex()
    results = json.loads(prediction_path.read_text())
    if not isinstance(results, list):
        raise ValueError('Predictions must be a COCO result list')
    for r in results:
        if r['image_id'] not in gt.imgs or r['category_id'] not in gt.cats:
            raise ValueError('Prediction IDs do not match the selected split/classes')
        value = r['score']
        if not np.isfinite(value) or value < 0 or (not allow_unbounded_scores and value > 1):
            raise ValueError('Prediction scores must be finite, nonnegative, and at most 1 unless ratios are enabled')
    output = {}
    for kind in ('bbox', 'segm'):
        if results:
            # Compute area from masks for segmentation; do not reuse box areas.
            clean = [{k: copy.deepcopy(v) for k, v in r.items()
                      if k in ('image_id', 'category_id', 'score',
                               'bbox' if kind == 'bbox' else 'segmentation')}
                     for r in results]
            dt = gt.loadRes(clean)
        else:
            dt = COCO()
            dt.dataset = copy.deepcopy(gt.dataset)
            dt.dataset['annotations'] = []
            dt.createIndex()
        evaluator = COCOeval(gt, dt, kind)
        evaluator.params.imgIds = sorted(gt.imgs)
        if class_agnostic:
            evaluator.params.useCats = 0
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        overall = {name: percent(v) for name, v in zip(METRICS, evaluator.stats[:6])}
        per_class = {}
        # precision axes: IoU threshold, recall, category, area, max detections.
        precision = evaluator.eval['precision']
        categories = [(0, 'all_waste')] if class_agnostic else [
            (i, gt.cats[c]['name']) for i, c in enumerate(evaluator.params.catIds)]
        for index, name in categories:
            values = precision[:, :, index, 0, -1]
            values = values[values > -1]
            per_class[name] = float(np.mean(values) * 100) if values.size else None
        output[kind] = {'overall': overall, 'per_class_AP': per_class}
    return {'images': len(gt.imgs), 'predictions': len(results),
            'annotations_file': str(annotation_path), 'predictions_file': str(prediction_path),
            'metrics': output}


def display(value):
    return 'N/A' if value is None else f'{value:.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('artifacts/zerowaste/maskrcnn'))
    parser.add_argument('--data', type=Path, default=Path('datasets/ZeroWaste/splits_final_deblurred'))
    parser.add_argument('--output', type=Path, help='Default: RUN_DIR/paper_results')
    args = parser.parse_args()
    test = args.run_dir / 'test' / 'predictions.json'
    if not test.is_file():
        parser.error(f'Missing {test}. Complete test evaluation with train_maskrcnn.py --evaluate first.')
    sources = {'test': test}
    best_path = args.run_dir / 'best_epoch.json'
    best = json.loads(best_path.read_text()) if best_path.is_file() else None
    notes = []
    if best:
        val = args.run_dir / 'validation' / f'epoch_{int(best["epoch"]):03d}' / 'predictions.json'
        if val.is_file():
            sources['val'] = val
        else:
            notes.append('Best-epoch validation predictions are missing; only test results are included.')
    else:
        notes.append('best_epoch.json is missing; the validation checkpoint cannot be identified.')
    report = {'units': 'percent (0-100); null means unavailable', 'paper': PAPER,
              'best_epoch': best, 'notes': notes,
              'splits': {s: score(args.data / s / 'labels.json', p) for s, p in sources.items()}}
    output = args.output or args.run_dir / 'paper_results'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (output / 'overall.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'task', *METRICS])
        for split, data in report['splits'].items():
            for kind, metrics in data['metrics'].items():
                writer.writerow([split, kind, *[metrics['overall'][m] for m in METRICS]])
    with (output / 'per_class.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'task', 'class', 'AP'])
        for split, data in report['splits'].items():
            for kind, metrics in data['metrics'].items():
                writer.writerows([split, kind, name, value] for name, value in metrics['per_class_AP'].items())
    lines = ['# ZeroWaste results', '', 'All scores are percentages. AP averages IoU thresholds 0.50:0.05:0.95.',
             'AP50 and AP75 use IoU 0.50 and 0.75. N/A means no evaluable ground truth.', '',
             f'Paper: {PAPER}', '',
             'Table 2 reports detection AP, AP50, AP75, and size-specific AP; Table 4 reports class-wise AP.',
             'Use the bbox rows for detection comparisons. Mask AP is reported separately as segm.',
             'The paper also reports semantic mIoU/pixel accuracy for other models; those are different metrics.', '',
             'This run is not an exact paper reproduction: it uses torchvision and its own training schedule',
             'and augmentation, while the paper uses Detectron2, 40,000 iterations, batch size 8, and heavier augmentation.',
             'Compare only like-for-like tasks, dataset versions, and splits. No paper scores are treated as your results.', '']
    if best:
        lines += [f'Checkpoint selected by validation mask AP: epoch {best["epoch"]}.', '']
    lines += notes + ['', '| Split | Task | ' + ' | '.join(METRICS) + ' |',
                       '|---|---|' + '---|' * len(METRICS)]
    for split, data in report['splits'].items():
        for kind, metrics in data['metrics'].items():
            lines.append('| ' + ' | '.join([split, kind, *[display(metrics['overall'][m]) for m in METRICS]]) + ' |')
    lines += ['', '| Split | Task | Class | AP |', '|---|---|---|---|']
    for split, data in report['splits'].items():
        for kind, metrics in data['metrics'].items():
            lines.extend(f'| {split} | {kind} | {name} | {display(value)} |'
                         for name, value in metrics['per_class_AP'].items())
    text = '\n'.join(lines) + '\n'
    (output / 'results.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Saved report to {output.resolve()}')


if __name__ == '__main__':
    main()
