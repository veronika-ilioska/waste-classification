"""Evaluate a ZeroWaste checkpoint using TACO class, litter, and ratio scores."""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

from train_maskrcnn import ZeroWaste, build_model
from report_results import score, METRICS, display

# Reuse this repository's TACO ranking protocol, not its dataset/training loop.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'TACO'))
from train_taco_maskrcnn import predict_paper_score_variants, prediction_to_coco_results_with_scores

SCORES = ('class_score', 'litter_score', 'ratio_score')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/zerowaste/maskrcnn/best_model.pth'))
    parser.add_argument('--data', type=Path, default=Path('datasets/ZeroWaste/splits_final_deblurred'))
    parser.add_argument('--split', choices=('test', 'val'), default='test')
    parser.add_argument('--output', type=Path, help='Default: checkpoint directory/score_comparison/SPLIT')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--score-threshold', type=float, default=0.001,
                        help='Common class-score candidate threshold, not a threshold on each ranking score')
    parser.add_argument('--limit', type=int, help='Debug subset only; not a full benchmark')
    parser.add_argument('--check-only', action='store_true', help='Random weights, reduced resolution, one image; checks execution only')
    args = parser.parse_args()
    if not 0 <= args.score_threshold <= 1 or (args.limit is not None and args.limit < 1):
        parser.error('Threshold must be in [0,1], and limit must be positive')
    if not args.check_only and not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment')
    suffix = args.split + ('_smoke' if args.check_only else f'_subset_{args.limit}' if args.limit else '')
    output = args.output or args.checkpoint.parent / 'score_comparison' / suffix
    if output.exists() and any(output.iterdir()):
        parser.error(f'Output is not empty: {output}. Choose a new --output to preserve prior results.')
    dataset = ZeroWaste(args.data, args.split)
    if args.check_only or args.limit:
        dataset.ids = dataset.ids[:1 if args.check_only else args.limit]
    torch.manual_seed(42)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device(args.device)
    model = build_model(pretrained=False, min_size=128 if args.check_only else 800).to(device)
    if not args.check_only:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    output.mkdir(parents=True, exist_ok=True)
    selected = set(dataset.ids)
    ground_truth = dict(dataset.coco.dataset)
    ground_truth['images'] = [im for im in ground_truth['images'] if im['id'] in selected]
    ground_truth['annotations'] = [a for a in ground_truth['annotations'] if a['image_id'] in selected]
    annotation_path = output / 'ground_truth.json'
    annotation_path.write_text(json.dumps(ground_truth))
    predictions = {name: [] for name in SCORES}
    print(f'Evaluating {len(dataset)} {args.split} images on {device}; no training', flush=True)
    if args.check_only:
        print('SMOKE CHECK: random weights and reduced resolution, not benchmark results.', flush=True)
    with torch.inference_mode():
        for index in range(len(dataset)):
            image, target = dataset[index]
            variants = predict_paper_score_variants(model, [image], device, args.score_threshold)
            for name in SCORES:
                prediction = variants[name][0]
                # Candidate filtering already used class score. Ratios may exceed 1.
                predictions[name].extend(prediction_to_coco_results_with_scores(
                    prediction, prediction[name], int(target['image_id']), score_threshold=0.0))
            del variants, prediction
            if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                print(f'Inference {index + 1}/{len(dataset)}', flush=True)
    report = {'checkpoint': str(args.checkpoint) if not args.check_only else None,
              'split': args.split, 'image_count': len(dataset), 'smoke_check': args.check_only,
              'subset_requested': args.limit, 'units': 'percent (0-100); null = unavailable',
              'protocol': {'class_score': 'P(predicted foreground class)',
                           'litter_score': '1 - P(background)',
                           'ratio_score': 'P(predicted foreground class) / (P(background) + 0.0001)',
                           'candidate_filter': 'argmax over all classes must be foreground; common class-score threshold',
                           'class_score_threshold': args.score_threshold,
                           'nms': 'class-aware NMS using class score, shared by all ranking methods',
                           'nms_threshold': model.roi_heads.nms_thresh,
                           'max_detections': model.roi_heads.detections_per_img,
                           'selection': 'rank shared NMS survivors with each score, then take top 100',
                           'mask_threshold': 0.5,
                           'classless': 'same detections, COCO useCats=0; no additional NMS'},
              'results': {}}
    rows, class_rows = [], []
    for name in SCORES:
        path = output / f'{name}_predictions.json'
        path.write_text(json.dumps(predictions[name]))
        report['results'][name] = {}
        for task, classless in [('four_class', False), ('classless', True)]:
            metrics = score(annotation_path, path, allow_unbounded_scores=True, class_agnostic=classless)
            report['results'][name][task] = metrics
            for kind, values in metrics['metrics'].items():
                rows.append([name, task, kind, *[values['overall'][m] for m in METRICS]])
                class_rows.extend([name, task, kind, c, ap] for c, ap in values['per_class_AP'].items())
    (output / 'metrics.json').write_text(json.dumps(report, indent=2))
    for filename, header, values in [
        ('overall.csv', ['score', 'task', 'iou_type', *METRICS], rows),
        ('per_class.csv', ['score', 'task', 'iou_type', 'class', 'AP'], class_rows)]:
        with (output / filename).open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(values)
    lines = ['# ZeroWaste: TACO scoring comparison', '',
             f'Split: {args.split}; images: {len(dataset)}; checkpoint: {report["checkpoint"]}', '',
             'SMOKE CHECK ONLY: not trained-model results.' if args.check_only else
             'SUBSET ONLY: not a full test benchmark.' if args.limit else 'Full selected split.', '',
             'Scores below are AP percentages. N/A means unavailable.',
             'four_class requires correct material labels; classless evaluates any waste regardless of material.',
             'This adapts the TACO scoring methods to ZeroWaste, not a reproduction of TACO dataset results.',
             'Shared candidates: foreground argmax, class-score filter, class-score NMS; each score ranks its top 100.',
             'This argmax protocol differs from the original torchvision evaluation; class-score AP may differ.',
             'Ratio uses epsilon 0.0001; ratio values are unbounded and are not probabilities.', '',
             '| Score | Task | IoU type | ' + ' | '.join(METRICS) + ' |',
             '|---|---|---|' + '---|' * len(METRICS)]
    lines.extend('| ' + ' | '.join(row[:3] + [display(v) for v in row[3:]]) + ' |' for row in rows)
    text = '\n'.join(lines) + '\n'
    (output / 'results.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Saved scoring comparison to {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
