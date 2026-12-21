"""Score ID-keyed predictions on frozen gold rows; never silently drop failures.

Gold JSONL: id, config, text (the dataset manifest sidecar). Predictions JSONL:
id, hypothesis. An explicit failed request must have hypothesis="" and
status="failed".

The manifest is shared by ASR and text-only/clone TTS rows; report per-config
and per-config/domain metrics. Challenge domains (news, narrative, numbers,
names_loanwords, code_switch, numbers_currency) stay separate from human
reference panels. No combined cross-language headline is defined.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from contract import CONFIGS, normalize


def unique(rows):
    result = {}
    for row in rows:
        if row['id'] in result:
            raise ValueError('Duplicate prediction/gold ID: ' + row['id'])
        result[row['id']] = row
    return result


def score(gold, predictions):
    from jiwer import process_words, cer
    gold, predictions = unique(gold), unique(predictions)
    if gold.keys() != predictions.keys():
        raise ValueError(f'Prediction coverage mismatch: missing={len(gold.keys()-predictions.keys())}, extra={len(predictions.keys()-gold.keys())}')
    unknown = {r['config'] for r in gold.values()} - CONFIGS.keys()
    if unknown:
        raise ValueError('Unknown benchmark configs: ' + str(sorted(unknown)))
    for prediction in predictions.values():
        if not isinstance(prediction.get('hypothesis'), str):
            raise ValueError('Every prediction requires a string hypothesis')
        if prediction.get('status') == 'failed' and prediction['hypothesis']:
            raise ValueError('Failed requests must be scored as empty hypotheses')

    def metrics(pool):
        refs = [normalize(r['text']) for r in pool]
        hyps = [normalize(predictions[r['id']]['hypothesis']) for r in pool]
        out = process_words(refs, hyps)
        return {'clips': len(pool), 'wer': out.wer, 'cer': cer(refs, hyps),
                'reference_words': out.hits + out.substitutions + out.deletions,
                'substitutions': out.substitutions, 'deletions': out.deletions,
                'insertions': out.insertions, 'empty_outputs': sum(not h for h in hyps),
                'failed_requests': sum(predictions[r['id']].get('status') == 'failed' for r in pool)}

    domains = {c: metrics([r for r in gold.values() if r['config'] == c])
               for c in CONFIGS if any(r['config'] == c for r in gold.values())}
    by_config_domain = {}
    for c in CONFIGS:
        cfg_rows = [r for r in gold.values() if r['config'] == c]
        if not cfg_rows:
            continue
        for domain in sorted({r.get('domain') for r in cfg_rows}):
            section = f'{c}/{domain}'
            by_config_domain[section] = metrics([r for r in cfg_rows if r.get('domain') == domain])

    by_task = {}
    for task in ['asr', 'tts']:
        means = {}
        for language in ['sna', 'nde', 'eng']:
            names = [c for c, spec in CONFIGS.items()
                     if spec['task'] == task and spec['language'] == language and spec['primary']]
            if names and all(c in domains for c in names):
                means[language] = sum(domains[c]['wer'] for c in names) / len(names)
        by_task[task] = {'primary_equal_config_wer_by_language': means}
    return {'normalization': 'NFKC, casefold, Unicode punctuation to spaces, whitespace collapse; symbols retained',
            'per_config': domains, 'per_config_domain': by_config_domain,
            'primary_equal_config_wer_by_language': by_task['asr']['primary_equal_config_wer_by_language'],
            'by_task': by_task, 'cross_language_headline': None,
            'all_predictions_accounted_for': True}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gold', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve previous score output')
    load = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
    a.output.write_text(json.dumps(score(load(a.gold), load(a.predictions)), indent=2) + '\n')
