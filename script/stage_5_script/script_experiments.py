"""Evaluate a predeclared GCN recipe over ten random splits per protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch.nn import functional as F

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def evaluate(logits, labels, ids):
    loss = F.cross_entropy(logits[ids], labels[ids])
    accuracy = (logits[ids].argmax(1) == labels[ids]).float().mean()
    return loss.item(), accuracy.item()


def train_run(data, split, config, path, device):
    if (path / 'metrics.json').exists():
        return json.loads((path / 'metrics.json').read_text())
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / 'split_indices.npz', **split)
    torch.manual_seed(config['initialization_seed'])
    features, labels, adj = (data[key].to(device) for key in ('features', 'labels', 'adjacency'))
    ids = {key: torch.as_tensor(value, device=device) for key, value in split.items()}
    model = Method_GCN(features.shape[1], len(data['classes']), config['hidden'], config['dropout']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    history, best_loss, stale = [], float('inf'), 0
    start = perf_counter()
    for epoch in range(1, config['max_epochs'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, adj)
        train_ce = F.cross_entropy(logits[ids['train']], labels[ids['train']])
        penalty = .5 * config['l2'] * model.first.square().sum()
        (train_ce + penalty).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(features, adj)
            fit_loss, fit_acc = evaluate(logits, labels, ids['train'])
            val_loss, val_acc = evaluate(logits, labels, ids['validation'])
        history.append(dict(epoch=epoch, train_loss=fit_loss, validation_loss=val_loss,
                            train_accuracy=fit_acc, validation_accuracy=val_acc))
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= config['patience']:
            break
    elapsed = perf_counter() - start
    with (path / 'history.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    # Save the validation-selected checkpoint before the test predictions are computed.
    torch.save(dict(state_dict=state, config=config, best_epoch=best_epoch,
                    classes=data['classes']), path / 'model.pt')
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits = model(features, adj)
        val_loss, val_acc = evaluate(logits, labels, ids['validation'])
        test_loss, _ = evaluate(logits, labels, ids['test'])
        pred = logits[ids['test']].argmax(1).cpu().numpy()
    true = labels[ids['test']].cpu().numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(true, pred, average='macro', zero_division=0)
    np.savetxt(path / 'test_predictions.csv', np.column_stack((split['test'], true, pred)),
               delimiter=',', fmt='%d', header='node_row,true_label,predicted_label', comments='')
    metrics = dict(config=config, statistics=data['statistics'], training_nodes=len(split['train']),
                   validation_nodes=len(split['validation']), test_nodes=len(split['test']),
                   best_epoch=best_epoch, epochs_completed=epoch, training_seconds=elapsed,
                   validation_loss=val_loss, validation_accuracy=val_acc, test_loss=test_loss,
                   test_accuracy=accuracy_score(true, pred), precision_macro=precision,
                   recall_macro=recall, f1_macro=f1, confusion_matrix=confusion_matrix(true, pred).tolist(),
                   parameters=sum(p.numel() for p in model.parameters()))
    save_json(path / 'metrics.json', metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'stage_5_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'result/stage_5_result/comparison')
    parser.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    parser.add_argument('--protocols', nargs='+', choices=['course', 'paper'], default=['course', 'paper'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(10)))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--hidden', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(hidden=args.hidden, dropout=.5, learning_rate=.01, l2=.0005,
                  max_epochs=200, patience=10, checkpoint_selection='minimum validation cross-entropy',
                  early_stopping='10 consecutive epochs without a new minimum',
                  device=args.device)
    plan = dict(config=config, protocols=args.protocols, split_seeds=args.seeds,
                datasets=args.datasets, paper_reference=dict(citeseer=.679, cora=.801, pubmed=.789))
    save_json(args.output / 'experiment_plan.json', plan)
    all_results = []
    for name in args.datasets:
        print('Loading', name, flush=True)
        data = Dataset_Loader(args.data, name).load()
        save_json(args.output / f'{name}_statistics.json', data['statistics'])
        for protocol in args.protocols:
            for seed in args.seeds:
                split = Dataset_Loader.split(data['labels'].numpy(), name, protocol, seed)
                cfg = dict(config, dataset=name, protocol=protocol, split_seed=seed, initialization_seed=1000 + seed)
                path = args.output / name / protocol / f'seed_{seed:02d}'
                result = train_run(data, split, cfg, path, args.device)
                all_results.append(result)
                print(f'{name} {protocol} seed{seed}: val={result["validation_accuracy"]:.2%}, '
                      f'test={result["test_accuracy"]:.2%}, epochs={result["epochs_completed"]}, '
                      f'{result["training_seconds"]:.1f}s', flush=True)
    save_json(args.output / 'all_results.json', all_results)
    summary = []
    for name in args.datasets:
        for protocol in args.protocols:
            rows = [r for r in all_results if r['config']['dataset'] == name and r['config']['protocol'] == protocol]
            values = np.array([r['test_accuracy'] for r in rows])
            row = dict(dataset=name, protocol=protocol, runs=len(rows), accuracy_mean=float(values.mean()),
                       accuracy_sd=float(values.std(ddof=1)) if len(rows) > 1 else None,
                       accuracy_sem=float(values.std(ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else None)
            for key in ['precision_macro', 'recall_macro', 'f1_macro']:
                row[key] = float(np.mean([r[key] for r in rows]))
            summary.append(row)
    save_json(args.output / 'summary.json', summary)
    with (args.output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    hashes = {str(p.relative_to(args.data)): hashlib.sha256(p.read_bytes()).hexdigest()
              for name in args.datasets for p in (args.data / name / 'node', args.data / name / 'link')}
    save_json(args.output / 'data_sha256.json', hashes)
    print('COMPLETE', args.output, flush=True)


if __name__ == '__main__':
    main()
