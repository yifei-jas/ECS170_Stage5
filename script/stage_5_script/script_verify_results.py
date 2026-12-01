"""Reload saved GCN weights and reproduce every recorded test prediction."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT / 'stage_5_data')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = json.loads((args.run_dir / 'all_results.json').read_text())
    packed_path = args.run_dir / 'records.json'
    packed = json.loads(packed_path.read_text()) if packed_path.exists() else None
    graphs, count = {}, 0
    for result in results:
        cfg = result['config']
        name, protocol, seed = cfg['dataset'], cfg['protocol'], cfg['split_seed']
        key = f'{name}/{protocol}/seed_{seed:02d}'
        path = args.run_dir / key
        if name not in graphs:
            data = Dataset_Loader(args.data, name).load()
            data['features'] = data['features'].to(device)
            data['adjacency'] = data['adjacency'].to(device)
            graphs[name] = data
        data = graphs[name]
        split = Dataset_Loader.split(data['labels'].numpy(), name, protocol, seed)
        if packed is None:
            with np.load(path / 'split_indices.npz') as saved:
                for k, v in split.items():
                    np.testing.assert_array_equal(v, saved[k])
            predictions = np.loadtxt(path / 'test_predictions.csv', delimiter=',', skiprows=1, dtype=int)
        else:
            for k, v in split.items():
                np.testing.assert_array_equal(v, packed[key]['split_indices'][k])
            predictions = np.asarray(packed[key]['test_predictions'], dtype=int)
        checkpoint = torch.load(path / 'model.pt', map_location=device, weights_only=True)
        model = Method_GCN(data['features'].shape[1], len(data['classes']), cfg['hidden'], cfg['dropout']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        with torch.no_grad():
            pred = model(data['features'], data['adjacency'])[split['test']].argmax(1).cpu().numpy()
        true = data['labels'][split['test']].numpy()
        np.testing.assert_array_equal(predictions, np.column_stack((split['test'], true, pred)))
        np.testing.assert_allclose(accuracy_score(true, pred), result['test_accuracy'], rtol=0, atol=1e-12)
        count += len(pred)
    print(f'VERIFIED {len(results)} checkpoints and {count} individual test predictions', flush=True)


if __name__ == '__main__':
    main()
