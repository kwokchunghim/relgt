import json

import h5py
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from relbench.base import Table, TaskType

from utils import RelGTTokens, _reset_sampling_globals, local_nodes_hetero


def make_temporal_graph(with_edges: bool = True) -> HeteroData:
    data = HeteroData()
    data["driver"].num_nodes = 1
    data["event"].num_nodes = 2
    data["event"].time = torch.tensor([10, 20], dtype=torch.long)
    if with_edges:
        edge_index = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    data["driver", "has", "event"].edge_index = edge_index
    data["event", "rev_has", "driver"].edge_index = edge_index.flip(0)
    return data


def sample_same_driver_at_two_times(data: HeteroData):
    _reset_sampling_globals()
    return local_nodes_hetero(
        data=data,
        K=3,
        table_input_nodes=("driver", torch.tensor([0, 0])),
        table_input_time=torch.tensor([15, 25]),
        num_workers=0,
        seed=7,
    )


def test_samples_are_row_specific_and_exclude_future_nodes():
    samples = sample_same_driver_at_two_times(make_temporal_graph())

    assert len(samples) == 2
    early_tokens, _ = samples[0]
    late_tokens, _ = samples[1]
    assert all(not (node_type == "event" and node_idx == 1) for node_type, node_idx, *_ in early_tokens)
    assert any(node_type == "event" and node_idx == 1 for node_type, node_idx, *_ in late_tokens)
    assert all(relative_days >= 0 for _, _, _, relative_days, _ in early_tokens)
    assert all(relative_days >= 0 for _, _, _, relative_days, _ in late_tokens)


def test_fallback_excludes_future_temporal_nodes():
    samples = sample_same_driver_at_two_times(make_temporal_graph(with_edges=False))
    early_tokens, _ = samples[0]

    assert all(not (node_type == "event" and node_idx == 1) for node_type, node_idx, *_ in early_tokens)
    assert all(relative_days >= 0 for _, _, _, relative_days, _ in early_tokens)


def test_sampling_is_deterministic_for_a_fixed_seed():
    data = make_temporal_graph()
    first = sample_same_driver_at_two_times(data)
    second = sample_same_driver_at_two_times(data)

    for (first_tokens, first_edges), (second_tokens, second_edges) in zip(first, second):
        assert first_tokens == second_tokens
        np.testing.assert_array_equal(first_edges, second_edges)


class FakeTask:
    entity_col = "driver_id"
    entity_table = "driver"
    time_col = "timestamp"
    target_col = "target"
    task_type = TaskType.BINARY_CLASSIFICATION

    def __init__(self):
        self.table = Table(
            df=pd.DataFrame(
                {
                    "driver_id": [0, 0],
                    "timestamp": pd.to_datetime([15, 25], unit="s"),
                    "target": [0, 1],
                }
            ),
            fkey_col_to_pkey_table={"driver_id": "driver"},
            pkey_col=None,
            time_col="timestamp",
        )

    def get_table(self, split):
        assert split == "train"
        return self.table


def test_precompute_preserves_row_alignment_and_validates_metadata(tmp_path):
    _reset_sampling_globals()
    tokens = RelGTTokens(
        data=make_temporal_graph(),
        task=FakeTask(),
        K=3,
        split="train",
        num_workers=0,
        precomputed_dir=str(tmp_path),
        seed=11,
        row_indices=[0, 1],
    )

    assert tokens._cache_is_valid()
    with h5py.File(tokens.precomputed_path, "r") as cache:
        metadata = json.loads(cache.attrs["metadata"])
        assert metadata == tokens.cache_metadata
        types = cache["types"][:]
        indices = cache["indices"][:]
        early_pairs = set(zip(types[0].tolist(), indices[0].tolist()))
        late_pairs = set(zip(types[1].tolist(), indices[1].tolist()))
        event_type = tokens.node_type_to_index["event"]
        assert (event_type, 1) not in early_pairs
        assert (event_type, 1) in late_pairs

    subset = RelGTTokens(
        data=make_temporal_graph(),
        task=FakeTask(),
        K=3,
        split="train",
        num_workers=0,
        precomputed_dir=str(tmp_path),
        seed=11,
        row_indices=[1],
    )
    assert subset.precomputed_path != tokens.precomputed_path
    assert subset.task_row_indices.tolist() == [1]
