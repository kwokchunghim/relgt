import torch

from local_module import LocalModule


def test_readout_keeps_batch_dimension_for_batch_size_one():
    model = LocalModule(
        seq_len=4,
        input_dim=8,
        n_layers=1,
        num_heads=2,
        hidden_dim=8,
        dropout_rate=0.0,
    )
    model.eval()

    output = model(torch.randn(1, 4, 8))

    assert output.shape == (1, 8)
