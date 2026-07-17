import sys
from unittest.mock import patch, MagicMock
import numpy as np
import pytest
import torch
import halludet.cli as cli

@patch("halludet.cli.ProbExtractor")
@patch("halludet.cli.load_ragtruth_hf")
@patch("halludet.cli.load_halueval_hf")
def test_main_runs_on_mocked_data(mock_hu, mock_rt, mock_extractor):
    mock_rt.return_value = [
        {
            "passage": "A passage.",
            "question": "A question?",
            "response": "A response.",
            "labels": [{"start": 2, "end": 6, "type": "contradictory"}],
            "generator": "model_a"
        },
        {
            "passage": "Another passage.",
            "question": "Another question?",
            "response": "Another response.",
            "labels": [],
            "generator": "model_b"
        }
    ]

    mock_hu.return_value = [
        {
            "passage": "Knowledge.",
            "question": "Question?",
            "response": "Answer.",
            "labels": [],
            "generator": "halueval_correct"
        }
    ]

    extractor_instance = MagicMock()
    mock_extractor.return_value = extractor_instance

    tokenizer_mock = MagicMock()
    tokenizer_mock.return_value = {"offset_mapping": [(0, 1), (2, 5), (6, 10)]}
    tokenizer_mock.eos_token = "<eos>"
    tokenizer_mock.vocab_size = 1000
    tokenizer_mock.eos_token_id = 50256
    tokenizer_mock.decode.side_effect = lambda ids, **kwargs: "some response" if isinstance(ids, list) else "token"
    extractor_instance.tokenizer = tokenizer_mock

    model_mock = MagicMock()
    model_mock.generate.return_value = MagicMock()
    extractor_instance.model = model_mock

    P_ctx = torch.full((3, 1000), 1.0 / 1000)
    P_no_ctx = torch.full((3, 1000), 1.0 / 1000)
    extractor_instance.get_distributions.return_value = (P_ctx, P_no_ctx)
    extractor_instance._token_emb_norm = np.random.randn(1000, 10)
    extractor_instance._token_emb_norm_gpu = torch.randn(1000, 10)

    with patch("os.path.exists", return_value=False), \
         patch("numpy.savez"), \
         patch("halludet.reporting.save_plot"), \
         patch("halludet.cli.save_json") as mock_save_json:
        
        with patch("sys.argv", ["halludet", "--subset", "2", "--no-selfcheck"]):
            cli.main()

        mock_rt.assert_called()
        mock_hu.assert_called()
        mock_save_json.assert_called()
