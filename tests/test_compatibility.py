"""Offline compatibility checks against the unmodified model's numerics."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

import the_annotated_transformer as model_code
from transformer_data import Multi30k, Vocabulary, build_vocab_from_iterator


class ModelCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.reference = np.load(
            Path(__file__).parent / "fixtures" / "legacy_model.npz"
        )

    @classmethod
    def tearDownClass(cls):
        cls.reference.close()

    def setUp(self):
        self.model = model_code.make_model(
            11, 11, N=1, d_model=8, d_ff=16, h=2, dropout=0
        )
        self.model.load_state_dict(
            {
                name: torch.from_numpy(self.reference["initial:" + name])
                for name in self.model.state_dict()
            }
        )
        self.batch = model_code.Batch(
            torch.from_numpy(self.reference["src"]),
            torch.from_numpy(self.reference["tgt"]),
        )
        self.loss_compute = model_code.SimpleLossCompute(
            self.model.generator, model_code.LabelSmoothing(11, 2, 0.1)
        )

    def assert_reference(self, value, key):
        self.assertTrue(torch.isfinite(value).all(), key)
        torch.testing.assert_close(
            value.detach().cpu(),
            torch.from_numpy(self.reference[key]),
            rtol=1e-5,
            atol=1e-6,
            msg=lambda message: f"{key}: {message}",
        )

    def test_full_model_outputs_loss_and_every_parameter_gradient(self):
        self.model.eval()
        batch = self.batch
        out = self.model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        self.assertEqual(out.shape, (2, 4, 8))
        self.assert_reference(out, "output")
        log_probs = self.model.generator(out)
        self.assertEqual(log_probs.shape, (2, 4, 11))
        self.assert_reference(log_probs, "log_probs")
        torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones(2, 4))
        loss, node = self.loss_compute(out, batch.tgt_y, batch.ntokens)
        self.assert_reference(loss, "loss")
        node.backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assert_reference(param.grad, "grad:" + name)

    def test_original_training_and_accumulation_are_preserved(self):
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9
        )
        scheduler = LambdaLR(
            optimizer, lambda step: model_code.rate(step, 8, 1, 4)
        )
        torch.manual_seed(123)
        with redirect_stdout(io.StringIO()):
            loss, state = model_code.run_epoch(
                [self.batch] * 4,
                self.model,
                self.loss_compute,
                optimizer,
                scheduler,
                accum_iter=2,
                train_state=model_code.TrainState(),
            )
        self.assert_reference(loss, "epoch_loss")
        np.testing.assert_array_equal(
            [
                state.step,
                state.accum_step,
                state.samples,
                int(state.tokens),
                scheduler.last_epoch,
            ],
            self.reference["train_state"],
        )
        for name, param in self.model.named_parameters():
            self.assert_reference(param, "trained:" + name)
            self.assert_reference(param.grad, "residual_grad:" + name)

    def test_masks_and_padding_edge_cases(self):
        mask = model_code.subsequent_mask(4)
        self.assertEqual(mask.dtype, torch.bool)
        torch.testing.assert_close(
            mask[0], torch.ones(4, 4, dtype=torch.bool).tril()
        )
        self.assertEqual(self.batch.src_mask.shape, (2, 1, 5))
        self.assertEqual(self.batch.tgt_mask.shape, (2, 4, 4))
        self.assertEqual(self.batch.ntokens.item(), 5)
        for targets in ([4], [2], [4, 2], [2, 2]):
            logits = torch.randn(len(targets), 11, requires_grad=True)
            criterion = model_code.LabelSmoothing(11, 2, 0.1)
            loss = criterion(logits.log_softmax(-1), torch.tensor(targets))
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            for i, target in enumerate(targets):
                if target == 2:
                    self.assertEqual(criterion.true_dist[i].sum().item(), 0)
                    self.assertEqual(logits.grad[i].abs().sum().item(), 0)

    def test_state_dict_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(self.model.state_dict(), path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            for key, value in state.items():
                torch.testing.assert_close(value, self.model.state_dict()[key])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_shapes_values_and_gradients(self):
        self.model.eval().cuda()
        batch = model_code.Batch(
            torch.from_numpy(self.reference["src"]).cuda(),
            torch.from_numpy(self.reference["tgt"]).cuda(),
        )
        self.loss_compute.criterion.cuda()
        out = self.model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        self.assert_reference(out, "output")
        loss, node = self.loss_compute(out, batch.tgt_y, batch.ntokens)
        self.assert_reference(loss, "loss")
        node.backward()
        for name, param in self.model.named_parameters():
            self.assert_reference(param.grad, "grad:" + name)


class DataCompatibilityTests(unittest.TestCase):
    def test_build_vocabulary_and_dataloaders_keep_original_data_flow(self):
        import spacy

        splits = (
            [("eins eins", "one one"), ("zwei", "two")],
            [("zwei", "two")],
            [("test", "test")],
        )
        de, en = spacy.blank("de"), spacy.blank("en")
        with patch.object(model_code, "Multi30k", return_value=splits):
            with redirect_stdout(io.StringIO()):
                src, tgt = model_code.build_vocabulary(de, en)
            self.assertEqual(src.get_itos()[4:], ["eins", "zwei"])
            self.assertEqual(tgt.get_itos()[4:], ["one", "two"])
            self.assertEqual(src["test"], 3)
            train, valid = model_code.create_dataloaders(
                "cpu",
                src,
                tgt,
                de,
                en,
                batch_size=2,
                max_padding=5,
                is_distributed=False,
            )
            self.assertEqual(len(train.dataset), 2)
            self.assertEqual(len(valid.dataset), 1)
            source, target = next(iter(train))
            self.assertEqual(source.shape, (2, 5))
            self.assertEqual(
                sorted(source.tolist()),
                sorted([[0, 4, 4, 1, 2], [0, 5, 1, 2, 2]]),
            )
            torch.testing.assert_close(source, target)

    def test_vocabulary_order_specials_frequency_and_unknown(self):
        vocab = build_vocab_from_iterator(
            [["z", "a", "z", "<s>"], ["b", "a", "b", "once"]],
            min_freq=2,
            specials=["<s>", "</s>", "<blank>", "<unk>"],
        )
        self.assertEqual(
            vocab.get_itos(),
            ["<s>", "</s>", "<blank>", "<unk>", "a", "b", "z"],
        )
        with self.assertRaises(RuntimeError):
            vocab["missing"]
        vocab.set_default_index(vocab["<unk>"])
        self.assertEqual(vocab(["a", "missing", "<blank>"]), [4, 3, 2])
        restored = Vocabulary.from_state_dict(vocab.state_dict())
        self.assertEqual(restored.get_stoi(), vocab.get_stoi())
        self.assertEqual(restored["missing"], 3)

    def test_vocab_cache_uses_weights_only_compatible_containers(self):
        vocab = build_vocab_from_iterator(
            [["x", "x"]], specials=["<s>", "</s>", "<blank>", "<unk>"]
        )
        vocab.set_default_index(3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.pt"
            with patch.object(model_code, "exists", return_value=False):
                with patch.object(
                    model_code, "build_vocabulary", return_value=(vocab, vocab)
                ):
                    with patch.object(model_code.torch, "save") as save:
                        with redirect_stdout(io.StringIO()):
                            model_code.load_vocab(None, None)
                        states = save.call_args.args[0]
            torch.save(states, path)
            real_load = torch.load
            with patch.object(model_code, "exists", return_value=True):
                with patch.object(
                    model_code.torch,
                    "load",
                    side_effect=lambda *a, **kw: real_load(path, **kw),
                ):
                    with redirect_stdout(io.StringIO()):
                        src, tgt = model_code.load_vocab(None, None)
            self.assertEqual(src.get_itos(), vocab.get_itos())
            self.assertEqual(tgt["missing"], 3)

    def test_local_multi30k_order_reverse_language_and_collation(self):
        with tempfile.TemporaryDirectory() as directory:
            for prefix in ("train", "val", "test_2016_flickr"):
                Path(directory, prefix + ".de").write_text(
                    "  eins zwei\n\ndrei\n", encoding="utf-8"
                )
                Path(directory, prefix + ".en").write_text(
                    "  one two\n\nthree\n", encoding="utf-8"
                )
            with patch("transformer_data.urlopen") as download:
                train, valid, test = Multi30k(root=directory)
                self.assertEqual(train, valid)
                self.assertEqual(train, test)
                self.assertEqual(train[0], ("  eins zwei", "  one two"))
                self.assertEqual(train[1], ("", ""))
                reverse = Multi30k(directory, "test", ("en", "de"))
                self.assertEqual(reverse[0], tuple(reversed(train[0])))
                download.assert_not_called()
            vocab = build_vocab_from_iterator(
                [["eins", "zwei", "one", "two", "drei", "three"]],
                specials=["<s>", "</s>", "<blank>", "<unk>"],
            )
            src, tgt = model_code.collate_batch(
                train, str.split, str.split, vocab, vocab, "cpu", max_padding=5
            )
            self.assertEqual(src.shape, (3, 5))
            self.assertEqual(tgt.dtype, torch.int64)
            self.assertEqual(
                src[0].tolist(), [0, vocab["eins"], vocab["zwei"], 1, 2]
            )
            self.assertEqual(tgt[1].tolist(), [0, 1, 2, 2, 2])
            short, _ = model_code.collate_batch(
                train[:1],
                str.split,
                str.split,
                vocab,
                vocab,
                "cpu",
                max_padding=3,
            )
            self.assertEqual(
                short[0].tolist(), [0, vocab["eins"], vocab["zwei"]]
            )

    def test_multi30k_download_and_cache(self):
        import gzip

        with tempfile.TemporaryDirectory() as directory:

            def response(url, **kwargs):
                text = (
                    "eins\nzwei\n" if url.endswith(".de.gz") else "one\ntwo\n"
                )
                return io.BytesIO(gzip.compress(text.encode()))

            with patch(
                "transformer_data.urlopen", side_effect=response
            ) as download:
                data = Multi30k(directory, "train")
                self.assertEqual(data, [("eins", "one"), ("zwei", "two")])
                self.assertEqual(Multi30k(directory, "train"), data)
                self.assertEqual(download.call_count, 2)

    def test_charts_accept_current_pandas_and_altair(self):
        for name in (
            "example_mask",
            "example_positional",
            "example_learning_schedule",
            "example_label_smoothing",
            "penalization_visualization",
        ):
            with self.subTest(chart=name):
                chart = getattr(model_code, name)()
                self.assertIn("$schema", chart.to_dict())

    def test_notebook_code_matches_script(self):
        import jupytext

        root = Path(__file__).resolve().parents[1]
        script = jupytext.read(root / "the_annotated_transformer.py")
        notebook = json.loads(
            (root / "AnnotatedTransformer.ipynb").read_text(encoding="utf-8")
        )
        script_code = [
            c.source.strip() for c in script.cells if c.cell_type == "code"
        ]
        notebook_code = [
            "".join(c["source"]).strip()
            for c in notebook["cells"]
            if c["cell_type"] == "code"
        ]
        self.assertEqual(script_code, notebook_code)


if __name__ == "__main__":
    unittest.main()
