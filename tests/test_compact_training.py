"""Optional local tiny-model checks; no Hub requests."""
from pathlib import Path
import sys
import unittest

from toolshift.training import set_softmax_loss_gradient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_compact import loss, packed, shuffled_indices


class ScheduleTests(unittest.TestCase):
    def test_shuffled_epoch_stream(self):
        order = shuffled_indices(10, 27, 17)
        self.assertEqual(order, shuffled_indices(10, 27, 17))
        self.assertNotEqual(order, shuffled_indices(10, 27, 29))
        self.assertEqual(len(order), 27)
        self.assertEqual(sorted(order[10:20]), list(range(10)))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import transformers
            import peft
        except ImportError as exc:
            raise unittest.SkipTest("Optional HF model dependencies are not installed") from exc

    def test_masked_set_loss_is_correct_and_excludes_illegal_slots(self):
        import torch
        logits = torch.tensor([[0.2, 900., -0.5, 1.3]], dtype=torch.float64, requires_grad=True)
        available = torch.tensor([[True, False, True, True]])
        acceptable = torch.tensor([[True, False, False, True]])
        objective = loss(logits, available, acceptable)
        objective.backward()
        expected, gradient = set_softmax_loss_gradient([.2, -.5, 1.3], [0, 2])
        self.assertAlmostEqual(objective.item(), expected, places=10)
        self.assertEqual(logits.grad[0, 1].item(), 0.0)
        for result, target in zip(logits.grad[0, [0, 2, 3]].tolist(), gradient):
            self.assertAlmostEqual(result, target, places=10)

    def test_padded_batch_matches_unpadded_single_forward_and_updates_lora(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        class Tokenizer:
            pad_token_id = 0

            def encode(self, text, **kwargs):
                return [ord(c) - 64 for c in text]

        torch.manual_seed(42)
        base = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, pad_token_id=0))
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2,
                                                target_modules=["q_proj", "v_proj"]))
        batch = [("HELLO", "ABF", "A"), ("HI", "FGIK", "GI")]
        ids, mask, menu, good = packed(batch, Tokenizer())
        outputs = model(input_ids=ids, attention_mask=mask,
                        position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=False,
                        logits_to_keep=1).logits[:, -1, 1:15]
        single = model(input_ids=ids[1:, -2:], use_cache=False,
                       logits_to_keep=1).logits[0, -1, 1:15]
        torch.testing.assert_close(outputs[1], single, rtol=1e-5, atol=1e-5)
        objective = loss(outputs, menu, good)
        objective.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                            for p in model.parameters() if p.requires_grad))
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        with self.assertRaises(ValueError):
            packed([("HI", "AB", "F")], Tokenizer())


if __name__ == "__main__":
    unittest.main()
