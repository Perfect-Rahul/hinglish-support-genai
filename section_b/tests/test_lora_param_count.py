"""Cross-check answers.md Q1: build the Q1 architecture on the meta device (no
weights, no download), wrap it with the same LoRA config as train_lora.py and
count trainable parameters. Qwen3-1.7B has exactly this shape."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def test_lora_trainable_params_match_hand_calculation():
    from transformers import AutoModelForCausalLM, Qwen3Config
    from peft import LoraConfig, get_peft_model

    cfg = Qwen3Config(hidden_size=2048, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                      head_dim=128, intermediate_size=6144, vocab_size=1024, attention_bias=False)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    lora = LoraConfig(r=16, lora_alpha=32, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    per_layer = 16 * ((2048 + 2048) + (2048 + 1024) * 2 + (2048 + 2048) + (2048 + 6144) * 3)
    assert per_layer == 622_592
    assert trainable == 28 * per_layer == 17_432_576
