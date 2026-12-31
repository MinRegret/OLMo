"""Tests for STU (Spectral Transform Unit) integration."""

import pytest
import torch

from olmo.config import ModelConfig
from olmo.model import OLMo
from olmo.stu import get_hankel, get_spectral_filters, nearest_power_of_two


class TestSTUUtils:
    """Test STU utility functions."""

    def test_nearest_power_of_two_round_up(self):
        assert nearest_power_of_two(1, round_up=True) == 1
        assert nearest_power_of_two(2, round_up=True) == 2
        assert nearest_power_of_two(3, round_up=True) == 4
        assert nearest_power_of_two(7, round_up=True) == 8
        assert nearest_power_of_two(1024, round_up=True) == 1024

    def test_nearest_power_of_two_round_down(self):
        assert nearest_power_of_two(1, round_up=False) == 1
        assert nearest_power_of_two(2, round_up=False) == 2
        assert nearest_power_of_two(3, round_up=False) == 2
        assert nearest_power_of_two(7, round_up=False) == 4
        assert nearest_power_of_two(1024, round_up=False) == 1024

    def test_get_hankel_shape(self):
        seq_len = 128
        hankel = get_hankel(seq_len, use_hankel_L=False)
        assert hankel.shape == (seq_len, seq_len)

    def test_get_hankel_L_shape(self):
        seq_len = 128
        hankel_L = get_hankel(seq_len, use_hankel_L=True)
        assert hankel_L.shape == (seq_len, seq_len)

    def test_get_spectral_filters_shape(self):
        seq_len = 128
        num_eigh = 24
        phi = get_spectral_filters(seq_len, num_eigh, use_hankel_L=False)
        assert phi.shape == (seq_len, num_eigh)

    def test_get_spectral_filters_dtype(self):
        seq_len = 128
        num_eigh = 24
        phi = get_spectral_filters(seq_len, num_eigh, dtype=torch.float32)
        assert phi.dtype == torch.float32


class TestSTUModel:
    """Test STU model integration."""

    @pytest.fixture
    def base_config(self):
        """Create a minimal config for testing."""
        return ModelConfig(
            d_model=256,
            n_heads=4,
            n_layers=4,
            max_sequence_length=512,
            vocab_size=1000,
            embedding_size=1024,
            init_device="cpu",
            include_bias=False,
        )

    @pytest.mark.parametrize("schedule", ["all", "alternating"])
    def test_generation_matches_full_prefix(self, base_config, schedule):
        torch.manual_seed(7)
        base_config.stu_layer_schedule = schedule
        base_config.stu_num_eigh = 4
        base_config.eos_token_id = 999
        model = OLMo(base_config, init_params=True).eval()
        prompt = torch.tensor([[1, 2, 3]])
        prefix = prompt
        with torch.no_grad():
            for _ in range(3):
                token = model(prefix).logits[:, -1].argmax(-1, keepdim=True)
                prefix = torch.cat((prefix, token), dim=1)
            result = model.generate(prompt, max_steps=3, beam_size=1)
        torch.testing.assert_close(result.token_ids[:, 0], prefix[:, 3:])

    @pytest.mark.parametrize("autocast", [False, True])
    def test_stu_filter_gradient(self, base_config, autocast):
        torch.manual_seed(7)
        base_config.stu_layer_schedule = "all"
        base_config.stu_num_eigh = 4
        model = OLMo(base_config, init_params=True).eval()
        stu = model.transformer.blocks[0].stu
        assert stu.phi.dtype == torch.bfloat16
        assert stu.M_filters.dtype == torch.float32

        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            logits = model(torch.tensor([[1, 2, 3]])).logits
            loss = logits.float().square().mean()
        loss.backward()
        grad = stu.M_filters.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0

    @torch.no_grad()
    def test_stu_beam_scores_match_full_sequence(self, base_config):
        torch.manual_seed(7)
        base_config.stu_layer_schedule = "attention_last"
        base_config.stu_num_eigh = 4
        base_config.eos_token_id = 999
        model = OLMo(base_config, init_params=True).eval()
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = model.generate(
            prompt, attention_mask=torch.ones_like(prompt), min_steps=3, max_steps=3, beam_size=2
        )

        # Score each beam independently, including its full convolution history.
        for tokens, score in zip(result.token_ids.unbind(1), result.scores.unbind(1)):
            prefix = torch.cat((prompt, tokens[:, :-1]), dim=1)
            logits = model(prefix).logits[:, prompt.size(1) - 1 :]
            log_probs = logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1))
            torch.testing.assert_close(score, log_probs.squeeze(-1).sum(-1))

    @pytest.mark.parametrize("schedule", [None, "all", "alternating"])
    @torch.no_grad()
    def test_hf_generation_matches_full_prefix(self, base_config, schedule):
        from hf_olmo import OLMoConfig, OLMoForCausalLM

        torch.manual_seed(7)
        base_config.stu_layer_schedule = schedule
        base_config.stu_num_eigh = 4
        base_config.block_group_size = 2
        base_config.eos_token_id = 999
        base_config.pad_token_id = 998
        model = OLMo(base_config, init_params=True).eval()
        wrapped = OLMoForCausalLM(OLMoConfig(**base_config.asdict()), model=model).eval()
        prompt = torch.tensor([[1, 2, 3]])
        prefix = prompt
        cached = model(prompt, use_cache=True)
        assert (cached.attn_key_values is None) == (schedule is not None)
        if schedule is not None:
            with pytest.raises(ValueError, match="full prefix"):
                model(prompt, past_key_values=[None] * base_config.n_layers)
        result = wrapped.generate(
            prompt, use_cache=True, do_sample=False, max_new_tokens=3,
            return_dict_in_generate=True, output_scores=True,
        )
        assert len(result.scores) == 3
        for scores in result.scores:
            expected = model(prefix).logits[:, -1]
            torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)
            prefix = torch.cat((prefix, expected.argmax(-1, keepdim=True)), dim=1)
        torch.testing.assert_close(result.sequences, prefix)

    def test_model_without_stu(self, base_config):
        """Test that model works without STU layers."""
        model = OLMo(base_config, init_params=True)
        assert model is not None
        
        # Test forward pass
        batch_size = 2
        seq_len = 64
        input_ids = torch.randint(0, base_config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids)
        assert output.logits.shape == (batch_size, seq_len, base_config.embedding_size)

    def test_model_with_all_stu(self, base_config):
        """Test model with all STU layers."""
        base_config.stu_layer_schedule = "all"
        base_config.stu_num_eigh = 16  # Smaller for faster tests
        
        model = OLMo(base_config, init_params=True)
        assert model is not None
        
        # Verify STU blocks were created
        from olmo.stu import OLMoSTUBlock
        if base_config.block_group_size == 1:
            for block in model.transformer.blocks:
                assert isinstance(block, OLMoSTUBlock), f"Expected OLMoSTUBlock, got {type(block)}"
        
        # Test forward pass
        batch_size = 2
        seq_len = 64
        input_ids = torch.randint(0, base_config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids)
        assert output.logits.shape == (batch_size, seq_len, base_config.embedding_size)

    def test_model_with_alternating_stu(self, base_config):
        """Test model with alternating STU and attention layers."""
        base_config.stu_layer_schedule = "alternating"
        base_config.stu_num_eigh = 16
        
        model = OLMo(base_config, init_params=True)
        assert model is not None
        
        # Verify alternating pattern
        from olmo.model import OLMoSequentialBlock
        from olmo.stu import OLMoSTUBlock
        
        if base_config.block_group_size == 1:
            for i, block in enumerate(model.transformer.blocks):
                if i % 2 == 0:
                    assert isinstance(block, OLMoSTUBlock), f"Layer {i} should be STU"
                else:
                    assert isinstance(block, OLMoSequentialBlock), f"Layer {i} should be attention"
        
        # Test forward pass
        batch_size = 2
        seq_len = 64
        input_ids = torch.randint(0, base_config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids)
        assert output.logits.shape == (batch_size, seq_len, base_config.embedding_size)

    def test_model_with_attention_last(self, base_config):
        """Test model with STU everywhere except the last layer."""
        base_config.stu_layer_schedule = "attention_last"
        base_config.stu_num_eigh = 16
        
        model = OLMo(base_config, init_params=True)
        assert model is not None
        
        # Verify pattern: STU for all but last
        from olmo.model import OLMoSequentialBlock
        from olmo.stu import OLMoSTUBlock
        
        if base_config.block_group_size == 1:
            for i, block in enumerate(model.transformer.blocks):
                if i < base_config.n_layers - 1:
                    assert isinstance(block, OLMoSTUBlock), f"Layer {i} should be STU"
                else:
                    assert isinstance(block, OLMoSequentialBlock), f"Layer {i} should be attention"
        
        # Test forward pass
        batch_size = 2
        seq_len = 64
        input_ids = torch.randint(0, base_config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids)
        assert output.logits.shape == (batch_size, seq_len, base_config.embedding_size)

    def test_stu_config_parameters(self, base_config):
        """Test that STU config parameters are properly used."""
        base_config.stu_layer_schedule = "all"
        base_config.stu_num_eigh = 32
        base_config.stu_use_hankel_L = True
        base_config.stu_use_approx = False
        
        model = OLMo(base_config, init_params=True)
        
        # Check that the first STU block has the right config
        from olmo.stu import OLMoSTUBlock
        if base_config.block_group_size == 1:
            first_block = model.transformer.blocks[0]
            if isinstance(first_block, OLMoSTUBlock):
                assert first_block.stu.K == 32
                assert first_block.stu.use_hankel_L is True
                assert first_block.stu.use_approx is False

    def test_invalid_stu_schedule(self, base_config):
        """Test that invalid STU schedules raise errors."""
        base_config.stu_layer_schedule = "invalid_schedule"
        
        with pytest.raises(Exception):  # Should raise OLMoConfigurationError
            model = OLMo(base_config, init_params=True)
            # Try to call the method that would fail
            _ = model._should_use_stu_layer(0)

