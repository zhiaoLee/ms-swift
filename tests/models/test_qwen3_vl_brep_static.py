"""Static + light unit tests for the Qwen3-VL B-Rep integration.

These tests intentionally avoid importing ``dgl`` or instantiating Qwen3-VL: they
parse the changed files, assert the framework wiring strings are present, and exercise
the dgl-free bridge modules (resampler / projector) with mock tensors. End-to-end
training / generation and the UV-Net forward (which needs ``dgl``) are out of scope and
documented as to-verify in docs/brep_integration_implementation.md.
"""
import ast
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_brep_encoder():
    # Load swift/model/models/brep_encoder.py standalone (no dgl / no swift import).
    path = ROOT / 'swift/model/models/brep_encoder.py'
    spec = importlib.util.spec_from_file_location('brep_encoder_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_brep_changed_python_files_parse():
    paths = [
        'swift/model/models/brep_encoder.py',
        'swift/model/models/uvnet/__init__.py',
        'swift/model/models/uvnet/encoders.py',
        'swift/model/models/uvnet/models.py',
        'swift/model/models/qwen.py',
        'swift/template/templates/qwen.py',
        'swift/template/template_inputs.py',
        'swift/infer_engine/protocol.py',
    ]
    for relative_path in paths:
        ast.parse((ROOT / relative_path).read_text(encoding='utf-8'), filename=relative_path)


def test_brep_contract_is_wired_through_framework_layers():
    template_inputs = (ROOT / 'swift/template/template_inputs.py').read_text(encoding='utf-8')
    preprocessor = (ROOT / 'swift/dataset/preprocessor/core.py').read_text(encoding='utf-8')
    base = (ROOT / 'swift/template/base.py').read_text(encoding='utf-8')
    template = (ROOT / 'swift/template/templates/qwen.py').read_text(encoding='utf-8')
    model = (ROOT / 'swift/model/models/qwen.py').read_text(encoding='utf-8')
    assert 'breps: List[str]' in template_inputs
    assert "'breps'" in preprocessor
    assert '<brep>' in base
    assert 'class Qwen3VLBrepTemplate' in template
    assert 'class Qwen3VLBrepLoader' in model
    assert 'brep_token_count' in model
    assert 'MLLMModelType.qwen3_vl_brep' in model


def test_vendored_uvnet_is_self_contained():
    # The vendored backbone must not import the upstream UV-Net repo.
    models_src = (ROOT / 'swift/model/models/uvnet/models.py').read_text(encoding='utf-8')
    assert 'from .encoders import' in models_src
    assert 'import uvnet' not in models_src  # no dependency on an external `uvnet` package


def test_training_examples_use_correct_tuners():
    directory = ROOT / 'examples/train/multimodal/brep'
    stage2 = (directory / 'stage2_projector_align.sh').read_text(encoding='utf-8')
    stage3 = (directory / 'stage3_instruction_lora.sh').read_text(encoding='utf-8')
    assert '--tuner_type full' in stage2
    assert '--freeze_llm true' in stage2
    assert '--tuner_type lora' in stage3
    assert '--modules_to_save brep_resampler brep_projector' in stage3
    assert 'language_model' in stage3


def test_brep_config_vendored_defaults():
    m = _load_brep_encoder()
    cfg = m.BrepEncoderConfig()
    assert cfg.encoder_class == 'swift.model.models.uvnet:UVNetBrepBackbone'
    assert cfg.encoder_output_dim == 192          # node_emb(64) + graph_emb(128)
    assert cfg.num_tokens == 64
    assert cfg.checkpoint_state_dict_key == 'state_dict'
    assert cfg.checkpoint_strip_prefix == 'model.'
    # from_env with no BREP_* env vars must fall back to the vendored defaults.
    assert m.BrepEncoderConfig.from_env().encoder_class == cfg.encoder_class


def test_resampler_and_projector_shapes_and_state_dict():
    m = _load_brep_encoder()
    enc_dim, llm_hidden, num_tokens = 192, 2048, 64
    resampler = m.BrepTokenResampler(enc_dim, num_tokens=num_tokens, num_heads=8)
    projector = m.BrepProjector(enc_dim, llm_hidden, hidden_dim=1024)

    face_counts = [14, 1, 233]            # mixed: small / single-face / large part
    face_features = torch.randn(sum(face_counts), enc_dim)
    brep_features = resampler(face_features, face_counts)
    brep_embeds = projector(brep_features)
    assert brep_features.shape == (len(face_counts) * num_tokens, enc_dim)
    assert brep_embeds.shape == (len(face_counts) * num_tokens, llm_hidden)

    # New bridge modules must contribute parameters to state_dict (checkpointing).
    assert any(k.startswith('queries') or 'attention' in k for k in resampler.state_dict())
    assert any('proj' in k for k in projector.state_dict())
    assert sum(p.numel() for p in resampler.parameters()) > 0
    assert sum(p.numel() for p in projector.parameters()) > 0


def test_masked_scatter_length_consistency():
    m = _load_brep_encoder()
    enc_dim, llm_hidden, num_tokens = 192, 2048, 64
    resampler = m.BrepTokenResampler(enc_dim, num_tokens=num_tokens, num_heads=8)
    projector = m.BrepProjector(enc_dim, llm_hidden)
    face_counts = [10, 42]
    brep_embeds = projector(resampler(torch.randn(sum(face_counts), enc_dim), face_counts))

    brep_id = 99999
    placeholders = [brep_id] * (len(face_counts) * num_tokens)
    input_ids = torch.tensor([[1, 2, 3] + placeholders + [4, 5]])
    inputs_embeds = torch.randn(1, input_ids.shape[1], llm_hidden)
    labels = torch.full((1, input_ids.shape[1]), -100)

    brep_mask = (input_ids == brep_id).unsqueeze(-1).expand_as(inputs_embeds)
    placeholder_count = int(brep_mask[..., 0].sum())
    assert placeholder_count == brep_embeds.shape[0]            # tokens match embeds
    assert input_ids.shape[1] == labels.shape[1] == inputs_embeds.shape[1]  # lengths aligned

    out = inputs_embeds.masked_scatter(brep_mask, brep_embeds.to(inputs_embeds.dtype))
    assert out.shape == inputs_embeds.shape
    filled = out[brep_mask].reshape(-1, llm_hidden)
    assert torch.allclose(filled, brep_embeds.to(inputs_embeds.dtype))   # row-major fill order


def test_batchnorm_lock_keeps_eval_under_train():
    m = _load_brep_encoder()

    class _DummyBackbone(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.bn = torch.nn.BatchNorm1d(4)

        def forward(self, graph):
            return torch.randn(2, 192)

    # Register the dummy under a fixed throwaway module name so import_object resolves it
    # regardless of how this test file itself was loaded (pytest or a standalone driver).
    import sys
    import types
    mod_name = '_brep_bn_dummy_mod'
    dummy_mod = types.ModuleType(mod_name)
    dummy_mod._DummyBackbone = _DummyBackbone
    sys.modules[mod_name] = dummy_mod
    cfg = m.BrepEncoderConfig(encoder_class=f'{mod_name}:_DummyBackbone', encoder_output_dim=192)
    enc = m.ExternalUVNetEncoder(cfg)
    enc.train(True)
    assert enc.encoder.bn.training is True            # normal module follows train()
    enc.lock_batchnorm()
    enc.train(True)                                    # Trainer flips whole model to train
    assert enc.encoder.bn.training is False            # but locked BN stays in eval
