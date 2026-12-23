"""Read tensor-only weights. Legacy names support the original local experiment."""

import torch


def load_encoder(model, folder):
    state = torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True)
    if "time_encoder.basis_freq" in state:
        # Old files had an unused projection and different names for the
        # attention, feed-forward and time parameters. Tables come from disk.
        migrated = {}
        for key, tensor in state.items():
            if key.startswith("merge_layer."):
                continue
            for old, new in (
                ("time_encoder.basis_freq", "clock.frequency"),
                ("time_encoder.phase", "clock.offset"),
                ("affinity_score.", "score."),
                ("attn_model_list.", "layers."),
                ("merger.", "update."),
                ("multi_head_target.", ""),
                ("layer_norm.", "norm."),
                ("fc1.", "0."),
                ("fc2.", "2."),
                ("fc.", "mix."),
                ("w_qs.", "projections.0."),
                ("w_ks.", "projections.1."),
                ("w_vs.", "projections.2."),
            ):
                key = key.replace(old, new)
            migrated[key] = tensor
        state = migrated
    model.load_state_dict(state)


def load_head(model, folder):
    state = torch.load(folder / "classifier.pt", map_location="cpu", weights_only=True)
    if "fc_1.weight" in state:
        state = {
            k.replace("fc_1.", "0.").replace("fc_2.", "3.").replace("fc_3.", "6."): v
            for k, v in state.items()
        }
    model.load_state_dict(state)
