# -*- coding: utf-8 -*-
"""Numeric demo of the DPO computation on ONE real preference pair.

Loads the d18-merged base + the trained DPO adapter (adapter_dpo/epoch1) and
prints, for one <chosen, rejected> pair from train_dpo.json:
  - the exact completion tokens that are scored (everything after the prompt)
  - per-token logp under the reference (adapter disabled) and the policy
    (adapter enabled), and the per-token delta
  - the summed logps, Δ_chosen / Δ_rejected, the margin, and the loss

Ref vs policy share the same weights; "reference model" = disable_adapter().

  conda run -n Qwen3VL python debias/code/demo_dpo_math.py [pair_index]
"""
import sys

import torch

sys.path.insert(0, "/mnt/e/GitHub/Qwen3-VL/debias/code")
from train_dpo_lora import DPODataset, set_pixels  # noqa: E402

BASE = "/mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-4B-Instruct-d18merged"
ADAPTER = "/mnt/e/GitHub/Qwen3-VL/debias/adapter_dpo/epoch1"
DPO_JSON = "/mnt/e/GitHub/Qwen3-VL/debias/data/train_dpo.json"
BETA = 0.1


def per_token_logps(model, enc, device):
    """Replicates completion_logps() but keeps the per-token vector."""
    with torch.no_grad():
        out = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=torch.ones_like(enc["input_ids"]).to(device),
            position_ids=enc["position_ids"].to(device),
            pixel_values=enc["pixel_values"].to(device),
            image_grid_thw=enc["image_grid_thw"].to(device),
        )
    logits = out.logits[0, :-1].float()              # position t predicts token t+1
    targets = enc["input_ids"][0, 1:].to(device)
    mask = enc["comp_mask"][0, 1:].to(device)
    logp = torch.log_softmax(logits, dim=-1).gather(
        -1, targets.unsqueeze(-1)).squeeze(-1)
    return targets[mask].tolist(), logp[mask].tolist()   # completion tokens only


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else None
    device = "cuda"

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel

    processor = AutoProcessor.from_pretrained(BASE)
    set_pixels(processor, 3136, 602112)
    ds = DPODataset(DPO_JSON, processor, 4096)

    if idx is None:  # pick a model-sourced rejected with short completions
        cands = [i for i, r in enumerate(ds.records)
                 if r["rejected_source"] == "model"]
        idx = min(cands, key=lambda i: len(ds.records[i]["chosen"])
                  + len(ds.records[i]["rejected"]))
    rec = ds.records[idx]
    print("pair #%d (rejected_source=%s)" % (idx, rec["rejected_source"]))
    print("images: %s ..." % rec["image"][0].split("/")[-1])

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, attn_implementation="sdpa", dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model = model.to(device).eval()

    tok = processor.tokenizer
    sums = {}
    for side, text in (("chosen", rec["chosen"]), ("rejected", rec["rejected"])):
        enc = ds._encode(rec, text)
        with model.disable_adapter():               # reference = same weights, no LoRA
            ids_r, lp_r = per_token_logps(model, enc, device)
        ids_p, lp_p = per_token_logps(model, enc, device)  # policy = LoRA enabled
        sums[side] = (sum(lp_r), sum(lp_p))

        print("\n=== %s completion (%d tokens) ===" % (side, len(ids_r)))
        print("%-14s %10s %10s %10s" % ("token", "logp_ref", "logp_pi", "delta"))
        for tid, r, p in zip(ids_r, lp_r, lp_p):
            print("%-14s %10.4f %10.4f %+10.4f" % (
                repr(tok.decode([tid]))[:14], r, p, p - r))
        print("SUM logp_ref = %.4f   logp_pi = %.4f" % (sum(lp_r), sum(lp_p)))

    d_c = sums["chosen"][1] - sums["chosen"][0]
    d_r = sums["rejected"][1] - sums["rejected"][0]
    margin = BETA * (d_c - d_r)
    loss = -torch.nn.functional.logsigmoid(torch.tensor(margin)).item()
    print("\n=== DPO assembly (beta=%.3g) ===" % BETA)
    print("Δ_chosen   = logp_pi - logp_ref = %+.4f" % d_c)
    print("Δ_rejected = logp_pi - logp_ref = %+.4f" % d_r)
    print("beta·(Δ_c - Δ_r) = %+.4f" % margin)
    print("loss = -log sigmoid(margin) = %.4f" % loss)
    print("preference satisfied (margin > 0): %s" % (margin > 0))


if __name__ == "__main__":
    main()
