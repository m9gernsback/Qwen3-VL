# -*- coding: utf-8 -*-
"""DPO on the order-balanced preference pairs (Path B: custom loop, no TRL).

Reuses the qwen-vl-finetune preprocessing (chat template, 3D MRoPE position
ids, pixel caps) so the DPO data path is identical to the validated SFT one.
Reference model is free: fresh LoRA on top of the d18-merged base, ref logps
via peft's disable_adapter() (no second model copy — fits the 16 GB budget).

Policy init = ref = d18 (SFT epoch-1 adapter merged into the base), so DPO
only needs to widen the chosen/rejected margin, not relearn judgment.

Single GPU, plain python (no torchrun/DeepSpeed):
  conda activate Qwen3VL
  python /mnt/e/GitHub/Qwen3-VL/debias/code/train_dpo_lora.py

Then serve per runbook §5 with --lora-modules dpo=<out>/epochN (max-lora-rank 32)
and evaluate with eval_debias_heldout.py (30 held-out pairs, both orders).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

FINETUNE_ROOT = "/mnt/e/GitHub/Qwen3-VL/qwen-vl-finetune"
sys.path.insert(0, FINETUNE_ROOT)

from qwenvl.data.data_processor import _build_messages, IGNORE_INDEX  # noqa: E402
from qwenvl.data.rope2d import get_rope_index_3  # noqa: E402

BASE_MODEL = "/mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-4B-Instruct"
D18_ADAPTER = "/mnt/e/GitHub/Qwen3-VL/debias/adapter/checkpoint-18"
DPO_JSON = "/mnt/e/GitHub/Qwen3-VL/debias/data/train_dpo.json"
OUT_DIR = "/mnt/e/GitHub/Qwen3-VL/debias/adapter_dpo"

IM_END = 151645  # <|im_end|>


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--init-adapter", default=D18_ADAPTER,
                    help="SFT adapter to merge into the base before DPO "
                         "(policy init = ref = this); empty string = raw base")
    ap.add_argument("--data", default=DPO_JSON)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8,
                    help="preference pairs per optimizer step (2 seqs each)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-pixels", type=int, default=602112)  # 768x768, as SFT
    ap.add_argument("--min-pixels", type=int, default=3136)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def set_pixels(processor, min_pixels, max_pixels):
    """Same caps the SFT run used (update_processor_pixels equivalent)."""
    ip = processor.image_processor
    ip.min_pixels = min_pixels
    ip.max_pixels = max_pixels
    if isinstance(getattr(ip, "size", None), dict):
        ip.size["shortest_edge"] = min_pixels
        ip.size["longest_edge"] = max_pixels


class DPODataset(torch.utils.data.Dataset):
    """One item = (chosen, rejected) encoded on the same multimodal prompt."""

    def __init__(self, path, processor, max_length):
        self.records = json.load(open(path))
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def _encode(self, rec, completion):
        item = {"image": rec["image"], "data_path": "",
                "conversations": rec["conversations"]}
        messages = _build_messages(item, Path(""))
        prompt = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=True)
        prompt_ids = prompt["input_ids"]  # (1, Lp)

        comp = self.tokenizer(completion + "<|im_end|>\n",
                              add_special_tokens=False,
                              return_tensors="pt")["input_ids"]  # (1, Lc)

        input_ids = torch.cat([prompt_ids, comp], dim=1)
        assert input_ids.size(1) <= self.max_length, \
            "sequence %d > %d" % (input_ids.size(1), self.max_length)
        # completion tokens supervised; prompt + pads masked
        comp_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        comp_mask[0, prompt_ids.size(1):] = True

        position_ids, _ = get_rope_index_3(
            self.merge_size, input_ids,
            image_grid_thw=prompt.get("image_grid_thw"))
        return {
            "input_ids": input_ids,                       # (1, L)
            "comp_mask": comp_mask,                       # (1, L)
            "position_ids": position_ids,                 # (3, 1, L)
            "pixel_values": prompt.get("pixel_values"),   # (n_patches, d)
            "image_grid_thw": prompt.get("image_grid_thw"),  # (n_imgs, 3)
        }

    def __getitem__(self, i):
        rec = self.records[i]
        return self._encode(rec, rec["chosen"]), self._encode(rec, rec["rejected"])


def pad_stack(seqs, pad_id):
    """List of (1, L) / (3, 1, L) tensors -> right-padded batch."""
    maxlen = max(s["input_ids"].size(1) for s in seqs)
    ids, mask, cmask, pos = [], [], [], []
    for s in seqs:
        L = s["input_ids"].size(1)
        pad = maxlen - L
        ids.append(F.pad(s["input_ids"], (0, pad), value=pad_id))
        cmask.append(torch.cat([s["comp_mask"], torch.zeros(
            1, pad, dtype=torch.bool)], dim=1))
        mask.append(F.pad(torch.ones(1, L, dtype=torch.long), (0, pad), value=0))
        # pad positions are masked out anyway; extend with the last position
        last = s["position_ids"][:, :, -1:].expand(3, 1, pad)
        pos.append(torch.cat([s["position_ids"], last], dim=2))
    batch = {
        "input_ids": torch.cat(ids, 0),
        "attention_mask": torch.cat(mask, 0),
        "comp_mask": torch.cat(cmask, 0),
        "position_ids": torch.cat(pos, 1),
        "pixel_values": torch.cat([s["pixel_values"] for s in seqs], 0),
        "image_grid_thw": torch.cat([s["image_grid_thw"] for s in seqs], 0),
    }
    return batch


def completion_logps(model, batch, device):
    """Sum logp over completion tokens per sequence. Returns (B,) float32."""
    out = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        position_ids=batch["position_ids"].to(device),
        pixel_values=batch["pixel_values"].to(device),
        image_grid_thw=batch["image_grid_thw"].to(device),
    )
    logits = out.logits[:, :-1].float()
    targets = batch["input_ids"][:, 1:].to(device)
    mask = batch["comp_mask"][:, 1:].to(device)
    logp = torch.log_softmax(logits, dim=-1).gather(
        -1, targets.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(dim=-1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    processor = AutoProcessor.from_pretrained(args.base_model)
    set_pixels(processor, args.min_pixels, args.max_pixels)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base_model, attn_implementation="sdpa", dtype=torch.bfloat16)

    if args.init_adapter:
        # Fold the SFT policy into the weights: policy init = ref = d18.
        print("merging init adapter: %s" % args.init_adapter)
        model = PeftModel.from_pretrained(model, args.init_adapter)
        model = model.merge_and_unload()

    for p in model.parameters():
        p.requires_grad = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                      lora_dropout=args.lora_dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = model.to(device)
    model.train()

    ds = DPODataset(args.data, processor, args.max_length)
    print("preference pairs: %d" % len(ds))

    steps_per_epoch = -(-len(ds) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=0.0)
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(
        opt, int(0.03 * total_steps), total_steps)

    pad_id = processor.tokenizer.pad_token_id
    step = 0
    for epoch in range(args.epochs):
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(
            args.seed + epoch)).tolist()
        t0 = time.time()
        acc_loss = acc_margin = acc_correct = acc_n = 0.0
        for n, idx in enumerate(order):
            chosen, rejected = ds[idx]
            batch = pad_stack([chosen, rejected], pad_id)

            with model.disable_adapter(), torch.no_grad():
                ref = completion_logps(model, batch, device)
            pi = completion_logps(model, batch, device)

            logits = args.beta * ((pi[0] - ref[0]) - (pi[1] - ref[1]))
            loss = -F.logsigmoid(logits) / args.grad_accum
            loss.backward()

            acc_loss += loss.item()
            acc_margin += (logits / args.beta).item()
            acc_correct += float(logits > 0)
            acc_n += 1

            if (n + 1) % args.grad_accum == 0 or n == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                print("epoch %d step %d/%d  loss %.4f  margin %+.3f  acc %.2f  "
                      "lr %.2e  %.0fs" % (
                          epoch + 1, step, total_steps,
                          acc_loss, acc_margin / acc_n, acc_correct / acc_n,
                          sched.get_last_lr()[0], time.time() - t0), flush=True)
                acc_loss = acc_margin = acc_correct = acc_n = 0.0
                t0 = time.time()

        epoch_dir = os.path.join(args.out, "epoch%d" % (epoch + 1))
        model.save_pretrained(epoch_dir)
        print("saved adapter -> %s" % epoch_dir, flush=True)

    print("done. serve with: --lora-modules dpo=%s/epoch%d "
          "--enable-lora --max-lora-rank 32" % (args.out, args.epochs))


if __name__ == "__main__":
    main()
