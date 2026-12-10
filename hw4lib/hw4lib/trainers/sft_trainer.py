"""Response-only supervised fine-tuning for the P1 decoder."""
import json
import math
import re
import yaml
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from .base_trainer import BaseTrainer
from ..decoding.sequence_generator import SequenceGenerator
from ..utils.webnlg import format_webnlg_prompt, score_webnlg
from ..data.augment import delexicalize_triples, normalize_triples, preprocess_triples, relexicalize


class SFTTrainer(BaseTrainer):
    """Train a decoder on prompt/response pairs.

    Complete the marked training, validation, and generation methods.
    Reuse your P1 model and decoding implementation.
    """
    def __init__(self, model, tokenizer, config, run_name, config_file, device=None):
        super().__init__(model, tokenizer, config, run_name, config_file, device)
        self.best_metric = -float("inf")  # Higher Kaggle score is better.
        self.amp_enabled = bool(config["training"].get("amp", True)) and torch.device(self.device).type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        # TODO: Use summed cross-entropy, ignoring labels equal to -100.
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    def _init_experiment(self, run_name, config_file):
        """Provided: use a new output directory, or explicitly resume an existing run."""
        from time import time_ns
        root = (
            Path(self.config.get("output_dir", "expts"))
            .expanduser()
            .resolve()
            / run_name
        )
        resume = self.config["training"].get("resume", False)
        if resume:
            last_checkpoint = root / "checkpoints" / "last.pth"
            if not last_checkpoint.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: {last_checkpoint} was not found. "
                    "If training stopped before the first checkpoint, set this run's resume flag to false and rerun."
                )
        else:
            if root.exists():
                # Preserve any experiment containing saved model weights.
                has_checkpoint = any(
                    path.is_file()
                    and path.suffix.lower() in {".pth", ".pt", ".ckpt"}
                    for path in root.rglob("*")
                )
                if has_checkpoint:
                    raise FileExistsError(
                        f"Experiment {run_name!r} already contains saved model weights. "
                        "Set resume to true to continue from last.pth, or choose a new run name."
                    )
                # Finish the notebook's previous W&B session before
                # moving its files.
                if self.use_wandb:
                    import wandb
                    if wandb.run is not None:
                        wandb.finish()
                archived_root = root.with_name(
                    f"{root.name}-before-first-checkpoint-{time_ns()}"
                )
                root.rename(archived_root)
                print(
                    "Note: The previous attempt has no saved checkpoint. "
                    f"Its files were preserved at {archived_root}. "
                    "Starting this experiment again from the P1 checkpoint."
                )
            root.mkdir(parents=True, exist_ok=False)
            (root / "config.yaml").write_text(yaml.safe_dump(self.config))
            (root / "model.txt").write_text(str(self.model) + "\n")
        checkpoint, attn, text = (root / part for part in ("checkpoints", "attn", "text"))
        for directory in (checkpoint, attn, text):
            directory.mkdir(exist_ok=True)
        if self.use_wandb:
            import wandb
            if wandb.run is not None:
                wandb.finish()
            self.wandb_run = wandb.init(
                project=self.config["training"].get("wandb_project", "hw4p2"),
                entity=self.config["training"].get("wandb_entity") or None,
                name=run_name, config=self.config,
                group=self.config["training"].get("wandb_group") or None,
                job_type=self.config["training"].get("wandb_job_type") or None,
                tags=self.config["training"].get("wandb_tags") or None,
                id=self.config["training"].get("wandb_run_id") or None,
                resume="must" if resume else None, dir=str(root))
        return root, checkpoint, attn, text, checkpoint / "best.pth", checkpoint / "last.pth"


    @staticmethod
    def _metrics(loss_sum, token_count):
        """Provided: perplexity here is response-token PPL, not character PPL."""
        if token_count <= 0:
            raise ValueError("No supervised response tokens")
        ce = loss_sum / token_count
        if not math.isfinite(ce):
            raise FloatingPointError("Non-finite response loss")
        return {"response_ce": ce, "response_ppl": math.exp(ce), "response_tokens": token_count}

    def _batch(self, batch):
        """Provided: move tensors and reject a batch without supervised targets."""
        inputs, labels = batch["input_ids"].to(self.device), batch["labels"].to(self.device)
        if inputs.ndim != 2 or inputs.shape != labels.shape:
            raise ValueError("input_ids and labels must have matching (B, T) shapes")
        count = int((labels != -100).sum())
        if count == 0:
            raise ValueError("Batch has no supervised response tokens")
        return inputs, labels, count

    def _train_epoch(self, dataloader):
        """Accumulate summed losses; normalize gradients by the cycle's token count.

        Handle a partial final accumulation cycle. Unscale before clipping.
        Advance the scheduler only when the optimizer step ran.
        """
        # Provided: keep this call when implementing the training loop.
        self._bind_model_to_active_wandb()
        num_batches = len(dataloader)
        if num_batches == 0:
            raise ValueError("Training dataloader must contain at least one batch")
        if self.optimizer is None:
            raise ValueError("Optimizer is not initialized, initialize it first")
        accumulation_steps = self.config["training"].get("gradient_accumulation_steps", 1)
        if (not isinstance(accumulation_steps, int) or isinstance(accumulation_steps, bool)
                or accumulation_steps <= 0):
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        clip = self.config["training"].get("gradient_clip")
        device_type = torch.device(self.device).type

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum, token_count, cycle_tokens = 0.0, 0, 0
        bar = tqdm(total=num_batches, dynamic_ncols=True, leave=False, desc="[Training SFT]")

        for batch_index, batch in enumerate(dataloader):
            inputs, labels, count = self._batch(batch)
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=self.amp_enabled):
                logits, _ = self.model(inputs)
            # Summed CE over response targets only (prompt/padding are -100).
            supervised = labels != -100  # same summed CE; skips prompt/padding logits to save memory
            loss = self.criterion(logits[supervised].float(), labels[supervised])
            self.scaler.scale(loss).backward()

            loss_sum += loss.item()
            token_count += count
            cycle_tokens += count

            # Step after a full cycle, or at the end for a partial final cycle.
            if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == num_batches:
                self.scaler.unscale_(self.optimizer)
                # Normalize by the cycle's supervised token count.
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(cycle_tokens)
                if clip:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.grad is not None], clip)
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                # An AMP overflow lowers the scale and skips the step.
                step_ran = self.scaler.get_scale() >= scale_before
                if step_ran:
                    self.global_optimizer_step += 1
                    if (self.scheduler is not None and not isinstance(
                            self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)):
                        self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                cycle_tokens = 0

            bar.set_postfix(response_ce=f"{loss_sum / token_count:.4f}")
            bar.update()
        bar.close()
        return self._metrics(loss_sum, token_count)

    @torch.inference_mode()
    def _validate_epoch(self, dataloader):
        """Compute response CE from total NLL / total supervised tokens."""
        if len(dataloader) == 0:
            raise ValueError("Validation dataloader must contain at least one batch")
        device_type = torch.device(self.device).type
        self.model.eval()
        loss_sum, token_count = 0.0, 0
        for batch in tqdm(dataloader, dynamic_ncols=True, leave=False, desc="[Validating SFT]"):
            inputs, labels, count = self._batch(batch)
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=self.amp_enabled):
                logits, _ = self.model(inputs)
            supervised = labels != -100  # same summed CE; skips prompt/padding logits to save memory
            loss = self.criterion(logits[supervised].float(), labels[supervised])
            loss_sum += loss.item()
            token_count += count
        return self._metrics(loss_sum, token_count)

    @torch.inference_mode()
    def generate(self, records):
        """Generate from the triples alone, using your P1 greedy decoder.

        Do not append references to prompts. Decode one unpadded prompt at a time.
        Limit total context and stop at generated EOS, excluding prompt text.

        Config ``generation``: max_new_tokens, beam_width (1 = greedy),
        length_penalty, no_repeat_ngram, repeat_penalty, normalize_inputs.
        """
        self.model.eval()
        gen = self.config.get("generation", {})
        model_max_len = int(self.model.max_len)
        max_new_tokens = int(gen.get("max_new_tokens", 128))
        beam_width = int(gen.get("beam_width", 1))
        use_cache = bool(getattr(self.model, "use_rope", False)) and hasattr(self.model, "score_cached")
        device_type = torch.device(self.device).type
        eos_id = self.tokenizer.eos_id
        # The notebook's inference predictor skips __init__, so derive AMP here too.
        amp = getattr(self, "amp_enabled", None)
        if amp is None:
            amp = bool(self.config.get("training", {}).get("amp", True)) and device_type == "cuda"

        predictions = []
        for record in tqdm(records, dynamic_ncols=True, leave=False, desc="[Generating SFT]"):
            triples = record["triples"]
            # Delexicalization: entities -> ENT1.. in the prompt, names restored after decoding.
            delex = self.config.get("delex") or {}
            pre = self.config.get("preprocess") or {}
            mapping = None
            if delex.get("enabled", False) or pre.get("delex", False):
                triples, mapping = delexicalize_triples(normalize_triples(triples), delex)
            if pre.get("enabled", False):
                triples = preprocess_triples(triples, pre)
            elif gen.get("normalize_inputs", False):
                triples = normalize_triples(triples)
            prompt_ids = self.tokenizer.encode(format_webnlg_prompt(triples))
            if not prompt_ids:
                raise ValueError(f"Input {record.get('id')} has an empty prompt")
            if len(prompt_ids) > model_max_len:
                raise ValueError(
                    f"Input {record.get('id')} prompt has {len(prompt_ids)} tokens; "
                    f"the model context is {model_max_len}")
            # Total context = prompt + new tokens, capped at the model's max_len.
            max_length = min(model_max_len, len(prompt_ids) + max_new_tokens)
            prompt = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            score_fn, cache_fn = self.model.score, (self.model.score_cached if use_cache else None)
            copy_bias = float(gen.get("copy_bias", 0.0))
            if copy_bias:
                bias = self._copy_bias_vector(triples, copy_bias)
                score_fn = (lambda f: lambda x: f(x) + bias)(self.model.score)
                if cache_fn is not None:
                    cache_fn = (lambda f: lambda x, c: (lambda out: (out[0] + bias, out[1]))(f(x, c)))(self.model.score_cached)
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp):
                if beam_width > 1 and use_cache:
                    generated = self._beam_search(prompt, max_length, gen, cache_fn)
                else:
                    generator = SequenceGenerator(
                        score_fn=score_fn,
                        tokenizer=self.tokenizer,
                        max_length=max_length,
                        device=self.device,
                        cache_score_fn=cache_fn,
                    )
                    sequences, _ = generator.generate_greedy(
                        prompt, repeat_penalty=float(gen.get("repeat_penalty", 1.0)))
                    # Keep only generated tokens.
                    generated = sequences[0, len(prompt_ids):]
            # Cut at the first generated EOS.
            eos_positions = (generated == eos_id).nonzero()
            if len(eos_positions) > 0:
                generated = generated[:eos_positions[0].item()]
            text = self.tokenizer.decode(generated.tolist()).strip()
            predictions.append(relexicalize(text, mapping) if mapping else text)
        return predictions

    def _copy_bias_vector(self, triples, value):
        """Logit bonus for tokens that spell the input entities (copy bias).

        Each entity word is encoded with and without a leading space, so the
        text form (" Dawn") is boosted even though the prompt holds "D"+"awn".
        Inference-only; uses nothing but the input triples.
        """
        words = set()
        for triple in triples:
            parts = [part.strip() for part in triple.split("|")]
            if len(parts) != 3:
                continue
            for entity in (parts[0], parts[2]):
                for word in re.findall(r"[^\s_()\"“”,]+", entity):
                    words.add(word)
        ids = set()
        for word in words:
            for form in (word, " " + word):
                ids.update(self.tokenizer.encode(form))
        bias = torch.zeros(int(self.model.num_classes if hasattr(self.model, "num_classes") else
                               self.tokenizer.vocab_size), device=self.device)
        if ids:
            bias[torch.tensor(sorted(ids), device=self.device)] = value
        return bias

    def _beam_search(self, prompt, max_length, gen, cache_fn=None):
        """KV-cached beam search for one prompt; returns generated token ids.

        Finished hypotheses are ranked by logprob / length**length_penalty.
        """
        width = int(gen.get("beam_width", 4))
        alpha = float(gen.get("length_penalty", 1.0))
        no_repeat = int(gen.get("no_repeat_ngram", 0))
        repeat_penalty = float(gen.get("repeat_penalty", 1.0))
        eos_id = self.tokenizer.eos_id
        steps = max_length - prompt.size(1)
        if steps <= 0:
            return prompt.new_empty(0)

        def adjust(log_probs, beams):
            if repeat_penalty != 1.0:
                for i, beam in enumerate(beams):
                    if beam:
                        idx = torch.tensor(sorted(set(beam)), device=log_probs.device)
                        log_probs[i, idx] -= math.log(repeat_penalty)
            if no_repeat > 0:
                for i, beam in enumerate(beams):
                    if len(beam) >= no_repeat:
                        prefix = tuple(beam[-(no_repeat - 1):]) if no_repeat > 1 else ()
                        banned = {tuple(beam[j:j + no_repeat])[-1] for j in range(len(beam) - no_repeat + 1)
                                  if tuple(beam[j:j + no_repeat - 1]) == prefix}
                        if banned:
                            log_probs[i, list(banned)] = float("-inf")
            return log_probs

        score_cached = cache_fn or self.model.score_cached
        logits, cache = score_cached(prompt, None)
        log_probs = adjust(torch.log_softmax(logits.float(), dim=-1), [[]])
        scores, tokens = log_probs[0].topk(width)
        beams = [[t] for t in tokens.tolist()]
        scores = scores.tolist()
        cache = tuple((k.expand(width, *k.shape[1:]).contiguous(),
                       v.expand(width, *v.shape[1:]).contiguous()) for k, v in cache)
        finished = []

        def finish(tokens_, score):
            length = max(1, len(tokens_))
            finished.append((score / (length ** alpha), tokens_))

        alive = []
        for beam, score in zip(beams, scores):
            if beam[-1] == eos_id:
                finish(beam[:-1], score)
            else:
                alive.append((beam, score))
        if alive:
            keep = [i for i, b in enumerate(beams) if b[-1] != eos_id]
            idx = torch.tensor(keep, device=prompt.device)
            cache = tuple((k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache)

        for _ in range(steps - 1):
            if not alive:
                break
            if len(finished) >= width:
                # Heuristic stop (as in HF early_stopping=False): best live beam,
                # normalized at its current length, cannot beat the kept finished ones.
                worst_kept = sorted((f[0] for f in finished), reverse=True)[width - 1]
                best_alive = max(s / (len(b) ** alpha) for b, s in alive)
                if best_alive < worst_kept:
                    break
            last = torch.tensor([[b[-1]] for b, _ in alive], device=prompt.device)
            logits, cache = score_cached(last, cache)
            log_probs = adjust(torch.log_softmax(logits.float(), dim=-1), [b for b, _ in alive])
            totals = log_probs + torch.tensor([s for _, s in alive], device=prompt.device).unsqueeze(1)
            flat_scores, flat_idx = totals.reshape(-1).topk(min(2 * width, totals.numel()))
            vocab = log_probs.size(-1)
            new_alive, parents = [], []
            for score, index in zip(flat_scores.tolist(), flat_idx.tolist()):
                if score == float("-inf"):
                    break
                parent, token = divmod(index, vocab)
                beam = alive[parent][0] + [token]
                if token == eos_id:
                    finish(beam[:-1], score)
                else:
                    new_alive.append((beam, score))
                    parents.append(parent)
                if len(new_alive) == width:
                    break
            alive = new_alive
            if alive:
                idx = torch.tensor(parents, device=prompt.device)
                cache = tuple((k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache)

        for beam, score in alive:  # ran out of length: treat as finished
            finish(beam, score)
        finished.sort(key=lambda item: item[0], reverse=True)
        best = finished[0][1]
        mbr_n = int(gen.get("mbr_candidates", 0))
        if mbr_n > 1 and len(finished) > 1:
            best = self._mbr_select([tokens_ for _, tokens_ in finished[:mbr_n]])
        return torch.tensor(best, dtype=torch.long, device=prompt.device)

    def _mbr_select(self, candidates):
        """Minimum Bayes risk: pick the candidate closest to the others under
        the competition metric's ingredients (sentence BLEU + ROUGE-L F1)."""
        from rouge_score.rouge_scorer import RougeScorer
        from sacrebleu.metrics import BLEU
        if not hasattr(self, "_mbr_tools"):
            self._mbr_tools = (BLEU(tokenize="13a", effective_order=True), RougeScorer(["rougeL"]))
        bleu, rouge = self._mbr_tools
        eos_id = self.tokenizer.eos_id
        texts = []
        for tokens_ in candidates:
            if eos_id in tokens_:
                tokens_ = tokens_[:tokens_.index(eos_id)]
            texts.append(self.tokenizer.decode(tokens_).strip())
        best_index, best_gain = 0, -1.0
        for i, hyp in enumerate(texts):
            gain = 0.0
            for j, ref in enumerate(texts):
                if i != j:
                    gain += (bleu.sentence_score(hyp, [ref]).score
                             + 100 * rouge.score(ref, hyp)["rougeL"].fmeasure) / 2
            if gain > best_gain:
                best_index, best_gain = i, gain
        return candidates[best_index]

    def evaluate(self, dataloader, records=None):
        """Provided: combine teacher-forced response loss with generated-text metrics."""
        metrics = self._validate_epoch(dataloader)
        if records is not None:
            predictions = self.generate(records)
            scores = score_webnlg(predictions, [row["references"] for row in records])
            metrics.update(bleu=scores["bleu"], rouge_l=scores["rouge_l"],
                           kaggle_score=scores["kaggle_score"], examples=len(records))
        return metrics

    def train(self, train_dataloader, val_dataloader, dev_records):
        """Run epochs and select the best generated dev Kaggle-score checkpoint.

        Save last.pth for resuming the next epoch and best.pth for prediction.
        Log token loss and generation scores as different quantities.
        """
        if self.optimizer is None:
            raise ValueError("Optimizer is not initialized, initialize it first")
        epochs = self.config["training"]["epochs"]
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("training.epochs must be a positive integer")

        # current_epoch > 0 when resuming from last.pth.
        for epoch in range(self.current_epoch, epochs):
            sampler = getattr(train_dataloader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_metrics = self._train_epoch(train_dataloader)
            val_metrics = self.evaluate(val_dataloader, dev_records)

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics["response_ce"])

            # Token-level loss and generation scores are logged as separate groups.
            generation_keys = ("bleu", "rouge_l", "kaggle_score", "examples")
            self._log_metrics({
                "train": train_metrics,
                "val": {k: v for k, v in val_metrics.items() if k not in generation_keys},
                "dev_generation": {k: v for k, v in val_metrics.items() if k in generation_keys},
            }, epoch + 1)

            score = val_metrics["kaggle_score"]
            is_best = score > self.best_metric
            if is_best:
                self.best_metric = score

            self.current_epoch = epoch + 1
            self.save_checkpoint("last.pth")
            if is_best:
                self.save_checkpoint("best.pth")
                print(f"New best dev Kaggle score {score:.2f} at epoch {self.current_epoch}")
            (self.expt_root / "history.json").write_text(
                json.dumps(self.training_history, indent=2))
