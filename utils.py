import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_easyedit_path(path: str | Path = "external/EasyEdit") -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir(), "matplotlib-easyedit").resolve()),
    )
    easyedit_root = Path(path).resolve()
    package_dir = easyedit_root / "easyeditor"
    if not package_dir.exists():
        raise FileNotFoundError(
            f"EasyEdit package not found at {package_dir}. "
            "Clone it with: git clone https://github.com/zjunlp/EasyEdit.git external/EasyEdit"
        )

    easyedit_root_str = str(easyedit_root)
    if easyedit_root_str not in sys.path:
        sys.path.insert(0, easyedit_root_str)


def _remap_cuda_device(value: Any, fallback: str) -> Any:
    if isinstance(value, str) and value.startswith("cuda"):
        return fallback
    if isinstance(value, torch.device) and value.type == "cuda":
        return torch.device(fallback)
    return value


def _remap_cuda_args(args: Tuple[Any, ...], kwargs: Dict[str, Any], fallback: str):
    args = tuple(_remap_cuda_device(arg, fallback) for arg in args)
    if "device" in kwargs:
        kwargs = dict(kwargs)
        kwargs["device"] = _remap_cuda_device(kwargs["device"], fallback)
    return args, kwargs


def redirect_cuda_to_available_device(fallback: str = "cpu") -> str:
    """Let CUDA-only EasyEdit code run on machines without CUDA.

    EasyEdit's ROME implementation currently uses strings such as `cuda:0` in
    several places. On Apple Silicon or CPU-only machines that makes the script
    fail before the actual algorithm starts. This small compatibility shim maps
    those device requests to CPU. It is only enabled when CUDA is unavailable.
    """

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "_easyedit_cuda_redirect_enabled", False):
        return fallback

    original_tensor_to = torch.Tensor.to
    original_module_to = torch.nn.Module.to
    original_tensor = torch.tensor
    original_zeros = torch.zeros
    original_ones = torch.ones
    original_empty = torch.empty
    original_full = torch.full

    def tensor_to(self, *args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_tensor_to(self, *args, **kwargs)

    def module_to(self, *args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_module_to(self, *args, **kwargs)

    def tensor(*args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_tensor(*args, **kwargs)

    def zeros(*args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_zeros(*args, **kwargs)

    def ones(*args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_ones(*args, **kwargs)

    def empty(*args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_empty(*args, **kwargs)

    def full(*args, **kwargs):
        args, kwargs = _remap_cuda_args(args, kwargs, fallback)
        return original_full(*args, **kwargs)

    torch.Tensor.to = tensor_to
    torch.nn.Module.to = module_to
    torch.tensor = tensor
    torch.zeros = zeros
    torch.ones = ones
    torch.empty = empty
    torch.full = full
    torch._easyedit_cuda_redirect_enabled = True
    return fallback


def patch_easyedit_nethook() -> None:
    """Patch EasyEdit's hook wrapper for current PyTorch forward-hook order."""

    from easyeditor.util import nethook

    if getattr(nethook, "_qwen_assignment_trace_patch", False):
        return

    class PatchedTrace(nethook.contextlib.AbstractContextManager):
        def __init__(
            self,
            module,
            layer=None,
            retain_output=True,
            retain_input=False,
            clone=False,
            detach=False,
            retain_grad=False,
            edit_output=None,
            stop=False,
        ):
            retainer = self
            self.layer = layer
            if layer is not None:
                module = nethook.get_module(module, layer)

            def retain_hook(m, inputs, kwargs, output):
                if retain_input:
                    if len(inputs) > 0:
                        retainer.input = nethook.recursive_copy(
                            inputs[0] if len(inputs) == 1 else inputs,
                            clone=clone,
                            detach=detach,
                            retain_grad=False,
                        )
                    elif kwargs is not None and "hidden_states" in kwargs:
                        retainer.input = nethook.recursive_copy(
                            kwargs["hidden_states"],
                            clone=clone,
                            detach=detach,
                            retain_grad=False,
                        )
                    else:
                        retainer.input = None

                if edit_output:
                    output = nethook.invoke_with_optional_args(
                        edit_output,
                        output=output,
                        layer=self.layer,
                    )

                if retain_output:
                    retainer.output = nethook.recursive_copy(
                        output,
                        clone=clone,
                        detach=detach,
                        retain_grad=retain_grad,
                    )
                    if retain_grad:
                        output = nethook.recursive_copy(
                            retainer.output,
                            clone=True,
                            detach=False,
                        )

                if stop:
                    raise nethook.StopForward()
                return output

            try:
                self.registered_hook = module.register_forward_hook(
                    retain_hook,
                    with_kwargs=True,
                )
            except TypeError:
                def legacy_hook(m, inputs, output):
                    return retain_hook(m, inputs, None, output)

                self.registered_hook = module.register_forward_hook(legacy_hook)
            self.stop = stop

        def __enter__(self):
            return self

        def __exit__(self, type, value, traceback):
            self.close()
            if self.stop and issubclass(type, nethook.StopForward):
                return True
            return None

        def close(self):
            self.registered_hook.remove()

    nethook.Trace = PatchedTrace
    nethook._qwen_assignment_trace_patch = True


def patch_easyedit_local_stats() -> None:
    """Allow MEMIT covariance statistics to be computed from a local JSON file."""

    from easyeditor.models.memit import memit_main

    if getattr(memit_main, "_qwen_assignment_local_stats_patch", False):
        return

    original_layer_stats = memit_main.layer_stats

    def local_layer_stats(
        model,
        tokenizer,
        layer_name,
        stats_dir,
        ds_name,
        to_collect,
        model_name=None,
        sample_size=None,
        precision=None,
        batch_tokens=None,
        download=True,
        progress=None,
        force_recompute=False,
        hparams=None,
    ):
        ds_path = Path(ds_name)
        if not ds_path.exists():
            return original_layer_stats(
                model,
                tokenizer,
                layer_name,
                stats_dir,
                ds_name,
                to_collect,
                model_name=model_name,
                sample_size=sample_size,
                precision=precision,
                batch_tokens=batch_tokens,
                download=download,
                progress=progress,
                force_recompute=force_recompute,
                hparams=hparams,
            )

        from tqdm.auto import tqdm

        from easyeditor.models.rome.tok_dataset import (
            TokenizedDataset,
            dict_to_,
            flatten_masked_batch,
            length_collation,
        )
        from easyeditor.util import nethook
        from easyeditor.util.runningstats import CombinedStat, Mean, NormMean, SecondMoment, tally

        stat_types = {
            "mom2": SecondMoment,
            "mean": Mean,
            "norm_mean": NormMean,
        }

        raw_records = load_json(ds_path)
        texts = []
        for record in raw_records:
            parts = [
                record.get("prompt"),
                record.get("ground_truth"),
                record.get("target_new"),
                record.get("rephrase_prompt"),
            ]
            text = " ".join(str(part) for part in parts if part)
            if text:
                texts.append({"text": text})
        if not texts:
            raise ValueError(f"No text records found in local stats file: {ds_path}")

        if hasattr(model.config, "n_positions"):
            npos = model.config.n_positions
        elif hasattr(model.config, "max_sequence_length"):
            npos = model.config.max_sequence_length
        elif hasattr(model.config, "max_position_embeddings"):
            npos = model.config.max_position_embeddings
        elif hasattr(model.config, "seq_length"):
            npos = model.config.seq_length
        else:
            npos = 4096
        if getattr(model.config, "model_type", "") and "qwen2" in model.config.model_type:
            npos = 4096

        if batch_tokens is None:
            batch_tokens = npos * 3
        if precision is None:
            precision = "float64"
        dtype = getattr(torch, precision)
        effective_sample_size = min(sample_size or len(texts), len(texts))

        if model_name is None:
            model_name = model.config._name_or_path.rsplit("/")[-1]
        safe_ds_name = ds_path.stem
        size_suffix = f"_{effective_sample_size}"
        filename = (
            Path(stats_dir)
            / f"{model_name}/{safe_ds_name}_stats/{layer_name}_{precision}_{'-'.join(sorted(to_collect))}{size_suffix}.npz"
        )

        print(f"Computing covariance locally from {ds_path} ({effective_sample_size} samples).")
        ds = TokenizedDataset(texts, tokenizer, maxlen=npos) if not filename.exists() else None
        progress = progress or tqdm

        stat = CombinedStat(**{key: stat_types[key]() for key in to_collect})
        loader = tally(
            stat,
            ds,
            cache=(filename if not force_recompute else None),
            sample_size=effective_sample_size,
            batch_size=100,
            collate_fn=length_collation(batch_tokens),
            pin_memory=torch.cuda.is_available(),
            random_sample=1,
            num_workers=0,
        )
        batch_count = -(-effective_sample_size // 100)
        with torch.no_grad():
            for batch_group in progress(loader, total=batch_count):
                for batch in batch_group:
                    batch = dict_to_(batch, f"cuda:{hparams.device}")
                    with nethook.Trace(model, layer_name, retain_input=True, retain_output=False, stop=True) as tr:
                        model(**batch)
                    feats = flatten_masked_batch(tr.input, batch["attention_mask"])
                    stat.add(feats.to(dtype=dtype))
        return stat

    memit_main.layer_stats = local_layer_stats
    memit_main._qwen_assignment_local_stats_patch = True


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def contains_answer(output: str, answer: Optional[str]) -> bool:
    if not answer:
        return False
    return normalize_text(answer) in normalize_text(output)


def load_causal_lm(model_name: str, dtype: str = "auto", device_map: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = "auto"
    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype == "float32":
        torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    do_sample = temperature > 0
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def build_locality_inputs(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, List[str]]]:
    return {
        "neighborhood": {
            "prompt": [r["locality_prompt"] for r in records],
            "ground_truth": [r["locality_ground_truth"] for r in records],
        }
    }


def numeric_values(value: Any) -> Iterable[float]:
    if isinstance(value, bool):
        yield float(value)
    elif isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, list):
        for item in value:
            yield from numeric_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from numeric_values(item)


def mean_or_none(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)
