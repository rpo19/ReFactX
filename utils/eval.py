from dotenv import load_dotenv
import torch
import ctypes
from pathlib import Path
from tqdm import tqdm

# bitsandbytes may not find CUDA libraries bundled in this environment.
_cuda_lib = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cu13" / "lib"
if _cuda_lib.is_dir():
    ctypes.CDLL(str(_cuda_lib / "libnvJitLink.so.13"), mode=ctypes.RTLD_GLOBAL)
from transformers import LogitsProcessorList
from refactx import patch_model
import refactx
from refactx.generate import (
    CONSTRAINED_STATES,
    get_constrained_logits_processor,
)
import json
import importlib
import os
from torch.utils.data import DataLoader
import copy
import datetime
import click
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, AutoModelForImageTextToText
from datasets import load_dataset


def eq_metadata(m1, m2):
    ignore_keys = set(["date"])
    all_keys = set(m1.keys()).intersection(set(m2.keys())) - ignore_keys
    return all(m1.get(k) == m2.get(k) for k in all_keys)

def logrotate(file_name, dataset_length=None, metadata=None):
    idx = 0
    dataset_start_from = 0
    while True:
        path = f'{file_name}.{idx}'
        if not os.path.isfile(path):
            break
        print(f'Found file: {path}. Checking if it is complete.')
        if dataset_length is not None:
            with open(path) as fd:
                prev_output = fd.readlines()
                if not prev_output:
                    print(f'Found empty file: {path}. Skipping.')
                    idx += 1
                    continue
                header = json.loads(prev_output[0])
                prev_output = prev_output[1:]
                prev_dataset_length = len(prev_output)
            if prev_dataset_length < dataset_length:
                if eq_metadata(header, metadata):
                    dataset_start_from = prev_dataset_length
                    print(f'Found incomplete run file: {path}. Continuing from {dataset_start_from}.')
                    break
                else:
                    print(f'Found incomplete run file: {path}, but metadata mismatch. Ignoring it.')
        idx += 1
    return f'{file_name}.{idx}', dataset_start_from


def get_utc_date_and_time():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%d/%m/%Y %H:%M:%S UTC")


def import_module(path):
    if path.endswith('.py'):
        path = path[:-3]
    return importlib.import_module(path)


def get_field(sample, key):
    value = sample
    for part in key.split('.'):
        value = value[part]
    return value


def calculate_metrics(prediction, input_sample, answer_key='answer', lowercase=True):
    # Calculate precision, recall, F1 score, boolean accuracy (1 correct or 0 error), i don't know
    if not bool(prediction):
        return 0, 0, 0, 0, 0
    reference = input_sample.get(answer_key, [])
    if isinstance(reference, str):
        reference = [reference]

    assert isinstance(prediction, list)
    if lowercase:
        prediction = [p.lower() for p in prediction]
        reference = [r.lower() for r in reference]

    reference_set = set(reference)
    prediction_set = set(prediction)
    precision = len(prediction_set & reference_set) / len(prediction_set) if prediction_set else 0
    recall = len(prediction_set & reference_set) / len(reference_set) if reference_set else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    correct = int(prediction_set == reference_set)
    dont_know = int("i don't know" in prediction[0].lower())
    return precision, recall, f1, correct, dont_know


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True), help="Path to JSON config file.")
@click.option("--flush", "flush_output", is_flag=True, help="Flush the output log after each batch.")
@click.option("--no-cuda", is_flag=True, help="Allow running without CUDA (default: require CUDA).")
def main(config_path, flush_output, no_cuda):
    with open(config_path) as f:
        _backend = json.load(f).get("backend", "hf")
    if not no_cuda and _backend == "hf" and not torch.cuda.is_available():
        raise click.ClickException(
            "CUDA is required by default but is not available. "
            "Use --no-cuda only when a CPU run is intentional."
        )

    with open(config_path) as f:
        cfg = json.load(f)

    # Allow HPC configs to use ${WS_PATH}, ${KQAPRO_DIR}, ~, etc. in paths.
    for key in ("prompt", "data_files", "index_path", "adapter_path",
                "output", "log_dir", "sample_index_file"):
        value = cfg.get(key)
        if isinstance(value, list):
            cfg[key] = [os.path.expanduser(os.path.expandvars(v)) for v in value]
        elif isinstance(value, str):
            cfg[key] = os.path.expanduser(os.path.expandvars(value))

    print("Loading tokenizer and model...")
    try:
        processor = None
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side='left')
    except Exception as e:
        print('exc vlm', e)
        try:
            processor = AutoProcessor.from_pretrained(cfg["model_name"], padding_side='left')
            tokenizer = processor.tokenizer
        except Exception as e2:
            # e.g. nemotron-nas: the config needs remote code, the tokenizer files do not
            print('exc processor', e2, '-> PreTrainedTokenizerFast')
            from transformers import PreTrainedTokenizerFast
            processor = None
            tokenizer = PreTrainedTokenizerFast.from_pretrained(cfg["model_name"], padding_side='left')

    backend = cfg.get("backend", "hf")
    if backend == "llama_cpp":
        # GGUF via llama.cpp: layers split over GPUs and system RAM
        # (n_gpu_layers / tensor_split / override_tensor / n_cpu_moe in cfg["llama_cpp"]).
        from refactx.llamacpp_backend import LlamaCppModel
        assert not cfg.get("adapter_path"), \
            'adapter_path is HF-only; for llama.cpp convert the adapter to GGUF and set llama_cpp.lora_path'
        assert cfg.get("batch_size", 1) == 1, 'llama_cpp backend requires batch_size 1'
        assert not cfg.get("own_beam") and cfg.get("num_beams", 1) == 1, \
            'llama_cpp backend supports greedy/sampling only (num_beams 1)'
        llama_cfg = dict(cfg["llama_cpp"])
        model = LlamaCppModel(**llama_cfg)
        model.check_tokenizer(tokenizer)
        print(f"llama.cpp model {llama_cfg['model_path']} (n_vocab {model.n_vocab}, "
              f"overrides {model.override_tensor})")
    else:
        device = cfg.get("device", "auto")
        # "auto"/"balanced"/"balanced_low_0"/"sequential" are resolved by accelerate;
        # an explicit {"layer": "cuda:1", ...} map is passed through untouched. Note that
        # inputs are moved to model.device (the device holding the first parameter), so
        # "balanced_low_0" must not be used unless the embedding layer is kept on GPU 0.
        device_map = cfg.get("device_map", "auto" if device == "auto" else None)
        max_memory = cfg.get("max_memory", None)
        if max_memory is not None:
            # JSON object keys are always strings, but accelerate only accepts integer
            # device ids (or "cpu"/"disk") as max_memory keys.
            max_memory = {int(k) if str(k).isdigit() else k: v for k, v in max_memory.items()}

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }

        torch_dtype = dtype_map.get(
            cfg.get("model_dtype", "float16"),
            torch.float16,
        )
        if (
            torch_dtype == torch.bfloat16
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] < 8
        ):
            print("bfloat16 is unsupported on this GPU; using float16 instead.")
            torch_dtype = torch.float16

        try:
            if device_map is not None:
                model = AutoModelForCausalLM.from_pretrained(
                    cfg["model_name"],
                    device_map=device_map,
                    max_memory=max_memory,
                    dtype=torch_dtype,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=torch_dtype).to(device)
        except Exception as e:
            print('exc loading model, trying VLM path', type(e), e)
            if device_map is not None:
                model = AutoModelForImageTextToText.from_pretrained(
                    cfg["model_name"],
                    device_map=device_map,
                    max_memory=max_memory,
                    dtype=torch_dtype,
                )
            else:
                model = AutoModelForImageTextToText.from_pretrained(cfg["model_name"], dtype=torch_dtype).to(device)

        hf_device_map = getattr(model, "hf_device_map", None)
        if hf_device_map is not None:
            per_device = {}
            for module_name, module_device in hf_device_map.items():
                per_device.setdefault(str(module_device), []).append(module_name)
            print(f"Resolved device_map ({device_map}):")
            for module_device in sorted(per_device):
                names = per_device[module_device]
                print(f"  {module_device}: {len(names)} modules (e.g. {names[0]})")

        adapter_path = cfg.get("adapter_path")
        if adapter_path:
            from peft import PeftModel
            print(f"Loading LoRA adapter: {adapter_path}")
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
            model = model.merge_and_unload(safe_merge=True)
            model = model.to(torch_dtype)
            print("Adapter loaded and merged into the base model.")

        try:
            patch_model(model)
        except Exception as e:
            print(f"Skipping patch_model: {type(e).__name__}: {e}")
        model.eval()

    prompt_path = cfg.get("prompt", "prompts/prompt_qwen36_angular2.json")
    PROMPT_TEMPLATE = refactx.load_prompt(prompt_path)
    print(f"Loaded prompt from {prompt_path}")

    experiment_name = cfg.get("experiment_name")
    if experiment_name is None:
        experiment_name = f'{os.path.basename(cfg["dataset"])}.{os.path.basename(cfg.get("model_config", cfg["model_name"]))}.{os.path.basename(cfg["index_config"])}'

    output_file = cfg.get("output")
    if output_file is None:
        os.makedirs(cfg.get("log_dir", "."), exist_ok=True)
        output_file = os.path.join(cfg.get("log_dir", "."), f'{experiment_name}.out')

    question_key = cfg.get("question_key", "question")
    options_key = cfg.get("options_key")
    choices_key = cfg.get("choices_key")
    prompt_length = tokenizer(refactx.apply_prompt_template(tokenizer, PROMPT_TEMPLATE, "question"),
                    return_tensors='pt', padding=False)['input_ids'].shape[1]


    print("Loading index...")
    load_dotenv()
    if cfg.get("kg"):
        # graph-backed spans: only entity names are indexed (refactx/graph_span.py);
        # the fact trie is not needed
        cfg.setdefault("index_path", "kg")
    index_path = cfg.get("index_path") or os.getenv("BASE_INDEX_PATH")
    assert index_path is not None, 'ERROR: index must be provided via config index_path or BASE_INDEX_PATH environment variable.'

    if cfg.get("kg"):
        from refactx.index import DictIndex
        index = DictIndex()  # unused: facts come from the graph
        index.rootkey = -100
    else:
        tablename = cfg.get("tablename", None)
        assert tablename or 'tablename' in index_path or os.path.isfile(index_path), 'tablename must be provided in config or as part of index filename'

        if tablename:
            separator = '&' if '?' in index_path else '?'
            index_path = f'{index_path}{separator}tablename={tablename}'

        # index_tokenizer: the tokenizer the index was built with ("auto" = read it
        # from the pickle metadata). If it differs from the model's, the index is
        # walked in bytes (refactx/bytewalk.py): one index serves every tokenizer.
        index_tokenizer = tokenizer
        index_tok_name = cfg.get("index_tokenizer")
        if index_tok_name == "auto":
            assert index_path.endswith(".pkl"), 'index_tokenizer "auto" needs a .pkl index; give the tokenizer name instead'
            import pickle
            with open(index_path.split("?")[0], "rb") as fd:
                index_tok_name = pickle.load(fd).get("tokenizer_name")
        if index_tok_name and index_tok_name != getattr(tokenizer, "name_or_path", None):
            index_tokenizer = AutoTokenizer.from_pretrained(index_tok_name)
            if index_tokenizer.get_vocab() == tokenizer.get_vocab():
                index_tokenizer = tokenizer  # same vocabulary: no walk needed

        index_kwargs = {}
        if index_path.startswith(("http://", "https://")):
            index_kwargs["rootcert"] = cfg.get("http_rootcert")
        elif not index_path.startswith(("postgres://", "postgresql://")):
            index_kwargs["tokenizer"] = index_tokenizer
        index = refactx.load_index(index_path, **index_kwargs)
        index.set_tokenizer(index_tokenizer)
        if cfg.get("index_rules"):
            # Derived relations (e.g. inverses) applied in memory; see refactx/rules.py.
            from refactx.rules import build_rules_index
            rules_cfg = cfg["index_rules"]
            index = build_rules_index(index, rules_cfg["triples"], rules_cfg["rules"], index_tokenizer,
                                      fact_format=cfg.get("fact_format", "angle"))
        if index_tokenizer is not tokenizer:
            from refactx.bytewalk import ByteWalkIndex
            index = ByteWalkIndex(index, index_tokenizer, tokenizer)
            print(f"Byte-walking an index built with {index_tok_name} using {tokenizer.name_or_path} tokens")

    if tokenizer.pad_token is None:
        # e.g. Llama 3: no pad token; padding is only used for batching.
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id

    generation_config = cfg.get("generation_config", {})
    # Qwen tokenizers commonly define pad_token_id already, so do not use
    # its presence as a proxy for whether eos_token_id was configured. The v3
    # notebook explicitly supplies EOS; without it, generation can continue
    # normally after a constrained fact and emit stray text/punctuation.
    generation_config.setdefault('pad_token_id', pad_token_id)
    generation_config.setdefault('eos_token_id', eos_token_id)
    # KV cache must stay on: without it generation is ~2.7x slower.
    generation_config.setdefault('use_cache', True)
    cfg['generation_config'] = generation_config

    if backend == "llama_cpp":
        # stop on the tokenizer eos plus the model's generation_config eos list
        # (e.g. Gemma's <turn|>), minus "not_stop_tokens": tokens that only pause
        # for a tool result (Gemma's <|tool_response>), which ReFactX never waits for
        from transformers import GenerationConfig
        llama_stop_ids = {eos_token_id}
        try:
            extra = GenerationConfig.from_pretrained(cfg["model_name"]).eos_token_id
            llama_stop_ids |= set(extra if isinstance(extra, list) else [extra] if extra is not None else [])
        except OSError:
            pass
        llama_stop_ids -= {tokenizer.convert_tokens_to_ids(t) for t in cfg.get("not_stop_tokens", [])}
        print("stop tokens:", tokenizer.convert_ids_to_tokens(sorted(llama_stop_ids)))

    metadata = {**cfg, 'date': get_utc_date_and_time(), 'prompt_length': prompt_length}

    if cfg.get("data_files"):
        dataset = load_dataset(
            cfg["dataset"],
            data_files=cfg["data_files"],
            split=cfg.get("dataset_split", "train"),
        )
    else:
        dataset = load_dataset(
            cfg["dataset"],
            cfg.get("dataset_config", None),
            revision=cfg.get("dataset_revision", None),
            split=cfg.get("dataset_split", "train"),
        )

    sample_index_file = cfg.get("sample_index_file", None)
    if sample_index_file is not None:
        with open(sample_index_file) as fd:
            sample_ids = json.load(fd)
        assert isinstance(sample_ids, list), 'sample_index_file must contain a JSON list of ids.'
        id_key = cfg.get("id_key", "id")
        id_to_indices = {}
        if "." not in id_key:
            # Read only the id column: iterating rows materialises every sample (slow).
            id_values = dataset[id_key]
        else:
            id_values = [get_field(sample, id_key) for sample in dataset]
        for i, value in enumerate(id_values):
            id_to_indices.setdefault(str(value), []).append(i)
        missing = [sid for sid in sample_ids if str(sid) not in id_to_indices]
        assert not missing, f'ids from sample_index_file not found in dataset: {missing[:10]}'
        selected_indices = [idx for sid in sample_ids for idx in id_to_indices[str(sid)]]
        dataset = dataset.select(selected_indices)
        print(f'Selected {len(dataset)} samples from sample_index_file ({sample_index_file}).')

    n = cfg.get("n", None)
    if n is not None:
        dataset = dataset.select(range(min(n, len(dataset))))
        print(f'Limited dataset to first {n} samples.')

    if cfg.get("continue", False):
        output_file, dataset_start_from = logrotate(output_file, len(dataset), metadata)
    else:
        output_file, dataset_start_from = logrotate(output_file)
    print('Output file:', output_file)

    if cfg.get("wandb", False):
        print('Logging in wandb.')
        time.sleep(5)

    assert os.path.isfile(output_file) or dataset_start_from == 0

    if dataset_start_from > 0:
        output_file_mode = 'a'
        dataset = dataset.select(range(dataset_start_from, len(dataset)))
    else:
        output_file_mode = 'w'

    with open(output_file, output_file_mode) as output_fd:
        if dataset_start_from == 0:
            output_fd.write(json.dumps(metadata) + '\n')

        if cfg.get("wandb", False):
            import wandb
            wandb.init(
                project=experiment_name,
                config=metadata,
                name=f"{experiment_name}_{get_utc_date_and_time()}",
            )

        if index.rootkey >= 0 and index.rootkey <= max(tokenizer.vocab.values()):
            print(f'WARNING: rootkey ({index.rootkey}) could interfere with model tokens (if using postgres index)')


        # own_beam: ReFactX beam loop with one state per beam (refactx/beam.py).
        # Processor states are then single-beam; beams are handled by the loop.
        own_beam = bool(cfg.get("own_beam", False)) and not cfg.get("unconstrained_generation", False)
        proc_beams = 1 if own_beam else cfg.get('num_beams', 1)

        if cfg.get("unconstrained_generation", False):
            logits_processor_list = LogitsProcessorList([])
            constrained_processor = None
        else:
            logits_processor_list = get_constrained_logits_processor(
                tokenizer,
                index,
                num_beams=proc_beams,
                num_batches=cfg.get('batch_size', 1),
                sentinel=cfg.get('sentinel', True),
                fact_pattern=cfg.get('fact_pattern', '<fact>'),
                count_pattern=cfg.get('count_pattern', '<count>'),
                eot=cfg.get('fact_eot', '</fact>\n'),
                avoid_duplicates=cfg.get('avoid_duplicates', True),
                max_tool_calls=cfg.get('max_tool_calls'),
                fact_format=cfg.get('fact_format', 'angle'),
                **({'abbrev': True} if cfg.get('fact_abbrev') else {}),
                **({'exhausted_relations': False} if cfg.get('fact_exhausted_relations') is False else {}),
            )
            constrained_processor = logits_processor_list[0]
            if cfg.get("kg"):
                # `...` spans read from a graph; the decoder renders the syntax (refactx/graph_span.py)
                from refactx.graph_span import GraphSpanGeneration, SpanResources, span_trigger_ids
                from refactx.kg_backend import Neo4jKQA, kqa_inverse_relations
                kg_cfg = dict(cfg["kg"])
                span_args = kg_cfg.pop("span", {})
                tags = kg_cfg.pop("tags", None)  # e.g. {"<ent>": "</ent>", "<fact>": "</fact>"}
                rules = kg_cfg.pop("inverse_rules", None)
                inverse = kqa_inverse_relations(rules["triples"], rules["rules"]) if rules else set()
                kg = Neo4jKQA(inverse_relations=inverse, **kg_cfg)
                resources = SpanResources(kg, tokenizer)
                constrained_processor.clear_patterns()
                if tags:
                    # explicit tags open and close the spans; same syntax inside
                    for opener, closer in tags.items():
                        constrained_processor.add_pattern(
                            opener, GraphSpanGeneration, bridge=True,
                            resources=resources.with_close(closer, lead_space=True), **span_args)
                    print(f"graph spans: {len(resources.labels):,} names, {len(inverse)} inverse relations, "
                          f"tags {tags}, {span_args}")
                else:
                    triggers, blocked = span_trigger_ids(resources)
                    constrained_processor.add_pattern("`", GraphSpanGeneration, trigger_ids=triggers,
                                                      resources=resources, **span_args)
                    constrained_processor.block_in_free_text(blocked)
                    print(f"graph spans: {len(resources.labels):,} names, {len(inverse)} inverse relations, "
                          f"{len(triggers)} opening tokens, {span_args}")
            elif cfg.get("fact_format") == "tick":
                # one-line code spans: `Title`, `T1 | T2`, `S -- r --> O ; r2 --> O2`, `S -- r --> #`
                from refactx.tick import (TickSpanGeneration, tick_free_block_ids, tick_label_index,
                                          tick_qualifier_index, tick_trigger_ids)
                triples_path = cfg["index_rules"]["triples"]
                label_index, _labels = tick_label_index(triples_path, tokenizer)
                tick_args = dict(cfg.get("tick", {}))
                constrained_processor.clear_patterns()
                constrained_processor.add_pattern(
                    "`", TickSpanGeneration, trigger_ids=tick_trigger_ids(tokenizer),
                    index=index, label_index=label_index,
                    qual_index=tick_qualifier_index(triples_path, tokenizer), **tick_args)
                constrained_processor.block_in_free_text(tick_free_block_ids(tokenizer))
                print(f"tick spans: {len(_labels):,} titles, {tick_args}")
            if cfg.get("max_sentinel_streak"):
                # after N <fact> calls in a row that found only "no further records",
                # no more <fact>: the model has to answer (or use another tool)
                constrained_processor.cap_pattern("sentinel_streak", cfg["max_sentinel_streak"],
                                                  ["<", " <", "\n<"], "fact")
            if cfg.get("entity_list"):
                # <ent> E1; E2; ... </ent>: titles of KB entities, no repetition (refactx/entities.py)
                from refactx.entities import EntityListGeneration, Neo4jEntityLookup, build_name_index
                el = dict(cfg["entity_list"])
                pattern = el.pop("pattern", "<ent>")
                gen_args = {k: el.pop(k) for k in ("max_items", "sentinel", "one_name", "max_lists") if k in el}
                label_index = build_name_index(Neo4jEntityLookup(**el).labels(), tokenizer, terminator=";")
                constrained_processor.add_pattern(pattern, EntityListGeneration,
                                                  label_index=label_index, **gen_args)
                if gen_args.get("max_lists", 4) is not None:  # no more <ent> after the cap
                    constrained_processor.cap_pattern("ent_lists", gen_args.get("max_lists", 4),
                                                      ["<", " <", "\n<"], "ent")
                print(f"Entity list {pattern}: {el} {gen_args}")
            if cfg.get("entity_lookup"):
                # <ent> Name -> list of KB entities with that name (refactx/entities.py)
                from refactx.entities import (EntityLookupGeneration, Neo4jEntityLookup,
                                              build_name_index)
                el = dict(cfg["entity_lookup"])
                pattern = el.pop("pattern", "<ent>")
                lookup = Neo4jEntityLookup(**el)
                name_index = build_name_index(lookup.names(), tokenizer)
                constrained_processor.add_pattern(pattern, EntityLookupGeneration,
                                                  name_index=name_index, lookup=lookup)
                print(f"Entity lookup {pattern}: {el}")

        def collate_fn(batch):
            return {key: [d[key] for d in batch] for key in batch[0]}

        dataloader = DataLoader(
            dataset,
            batch_size=cfg.get('batch_size', 1),
            sampler=cfg.get('sampler', None),
            collate_fn=collate_fn,
        )

        model.eval()

        macro_evaluation = {
            "precision": [],
            "recall": [],
            "f1": [],
            "correct": [],
            "dont_know": []
        }

        with torch.no_grad():
            first_inputs = None

            for batch_number, batch in enumerate(tqdm(dataloader)):
                if cfg.get("debug", False):
                    print(f'\nBatch {batch_number}:')
                    for q in batch:
                        print(q)

                questions = [get_field(dataset_sample, question_key) for dataset_sample in dataset.select(
                    range(batch_number * cfg.get('batch_size', 1), min((batch_number + 1) * cfg.get('batch_size', 1), len(dataset))))]
                if options_key:
                    options = [get_field(dataset_sample, options_key) for dataset_sample in dataset.select(
                        range(batch_number * cfg.get('batch_size', 1), min((batch_number + 1) * cfg.get('batch_size', 1), len(dataset))))]
                    questions = [q + "\n\nOptions:\n" + "\n".join(f"{k}: {v}" for k, v in o.items()) for q, o in zip(questions, options)]
                if choices_key:
                    choices = [get_field(dataset_sample, choices_key) for dataset_sample in dataset.select(
                        range(batch_number * cfg.get('batch_size', 1), min((batch_number + 1) * cfg.get('batch_size', 1), len(dataset))))]
                    questions = [q + "\n\nChoices:\n" + "\n".join(f"- {c}" for c in cs) for q, cs in zip(questions, choices)]

                prompted_batch = [
                    refactx.apply_prompt_template(
                        tokenizer,
                        PROMPT_TEMPLATE,
                        q,
                        enable_thinking=cfg.get("thinking", False)
                    ) for q in questions]
                # Optional assistant prefix (e.g. "<answer>\n") forces the answer block
                # for base models that do not emit tags. Unset = no change.
                assistant_prefix = cfg.get("assistant_prefix") or ""
                if assistant_prefix:
                    prompted_batch = [p + assistant_prefix for p in prompted_batch]

                # "add_special_tokens": false avoids a second BOS when the chat template
                # already writes one (default true, as in all earlier runs).
                batch_inputs = tokenizer(prompted_batch, return_tensors="pt", padding=True,
                                         add_special_tokens=cfg.get("add_special_tokens", True)).to(model.device)

                if constrained_processor is not None:
                    # Keep the processor object stable; only reset its mutable
                    # per-request states. The helper also handles a short final
                    # batch by resizing and restoring the registered patterns.
                    constrained_processor.reset_states(
                        num_beams=proc_beams,
                        num_batches=len(questions),
                    )
                    if cfg.get("thinking_end_pattern"):
                        # facts retrieved while reasoning may be retrieved again in the
                        # answer: the duplicate cache is cleared when reasoning ends.
                        # Matched like the state does: last tokens, lowercase, no spaces.
                        end = "".join(cfg["thinking_end_pattern"].split()).lower()
                        for batch_states in refactx.get_constrained_states().states:
                            for st in batch_states:
                                st.thinking_end_pattern = end

                if first_inputs is None:
                    first_inputs = batch_inputs

                _t_gen = time.perf_counter()
                if own_beam:
                    from refactx.beam import constrained_beam_search
                    assert batch_inputs.input_ids.shape[0] == 1, 'own_beam requires batch_size 1'
                    prompt_ids = batch_inputs.input_ids[0].tolist()
                    gen, best_state, hit_max = constrained_beam_search(
                        model, constrained_processor, prompt_ids,
                        num_beams=int(cfg.get('num_beams')),
                        max_new_tokens=generation_config.get('max_new_tokens', 1024),
                        eos_id=eos_token_id,
                        length_penalty=float(cfg.get('length_penalty', 1.0)),
                    )
                    refactx.get_constrained_states().states[0][0] = best_state
                    seq = prompt_ids + gen + ([] if hit_max else [eos_token_id])
                    output = torch.tensor([seq], device=batch_inputs.input_ids.device)
                elif backend == "llama_cpp":
                    prompt_ids = batch_inputs.input_ids[0].tolist()
                    llama_processors = list(logits_processor_list or [])
                    if cfg.get("stop_only_after"):  # e.g. "</answer>"
                        from refactx.llamacpp_backend import StopOnlyAfter
                        llama_processors.append(StopOnlyAfter(
                            tokenizer, cfg["stop_only_after"], llama_stop_ids, len(prompt_ids)))
                    gen = model.generate(
                        prompt_ids,
                        logits_processor=llama_processors,
                        **{**generation_config, "eos_token_id": sorted(llama_stop_ids)},
                    )
                    if gen and gen[-1] in llama_stop_ids:
                        gen[-1] = eos_token_id  # e.g. Gemma's <turn|>: cut where eos is cut below
                    output = torch.tensor([prompt_ids + gen])
                else:
                    output = model.generate(
                        **batch_inputs,
                        logits_processor=logits_processor_list,
                        **generation_config,
                    )
                _gen_seconds = time.perf_counter() - _t_gen

                if not cfg.get("unconstrained_generation", False) and not own_beam:
                    refactx.get_constrained_states().beam_permutation()

                for i, (question, output_i) in enumerate(zip(questions, output)):
                    input_sample = {k: batch[k][i] for k in batch}
                    input_sample[cfg.get('answer_key', 'answer')] = get_field(input_sample, cfg.get('answer_key', 'answer'))
                    state = (refactx.get_constrained_states()[i, 0]
                             if not cfg.get("unconstrained_generation", False)
                             else None)

                    start_idx = len(batch_inputs.input_ids[0])

                    new_tokens_generated = 0
                    end_idx = start_idx
                    for token in output_i[start_idx:]:
                        if token == pad_token_id:
                            break
                        if token == eos_token_id and end_idx == start_idx:
                            # for removing imend, eos and padding tokens
                            end_idx = start_idx + new_tokens_generated
                            break
                        new_tokens_generated += 1
                    if end_idx == start_idx:
                        end_idx = start_idx + new_tokens_generated
                    reached_max_tokens = bool(
                        output_i[start_idx:].shape[0] == generation_config.get('max_new_tokens')
                        and output_i[-1] != pad_token_id
                    )

                    full_prediction = assistant_prefix + tokenizer.decode(output_i[start_idx:end_idx])
                    prediction = refactx.get_answer(full_prediction)
                    prediction_complete = bool(prediction)

                    # calculate metrics p r f1
                    precision, recall, f1, correct, dont_know = calculate_metrics(prediction, input_sample, answer_key=cfg.get('answer_key', 'answer'))
                    macro_evaluation["precision"].append(precision)
                    macro_evaluation["recall"].append(recall)
                    macro_evaluation["f1"].append(f1)
                    macro_evaluation["correct"].append(correct)
                    macro_evaluation["dont_know"].append(dont_know)

                    sample = dict(
                        input_sample=input_sample,
                        gt_answer=input_sample.get(cfg.get('answer_key', 'answer'), None),
                        question=question,
                        answer_complete=prediction_complete,
                        prediction=prediction,
                        full_prediction=full_prediction,
                        prompt=tokenizer.decode(output_i[:start_idx]),
                        full_sample=tokenizer.decode(output_i),
                        triples=(list(map(tokenizer.decode, state.generated_triples))
                                 if state is not None else []),
                        new_tokens_generated=new_tokens_generated,
                        generation_seconds=_gen_seconds,
                        reached_max_tokens=reached_max_tokens,
                        evaluation={
                            "precision": precision,
                            "recall": recall,
                            "f1": f1,
                            "correct": correct,
                            "dont_know": dont_know
                        }
                    )

                    output_fd.write(json.dumps(sample) + '\n')

                    if cfg.get("wandb", False):
                        wandb.log(sample)

                if flush_output:
                    output_fd.flush()

            macro_precision = sum(macro_evaluation["precision"]) / len(macro_evaluation["precision"]) if macro_evaluation["precision"] else 0
            macro_recall = sum(macro_evaluation["recall"]) / len(macro_evaluation["recall"]) if macro_evaluation["recall"] else 0
            macro_f1 = sum(macro_evaluation["f1"]) / len(macro_evaluation["f1"]) if macro_evaluation["f1"] else 0
            macro_correct_accuracy = sum(macro_evaluation["correct"]) / len(macro_evaluation["correct"]) if macro_evaluation["correct"] else 0
            macro_dont_know = sum(macro_evaluation["dont_know"]) / len(macro_evaluation["dont_know"]) if macro_evaluation["dont_know"] else 0

            macro_answered_precision = 0
            macro_answered_recall = 0
            macro_answered_f1 = 0
            macro_answered_accuracy = 0

            answered_question_num = 0
            for p, r, f1, correct, dont_know in zip(macro_evaluation["precision"], macro_evaluation["recall"], macro_evaluation["f1"], macro_evaluation["correct"], macro_evaluation["dont_know"]):
                if not dont_know:
                    answered_question_num += 1
                    macro_answered_precision += p
                    macro_answered_recall += r
                    macro_answered_f1 += f1
                    macro_answered_accuracy += correct

            macro_answered_precision /= answered_question_num if answered_question_num > 0 else 0
            macro_answered_recall /= answered_question_num if answered_question_num > 0 else 0
            macro_answered_f1 /= answered_question_num if answered_question_num > 0 else 0
            macro_answered_accuracy /= answered_question_num if answered_question_num > 0 else 0

            macro_metrics = {
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "macro_correct_accuracy": macro_correct_accuracy,
                "macro_dont_know": macro_dont_know,
                "macro_answered_precision": macro_answered_precision,
                "macro_answered_recall": macro_answered_recall,
                "macro_answered_f1": macro_answered_f1,
                "macro_answered_accuracy": macro_answered_accuracy
            }

            output_fd.write(json.dumps(macro_metrics) + '\n')

            if cfg.get("wandb", False):
                wandb.log(macro_metrics)

if __name__ == "__main__":
    main()
