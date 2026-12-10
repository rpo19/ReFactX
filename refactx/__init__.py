from refactx.index import load_index, populate_postgres_index, RoutedIndex
from refactx.prompt_base import PROMPT_TEMPLATE
import json
import yaml

def apply_prompt_template(tokenizer, prompt_template=PROMPT_TEMPLATE, question=None, **kwargs):
    if question is None:
        # only prompt for caching
        return tokenizer.apply_chat_template(prompt_template, tokenize=False, add_generation_prompt=True, **kwargs)
    else:
        question_w_role = {'role':'user', 'content': question}
        return tokenizer.apply_chat_template(prompt_template + [question_w_role], tokenize=False, add_generation_prompt=True, **kwargs)

def get_constrained_logits_processor(
    tokenizer, index, num_beams=1, num_batches=1, return_list=True,
    sentinel=True, **kwargs
):
    """Build constrained fact/count generation.

    The exhausted-retrieval sentinel (``<no further records>``) is on by
    default; pass ``sentinel=False`` to disable it.
    """
    from refactx.generate import get_constrained_logits_processor as _base
    return _base(
        tokenizer,
        index,
        num_beams=num_beams,
        num_batches=num_batches,
        return_list=return_list,
        sentinel=sentinel,
        **kwargs,
    )

def get_count_branches_logits_processor(tokenizer, kb_index, **kwargs):
    import warnings
    warnings.warn(
        "get_count_branches_logits_processor is deprecated. Use "
        "processor.add_pattern('<count>', CountBranchesGeneration, kb_index=kb_index) "
        "instead.", DeprecationWarning, stacklevel=2)
    from refactx.count_branches import CountBranchesLogitsProcessor
    return CountBranchesLogitsProcessor(tokenizer, kb_index, **kwargs)

def patch_model(model):
    from refactx.generate import patch_model as _base
    return _base(model)

def get_constrained_states():
    from refactx.generate import CONSTRAINED_STATES
    return CONSTRAINED_STATES

def _read_version_from_pyproject():
	try:
		import toml
		from pathlib import Path
		p = Path(__file__).resolve().parents[1] / 'pyproject.toml'
		data = toml.load(p)
		# PEP 621 field
		version = data.get('project', {}).get('version')
		if version:
			return version
	except Exception:
		pass
	return '0.0.0'

def get_answer(full_answer):
    """The JSON list after ``<answer>``: on the next line (``<answer>\n[...]``) or on
    the same line (``<answer>[...]</answer>``, as few-shot models often write it)."""
    answer = None
    idx = full_answer.find("<answer>")
    if idx < 0:
        return answer
    rest = full_answer[idx + len("<answer>"):].lstrip(" \t")
    if rest.startswith("\n"):
        rest = rest[1:]
    answer_raw = rest.split("\n")[0].split("</answer>")[0]
    try:
        answer = json.loads(answer_raw.strip())
    except json.decoder.JSONDecodeError:
        pass
    return answer

def load_prompt(path):
    """Load a JSON/YAML chat-message list or a plain-text system prompt."""
    with open(path, encoding="utf-8") as f:
        content = f.read()

    path_lower = str(path).lower()
    if path_lower.endswith(".json"):
        prompt = json.loads(content)
        if not isinstance(prompt, list):
            raise ValueError("JSON prompt must be a list of chat messages")
        return prompt
    if path_lower.endswith((".yml", ".yaml")):
        prompt = yaml.safe_load(content)
        if not isinstance(prompt, list):
            raise ValueError("YAML prompt must be a list of chat messages")
        return prompt
    return [{"role": "system", "content": content}]

__version__ = _read_version_from_pyproject()

__all__ = [load_index, populate_postgres_index, RoutedIndex, apply_prompt_template, load_prompt, get_constrained_logits_processor, get_count_branches_logits_processor, patch_model, get_constrained_states]
