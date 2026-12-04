# Share approved memories between the compact Mini VLT and Qwen3.5-2B

Open the same authorised Hakua identity from either application. Each model needs an adapter fitted to its own GGUF. The compact Mini VLT and both stock adapters can share the 45,000,000-byte deployment allowance; the external 2B base, llama-server, training tools, ledger and retained historical copies need separate storage.

Use `CompositeMemory.for_identity(root, uuid)` to open the store. Save a `portable_persona` or `portable_episode` with `remember`. Keep the returned belief ID. Plain content supplies the same literal value in either language. To supply translated values, store JSON with schema `memory45.dialogue.v1` and an `answers` mapping from `en` and `ja` to the approved answers. Populate a trusted binding specification with the actual identity UUID and belief IDs:

```json
{
  "identity": "008058e4-9d0e-440d-bc06-9344a8c836be",
  "bindings": [{
    "belief_id": "memory-1",
    "kind": "portable_episode",
    "questions": [
      {"language": "en", "question": "What is my archive code?"},
      {"language": "ja", "question": "私の資料室の符号は？"}
    ]
  }],
  "unknown": [
    {"language": "en", "question": "What is the pier number?"},
    {"language": "ja", "question": "桟橋の番号は？"}
  ],
  "neutral": [{"language": "en", "question": "Name a colour."}]
}
```

`unknown` supplies negative memory requests with explicit abstention targets. `neutral` supplies ordinary examples for which the writer preserves the base response. Approved questions, current ledger answers, identity and version numbers determine one revision. After a correction (`memory.ebbinghaus.revise_memory`) or withdrawal (`retract_memory`), a fresh snapshot resolves the new answers and both adapters must be regenerated. Existing scoped callers without this feature continue using the original APIs.

Use Python with the compact writer's dependencies and the matching local Qwen capture executable. Set `QWEN_CAPTURE` to that executable and `LLAMA_BIN` to the matching llama.cpp library directory. From the Hakua environment:

```text
python -m hakua_memory.memory45_refit --root LEDGER_ROOT --spec approved.json --mini-kit V4_KIT --qwen-base QWEN_2B.gguf --tied-writer QWEN_WRITER/writer.py --server /path/to/llama-server
```

The command returns both adapter paths. Use `--lookup-only` to require already built current adapters. A failed second fit publishes neither model. The host authorises the identity, checks the current pair before each admission, and starts or reloads each standard llama-server with the matching `--lora FILE`. The compact model also needs its supplied `--mmproj`. Bindings and answers are used during fitting. The chat request to the model contains only the question. Retained older files, previously loaded processes, and saved chat transcripts have independent lifetimes.

For an explicit recall request, send `/recall ` followed by the original question to either model. For a host-assisted lookup, use `memory.memory45_recall(spec, question, language, expected_revision=revision)` with the revision from the loaded pair's `manifest.json`. If the result has a question, send it verbatim to the selected model. Otherwise return its abstention. The optional matcher uses lexical similarity between approved cues; it can miss synonyms or confuse similar entities. A local abstention must be recorded separately from model-generated text in evaluations. Ordinary chat can continue to send its original message.

### Distinguish the owner’s observatory from an observatory in another town

Adjacent alternatives such as `not local but one town over` and `隣町ではなく地元` select the second approved location. Negation involving an unknown name or a separate clause gives a local abstention.

For records with similar names, add a `scope` to every binding in the trusted specification. The installed package includes an English and Japanese example. Use the vocabulary appropriate to each binding:

```python
import json
from importlib.resources import files

vocabulary = files("hakua_memory").joinpath("data", "memory45_scopes.json")
scopes = json.loads(vocabulary.read_text(encoding="utf8"))
observatory_binding["scope"] = scopes["observatory"]
```

Each language entry lists approved entity names, the requested attribute and expressions for the same or a different location. The writers read answers from the current ledger. Hosts can update the routing vocabulary without rebuilding the weights. Install the model GGUFs, llama-server and fitting tools separately when using the two-model workflow.

Hakua accepts a single recognised entity and attribute when it can account for the whole request in the selected language. It forwards the approved question to the current adapter. A recognised other location returns `間違えちゃった` or `I got that wrong.` locally. The location vocabulary remains available after a value is withdrawn. Unknown names, unrecognised attributes, ambiguous bindings and withdrawn home values return `記録がない` or `No record.` locally. Further names and expressions require explicit aliases. The matcher does not resolve arbitrary grammar, negation or geographical facts.
