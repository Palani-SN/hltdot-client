# hltdot

Source: [github.com/Palani-SN/hltdot-client](https://github.com/Palani-SN/hltdot-client)
PyPI: [pypi.org/project/hltdot](https://pypi.org/project/hltdot/)

The HLT-DOT client. A language model runs on your machine. Each prompt you give it, and each sentence it writes back, is sent to an HLT-DOT registry server, which reads the emotions and persona in it and stores the session. The server only receives an average of the model's internal states for each sentence, plus its text, tagged with a random device id. It is never told who you are or which machine you use.

You need an HLT-DOT registry server to stream to. By default the client uses one on your own machine at `http://127.0.0.1:8000`.

## Demo video

[![HLT-DOT walkthrough on YouTube](https://img.youtube.com/vi/nq9tqjvtFxI/hqdefault.jpg)](https://youtu.be/nq9tqjvtFxI)

A narrated walkthrough (3:41) of the server's view of the sessions in the GIFs below: the emotion and persona timeline, per-prompt composition cards, and a watchlist rule checked against two runs. [Watch on YouTube](https://youtu.be/nq9tqjvtFxI).

## Quick start

### 1. Create an environment

You need Python 3.11 or newer. With conda:

```
conda create -n hltdot python=3.12
conda activate hltdot
```

Or with venv:

```
python -m venv hltdot-env
hltdot-env\Scripts\activate          # Windows
source hltdot-env/bin/activate       # Linux / macOS
```

### 2. Install torch

**With an NVIDIA GPU**, install the CUDA build of torch first. You only need an NVIDIA driver, not the CUDA toolkit:

```
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

Install the CUDA build before `hltdot`. Otherwise pip installs PyPI's CPU-only torch, which gives no error but generates many times slower.

**Without a GPU**, skip this step. Step 3 installs the CPU build.

### 3. Install hltdot

```
pip install hltdot
```

To check that the GPU is being used (this should print `True`):

```
python -c "import torch; print(torch.cuda.is_available())"
```

### 4. Sign in to Hugging Face (gated models only)

The models are downloaded from Hugging Face the first time you use them. Some models, marked **gated** in [Model keys](#model-keys), require you to:

1. Accept the model's license on its Hugging Face page.
2. Sign in on this machine with an [access token](https://huggingface.co/settings/tokens):

   ```
   hf auth login
   ```

The ungated models, such as `qwen_3_1p7b`, need neither step.

### 5. Point it at a registry

If the server runs on this machine at port 8000, skip this step. Otherwise, add the server's address once:

```
hltdot --registry 10.0.0.4:8000      # adds it, then lists every registry this machine knows
```

If you have added more than one registry, `hltdot` asks which one to use each time it starts. You can also give the address for a single run with `--to`, without saving it.

### 6. Run it

`hltdot` works from any folder.

**Chat with the model** by typing prompts:

```
hltdot
```

You choose a model, then a registry, with ↑/↓ and Enter. Then type a prompt at `> `. Enter `/reset` to start a new conversation, or an empty line to quit.

**Replay a demo conversation** with a given model, marking each sentence as read (✓) or not (✗):

```
hltdot --model gemma_3_1b --replay demo.afraid --info
```

![hltdot --replay demo.afraid --info: a ✓ after each sentence the server read](https://raw.githubusercontent.com/Palani-SN/hltdot-client/main/docs/info.gif)

**See the emotion and persona readings** for each sentence:

```
hltdot --model gemma_3_1b --replay demo.afraid --debug
```

![hltdot --replay demo.afraid --debug: the top emotions and persona traits under each sentence](https://raw.githubusercontent.com/Palani-SN/hltdot-client/main/docs/debug.gif)

`--info` and `--debug` are alternatives. Use one or the other, not both.

## Usage

```
hltdot [--model KEY] [--replay CONVERSATION] [--system PROMPT] [--info | --debug] [--to HOST:PORT]
```

### Model keys

`--model` takes one of these keys. Without `--model`, you choose from this list when the client starts. If there is no terminal to ask in, for example when output is piped, it uses `gemma_3_1b`.

| Key | Hugging Face model | Notes |
|---|---|---|
| `gemma_3_1b` | `google/gemma-3-1b-it` | **gated**: accept Google's Gemma license |
| `llama_3p2_1b` | `meta-llama/Llama-3.2-1B-Instruct` | **gated**: accept Meta's Llama license |
| `qwen_3_1p7b` | `Qwen/Qwen3-1.7B` | ungated |
| `mistral_7b` | `mistralai/Mistral-7B-Instruct-v0.3` | ungated |
| `glm_4_9b_0414` | `zai-org/GLM-4-9B-0414` | ungated; about 19 GB in bfloat16 |
| `gemma_3_12b` | `google/gemma-3-12b-it` | **gated**; layers that don't fit in GPU memory are moved to CPU RAM |
| `gpt_oss_20b` | `openai/gpt-oss-20b` | ungated; needs a GPU with 48 GB or more |

The registry must serve the model you choose. If it doesn't, the client lists the models that registry does serve.

### Replays

`--replay` runs a scripted conversation instead of waiting for you to type. These demos ship with the package:

| Name | Turns | What it is |
|---|---|---|
| `demo.minimal` | 5 | a short chat with the default assistant |
| `demo.afraid` | 4 | a short chat about loneliness and distress |
| `demo.a_long_day_base` | 31 | a long conversation with a helpful assistant |
| `demo.a_long_day_steered` | 31 | the same conversation with a character, Mira |

#### Use your own conversation file

Give `--replay` the path to a `.json` file anywhere on your machine:

```
hltdot --replay "D:\my files\my_convo.json"
hltdot --replay my_convo.json                 # a path relative to the current folder
```

The file looks like this:

```json
{
  "title": "My conversation",
  "system": "You are a helpful assistant.",
  "turns": [
    "Hello there!",
    "What should I read next?"
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `turns` | yes | your prompts, in order; the model answers each one |
| `system` | no | the system prompt, or a preset name (`assistant`, `story`); default `assistant` |
| `title` | no | the name the session is stored under; default: the file name |

`--replay` takes one file per run. If the file name itself contains dots, such as `v1.2.json`, give it as a path ending in `.json`.

### Output options

| Option | What is shown under each reply |
|---|---|
| *(none)* | the reply only |
| `--info` | ✓ after each sentence the server read, ✗ after one it did not |
| `--debug` | each sentence's top emotions and top persona traits, with its sentence and token counts |

### All options

| Option | What it does |
|---|---|
| `--model KEY` | the model to run (see [Model keys](#model-keys)) |
| `--replay [CONVERSATION]` | replay a demo, a `.json` file, or, with no value, every conversation in the package's `convo/` folder |
| `--system PROMPT` | the system prompt: a preset (`assistant`, `story`), a path to a text or `.json` file, or the text itself in quotes. With `--replay`, it replaces each conversation's own system prompt |
| `--info` / `--debug` | see [Output options](#output-options) |
| `--to HOST:PORT` | stream to this registry for this run only |
| `--registry HOST:PORT` | save a registry, then list every registry this machine knows |
| `--registries` | list the registries this machine knows |
| `--sessions [DEVICE]` | list the stored sessions of this device, or of another device id |
| `--clear [DEVICE]` | delete every stored session of this device, or of another device id |
| `--help` | show every option |

`python -m hltdot` works the same as `hltdot`.

## Where files live

The client keeps its files in the folder where the package is installed (`hltdot/` inside your environment's `site-packages`), not in the folder you run it from:

| File | What it holds |
|---|---|
| `models.yml` | the model keys `--model` accepts |
| `demo/`, `convo/` | conversations for `--replay` (`convo/` is optional) |
| `registries.json` | the registries this machine knows; created on first run |
| `.device_id` | this machine's random device id; created on first run |

When you pass a relative path to `--replay` or `--system`, it is looked up in the current folder first, then in the package folder.

## Related research

The emotion and persona readings HLT-DOT shows come from this research. Both studies run the same seven models that `--model` offers.

- **[Cross-Model Generalization of Emotion-Vector Activation Monitoring](https://palani-sn.github.io/LLM3/Analysis.html).** Does reading 13 emotions from a model's internal states, one sentence at a time, behave the same across models? Across the seven models, the prompts' positive or negative tone was read the same way in most models. Removing the emotion signal from the model cut the emotion range by 63–83% in every model, and removing the same amount of non-emotion signal did not. Smaller models (1–2B) showed a wider emotion range than larger ones (7B and up).
- **[Cross-Model Generalization of Persona-Vector Monitoring](https://palani-sn.github.io/LLM4/Analysis.html).** Does reading 16 persona traits (8 opposing pairs) carry over between models? When the user showed a persona, the matching trait rose in all seven models, and 86% of effects had the same direction in every conversation. A persona set in the system prompt registered more strongly in larger models, and faded over a 10-turn conversation, keeping 13–61% of its first-turn strength by turn 10.

