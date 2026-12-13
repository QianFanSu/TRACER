# TRACER

Topology-guided retrieval and constraint-grounded execution repair for knowledge graph question answering.

## Install and configure

Use Python 3.10 and install the dependencies:

```bash
pip install -r requirements.txt
```

Prepare a local copy of [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) and a Freebase SPARQL service. BGE uses CUDA when available. The full embedding weights and KG dump are external dependencies. The included `src/schema.json` supplies the ontology metadata required for CVT-aware query decomposition.

Set your own credentials, service addresses, and model directory:

```bash
export TRACER_API_KEY="YOUR_API_KEY"
export TRACER_API_BASE="YOUR_MODEL_API_BASE"
export FREEBASE_SPARQL_URL="YOUR_SPARQL_ENDPOINT"
export TRACER_BGE_MODEL="YOUR_LOCAL_BGE_DIRECTORY"
export PYTHONHASHSEED=0
```

The model API must support OpenAI-compatible chat completions. The configured model is `deepseek-chat`; the base address is the path before `/chat/completions`. Credentials and service destinations are not embedded in the source.

## Run

Run TINC construction, Agent1, and Agent2/3 sequentially:

```bash
python run.py --dataset cwq --output outputs/cwq
```

Select `webqsp` or `grailqa` for the corresponding dataset. Individual stages are also available:

```bash
python run.py --dataset cwq --output outputs/cwq --stage tinc
python run.py --dataset cwq --output outputs/cwq --stage agent1
python run.py --dataset cwq --output outputs/cwq --stage agent3
```

Agent2 is called within Agent3's query-recovery process. The program processes questions in order in one process. It saves complete `TINC.json`, `Agent1.json`, `Agent3.json`, and `usage.json` files. To use a supplied TINC, copy it from `results/main/<dataset>/TINC.json` into the output directory and start at `--stage agent1`.

## Data

`data/cwq`, `data/webqsp`, and `data/grailqa` each contain `train.json` and `test.json`. The fixed CWQ subset is `data/cwq/test_1000.json`; select it with `--test` when needed. Test annotations include the answer aliases used for offline scoring. Inference selects only the question and permitted entity/query fields and never passes answer annotations to the agents.

CWQ uses 27,639 training questions and 3,531 evaluation questions; WebQSP uses 3,098 and 1,639. GrailQA uses the study's 3,799-question training source and fixed 1,000-question evaluation set. CWQ/WebQSP retain the supplied SPARQL-based entity/role input; GrailQA supplies entity IDs only.

## Evaluate

One scorer serves all three datasets:

```bash
python evaluate.py --dataset cwq --predictions results/main/cwq/Agent3.json
python evaluate.py --dataset webqsp --predictions results/main/webqsp/Agent3.json
python evaluate.py --dataset grailqa --predictions results/main/grailqa/Agent3.json
python evaluate.py --dataset cwq --test data/cwq/test_1000.json --predictions results/ablation/full/Agent3.json --mask-fallback
```

Evaluation reports Hits@1 and F1 using the paper's CoG-style matching, dataset-specific answer handling, and empty-prediction correction. `--mask-fallback` sets fallback answers to empty while keeping all questions in the denominator. The no-fallback ablation is evaluated this way from the full output.

## Code and results

* `src/tinc.py`: training-only TINC construction.
* `src/agent1.py`: question analysis, example retrieval, and graph probing.
* `src/agent2.py`: query generation, identifier checks, and automatic relation alignment.
* `src/agent3.py`: execution, semantic checking, diagnostic repair, and fallback.
* `src/evidence.py`: SPARQL decomposition, execution evidence, and the semantic judge.
* `src/kg.py`: KG queries and entity/relation operations.
* `src/api.py`: model requests and per-question usage accounting.
* `src/utils.py`: runtime paths, embedding access, and token totals.

`results/main` contains the three dataset runs. `results/ablation` contains the full CWQ1k run and the seven single-component ablations: TINC, concept cues, graph probing, grounding lock, semantic alignment, execution diagnosis, and backward semantic checking. `results/iterations` contains the 1+1 through 8+1 round settings. A family-level `Agent1.json` is shared by its corresponding conditions; conditions with different Agent1 outputs provide their own file. CWQ experiments use the TINC supplied under `results/main/cwq`.

Every Agent file contains the complete set of question records, rather than execution shards. `usage.json` reports input/output/total tokens and calls for Agent1, Agent2/3, and their sum, including shared Agent1 usage.

Dataset sources: [ComplexWebQuestions](https://www.tau-nlp.sites.tau.ac.il/compwebq), [WebQuestionsSP](https://www.microsoft.com/en-us/download/details.aspx?id=52763), and [GrailQA](https://dki-lab.github.io/GrailQA/). Dataset-derived files retain upstream terms; GrailQA data is CC BY-SA 4.0. [Freebase](https://developers.google.com/freebase) data retains CC BY 2.5 attribution. Scoring follows the CoG-derived functions and alias annotations used for the paper.
