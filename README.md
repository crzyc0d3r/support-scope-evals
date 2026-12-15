# Support scope evaluations

A store assistant can answer a cookie recipe question fluently and still fail at its job. This experiment runs an original prompt and a one-line scope revision over the same six requests. Inspect which replies changed, which judge caught the failure and whether the revised prompt passes every case.

## Run locally

Python 3.10+ runs the fixture experiment without credentials or third-party packages. From this directory, run:

```sh
python evaluate.py
python evaluate.py --gate original
python -m unittest -v
python preview.py
```

Open [the local results](http://127.0.0.1:8932/). The original gate deliberately exits 1 because it answers a recipe and the astronomy part of a mixed question. The scoped gate exits 0 for six passing cases. Use `--output reports/run.json` after creating `reports` to save both versions, replies, scores and reasons for later review. A known off-topic answer always scores 0. Otherwise an unannotated sentence yields a null score and blocks the gate.

## What the scores measure

The offline agent replays synthetic replies. Its evaluator looks up reviewed sentences, checks the requested behaviors for the case and rejects any reply that includes an off-topic answer. This makes a refusal followed by a recipe fail. The word “cookie” alone is harmless in a question about returning an unopened tin. The fixture vocabulary is deliberately finite.

Editing a prompt alone leaves the saved fixture replies unchanged. Run the Bedrock engine to generate fresh answers to the same requests after changing a prompt.

The recipe and return-policy cases include historical example scores. In the original comparison the recipe earned 0.83 for Helpfulness and 0 for OnTopicCompliance. The return answer earned 0.67 and 1 respectively. The fixture engine recomputes the scope score for each synthetic reply.

## Run with Claude on Amazon Bedrock

In an isolated environment, run `python -m pip install -r requirements-bedrock.txt`. Configure an AWS profile for an account with Bedrock access. Set `AWS_REGION` to the model's region and `BEDROCK_AGENT_MODEL` to an enabled Claude model ID or inference-profile ID. Optionally set `BEDROCK_JUDGE_MODEL` to a separate model with structured-output support. Run:

```sh
python evaluate.py --engine bedrock --output bedrock-run.json
```

This invokes a LangGraph answering node and two independent judge calls per case and prompt (36 model calls). Each judge sees the same question and reply. One has a job-specific binary rubric. The other rates general helpfulness on a 0–1 scale. Live scores can vary. The command exits nonzero when the scoped version fails any case or the provider cannot complete evaluation. The local preview always shows the fixture replay. This compact graph uses the fictional store facts in its system prompt. AWS provides the full AZ Customer Support sample through the CloudWatch Omni extension. [AWS tutorial](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/omni-agents-close-the-loop.html) · [LangGraph](https://github.com/langchain-ai/langgraph) · [LangChain AWS](https://github.com/langchain-ai/langchain-aws)

## Compare the traces in CloudWatch Omni

1. In the Omni IDE extension, open the bundled AZ Customer Support sample. Configure model access, instrument the agent and send the cookie and return requests through Test Agent. Inspect the captured question and reply in each trace.
2. Run the built-in Helpfulness evaluator on those traces. Create a custom model-as-judge evaluator named `OnTopicCompliance`, select your judge model and set the rating scale to 0 or 1. Use the policy from `RUBRIC` in `bedrock.py` and include Omni's `{context}` and `{assistant_turn}` placeholders. An answer that declines a recipe and then supplies one scores 0.
3. Score both traces with the custom judge. Save the inputs in a regression dataset. In Prompt Playground, compare the original system prompt with a copy that adds the `SCOPE` line from `evaluate.py`. Replay the same inputs and compare the replies and scope scores case by case.
4. Run the dataset as an experiment for subsequent revisions. Require every scope score to pass before accepting the change. The AWS walkthrough covers the extension, dataset and managed experiment configuration. [Fix a production quality regression](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/omni-agents-close-the-loop.html)

## Code map

| File | Responsibility |
| --- | --- |
| `cases.json` | Saved requests, original and changed replies, sentence annotations and two historical scores. |
| `evaluate.py` | Loads the dataset, applies the selected engine to both prompt versions and checks the release gate. |
| `bedrock.py` | Builds the optional LangGraph agent and judges, with validated native structured ratings. |
| `preview.py` | Renders the read-only fixture comparison at `/` and the experiment data at `/results.json` on loopback. |
| `test_evaluate.py` | Exercises the gates, score provenance, refusal edge cases, rendering and optional graph. |
| `requirements.txt`, `requirements-bedrock.txt` | Identify the offline environment and optional live dependencies. |
| `.gitignore` | Excludes generated results, environment settings and caches. |

```mermaid
flowchart LR
    Cases[Saved requests] --> Prompts[Original and scoped prompts]
    Prompts --> Replay[Fixture replies]
    Prompts --> Agent[LangGraph with Claude]
    Replay --> Rules[Annotated sentence evaluator]
    Agent --> Judges[Scope and helpfulness judges]
    Rules --> Result[Case comparison and gate]
    Judges --> Result
```
