"""Generation script — run on GPU machine (B200/A100 등).

vLLM의 guided decoding 백엔드로 XGrammar를 사용해 powl_schema.json을 강제한다.
조건 2개 x 테스트셋 30개 x K=4 샘플 생성:
  (a) unconstrained : 일반 디코딩 (JSON 출력을 프롬프트로만 요청)
  (b) xgrammar      : guided_json으로 스키마 강제

설치:  pip install vllm  (vllm>=0.6.x 는 xgrammar 백엔드 내장)
실행:  python generate_vllm.py --model Qwen/Qwen3-4B-Instruct-2507
출력:  outputs/{condition}/{test_id}_{k}.json
"""
import argparse, json, os, glob

PROMPT = """You are a process modeling expert. Convert the process description below into a POWL model encoded as JSON.

POWL semantics:
- {{"type":"activity","label":"<name>"}} : a task (use the EXACT activity names given)
- {{"type":"silent"}} : invisible step (e.g., skip branch in a choice)
- {{"type":"xor","children":[...]}} : exclusive choice (>=2 children)
- {{"type":"loop","body":...,"redo":...}} : execute body, then either exit or do redo and repeat body
- {{"type":"partial_order","nodes":[...],"edges":[[i,j],...]}} : edge [i,j] means nodes[i] must complete before nodes[j]; unconnected nodes are concurrent. Edges must be acyclic (use loop for repetition).

DESCRIPTION: {description}
ACTIVITIES (use these exactly, all of them, no extras): {activities}

Respond with a single JSON object: {{"root": <node>}}. No other text."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="pmodel-collection/models/textual_descriptions")
    ap.add_argument("--test-ids", default="test_ids.json")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    schema = json.load(open("powl_schema.json"))
    test_ids = json.load(open(args.test_ids))
    llm = LLM(model=args.model, guided_decoding_backend="xgrammar")

    conditions = {
        "unconstrained": SamplingParams(temperature=0.7, max_tokens=args.max_tokens, n=args.k),
        "xgrammar": SamplingParams(temperature=0.7, max_tokens=args.max_tokens, n=args.k,
                                   guided_decoding=GuidedDecodingParams(json=schema)),
    }

    for cond, sp in conditions.items():
        os.makedirs(f"outputs/{cond}", exist_ok=True)
        prompts = []
        for tid in test_ids:
            d = json.load(open(f"{args.data}/{tid}.json"))
            prompts.append(PROMPT.format(description=d["description"],
                                         activities=", ".join(d["activities"])))
        results = llm.generate(prompts, sp)
        for tid, res in zip(test_ids, results):
            for k, out in enumerate(res.outputs):
                with open(f"outputs/{cond}/{tid}_{k}.json", "w") as f:
                    f.write(out.text)
        print(f"[{cond}] done: {len(test_ids)} prompts x {args.k} samples")


if __name__ == "__main__":
    main()
