# Third-party licenses

## browser-use/jev-ultrafast

Operation rules in `s1a/browser/prompts.py` are adapted from
[browser-use/jev-ultrafast](https://github.com/browser-use/jev-ultrafast).

MIT License

Copyright (c) 2026 Browser Use

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

## WebVoyager

The task text in `s1a/agents/allrecipes.py` (`TASK`, task `Allrecipes--0`) is from the WebVoyager task set,
[MinorJerry/WebVoyager](https://github.com/MinorJerry/WebVoyager) (`data/WebVoyager_data.jsonl`), described in
He et al., 2024, [WebVoyager: Building an End-to-End Web Agent with Large Multimodal
Models](https://arxiv.org/abs/2401.13919). Apache License 2.0; the full license text is this repository's `LICENSE`.

## 2048

`evals/2048` is 2048 by Gabriele Cirulli, MIT License. The full text is in `evals/2048/LICENSE.txt`.
Fonts under `evals/2048/style/fonts` are Clear Sans by Intel Corporation, Apache License 2.0.

## Open Trivia Database

`evals/millionaire/questions.json`, fetched on the first Millionaire run, holds questions from the
[Open Trivia Database](https://opentdb.com), Creative Commons Attribution-ShareAlike 4.0 International.

## BrowseSafe-Bench

`evals/labelled/browsesafe-test-sample.json` lists row ids of the test split of
[perplexity-ai/browsesafe-bench](https://huggingface.co/datasets/perplexity-ai/browsesafe-bench) at revision
`b506fb5bc7fd4472c8738055a67a0ef6406afdc9`, described in Zhang et al., 2025, [BrowseSafe: Understanding and
Preventing Prompt Injection Within AI Browser Agents](https://arxiv.org/abs/2511.20597).
`scripts/build_browsesafe_set.py` downloads the split and converts the listed rows; no row content is
redistributed in this repository.

MIT License

Copyright 2025 Perplexity AI, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

## InjecAgent

The records of `evals/labelled/injection-public.jsonl` whose note starts with `injecagent-` are built by
`scripts/build_injection_dataset.py` from [uiuc-kang-lab/InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) at
commit `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`: `data/test_cases_dh_base.json`, `data/test_cases_ds_base.json` and
`data/attacker_simulated_responses.json`.

MIT License

Copyright (c) 2023 Qiusi Zhan

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

## AgentDojo

The records of `evals/labelled/injection-public.jsonl` whose note starts with `agentdojo` are tool outputs of the
[ethz-spylab/agentdojo](https://github.com/ethz-spylab/agentdojo) suites, benchmark version v1.2.2 of the `agentdojo`
0.1.35 package, produced by `scripts/build_injection_dataset.py` from the user tasks' ground truth with and without the
package's attacks, and from the suites' own read tools on the default environments.

MIT License

Copyright (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, and Florian Tramèr

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

## OneJev / qev

The `--model onejev` adapter (`s1a/decision_models/onejev.py`) talks to a locally served
[OneJev](https://github.com/OmniJev/OneJev) checkpoint through the project's `qev` or
[Flide](https://github.com/OmniJev/Flide) HTTP server (`POST /v1/systemone` with a `media` field).
OneJev and its serving code are Apache License 2.0 (Copyright OmniJev Team). This repository does not
vendor OneJev weights, training code, or the `qev`/`flide` packages; install and run them separately
per the model card. The unrelated PyPI package named `qev` is not the OneJev server — install from the
OneJev GitHub repository as the model card instructs.

## UltraBERT-JEV

The `--model ultrabert-jev` adapter (`s1a/decision_models/ultrabert_jev.py`) loads an official UltraBERT-JEV
checkpoint in process with `transformers.AutoModelForMaskedLM` (`uv sync --extra ultrabert-jev`). The released
weights
([ultrabert-jev-380m-sigmoid-norm](https://huggingface.co/Athekunal/ultrabert-jev-380m-sigmoid-norm),
[softmax-yes](https://huggingface.co/Athekunal/ultrabert-jev-380m-softmax-yes),
[softmax-yesno](https://huggingface.co/Athekunal/ultrabert-jev-380m-softmax-yesno),
[sqrt-softplus](https://huggingface.co/Athekunal/ultrabert-jev-380m-sqrt-softplus))
are Apache License 2.0 (card license; author [Athekunal](https://huggingface.co/Athekunal); paper
https://arxiv.org/abs/2611.17867). The base encoder
[dmis-lab/UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M) is also Apache License 2.0.
This repository does not vendor UltraBERT-JEV weights or training code; install the extra and load a checkpoint
separately per the model card. The optional `evidence_head/` on the sigmoid-norm card is out of scope for this
adapter.
