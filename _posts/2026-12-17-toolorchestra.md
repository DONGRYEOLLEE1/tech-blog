---
layout: post
title: ToolOrchestra - Elevating Intelligence via Efficient Model and Tool Orchestration [2025]
subtitle: 
tags: [paper-review]
categories: PaperReview
use_math: true
comments: true
published: true
---

> Paper: [https://arxiv.org/abs/2511.21689](https://arxiv.org/abs/2511.21689)  
> Hongjin Su, Shizhe Diao 외 (NVIDIA, University of Hong Kong), 2025.11

큰 모델 하나에 검색·코드 실행 도구를 붙이는 대신, 8B짜리 작은 모델이 "어떤 도구와 어떤 모델을 언제 부를지"만 결정하도록 RL로 학습시킨 논문임. 여기서 도구에는 web search 같은 일반 도구뿐 아니라 GPT-5, Claude Opus 4.1, Qwen2.5-Math 같은 다른 LLM도 들어감. 결과적으로 HLE에서 GPT-5(35.1)보다 높은 37.1을 기록하면서 2.5배 효율적이라는 게 저자들의 핵심 주장임. HLE와 FRAMES 평균 비용으로 보면 GPT-5의 약 30%를 씀.

## Introduction

Humanity's Last Exam(HLE) 같은 어려운 agentic task는 frontier 모델로도 점수가 낮고, 풀려고 하면 비용이 많이 듦. 도구 사용(tool use)이 이 한계를 넘는 유력한 방법이지만, 지금까지의 tool-use agent 연구는 대부분 **강한 모델 하나에 web search, calculator 같은 utility tool을 붙이는 구조**였음.

저자들은 사람이 어려운 문제를 풀 때 전문가나 더 정교한 시스템을 불러 쓰듯, 모델도 자기보다 똑똑한 모델을 "도구"로 부를 수 있어야 한다고 봄. 이를 **orchestration paradigm**이라 부르고, 중심에 있는 orchestrator 모델이 과제를 잘게 나눠 적절한 도구(모델 포함)에 맡기는 composite system을 제안함. 도구마다 성능과 비용이 다르기 때문에, orchestrator는 정답률과 비용, 그리고 사용자가 원하는 도구 선호까지 함께 고려해야 함.

가장 쉬운 구현은 기성 LLM에 프롬프트로 orchestrator 역할을 시키는 것인데, 저자들의 pilot study에서 이 방식은 편향이 심했음.

![프롬프트로 orchestrator 역할을 맡긴 GPT-5와 Qwen3-8B, RL로 학습한 Orchestrator-8B가 GPT-5, GPT-5-mini, Qwen3-32B, Qwen2.5-Coder-32B를 호출한 비율 막대그래프](/img/ToolOrchestra/figure2.png)

논문 Figure 3. HLE 300문제에서 각 orchestrator가 네 모델을 호출한 비율임. GPT-5에게 맡기면 66%를 GPT-5-mini에, 32%를 GPT-5에 보내 자기 계열 모델만 거의 씀(GPT-5 계열 합계 98%). Qwen3-8B는 반대로 73%를 GPT-5에 넘김. 즉 프롬프팅만으로는 (1) 자기와 같은 계열 모델을 과하게 쓰거나 (2) 비용과 상관없이 가장 강한 모델로 몰리는 문제가 생김. 같은 조건에서 RL로 학습한 Orchestrator-8B는 33/33/27/6%로 훨씬 고르게 나눠 씀.

그래서 저자들은 orchestration을 프롬프팅이 아닌 **별도의 학습 문제**로 다뤄야 한다고 결론 내리고, 작은 모델을 end-to-end RL로 학습시키는 ToolOrchestra를 제안함.

**이 논문의 novel한 점**

- **LLM을 도구로 다루는 orchestration 학습**: 기존 tool-use RL이 search, code interpreter처럼 같은 입력에 같은 결과를 내는(deterministic) 도구만 다뤘다면, 여기서는 자기보다 약하거나 강한 LLM(specialized, generalist)까지 같은 JSON 인터페이스의 도구로 묶고, 8B 모델이 이를 multi-turn으로 조합하도록 학습함.
- **정답률 너머의 reward 설계**: outcome reward에 더해 비용(달러), latency(실제 경과 시간), 사용자 도구 선호를 하나의 preference vector로 묶은 reward를 씀. 같은 모델이 "정확도 우선", "비용 우선", "로컬 도구만" 같은 지시에 맞춰 정책을 바꿀 수 있음.
- **ToolScale**: 10개 도메인에서 DB, tool API, 과제, 정답 행동을 LLM으로 자동 합성한 검증 가능한 multi-turn tool-use 데이터셋(과제 4,063개).
- **결과**: Orchestrator-8B가 HLE 37.1 / FRAMES 76.3 / $$\tau^2$$-Bench 80.2로 GPT-5, Claude Opus 4.1 기반 시스템을 모두 앞서면서 HLE·FRAMES 평균 비용은 9.2센트로 GPT-5(basic tools, 30.2센트)의 약 30%임. 학습 때 보지 못한 모델·가격 설정에서도 우위가 유지됨.

## Related Work

Tool learning 초기 연구(Toolformer, ToolLLM 등)는 GPT-4가 만든 도구 사용 대화 같은 라벨 데이터로 SFT를 했음. 이후 도구 사용을 sequential decision making으로 보고 RL로 최적화하는 흐름(WebGPT, Search-R1, ToRL, ToolRL, Nemotron-Research-Tool-N1 등)이 주류가 됐고, 그 위에 deep research agent나 SmolAgents, OWL 같은 범용 agent 프레임워크가 쌓였음. 다만 이 연구들은 주로 **정답률**에 집중했고, 도구는 대부분 search나 code interpreter 같은 utility에 머물렀음.

효율성과 제어 가능성 쪽에서는 Self Divide-and-Conquer, SMART처럼 프롬프트로 도구 호출을 줄이는 방법과, response length나 과제 난이도를 보조 reward로 넣는 RL 방법이 있었음. 저자들이 가장 가깝다고 꼽은 OTC는 불필요한 도구 호출에 패널티를 줘서 정확도를 유지하며 호출 수를 줄였음. ToolOrchestra는 호출 수를 줄이는 데서 나아가 **여러 모델과 도구를 multi-turn으로 조합하는 결정 자체를** 정답률·비용·선호를 함께 보는 RL로 학습함. 논문에서 다루지는 않지만, FrugalGPT나 RouteLLM 같은 LLM routing 연구와 비교하면 차이가 더 분명함. routing은 질의마다 모델 하나를 고르는 데 그치는 반면, 여기서는 한 과제 안에서 여러 모델과 도구를 번갈아 부름.

## Method

### 문제 정의

Multi-turn tool-use 과제를 MDP로 정의함. 사용자 지시 $$u$$와 도구별 선호 $$p_a \in [0,1]$$가 주어지고, orchestrator는 매 step마다 지금까지의 history $$h_k = (u, o_0, a_0, \ldots, o_k)$$를 보고 행동(도구 호출) $$a_k \sim \pi_\theta(a_k \mid h_k)$$를 고름. 각 행동에는 비용 $$c_i$$, latency $$l_i$$, 선호 $$p_{a_i}$$가 붙음. 목표는 정답 reward $$r(\tau)$$와 선호 합 $$\sum p_{a_i}$$는 키우고, 비용 합 $$\sum c_i$$와 latency 합 $$\sum l_i$$는 줄이는 것임.

Rollout은 reasoning(CoT) → tool call → tool response를 반복하는 구조이고, 환경이 종료 신호를 주거나 최대 50 turn에 도달하면 끝남.

### Orchestrator-8B와 도구 구성

![User의 질의와 선호를 받은 Orchestrator가 Reasoning, Tool Calling, Tool Response를 반복하며 Basic Tools, Specialized LLMs, Generalist LLMs를 호출하고, 결과에 Outcome, Efficiency, Preference reward를 주는 RL 루프 구조도](/img/ToolOrchestra/figure1.png)

논문 Figure 2. 전체 구조임. 사용자가 "K(1000,1000)의 Alon-Tarsi number는?"이라는 질문과 "가능하면 비용 효율적으로"라는 선호를 주면, orchestrator는 먼저 local search로 개념 정의를 찾고, 이어서 GPT-5에 상한 추정을 맡기는 식으로 도구를 번갈아 부름. 각 도구 옆의 💰 개수가 비용 등급이고, 최종 답에 대한 outcome·efficiency·preference reward가 RL로 다시 orchestrator를 업데이트함.

Orchestrator는 **Qwen3-8B**를 backbone으로 학습한 모델임. 도구는 세 종류로 나뉨.

- **Basic tools**: web search(Tavily API), local search(Qwen3-Embedding-8B로 만든 Faiss index), Python code interpreter, 그리고 `get_flight_status` 같은 도메인 함수
- **Specialized LLMs**: code writer(GPT-5, GPT-5-mini, Qwen2.5-Coder-32B), math model(Qwen2.5-Math-72B, Qwen2.5-Math-7B)
- **Generalist LLMs**: GPT-5, GPT-5-mini, Llama-3.3-70B-Instruct, Qwen3-32B

모든 도구는 이름, 설명, 타입이 붙은 파라미터 스키마를 가진 JSON 객체 하나로 통일됨. LLM을 도구로 쓸 때 문제는 "이 모델이 무엇을 잘하는지"를 설명으로 적어 줘야 한다는 점인데, 저자들은 (1) 학습 과제 10개를 뽑아 (2) 해당 LLM이 푼 trajectory를 얻고 (3) 다른 LLM이 과제, trajectory, 성공 여부를 보고 모델 설명을 쓰게 함. 예를 들어 Qwen3-32B는 "수학·과학 추론은 강하지만 화학 명명법이나 InChI 출력은 약하고, function call 파라미터를 가끔 틀림" 같은 설명을 받음.

### Reward 설계

세 종류의 reward를 씀.

**Outcome reward**: 과제를 풀었으면 1, 아니면 0. 정답 비교는 GPT-5 judge로 함.

$$
r_{\text{outcome}}(\tau) = \begin{cases} 1 & \text{if solved}(\tau) \\ 0 & \text{otherwise} \end{cases}
$$

**Efficiency reward**: $$r_{\text{compute}}(\tau) = -\text{Cost}(\tau)$$, $$r_{\text{latency}}(\tau) = -\text{Clock}(\tau)$$. 여기서 $$\text{Cost}(\tau)$$는 trajectory의 달러 비용, $$\text{Clock}(\tau)$$는 걸린 시간임. 오픈소스 모델과 API 모델의 연산량을 같은 단위로 비교하기 위해, 입력·출력 토큰을 third-party API 가격표 기준 달러로 환산함.

**Preference reward**: trajectory마다 도구별 호출 횟수와 위의 세 reward를 이어 붙인 벡터를 만듦.

$$
M^\tau = [m^\tau_{t_1}, \ldots, m^\tau_{t_n}, r_{\text{outcome}}(\tau), r_{\text{compute}}(\tau), r_{\text{latency}}(\tau)]
$$

각 원소를 rollout batch 안에서 min-max 정규화한 뒤($$M^\tau_{\text{normalized}}$$), 사용자 preference vector $$P = [p_{t_1}, \ldots, p_{t_n}, p_{\text{outcome}}, p_{\text{compute}}, p_{\text{latency}}]$$와 내적한 값이 최종 reward가 됨.

$$
R(\tau) = \begin{cases} M^\tau_{\text{normalized}} \cdot P & \text{if } r_{\text{outcome}}(\tau) \\ 0 & \text{otherwise} \end{cases}
$$

중요한 점은 **틀린 trajectory는 비용이 아무리 낮아도 0점**이라는 것임. 정답을 맞힌 trajectory 안에서만 "더 싸게, 더 빠르게, 원하는 도구로" 푼 쪽이 높은 점수를 받음. 예를 들어 $$p_{\text{outcome}}=1, p_{\text{compute}}=0$$이면 비용은 무시하고 정확도만 최적화하라는 뜻이 됨.

### 학습 절차

알고리즘은 GRPO임. 과제 하나에 대해 여러 trajectory를 뽑고, 그룹 안에서 reward를 정규화해 advantage를 구함.

$$
A(\tau) = \frac{R(\tau) - \text{mean}_{\tau \in T} R(\tau)}{\text{std}_{\tau \in T} R(\tau)}
$$

Agent RL에서 KL loss가 폭주하는 걸 막기 위해 세 가지 필터를 둠. (1) batch 내 reward 표준편차가 0.1 미만이면 학습 신호가 약하다고 보고 제외(homogeneity filtering), (2) tool call 형식이 틀린 샘플 제외, (3) 유효한 답을 내지 못한 샘플 제외.

학습 설정은 learning rate 1e-6, 최대 입력 24,000 토큰, 최대 생성 8,000 토큰, training batch 16, rollout batch 8, H100 16장임. 데이터는 GeneralThought-430K와 아래의 합성 데이터를 섞어 씀.

### ToolScale: 데이터 합성

![도메인에서 LLM이 DB 스키마와 엔트리, tool API를 만들고, 샘플링한 도구로 intent를 뽑은 뒤 DB 행과 intent를 결합해 과제 후보를 만들고 여러 번 진화시켜 task instruction과 gold action을 얻는 ToolScale 합성 파이프라인](/img/ToolOrchestra/figure3.png)

논문 Figure 4. 영화 예매 도메인을 예로 든 합성 과정임. LLM이 먼저 `bookings` 같은 DB 스키마와 엔트리, `cancel`, `refund` 같은 도구를 만들고(환경 시뮬레이션), 다음으로 도구를 샘플링해 "티켓 취소 후 환불" 같은 intent를 뽑음. DB의 특정 행과 intent를 결합해 과제를 만들고, 다른 LLM이 제약 조건을 추가해 과제를 여러 번 더 어렵게 만듦(evolving). 각 과제는 지시문, 정답 함수 호출 시퀀스, 풀이 중 반드시 언급해야 할 정보로 구성됨.

품질 관리를 위해 (1) 정답 함수 호출 실행이 에러 나는 과제, (2) LLM이 pass@8로도 못 푸는 과제, (3) 도구 없이도 풀리는 과제는 버림. 채점은 실행 후 DB 상태가 일치하는지, 필요한 정보를 언급했는지, 정답이 건드린 DB 엔트리를 똑같이 건드렸는지 세 조건을 모두 만족해야 정답으로 봄. 금융, 스포츠, 이커머스, 의료 등 10개 도메인에서 도메인당 도구 14–25개, 과제 247–622개가 만들어졌음.

여기에 두 가지 다양화가 더해짐.

- **사용자 선호 쌍**: LLM이 "사내 기밀이 있어서 API 호출은 피하고 로컬 모델과 검색을 쓰고 싶다" 같은 선호 지시문과 대응하는 preference vector를 만들고, 다른 LLM이 일관성을 검증함. 이 지시문을 과제에 붙여 학습·평가에 씀.
- **도구 구성과 가격 랜덤화**: 학습 instance마다 쓸 수 있는 도구의 부분집합과 가격표를 바꿔서, 특정 도구 조합이나 가격에 과적합하지 않게 함.

## Experiments

평가는 HLE(text-only subset), FRAMES(multi-hop factuality), $$\tau^2$$-Bench(대화형 function calling) 세 벤치마크에서 함. Baseline은 같은 LLM을 (1) 도구 없이, (2) basic tools만, (3) basic tools + specialized + generalist LLM 전체를 주고 프롬프트로 orchestrator를 시킨 세 설정임. 비용은 API 모델은 공식 가격, 오픈소스는 Together AI 가격으로 계산하고, temperature 0, 최대 50 turn으로 고정함.

### 메인 결과

![HLE, FRAMES, Tau2-Bench에서 Orchestrator-8B, GPT-5, Claude Opus 4.1, Qwen3-235B-A22B의 정확도 막대그래프. Orchestrator-8B가 HLE 37.1, FRAMES 76.3, Tau2-Bench 80.2로 세 벤치마크 모두 가장 높음](/img/ToolOrchestra/figure4.png)

논문 Figure 1. 세 벤치마크 모두 Orchestrator-8B가 가장 높음. 참고로 이 그림의 baseline 수치는 모델별로 가장 좋았던 설정을 가져온 것임(GPT-5는 basic tools, Claude Opus 4.1과 Qwen3-235B는 전체 도구 설정).

Table 1에서 주요 행만 뽑으면 아래와 같음. Cost(센트)와 Latency(분)는 HLE와 FRAMES 평균임.

| 도구 설정 | 모델 | HLE | FRAMES | τ²-Bench | Cost | Latency |
|---|---|---|---|---|---|---|
| 도구 없음 | GPT-5 | 23.4 | 66.3 | – | 6.2 | 4.1 |
| Basic tools | Claude Opus 4.1 | 19.8 | 63.5 | 46.0 | 76.2 | 32.5 |
| Basic tools | GPT-5 | 35.1 | 74.0 | 77.7 | 30.2 | 19.8 |
| 전체 도구 | Qwen3-8B | 30.6 | 68.9 | 72.3 | 27.6 | 18.3 |
| 전체 도구 | Qwen3-235B-A22B | 32.8 | 74.2 | 75.6 | 29.7 | 21.2 |
| 전체 도구 | Claude Opus 4.1 | 34.6 | 72.8 | 76.8 | 52.5 | 25.6 |
| 전체 도구 | GPT-5 | 21.2 | 57.5 | 62.3 | 17.8 | 13.6 |
| 전체 도구 | **Orchestrator-8B** | **37.1** | **76.3** | **80.2** | **9.2** | **8.2** |

몇 가지 읽을거리가 있음.

- 도구를 붙이면 대체로 좋아지지만 비용이 크게 늘어남. Claude Opus 4.1은 basic tools로 HLE 11.7 → 19.8이 됐지만 비용 2.8배, latency 4배가 됨.
- 전체 도구를 줬을 때 GPT-5는 오히려 35.1 → 21.2로 떨어짐. 앞의 pilot study처럼 GPT-5-mini로 일을 넘기는 편향 때문이라고 저자들은 설명함.
- 같은 backbone인 Qwen3-8B를 전체 도구와 함께 프롬프팅만 하면 HLE 30.6, 비용 27.6센트임. RL 학습 후에는 37.1, 9.2센트가 됨. 즉 같은 모델에서 **학습만으로 정확도는 6.5점 오르고 비용은 약 1/3로 줄었음**. 이 학습에는 RL 알고리즘뿐 아니라 합성 데이터와 도구·가격 랜덤화가 함께 들어감.

### 도구 호출 분석

![Qwen3-235B-A22B, Claude Opus 4.1, GPT-5, Orchestrator-8B가 orchestrator일 때 도구별 호출 비율 파이 차트. Claude는 GPT-5에 56.9%, GPT-5는 GPT-5-mini에 52.3%가 몰리고 Orchestrator-8B는 GPT-5 19.5%, GPT-5-mini 20.7%, Qwen-32B 15.9%, local search 22.0%로 고르게 분산됨](/img/ToolOrchestra/figure5.png)

논문 Figure 5. 세 벤치마크 평균 도구 호출 비율임. Claude Opus 4.1은 호출의 56.9%를 GPT-5에, Qwen3-235B는 42.2%를 GPT-5에 보내고, GPT-5는 52.3%를 GPT-5-mini에 보냄. Orchestrator-8B는 GPT-5(19.5%), GPT-5-mini(20.7%), Qwen3-32B(15.9%), local search(22.0%)에 고르게 나눠 씀. 과제 하나당 GPT-5 호출 횟수로 보면 Claude Opus 4.1과 Qwen3-235B가 6.2회인 반면 Orchestrator-8B는 1.6회임. 비싼 모델은 꼭 필요할 때만 부르고 나머지는 싼 모델과 검색으로 처리한다는 뜻임.

### 비용 대비 성능

![HLE 정확도와 비용의 관계 그래프. 최대 turn 수를 10, 20, 50, 100으로 늘릴 때 Orchestrator-8B 곡선이 GPT-5, Claude Opus 4.1, Qwen3-235B-A22B 곡선보다 모든 비용 구간에서 위에 있음](/img/ToolOrchestra/figure6.png)

논문 Figure 6. 최대 turn 수를 10, 20, 50, 100으로 바꿔 가며 비용과 HLE 정확도를 찍은 그래프임. 모든 모델이 turn을 늘리면 좋아지지만, Orchestrator-8B 곡선은 전 구간에서 다른 모델보다 위에 있음. 약 0.2달러의 비용으로 GPT-5가 0.6달러를 써서 얻는 정확도(약 36%)에 도달함.

### 일반화와 사용자 선호

**학습 때 보지 못한 모델**: query writer, code writer, math model, generalist를 학습 때 쓰지 않은 모델(Claude Opus 4.1, Claude Sonnet 4.1, o3-mini, GPT-4o, Codestral-22B, DeepSeek-Math-7B 등)로 바꿔 평가함. 다만 generalist로 쓴 Gemma-3-27B는 부록의 학습 도구 목록에도 있어서 완전히 처음 보는 모델은 아님. Orchestrator-8B는 HLE 22.0 / FRAMES 73.8 / $$\tau^2$$-Bench 48.8, 비용 34.8센트로, GPT-5(16.4 / 54.8 / 44.8, 81.3센트)와 Claude Opus 4.1(17.8 / 53.6 / 43.4, 102.4센트)보다 정확도는 높고 비용은 절반 이하임. 모델 설명만 보고 새 모델의 강약점을 파악해 쓸 수 있다는 근거로 제시됨.

**학습 때 보지 못한 가격표**: DeepInfra 가격 설정으로 바꿔도 36.9 / 76.6 / 80.4, 비용 7.5센트로 결과가 거의 그대로임.

**사용자 선호 반영**: 과제마다 선호 지시문을 붙이고, 선호 반영 정도를 reward로 계산한 평가에서 Orchestrator-8B는 HLE 46.7 / FRAMES 68.4 / $$\tau^2$$-Bench 79.5로, GPT-5(34.6 / 62.3 / 70.3)와 Claude Opus 4.1(40.2 / 63.4 / 73.5)보다 선호를 잘 따름.

## Conclusion

ToolOrchestra는 작은 모델에게 문제를 직접 다 풀게 하는 대신, 더 강한 모델과 도구에 일을 나눠 맡기는 판단을 RL로 가르침. 정답일 때만 비용·latency·선호를 반영하는 reward와, 도구 구성·가격을 랜덤화한 합성 데이터 덕분에 8B 모델이 frontier 모델 기반 시스템보다 높은 정확도를 약 1/3 비용으로 냄.

읽으면서 짚어 둘 점도 있음.

- "8B 모델이 GPT-5를 이겼다"기보다 "8B 모델이 GPT-5를 적게, 잘 불러서 이겼다"에 가까움. Orchestrator 혼자서는 이 성능이 나오지 않고, 비용 9.2센트에도 GPT-5 호출 비용이 포함돼 있음. 그래서 오히려 실용적임. 비싼 모델은 그대로 두고 앞단의 작은 orchestrator만 학습해도 비용을 크게 줄일 수 있음.
- Baseline은 모두 프롬프팅으로 만든 orchestrator임. 전체 도구를 준 GPT-5가 21.2로 떨어진 것처럼 프롬프트 설계에 따라 baseline이 약해졌을 가능성이 있고, OTC나 routing 계열처럼 학습된 방법과의 직접 비교는 없음.
- HLE는 text-only subset 기준이라 GPT-5 공식 수치(전체 set)와 바로 비교하긴 어렵고, outcome 판정도 GPT-5 judge에 의존함.
- 선호 반영 평가의 지표는 Qwen3-8B 실행 결과를 기준 벡터로 삼아 저자들이 정의한 것이라, 다른 연구와 비교 가능한 표준 지표는 아님.

실제 agent 시스템에서도 정답일 때만 비용 항을 반영하는 reward와 도구 구성·가격 랜덤화는 바로 따라 해 볼 수 있는 방식임.
