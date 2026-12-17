---
layout: post
title: "작은 reranker로 이모티콘 추천 품질 두 배 높이기"
subtitle: "LLM으로 문장을 합성하고 84,000쌍을 채점해 1.49억 파라미터 reranker를 학습했다. 미리 고정한 test 문장 250개에서 P@1은 33.6%에서 67.6%로 올랐다. 채점은 사람이 아니라 LLM judge가 했다"
date: 2026-12-17 10:00:00 +0900
permalink: /research/emoticon-reranker/
canonical_url: https://dongryeollee1.github.io/research/emoticon-reranker/
lang: ko
tags: [Reranking, Retrieval, Recommendation, LLM, Distillation, LoRA, Synthetic Data, Benchmark, research]
categories: Research
use_math: false
comments: true
published: true
excerpt: "메신저의 이모티콘 추천은 빨랐지만 1위 이미지가 자주 어긋났다. 어울리는 이미지는 대개 상위 8장 안에 있었고 순서가 문제였다. LLM으로 문장을 합성하고 문장마다 이미지 30장을 채점해 작은 reranker를 학습하자, LLM judge의 blind 평가에서 P@1이 33.6%에서 67.6%로 올랐다. 선행 연구, 데이터 파이프라인, loss와 학습 과정, 실패한 시도까지 정리했다."
---

두 사람이 함께 쓰는 셀프호스팅 워크스페이스를 만들어 쓰고 있다. 앞선 글에서는 여기에 붙인 AI 에이전트의 [지연](/research/agent-latency-harness/)과 [기억](/research/agent-memory-recall/)을 다뤘다. 이번 글의 대상은 같은 워크스페이스의 메신저에 있는 이모티콘 추천이다. 글을 쓰다가 입력이 잠시 멈추면 가장 어울리는 이모티콘 한 장을 입력창 위에 띄우고, 그 이미지를 누르면 추천 8장을 격자로 보여 준다. 이 메신저에 등록된 이모티콘은 34장이라, 추천은 34장 가운데 8장을 고르는 일이다.

속도는 충분히 빨랐다. 운영 요청 61건에서 서버 처리 시간의 중앙값은 81ms였다. 문제는 품질이었다. 사용자가 가장 먼저 보는 1위 이미지가 문장과 어울리지 않는 일이 잦았다.

그래서 추천 순서를 다시 정하는 작은 reranker를 학습하고, 미리 고정한 test set으로 baseline과 비교했다. 1절은 문제를 찾은 과정과 선행 연구, 2절은 데이터를 합성하고 채점해 모델을 학습한 과정이다. 3–4절은 평가 설계와 결과, 5–6절은 해석과 한계, 7절은 결론과 다음 단계다.

## TL;DR {#tldr}

- test 문장 250개에서 P@1(1위 이미지가 문장에 어울린 비율)이 **33.6%에서 67.6%로** 올랐다. 차이는 +34.0%p, 95% CI는 [+27.2, +40.8], p < 0.00001이다. 채점은 LLM judge가 맡았고, 어느 방식이 고른 이미지인지는 알려 주지 않았다.
- 병목은 retrieval보다 ranking에 있었다. baseline에서는 1위 이미지가 어울린 비율(34%)과 8위 이미지가 어울린 비율(29%)이 거의 같았다.
- 이득은 두 부분으로 나뉜다. 이미지 caption을 검색에 더한 몫이 12.4%p, 그 위에 reranker를 얹은 몫이 21.6%p다. 뒤의 몫에는 cross-encoder 구조의 효과와 30장씩 매긴 label의 효과가 섞여 있다(5.1절).
- 학습은 supervised learning이다. LLM teacher가 문장과 이미지 84,000쌍(train 75,000, validation 9,000)에 매긴 점수를 label로 썼다. 문장 생성과 teacher의 채점에 든 API 비용은 $18.11이고, 학습은 8GB GPU 한 장에서 72분 걸렸다.
- 학습에 쓰지 않은 문장과 작가의 이미지에서도 이득이 유지됐다. train 문장과 덜 비슷한 129문장에서는 이득이 +27.9%p로 줄었지만 사라지지 않았다. 직접 그린 이미지와 실제 대화처럼 분포가 다른 데이터에서는 아직 확인하지 않았다.
- 서비스의 이모티콘 수와 같은 34장을 모두 채점할 때 reranker만 잰 latency는 측정 환경에서 p95 93ms이고, 서비스 안의 HTTP 왕복까지 포함한 운영 값은 p95 132ms다. fp16으로 8장씩 나눠야 메모리 한도 안에 들어왔다.
- 점수가 낮은 추천을 숨기려던 시도는 실패했다. validation에서 정한 threshold가 test에서는 추천을 하나도 숨기지 않았다.
- judge는 사람이 아니라 LLM이다. 두 사람이 직접 써 본 평가는 아직 없다.

## 1. 문제: 찾기는 했는데 순서가 맞지 않았다 {#problem}

### 1.1 Baseline {#baseline}

baseline은 문장과 이미지를 각각 벡터로 바꿔 가까운 순서로 추천하는 bi-encoder다. 임베딩 모델은 EmbeddingGemma 2이고, query 쪽에만 LoRA를 붙여 학습했다(1.5절). 최종 점수는 문장-이미지 유사도와 문장-이모티콘 이름 유사도를 후보 안에서 표준화한 뒤 0.8과 0.2의 가중치로 더한 값이다. LoRA를 붙인 query encoder는 이미지 쪽에만 쓰고, 이름 쪽에는 학습 전 모델을 쓴다. 그림 1의 왼쪽이 이 구조다.

[![baseline은 문장과 이모티콘을 각각 벡터로 바꿔 가까운 순서로 8장을 고른다. 새 방식은 문장과 이미지 caption을 한 입력으로 이어 붙여 reranker가 읽고, 점수 순서로 8장을 고른다](/assets/research/emoticon-reranker/figures/fig01_architecture.png)](/assets/research/emoticon-reranker/figures/fig01_architecture.png)

*그림 1. 이 글에서 비교하는 두 방식. 회색은 baseline, 주황은 새 방식이다.*

### 1.2 8장 안에는 이미 답이 있었다 {#headroom}

개선에 앞서 과거 test set 두 벌을 다시 살펴봤다. 각각 문장이 100개이고, 상위 8장에 LLM judge가 점수를 매긴 기록이 남아 있었다. 8장의 구성은 그대로 두고 순서만 완벽하게 바꾸면 1위가 얼마나 좋아지는지 계산했다.

[![과거 test set 두 벌에서 baseline의 P@1은 모두 44%다. 같은 8장을 완벽하게 정렬하면 공개 데이터셋 문장에서는 72%, 새로 쓴 문장에서는 82%가 된다. 1위의 점수가 1.5점 이상이어야 맞은 것으로 치는 P@1 (strict, 3.2절)는 각각 9%에서 35%, 27%에서 64%로 오른다](/assets/research/emoticon-reranker/figures/fig02_diagnosis.png)](/assets/research/emoticon-reranker/figures/fig02_diagnosis.png)

*그림 2. 순서만 고쳤을 때의 상한. 이번 연구를 시작하기 전의 데이터다.*

P@1은 44%였지만 순서만 완벽하면 72%와 82%가 된다. 새 이미지를 더 찾지 않아도 개선할 여지가 28–38%p 있다는 뜻이다.

반면 점수 계산을 손보는 방법으로는 얻을 것이 적었다. 자주 나오는 이미지의 점수를 깎거나 caption 임베딩을 함께 써도 P@1은 4–6%p 오르는 데 그쳤다. 문장이 100개씩이라 우연과 구별하기 어려운 크기다.

### 1.3 Label에도 원인이 있었다 {#training-labels}

baseline의 train 문장 14,904개를 세어 보니 77%가 정답 이미지를 한 장만 갖고 있었다. 이모티콘 추천에서는 정답이 한 장뿐이라는 가정부터 맞지 않는다. "오늘 발표 무사히 끝났다"라는 문장에는 만세를 부르는 이미지도, 안도하는 이미지도, 축하하는 이미지도 어울린다. 정답으로 연결하지 않은 이미지는 어울리더라도 학습에서 negative가 된다.

### 1.4 선행 연구에서 확인한 것 {#related-work}

이모티콘 추천을 처음 설계할 때 스티커 검색 논문을 먼저 조사했다. 이번 reranker의 설계와 이어지는 결과만 추리면 다음과 같다.

- **PerSRV**(참고 7): 학습 없이 이미지 임베딩만 쓴 CLIP-cn의 M-MRR@20은 0.0087로 BM25(0.0494)보다 낮았고, BM25에 OCR 글자를 더하자 0.2772가 됐다. 이 글에서도 이미지 벡터에만 맡기지 않고 이미지 속 글자를 caption에 넣었다.
- **PEARL**(참고 11): 이미지-텍스트 검색기가 텍스트 기반 dense 검색기보다 낮았다. 이 글의 reranker도 텍스트만 읽는다.
- **Sticker820K**(참고 8): 사전학습 CLIP의 text-to-image R@1은 8.8%, 스티커로 fine-tuning한 모델은 71.3%였다. 이 글에서도 공개 모델을 그대로 쓰지 않고 이모티콘 데이터로 학습했다.
- **StickerTAG**(참고 9): 스티커 하나가 맥락에 따라 여러 뜻으로 읽힌다고 보고 tag를 여러 개 붙였다. 이 글에서는 문장 하나에 정답을 여러 장 두고 등급을 매겼다.
- **StickerInt**(참고 10): 몸짓, 자세, 표정, 글자 네 속성의 설명을 한꺼번에 빼자 mAP가 53.4에서 44.9로 떨어졌다. 이 글의 caption도 모습, 글자, 감정, 상황, 예문으로 나눴다.

이 논문들은 검색창에 친 query나 이어지는 대화를 다룬다. 쓰고 있는 문장 하나에 곁들일 이모티콘을 고르는 이 과제와는 조금 다르므로, 수치를 그대로 기대하지는 않았다.

reranking 쪽에서는 세 갈래의 연구가 바탕이 된다. 첫째, query와 후보를 한 입력으로 읽는 cross-encoder는 bi-encoder보다 느리지만 더 정확하게 순서를 매긴다(참고 1, 2). 둘째, RankGPT(참고 4)는 ChatGPT가 매긴 순위로 DeBERTa-large cross-encoder를 학습했고, 이 작은 모델이 BEIR 평균 nDCG@10에서 ChatGPT를 앞섰다(53.03 대 49.37). 셋째, LLM의 relevance label이 사람 labeler만큼 정확할 수 있다는 보고가 있다(참고 15). 다만 같은 논문은 prompt를 조금만 바꿔도 성능이 예측하기 어렵게 흔들린다고 했다. 이 글에서도 teacher의 점수를 학습에 쓰기 전에 따로 확인했다(2.5절).

### 1.5 먼저 해 본 학습: 임베딩 fine-tuning {#embedding-finetuning}

reranker 이전에는 임베딩 모델을 다섯 차례에 걸쳐 학습했다. baseline이 그 결과물이다. query encoder에만 LoRA(참고 5)를 붙이고, 이미지 벡터는 학습 전 모델로 미리 계산해 얼려 두었다. loss는 정답이 여러 장이어도 되는 contrastive loss(multi-positive InfoNCE)이고, train 이미지 거의 전부를 분모에 넣었다. 학습 query에는 이모티콘에 달린 검색 키워드와 caption의 예문을 썼고, 일부 설정에는 caption의 상황 항목도 query로 더했다.

[![dev set 45문장의 nDCG@3은 학습 전 0.657, q와 v layer에만 LoRA를 붙이면 0.652, 상황 query를 더하면 0.684, 모든 linear layer에 붙이면 0.744, 상황 query까지 더하면 0.782다. 이 설정을 seed 4개로 학습해 weight를 평균하면 0.756이고, 평균한 모델을 이미지 쪽에만 쓰면 0.797이다. 확인 test 네 번에서 학습 전 모델과의 차이는 +0.055, +0.035, +0.080, +0.088이고, 두 번째는 95% CI가 0을 포함한다](/assets/research/emoticon-reranker/figures/fig03_embedding.png)](/assets/research/emoticon-reranker/figures/fig03_embedding.png)

*그림 3. 임베딩 학습 실험. 위는 설정을 고른 dev set, 아래는 한 번씩만 연 확인 test다.*

이 실험에서 배운 것은 세 가지다.

- 같은 코드로 학습한 실행끼리 견주면 모든 linear layer에 LoRA를 붙인 모델(0.744, 0.782)이 q, v layer에만 붙인 모델(0.652, 0.684)보다 0.09–0.10 높았다. learning rate도 함께 달랐으므로 layer만의 효과라고 할 수는 없다.
- 실행에 따른 흔들림이 컸다. q, v layer 설정은 처음 학습에서 0.754였는데, 코드와 데이터를 조금 고쳐 같은 hyperparameter로 다시 학습하자 0.652가 됐다. 실행 하나를 믿기 어려워 seed 4개로 학습한 weight를 평균했다(model soup, 참고 14). 평균만으로는 0.756으로 오히려 낮아졌고, 평균한 query encoder를 이미지 쪽에만 쓰고 caption 쪽에는 학습 전 모델을 쓴 구성이 0.797로 가장 높았다. 1.1절의 baseline이 이 구성을 따른다.
- 학습 정밀도가 운영 출력에 영향을 줬다. base model을 fp32, bf16, 4-bit로 올려 LoRA를 20 step씩 학습한 다음, 학습 때의 출력과 LoRA를 fp32 모델에 병합한 운영 출력을 견줬다. 코사인 유사도의 최솟값은 fp32가 1.0, bf16이 0.9977, 4-bit가 0.9725였다. 이후 학습은 모두 fp32로 했다.

임베딩 학습의 이득은 있었지만 작았다. 첫 확인 test를 사후에 나눠 보니 이득은 학습에 쓴 검색 키워드의 개념에 몰렸고, 쓰지 않은 키워드의 개념에서는 −0.007로 사라졌다. 확인 test 네 번 가운데 한 번은 CI가 0을 포함했고, 1.2절에서 본 것처럼 상위 8장의 순서는 여전히 맞지 않았다.

여기서 두 가지 가설을 세웠다. 첫째, 문장과 caption을 함께 읽는 cross-encoder는 감정과 입장의 차이를 더 잘 가를 것이다. 둘째, 한 문장에 여러 장의 등급을 주면 모델이 순서를 배울 수 있을 것이다.

## 2. 방법 {#method}

### 2.1 Reranker {#reranker}

검색에서 널리 쓰는 retrieve-and-rerank 구조를 가져왔다. 빠른 임베딩이 후보를 추리고, query와 후보를 한 입력으로 읽는 cross-encoder가 순서를 다시 정한다. cross-encoder는 후보마다 계산이 필요해서 후보가 많으면 느리다. 다행히 이 서비스의 실제 후보는 34장뿐이라 모두 채점할 수 있다.

base model은 한국어를 지원하는 공개 reranker 세 개를 학습 전 상태로 견줘 골랐다. 점수는 validation 300문장에서 잰 P@1과 nDCG@3의 평균이다.

| 모델 | 파라미터 | 학습 전 validation 점수 |
|---|---|---|
| `nlpai-lab/KURE-Reranker-nano`(참고 3) | 1.49억 | 0.558 |
| `Horizon-Labs/multilingual-reranker-base` | 3.08억 | 0.505 |
| `Horizon-Labs/multilingual-reranker-small` | 1.41억 | 0.471 |

점수가 가장 높은 `KURE-Reranker-nano`를 골랐다. ModernBERT 계열의 22층 cross-encoder다. 가장 큰 모델은 점수가 더 낮았고, 학습과 운영의 메모리 한도에도 들어가지 않았다.

이 모델은 이미지를 직접 보지 못한다. 대신 이미지마다 미리 만들어 둔 caption을 읽는다.

### 2.2 데이터 파이프라인 {#data-pipeline}

학습에는 문장과 이미지, 둘이 얼마나 어울리는지 나타낸 점수가 필요하다. 문장과 이미지를 따로 준비해 train, validation, test로 나누고, train과 validation에 점수를 붙였다.

[![왼쪽에서 오른쪽으로 흐르는 파이프라인. 이모티콘 6,092장은 captioning을, 합성 문장 2,880개와 공개 데이터셋 11,823행은 filtering을 지난다. split에서 이미지는 train 4,536장과 validation 625장, 문장은 train 2,500개와 validation 300개가 되고, 문장마다 이미지 30장을 짝지어 0, 1, 2점으로 labeling한다. train 75,000쌍은 reranker 학습에, validation 9,000쌍은 모델과 설정 선택에 쓴다. test 문장 250개와 겹치는 문장은 filtering에서 뺀다. test 문장과 test 이미지 931장은 labeling을 거치지 않고 마지막 비교로 간다](/assets/research/emoticon-reranker/figures/fig04_data.png)](/assets/research/emoticon-reranker/figures/fig04_data.png)

*그림 4. 데이터 파이프라인 전체. captioning은 그림 5, 문장의 filtering과 split은 그림 6, pairing과 labeling은 그림 7에서 자세히 다룬다.*

문장은 filtering을 통과한 것 가운데 일부만 뽑아 썼다(2.4절). split 결과는 다음과 같다. 세 set 사이에 같은 작가, 이미지, 문장은 없다.

| | Train | Validation | Test |
|---|---|---|---|
| 이미지 | 4,536장 (작가 1,230명) | 625장 (160명) | 931장 (162명) |
| 문장 | 2,500개 (합성 1,991, 공개 509) | 300개 (합성 240, 공개 60) | 250개 (새 문장 125, 공개 125) |
| 점수를 매긴 문장-이미지 쌍 | 75,000쌍 | 9,000쌍 | 4,988쌍 |
| 점수를 매긴 모델 | GPT-6.2 Sol, caption을 읽음 | GPT-6.2 Sol, caption을 읽음 | Claude Opus 5.5 둘, 이미지를 봄 |

이미지는 작가 단위로 나눴다. 같은 작가의 이미지는 화풍과 말투가 비슷해서, 장 단위로 나누면 학습에서 본 캐릭터가 test에 다시 나오기 때문이다. test의 점수는 학습이 끝난 뒤 다른 모델이 따로 매겼다(3.2절).

### 2.3 Captioning: 이미지를 텍스트로 바꾸기 {#captioning}

caption은 GPT-6.2 Sol이 이미지마다 한 번씩 썼다. 이름이나 작가 정보는 주지 않고 이미지만 보냈다.

[![투명 배경의 원본 이미지를 흰 배경에 얹어 2배로 키운다. GPT-6.2 Sol이 모습, 움직임, 이미지 속 글자, 감정, 상황, 예문, 품질 표시의 일곱 항목을 채운다. 길이와 개수를 제한하고 중복을 없앤 뒤 모습, 글자, 감정, 상황, 예문의 다섯 줄로 잇는다](/assets/research/emoticon-reranker/figures/fig05_caption.png)](/assets/research/emoticon-reranker/figures/fig05_caption.png)

*그림 5. 이미지 한 장이 caption으로 바뀌는 과정. 이미지와 caption은 새로 만든 예다.*

이미지를 2배로 키운 것은 글자 때문이다. 같은 30장을 두 크기로 보내 견줬더니, 원본 크기에서는 2배로 키웠을 때와 다르게 읽은 이미지가 7장이었다. LLM agent에게 다르게 읽은 이미지를 직접 보게 하니 모두 2배 쪽이 맞았다. 이모티콘의 83%에 글자가 있고, 그 글자가 쓰임을 정하는 일이 많아 그냥 넘길 수 없었다.

답은 structured output으로만 받았다. 그 덕분에 6,092장의 caption이 모두 같은 구조가 됐고, 다섯 줄로 이어 붙이는 일도 코드로 끝났다. 비용은 모두 $8.57이었다.

caption은 reranker의 입력이면서 retrieval에도 쓰인다. caption의 글자, 감정, 상황, 예문을 EmbeddingGemma 2로 하나씩 벡터화하고, 문장 벡터와 가장 가까운 것의 유사도를 그 이미지의 점수로 삼는다. 아래에서 'caption 임베딩의 상위'는 이 점수로 줄 세운 결과를 가리킨다.

### 2.4 문장 합성과 filtering {#sentence-synthesis}

train 문장의 약 80%는 GPT-6.2 Sol로 합성했고, 약 20%는 공개 데이터셋(참고 6)에서 뽑았다.

[![먼저 test 문장 250개를 확정해 중복 검사의 기준으로 삼는다. 합성 문장은 주제, 말투, 길이를 섞은 요청 72번으로 2,880개를 만들고 190개를 빼 2,690개를 남긴다. 공개 데이터셋은 11,823행에서 11,248개를 남긴다. 두 묶음을 80 대 20으로 섞어 validation 300개와 train 2,500개를 얻는다](/assets/research/emoticon-reranker/figures/fig06_sentences.png)](/assets/research/emoticon-reranker/figures/fig06_sentences.png)

*그림 6. 문장을 만들고 거르는 과정과 단계마다 빠진 수.*

LLM에게 메신저 문장을 많이 써 달라고만 하면 비슷한 문장이 되풀이되기 쉽다. 그래서 요청마다 주제 10개, 말투 4개, 길이 네 구간을 다르게 섞어 40개씩 받았다. 감정이 약하거나 평범한 말도 넣게 했다. 실제 대화에는 그런 말도 섞이기 때문이다. 이렇게 해도 합성 문장끼리 같은 100개와 이전 연구의 query와 겹친 90개, 모두 190개를 버렸다.

test 문장은 train 문장보다 먼저 확정했다. 순서가 반대면 학습 데이터를 본 뒤에 test를 고르게 된다. 띄어쓰기와 문장부호를 지웠을 때 test 문장과 같은 것은 train 후보에서 모두 뺐다. 공개 데이터셋에서는 이번 test와 과거 test에 쓴 문장 226개가 이렇게 빠졌고, 합성 문장 가운데 test 문장과 같은 것은 없었다.

남은 문장은 합성 80%, 공개 데이터셋 20%로 섞었다. 먼저 validation용 300개를 떼고, 나머지 3,062개 가운데 채점 예산에 맞춰 2,500개를 train에 썼다.

### 2.5 Labeling: 한 문장에 30장씩 매긴 등급 {#labeling}

문장마다 이미지 30장을 골라 전부 채점했다. 채점은 GPT-6.2 Sol이 맡았고, 이 글에서는 label을 만드는 이 모델을 teacher model이라고 부른다. train 문장의 후보는 그림 7의 네 방법으로 골랐다. validation 문장의 후보는 test와 같은 규칙(baseline의 상위 20장과 caption 임베딩의 상위 10장)으로 골랐다.

[![train 문장마다 네 방법으로 후보 30장을 고른다. baseline의 상위 14장, caption 임베딩의 상위 8장, baseline의 15위에서 100위 사이 3장, 무작위 5장이다. 순서를 섞어 teacher model에 문장과 caption 30개를 보내고 번호마다 0, 1, 2점을 받는다. 점수는 listwise loss의 target 분포와 pointwise loss의 target 값으로 바뀐다](/assets/research/emoticon-reranker/figures/fig07_labeling.png)](/assets/research/emoticon-reranker/figures/fig07_labeling.png)

*그림 7. 문장 하나가 학습 묶음 하나가 되는 과정.*

teacher model은 문장 하나와 이미지 30장의 caption을 섞인 순서로 받아 이미지마다 0점(어울리지 않음), 1점(무난함), 2점(잘 어울림)을 매긴다. 1점은 상황이나 감정은 대체로 맞지만 어조나 세부가 조금 어긋나는 경우다. test의 judge에게도 같은 뜻의 기준을 줬다.

teacher의 점수를 믿어도 되는지부터 확인했다. 과거 test에서 60문장을 골라, teacher의 점수를 이미지를 직접 본 Claude judge 둘의 점수와 각각 견줬다. 통과 기준은 quadratic weighted kappa 0.60 이상으로 미리 정했다. 우연히 일치할 몫을 빼고 두 채점의 일치 정도를 재는 값이며, 점수 차이가 클수록 크게 깎는다.

[![teacher model과 judge의 점수를 비교한 3행 3열 표. judge가 0점을 준 쌍의 81%, 1점의 69%, 2점의 85%에 teacher도 같은 점수를 줬다. judge가 2점을 준 쌍에 teacher가 0점을 준 경우는 없다](/assets/research/emoticon-reranker/figures/fig08_teacher.png)](/assets/research/emoticon-reranker/figures/fig08_teacher.png)

*그림 8. caption만 읽은 teacher model과 이미지를 본 judge의 일치.*

kappa는 judge별로 0.756과 0.761이어서 둘 다 기준을 넘었다. 다만 teacher는 후했다. judge가 0점을 준 쌍 가운데 17%에 1점을 줬다. 4.5절의 숨기기 실험이 실패한 가장 유력한 원인도 이 경향으로 본다.

이렇게 train 2,500문장, validation 300문장을 채점했다. train 후보를 네 방법으로 고른 이유는 점수의 구성에서 드러난다.

[![후보를 고른 방법별 점수 비율. 0점, 1점, 2점 순서로 baseline의 상위는 62.9%, 29.3%, 7.8%, caption 임베딩의 상위는 49.8%, 33.3%, 16.9%, baseline의 15위에서 100위는 70.6%, 24.2%, 5.3%, 무작위는 82.8%, 14.9%, 2.3%다. 전체는 64.1%, 27.3%, 8.6%다](/assets/research/emoticon-reranker/figures/fig09_sources.png)](/assets/research/emoticon-reranker/figures/fig09_sources.png)

*그림 9. 후보를 고른 방법과 teacher score.*

caption 임베딩의 상위에는 2점이 많고, 무작위 이미지에는 0점이 많다. 한 가지 방법만 썼다면 점수가 한쪽으로 치우쳤을 것이다. baseline의 상위에서도 63%가 0점이었다. 문장과 관련이 있어 보이지만 어울리지 않는 hard negative라서, 순서를 가르치는 데 쓸모가 있다. 다만 teacher도 caption을 읽고 채점하므로 caption 임베딩이 고른 이미지에 점수가 후했을 수 있다.

train 문장 하나에 1점 이상을 받은 이미지는 중앙값으로 10장이었다.

[![train 문장마다 1점 이상을 받은 이미지의 수를 나타낸 막대그래프. 1장부터 27장까지 넓게 퍼져 있고 중앙값은 10장이다](/assets/research/emoticon-reranker/figures/fig10_positives.png)](/assets/research/emoticon-reranker/figures/fig10_positives.png)

*그림 10. 문장 하나에 어울리는 이미지의 수.*

후보에는 baseline이 고른 이미지가 많고 teacher는 1점을 후하게 주므로, 이 수는 실제보다 클 수 있다. 그래도 정답을 한 장만 두는 데이터가 놓친 것이 무엇인지는 보여 준다.

### 2.6 학습 방법: teacher의 등급을 label로 쓰는 supervised learning {#training-method}

teacher가 점수를 매긴다는 점에서 reinforcement learning처럼 보일 수 있지만, 이 학습은 supervised learning이다. 75,000쌍의 점수는 학습을 시작하기 전에 모두 매겨 고정했다. 모델이 추천을 내놓고 보상을 받는 과정은 없고, 고정된 label과의 차이를 loss로 바로 줄인다.

큰 LLM의 판단을 작은 모델에 옮긴다는 점에서는 넓은 뜻의 knowledge distillation이다. 다만 원래의 distillation(참고 13)은 teacher의 출력 확률 분포를 soft target으로 쓴다. 여기서는 0, 1, 2 등급만 받았고, target 분포는 그 등급으로 직접 만들었다.

문장 하나의 후보 30장에 대한 teacher의 등급을 `g`, reranker의 logit을 `s`라고 하면 loss는 두 항의 합이다.

```python
# 문장 1개와 caption 30개 → logit 30개
pairs = tokenize([text] * 30, captions)
s = model(**pairs).logits[:, 0]

# 0, 1, 2 → 0, 0.5, 1
pointwise = F.binary_cross_entropy_with_logits(s, g / 2)

# 30장 사이의 순서
target = F.softmax(g / 0.5, dim=0)
listwise = -(target * F.log_softmax(s, dim=0)).sum()

loss = pointwise + listwise
```

listwise loss는 30장 사이의 순서를 가르친다. 등급과 logit을 각각 softmax 분포로 바꿔 cross-entropy를 계산하며, ListNet(참고 12)의 top-one 확률 loss와 같은 꼴이다. 등급을 0.5로 나누면 분포가 더 뾰족해져 2점, 1점, 0점의 무게가 대략 55 대 7 대 1이 된다. 같은 등급은 같은 무게를 받으므로 정답이 여러 장이어도 괜찮다. 1.3절에서 본, 정답이 한 장뿐이라는 가정의 문제가 여기서 풀린다.

pointwise loss는 0과 1 사이의 절대 점수를 가르친다. listwise loss는 점수의 차이만 보므로 모든 logit에 같은 값을 더해도 변하지 않는다. 점수가 낮은 추천을 숨기려면 문장끼리 견줄 수 있는 절대 점수가 필요해서 이 항을 더했다. 그림 7의 3단계는 두 loss의 target을 실제 문장 하나로 계산한 예다.

### 2.7 학습 파이프라인 {#training-pipeline}

[![학습 파이프라인. 문장 1개와 caption 30개를 tokenizer가 30쌍으로 묶고, LoRA를 붙인 reranker가 logit 30개를 낸다. teacher score 30개와 함께 listwise와 pointwise loss를 계산하고, AdamW가 4문장씩 gradient를 누적해 weight를 갱신하는 과정을 1,250 step 반복한다. 125 step마다 validation 300문장으로 평가해 1,125 step의 checkpoint를 고르고, LoRA를 병합해 fp16으로 바꾼 뒤 운영에 올린다](/assets/research/emoticon-reranker/figures/fig11_training.png)](/assets/research/emoticon-reranker/figures/fig11_training.png)

*그림 11. 학습 한 step의 과정과, checkpoint를 골라 운영에 올리기까지의 과정.*

| 항목 | 값 |
|---|---|
| 입력 | 문장 먼저, caption 뒤. 최대 224 token이고 넘으면 caption의 끝을 자른다 |
| 학습한 파라미터 | LoRA r 32, alpha 64, dropout 0.05. attention과 MLP의 linear layer에 붙였다. 점수를 내는 head는 전체 학습. 모두 735만 개(4.7%) |
| batch | 문장 1개의 30쌍. 4문장마다 갱신(gradient accumulation) |
| optimizer | AdamW, learning rate 2e-4, weight decay 0.01, gradient clipping 1.0 |
| schedule | 앞 6% step은 linear warmup, 이후 cosine decay |
| 길이 | 2 epoch, 1,250 step |
| 선택 | 125 step마다 validation, 점수가 가장 높은 1,125 step |
| 장비 | RTX 2060 SUPER 8GB, fp32. 운영 추론이 1.6GB를 쓰는 상태로 함께 돌림 |
| 메모리와 시간 | 최대 1,439MiB, validation을 포함해 72분 |

batch를 문장 단위로 묶은 것은 listwise loss 때문이다. 같은 문장의 30장이 한 번에 들어가야 그 사이의 순서를 배울 수 있다.

메모리 한도는 1,800MiB로 잡았다. 같은 GPU에서 운영 서비스가 돌고 있기 때문이다. 한도에 맞추려고 gradient checkpointing을 켜고 한 번에 한 문장씩 계산했다. LoRA는 학습이 끝난 뒤 base weight에 병합하므로 추론 latency를 늘리지 않는다(참고 5).

계획에서는 설정을 바꿔 네 번까지 학습할 수 있게 했다. 첫 학습에서 통과 기준(3.1절의 'caption만 추가' 방식보다 validation 점수 0.03 이상 높음)을 크게 넘어 설정은 더 바꾸지 않았다. 남은 횟수로 3.08억 파라미터 모델을 학습해 크기의 몫을 보려 했지만, 메모리 한도를 넘어 돌리지 못했다(6절).

## 3. 평가 설계 {#evaluation}

### 3.1 Test set을 먼저 고정했다 {#fixed-test}

학습 데이터를 만들기 전에 test 문장, 34장 후보 목록과 문장 배정, judge의 prompt를 파일로 확정하고 해시를 남겼다. 가설과 통과 기준도 문서로 먼저 커밋했다. test는 한 번만 열고, 결과를 본 뒤에는 모델을 다시 고르지 않기로 했다.

test 문장은 250개다. 학습 데이터를 보지 않은 LLM 셋이 새로 쓴 메신저 문장에서 125개를 뽑았고, 나머지 125개는 공개 데이터셋에서 뽑았다. 후보 이미지는 train과 validation에 쓰지 않은 작가들의 외부 이모티콘 931장이다.

실제 서비스의 후보는 34장뿐이므로 그 조건을 흉내 낸 작은 test도 만들었다. 작가 1–3명의 이미지로 34장짜리 목록 10개를 만들고, test 문장 가운데 100개를 나눠 배정했다.

비교한 방식은 셋이다.

| 방식 | 이미지 쪽에서 읽는 정보 | 순서를 정하는 방법 |
|---|---|---|
| baseline | 이미지 벡터, 이미지 속 글자 | 벡터 유사도 |
| caption만 추가 | 이미지 벡터, caption의 글자·감정·상황·예문 | 벡터 유사도 |
| reranker | caption 전체 | 문장과 caption을 함께 읽은 점수 |

test 이미지에는 사람이 붙인 이름이 없어서 baseline의 이름 점수 자리에 이미지 속 글자를 넣었다(6절). 가운데 방식은 ablation이다. baseline의 이름 점수 자리에 2.3절의 caption 점수를 넣었고, 가중치는 validation에서 이미지 0.4, caption 0.6으로 골랐다. reranker는 순서를 정하는 방법뿐 아니라 읽는 정보도 baseline과 다르다. 그래서 이 방식이 없으면 이득이 정보에서 왔는지 모델에서 왔는지 구별할 수 없다.

931장을 모두 rerank하지는 않았다. baseline의 상위 20장과 caption 임베딩의 상위 10장을 합친 30장만 rerank했다. 34장 목록에서는 전부 채점했다.

### 3.2 LLM judge의 blind 평가 {#blind-judging}

[![baseline의 상위 8장, caption만 추가한 방식의 상위 3장, reranker의 상위 8장을 섞어 번호만 붙인 grid를 만든다. judge 둘이 번호마다 0, 1, 2점을 따로 매기고 두 점수를 평균한다. test를 먼저 고정하고, 학습 데이터를 만들고, validation으로 선택한 뒤, test는 한 번만 연다](/assets/research/emoticon-reranker/figures/fig12_design.png)](/assets/research/emoticon-reranker/figures/fig12_design.png)

*그림 12. 채점 방법과 실험 순서.*

judge는 Claude Opus 5.5 둘이다. label을 만든 GPT-6.2 Sol이 judge까지 맡으면 자기 점수로 학습한 모델을 자기 기준으로 채점하게 되므로 뺐다. judge에게는 문장과, 세 방식이 고른 이미지를 섞어 번호만 붙인 grid 한 장을 준다. 어느 방식이 고른 이미지인지, 다른 judge가 몇 점을 줬는지는 알려 주지 않았다.

두 judge의 평균이 1점 이상인 이미지를 문장에 어울리는 것으로 셌다. 지표는 다음과 같다.

| 지표 | 뜻 |
|---|---|
| P@1 | 1위 이미지가 어울린 문장의 비율. 주 지표다 |
| P@1 (strict) | 1위 이미지의 평균이 1.5점 이상인 문장의 비율 |
| Hit@3, Hit@8 | 상위 3장, 8장 안에 어울리는 이미지가 있는 문장의 비율 |

grid는 350장, 채점한 문장-이미지 쌍은 4,988개다. 두 judge의 quadratic weighted kappa는 0.817이었다.

주 가설은 하나다. 250문장에서 reranker의 P@1이 baseline보다 높아야 한다. paired bootstrap 95% CI의 하한이 0보다 크고, permutation test의 p가 0.05보다 작으면 통과로 정했다.

## 4. 결과 {#results}

### 4.1 Validation: 이득은 초반에 몰렸다 {#validation}

[![validation 점수의 학습 곡선. 학습 전 0.558에서 125 step에 0.751로 오르고 1,125 step에 0.816으로 가장 높다. caption만 추가한 방식은 0.493, baseline은 0.361이다](/assets/research/emoticon-reranker/figures/fig13_curve.png)](/assets/research/emoticon-reranker/figures/fig13_curve.png)

*그림 13. validation 점수는 P@1과 nDCG@3의 평균이다. nDCG@3은 상위 3장의 순서가 이상적인 순서에 얼마나 가까운지를 재는 값이다. 여기서 P@1은 teacher score가 1점 이상인 이미지가 1위에 온 비율이다.*

| | 학습 전 | 125 step | 375 step | 1,125 step |
|---|---|---|---|---|
| train loss (최근 400문장 평균) | - | 3.57 | 3.41 | 3.15 |
| validation P@1 | 62.7% | 82.7% | 89.0% | 88.3% |
| validation nDCG@3 | 0.490 | 0.676 | 0.734 | 0.749 |

첫 125 step, 곧 500문장을 본 시점에 이득의 대부분이 나왔다. 375 step 뒤로 train loss는 3.41에서 3.15로 대체로 줄었지만 P@1은 85–89%에서 오르내렸고, nDCG@3만 조금씩 올랐다. reranker의 점수에 caption만 추가한 방식의 점수를 섞으면 validation 점수가 0.816에서 0.811로 내려가서 섞지 않았다.

validation 점수는 모델을 고르는 데만 썼다. teacher와 reranker가 같은 caption을 읽으므로 reranker에 유리한 비교이기 때문이다.

### 4.2 Test: P@1이 33.6%에서 67.6%로 {#main-result}

[![세 방식의 test 결과 막대그래프. P@1은 baseline 33.6%, caption만 추가 46.0%, reranker 67.6%다. P@1 (strict)는 13.2%, 19.6%, 34.8%다. Hit@3은 56.4%, 67.2%, 83.6%다. Hit@8은 baseline 78.0%, reranker 92.4%다](/assets/research/emoticon-reranker/figures/fig14_main.png)](/assets/research/emoticon-reranker/figures/fig14_main.png)

*그림 14. test 결과.*

주 가설은 통과했다. P@1의 차이는 +34.0%p, 95% CI는 [+27.2, +40.8]이다. P@1 (strict)도 13.2%에서 34.8%로 올랐다.

caption만 추가한 방식은 baseline보다 12.4%p 높았고(95% CI [+6.0, +18.8]), reranker는 거기서 21.6%p 더 높았다(95% CI [+14.8, +28.4]). 이번 구성에서는 reranker의 몫이 caption을 더한 몫보다 컸다. 다만 두 CI가 겹치고, 둘의 크기 차이를 따로 검정하지는 않았다. 1.2절의 과거 test에서는 caption 임베딩을 더해도 4–6%p 오르는 데 그쳤다. 문장 수와 caption을 섞은 방법이 달랐는데, 이번에 이득이 더 컸던 이유는 확인하지 않았다.

[![test 문장 250개를 칸으로 나타낸 그림. reranker만 어울린 문장이 96개, baseline만 어울린 문장이 11개, 둘 다 어울린 문장이 73개, 둘 다 어울리지 않은 문장이 70개다](/assets/research/emoticon-reranker/figures/fig15_crosstab.png)](/assets/research/emoticon-reranker/figures/fig15_crosstab.png)

*그림 15. 문장별로 본 1위 이미지의 승패.*

### 4.3 순서에 뜻이 생겼다 {#rank-quality}

이번 결과에서 가장 눈에 띄는 것은 순위별 비율이다. test를 연 뒤에 계산한 값이라 가설 검정에는 쓰지 않았다.

[![순위별로 이미지가 어울린 비율. 후보 931장에서 baseline은 1위 34%, 8위 29%로 거의 평평하고 reranker는 1위 68%에서 8위 41%로 내려간다. 후보 34장에서 baseline은 22%에서 14%, reranker는 59%에서 11%로 내려간다](/assets/research/emoticon-reranker/figures/fig16_rank.png)](/assets/research/emoticon-reranker/figures/fig16_rank.png)

*그림 16. 순위마다 그 자리의 이미지가 어울린 비율.*

후보가 931장일 때 baseline은 1위와 8위가 거의 같은 비율로 어울렸다. 문장과 관련 있는 이미지를 모으기는 했지만, 그 안에서 무엇이 더 나은지는 알려 주지 못한 셈이다. reranker에서는 앞자리일수록 어울리는 비율이 높다.

이 차이는 제품에 바로 영향을 준다. 사용자는 8장을 펼치기 전에 1위 한 장을 먼저 본다.

### 4.4 처음 보는 데이터에서도 이득이 유지됐다 {#generalization}

차이가 예상보다 커서 data leakage부터 의심했다. 실험 설계에 참여하지 않은 LLM agent 셋에게 원본 데이터를 주고, 이 결과를 반증해 보라고 맡겼다.

- 별도 코드로 다시 계산한 비율과 승패가 모두 일치했다.
- test와 train, validation 사이에 같은 문장, 이미지, 작가는 없었다.
- 채점 기록을 모두 확인한 결과, 허용한 파일 말고 다른 파일을 연 judge는 없었다.

그다음 조건을 바꿔 가며 이득이 유지되는지 봤다.

[![조건별로 P@1의 차이를 나타낸 그림. 전체 +34.0%p, 새로 쓴 메신저 문장 +36.8%p, 공개 데이터셋 문장 +31.2%p, judge 한 명씩 +31.6%p와 +31.2%p, 후보 34장 +37.0%p다. train 문장과 비슷한 문장을 빼도 +34.9%p와 +27.9%p이고, 모든 95% CI의 하한이 0보다 크다](/assets/research/emoticon-reranker/figures/fig17_forest.png)](/assets/research/emoticon-reranker/figures/fig17_forest.png)

*그림 17. P@1의 차이와 95% CI.*

| 조건 | baseline P@1 | reranker P@1 | 차이 |
|---|---|---|---|
| test 전체 (처음 보는 문장과 작가) | 33.6% | 67.6% | +34.0%p |
| train 문장과 덜 비슷한 129문장 (유사도 0.87 미만) | 31.0% | 58.9% | +27.9%p |
| 더 먼 84문장 (유사도 0.85 미만) | 28.6% | 57.1% | +28.6%p |
| 후보를 34장으로 줄인 100문장 | 22.0% | 59.0% | +37.0%p |

유사도는 train과 validation 문장 가운데 가장 가까운 것과의 코사인 유사도이고, 학습 전 EmbeddingGemma 2로 쟀다. 유사도로 나눈 분석은 test를 연 뒤에 했다.

뜻이 거의 같은 문장(유사도 0.95 이상) 12개를 빼도 차이는 +34.9%p로 유지됐다. train과 덜 비슷한 문장에서도 이득은 사라지지 않았다. 이득이 train 문장을 외운 데서만 나온 것은 아니라는 근거다. 다만 129문장에서 baseline이 2.6%p 내려갈 때 reranker는 8.7%p 내려갔다. 이득의 일부는 train과 비슷한 문장에 기대고 있다고 봐야 한다.

그렇다고 out-of-distribution에 강건하다고 말하기는 이르다. 이 test는 학습에서 보지 못한 데이터이기는 해도 종류가 크게 다르지는 않다. 이미지는 모두 train과 같은 종류의 외부 이모티콘이고, 문장의 절반은 train에도 쓴 공개 데이터셋에서, 나머지 절반은 LLM에게서 나왔다. 직접 그린 이모티콘, 쓰는 중인 문장, 실제 대화에서는 추천 품질을 재지 않았다. 순위를 매기는 능력과 달리 점수의 절댓값은 새 데이터로 잘 옮겨 가지 않았다는 점도 다음 절에서 드러난다.

### 4.5 실패: 자신 없는 추천을 숨기지 못했다 {#hiding}

어울리는 이미지가 없을 때는 아무것도 띄우지 않는 편이 낫다. 그래서 1위 점수가 threshold보다 낮으면 추천을 숨기기로 했다. threshold는 validation에서 띄운 추천의 75% 이상이 어울리게 하는 가장 낮은 점수로 정했다.

[![띄운 추천의 비율과 P@1의 관계. validation은 추천을 모두 띄워도 88%가 어울려 목표 75%를 넘는다. test에서는 모두 띄웠을 때 후보 931장에서 68%, 후보 34장에서 59%로 목표에 못 미친다](/assets/research/emoticon-reranker/figures/fig18_hide.png)](/assets/research/emoticon-reranker/figures/fig18_hide.png)

*그림 18. 점수가 높은 추천부터 띄울 때 1위가 어울린 비율.*

validation에서는 추천을 모두 띄워도 88%가 어울려서 threshold가 최솟값으로 정해졌다. test에서는 이 threshold가 추천을 하나도 숨기지 않았고, 어울린 비율은 68%와 59%에 머물렀다.

가장 유력한 원인은 teacher의 후한 채점이다. validation의 label은 teacher가 매겼고 test는 다른 judge가 매겼다. 순서를 배우는 데는 점수가 전체적으로 후해도 문제가 작지만, 절대적인 threshold를 정할 때는 그 차이가 그대로 오차가 된다. 다만 validation과 test는 문장과 이미지도 다르므로 채점 차이만의 영향은 따로 재지 못했다.

점수에 쓸모가 없는 것은 아니다. 다만 아래 값은 모두 test를 연 뒤에 본 참고값이다. 931장 test에서 logit `s`가 0 이상인 추천만 띄웠다면 문장의 75%에 추천이 나오고 그중 76%가 어울렸다. 어울리는 1위와 그렇지 않은 1위를 점수로 가르는 AUC는 0.73이었다.

34장 test에서는 같은 기준(`s` ≥ 0)으로 문장의 58%에 추천이 나오고 그중 64%가 어울렸다. AUC는 0.61이었다. 0.5가 무작위와 같으므로 34장 조건에서 쓰기에는 부족하다. 그래서 두 threshold 모두 운영에 쓰지 않았고, 운영에서는 점수가 낮아도 추천을 숨기지 않는다.

### 4.6 Latency와 메모리 {#cost}

reranker는 기존 임베딩 서비스와 같은 GPU에 올라가야 한다. 미리 정한 조건은 추가 latency p95 200ms 이하, 서비스 전체 메모리 2,000MiB 이하다.

[![후보 34장을 채점할 때의 추가 latency와 메모리 합계. fp32로 34장씩은 194ms와 2,494MiB, fp16으로 34장씩은 78ms와 2,086MiB, 17장씩은 77ms와 2,004MiB, 8장씩은 93ms와 1,968MiB다](/assets/research/emoticon-reranker/figures/fig19_cost.png)](/assets/research/emoticon-reranker/figures/fig19_cost.png)

*그림 19. 정밀도와 batch 크기에 따른 비용.*

fp32에서는 latency가 한도에 가깝고 메모리는 넘쳤다. fp16으로 바꾸자 latency가 절반 아래로 줄었지만, 34장을 한 번에 넣으면 여전히 메모리가 넘쳤다. 8장씩 나누면 latency가 15ms 늘어나는 대신 두 조건을 모두 만족했다. fp16으로 바꿔도 test 100문장의 1위는 모두 그대로였다.

여유는 32MiB뿐이다. 게다가 이 합계는 따로 잰 두 값을 더한 것이라 실제 서비스에 함께 올려서 다시 재야 했다.

### 4.7 운영에 올린 결과 {#production}

조건을 모두 만족해 같은 날 운영에 올렸다. 먼저 서비스에 있는 이모티콘 34장의 caption을 만들었다. 직접 만든 이미지를 외부 API로 보내는 일이므로 그린 사람의 동의를 받았고, 이름이나 작가 정보 없이 이미지만 보냈다. 동의받은 장수와 보낼 장수가 다르면 한 장도 보내지 않도록 코드로 막았다. 비용은 $0.17이었다.

| 항목 | 측정 환경 | 운영 |
|---|---|---|
| 34장 채점 latency | p50 88ms, p95 93ms | p50 106ms, p95 132ms |
| GPU 메모리 합계 | 1,968MiB | 1,978MiB |

운영의 latency는 서비스 안의 HTTP 왕복까지 포함한 값이다. 새 방식은 34장을 모두 채점하므로 query 임베딩을 만들 필요가 없고, 그만큼 시간을 아낀다. 세 요청을 한꺼번에 보내도 가장 늦은 답이 300ms였고 실패는 없었다.

reranker가 실패하거나 늦으면 baseline의 순서로 답한다. caption이 없는 이미지는 점수를 낼 수 없어 추천에서 빠진다. 이 구조의 비용은 새 이모티콘이 caption을 만들기 전까지 추천에 나오지 않는다는 점이다.

## 5. 해석 {#interpretation}

### 5.1 왜 나아졌는가 {#why}

test를 연 뒤 승패가 갈린 문장을 살펴봤다. 문장의 낱말이 이미지 속 글자에 있다는 이유만으로 baseline이 상황이 다른 이미지를 1위로 올린 예가 눈에 띄었다. reranker는 낱말이 겹치지 않아도 상황과 감정이 맞는 이미지를 고른 예가 있었다. 예를 읽어 본 관찰이며, 세어서 검정한 결과는 아니다.

1.5절의 두 가설을 함께 적용했으므로 어느 쪽이 얼마나 기여했는지는 가르지 못했다. 하나는 문장과 caption을 함께 읽는 cross-encoder 구조이고, 다른 하나는 한 문장에 30장의 등급을 준 label이다. 정답 한 장짜리 데이터로 같은 reranker를 학습하거나, 같은 등급 label로 임베딩을 다시 학습하는 비교는 하지 않았다.

### 5.2 아직 틀리는 문장 {#errors}

reranker가 진 11문장에서는 세 가지 유형이 보였다.

첫째는 주제는 같지만 감정의 방향이 반대인 경우다. 불만이나 고민을 털어놓는 말에 다정한 이미지를 고르는 식이다. 둘째는 글자가 없는 이미지다. 슬픔이나 신남 같은 감정은 맞지만 문장이 말하는 구체적인 장면과는 다른 이미지가 올라왔다. 셋째는 긴 고민이나 질문이다. 이런 문장은 공개 데이터셋에 많고, 진 11문장 가운데 8개도 공개 데이터셋에서 나왔다.

둘 다 어울리지 않은 70문장 가운데 52문장은 reranker의 상위 8장 안에 어울리는 이미지가 있었다. 순서를 더 고칠 여지가 남아 있다.

## 6. 한계 {#limitations}

가장 큰 한계는 사람이 평가하지 않았다는 점이다. 두 judge는 같은 모델이므로 공통된 취향의 치우침은 걸러지지 않는다. 채점 기준이 순환할 여지도 있다. teacher의 점수가 Claude judge의 점수와 맞는지 확인한 뒤 학습에 썼고, 마지막 비교도 다시 Claude가 채점했다. 개선폭의 일부는 채점 기준을 배운 결과일 수 있으므로, 사람이 느끼는 품질이 같은 폭으로 좋아졌다고 말할 수는 없다.

점수의 절댓값은 조건에 따라 움직인다. 결과를 다시 확인하려고 부른 세 번째 Claude judge는 더 엄격해서, test 문장 24개의 P@1을 baseline 21%, reranker 46%로 매겼다. 방향은 같았다. 같은 문장과 이미지라도 34장 test의 grid에서는 점수가 평균 0.16점 높게 나왔다. 그래서 931장 test와 34장 test의 절댓값은 서로 견주지 않는다.

baseline의 점수도 과거와 달랐다. 같은 모델의 P@1이 과거 test에서는 44%, 이번에는 33.6%였다. 순위 계산은 과거 결과를 그대로 재현했다. 문장이나 함께 놓인 이미지, judge의 채점이 달랐을 수 있지만 원인을 확인하지 못했다. 과거의 44%와 이번의 67.6%를 바로 견주면 안 된다.

reranker는 seed 하나로 한 번만 학습했다. 1.5절의 임베딩 학습에서는 실행에 따라 결과가 크게 달라졌지만, reranker에서는 그 흔들림을 재지 않았다. 모델 크기의 영향도 재지 못했다. 3.08억 파라미터 모델은 같은 설정으로 학습하면 메모리 한도를 넘었다. fp16 weight만 약 616MiB라, 서비스 메모리 한도 2,000MiB에서 기존 임베딩 서비스의 몫을 뺀 약 374MiB에도 들어가지 않는다.

test 조건이 실제 서비스와 다른 점은 다음과 같다.

- test 이미지는 외부 이모티콘이고, 서비스가 추천하는 것은 직접 만든 34장이다. 34장 test는 후보 수만 흉내 냈으므로 실제 34장에서 같은 비율이 나온다고 말할 수 없다.
- test 이미지에는 사람이 붙인 이름이 없어 이미지 속 글자로 대신했다. 글자가 없는 이미지가 15%라 baseline이 조금 불리했을 수 있다. 글자가 있는 이미지만 후보로 해도 차이는 +32.5%p였다.
- 완성된 문장만 평가했다. 실제 서비스는 쓰는 중인 문장으로도 추천한다.
- 공개 데이터셋의 test 문장은 train 문장의 약 20%와 같은 데이터셋에서 나왔다. 겹치는 문장은 없지만 말투가 같아서, 결과를 새로 쓴 메신저 문장과 나눠 적었다.
- test 이미지는 과거 test에도 쓴 이미지다. 학습에는 넣지 않았지만, 이 이미지들로 순서가 문제라는 진단을 먼저 했다.

## 7. 결론과 다음 단계 {#conclusion}

이모티콘 추천의 품질 문제는 retrieval보다 ranking에 있었다. 이미지 caption을 더하고 LLM teacher의 등급으로 작은 reranker를 학습하자, LLM judge 기준 P@1이 33.6%에서 67.6%로 올랐다. 문장 생성과 채점에 든 API 비용은 $18.11이고 학습은 8GB GPU 한 장에서 72분 걸렸다. 미리 만들어 둔 caption의 비용 $8.57과 judge의 비용은 여기에 넣지 않았다.

운영 반영의 조건으로 미리 정한 다섯 가지를 모두 만족해 운영에 올렸다.

| 조건 | 결과 |
|---|---|
| 주 가설 통과 | 95% CI 하한 +27.2%p |
| P@1 60% 이상 | 67.6%, 95% CI [61.6, 73.2] |
| 새로 쓴 메신저 문장에서 나빠지지 않음 | +36.8%p |
| 후보 34장에서 5%p 넘게 나빠지지 않음 | +37.0%p |
| 추가 latency와 메모리 | p95 93ms, 1,968MiB |

남은 일은 다음과 같다.

1. 두 사람이 실제로 쓰면서 1위 추천이 어울린다고 느끼는지 확인한다. 직접 그린 이미지와 실제 대화라는 out-of-distribution 조건을 처음 보는 기회이기도 하다.
2. 숨기기 threshold는 teacher가 아닌 judge의 점수로 다시 맞추고, 새 문장으로 확인한다.
3. seed를 바꿔 다시 학습해 결과가 얼마나 흔들리는지 잰다. 등급 label로 임베딩을 다시 학습하는 비교도 함께 하면 5.1절에서 가르지 못한 두 몫을 나눌 수 있다.
4. 새 이모티콘에 caption을 붙이는 절차를 정한다. 지금은 동의를 받은 뒤 손으로 만든다.

## 참고 {#references}

1. Nogueira, R., Cho, K. [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085). 2019.
2. Humeau, S. 외. [Poly-encoders: Transformer Architectures and Pre-training Strategies for Fast and Accurate Multi-sentence Scoring](https://arxiv.org/abs/1905.01969). 2019.
3. [nlpai-lab/KURE-Reranker-nano](https://huggingface.co/nlpai-lab/KURE-Reranker-nano). Hugging Face.
4. Sun, W. 외. [Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents](https://arxiv.org/abs/2304.09542). 2023.
5. Hu, E. J. 외. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). 2021.
6. [songys/Chatbot_data](https://github.com/songys/Chatbot_data). 한국어 챗봇 학습용 공개 문답.
7. Chee, H. E. M. 외. [PerSRV: Personalized Sticker Retrieval with Vision-Language Model](https://arxiv.org/abs/2410.21801). WWW 2025.
8. Zhao, S. 외. [Sticker820K: Empowering Interactive Retrieval with Stickers](https://arxiv.org/abs/2306.06870). 2023.
9. Wang, B. 외. [Towards Real-World Stickers Use: A New Dataset for Multi-Tag Sticker Recognition](https://arxiv.org/abs/2403.05428). 2024.
10. Liang, B. 외. [Reply with Sticker: New Dataset and Model for Sticker Retrieval](https://arxiv.org/abs/2403.05427). IEEE TASLP 2025.
11. Zhou, C. 외. [A Generative Framework for Personalized Sticker Retrieval](https://arxiv.org/abs/2509.17749). Findings of EMNLP 2025.
12. Cao, Z. 외. [Learning to Rank: From Pairwise Approach to Listwise Approach](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-40.pdf). ICML 2007.
13. Hinton, G., Vinyals, O., Dean, J. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). 2015.
14. Wortsman, M. 외. [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://arxiv.org/abs/2203.05482). ICML 2022.
15. Thomas, P. 외. [Large language models can accurately predict searcher preferences](https://arxiv.org/abs/2309.10621). 2023.
