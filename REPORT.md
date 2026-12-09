# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 301 | 1팀 | 백상철, 박시후, 김정희 | Day 2~8 TODO 개인 구현 (`sangcheol` 브랜치), 팀 코드 리뷰·코어타임은 진행하지 않음 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

**text → token ID.** 문자열을 UTF-8 byte로 바꾼 뒤, BPE로 자주 붙는 쌍을 새 ID 하나로 합쳐 긴 1줄짜리 token ID 목록을 만든다. 아직 B·T로 나뉘지 않은 한 줄이다. merge 없이 byte를 그대로 쓰면 token 수가 너무 많아지고, 한 번에 보는 32칸 창에 담기는 글이 짧아진다.

**Dataset.** 긴 token 줄을 창 크기만큼 잘라 input을 만들고, target은 input을 한 칸 밀어서 만든다(`[5, 9, 2, 7]` → `[9, 2, 7, 1]`). target이 input과 같으면 그 자리의 다음 단어를 자기 자신으로 학습해 버린다. DataLoader가 이 쌍을 B개씩 묶어 `(B, T)`가 된다.

**embedding.** `(B, T)` token 번호는 `tok_emb`·`pos_emb`를 지나 `(B, T, C)`가 된다. 번호는 숫자 하나일 뿐이고, embedding 표에서 한 줄(C칸)을 꺼내야 정보가 담긴다. 두 표는 `tok_emb` `(V, C)`, `pos_emb` `(context, C)`이고(Smoke 설정 `(300, 64)`, `(32, 64)`), 두 줄을 칸끼리 더하므로 C가 같아야 한다. `pos_emb`가 없으면 위치 관계가 없어진다.

**attention.** `(B, T, C)`가 들어가서 `(B, T, C)`로 나온다. 같은 x를 `W_query`·`W_key`·`W_value`에 넣어 같은 모양의 Q·K·V를 만들고, head마다 Q와 K로 token × token 점수 표 `(B, H, T, T)`를 만든다. 가운데 연산에서는 축이 하나씩 사라진다. 점수 표를 만들 때(`Q @ Kᵀ`)는 head 하나 몫의 칸 D(Smoke 설정 16)가, 점수 표로 V를 섞을 때(`weights @ V`)는 보이는 쪽 token 축이 곱해서 더해지며 사라진다. 미래 칸을 가리지 않으면 다음 token을 맞히는 대신 미래 칸을 그대로 써 버린다(그 미래 칸이 곧 target이다).

**TransformerBlock.** 블록 하나도 `(B, T, C)`가 들어가서 `(B, T, C)`로 나온다. 안에서 `att`는 token끼리 섞고, `ff`는 token 하나씩 따로 펼쳤다가 GELU를 지나 다시 접어 비선형 변환을 한다. 입구와 출구 모양이 다르면 shortcut으로 원래 값에 더할 수 없다. 출구가 입구와 같아야 다음 블록에 그대로 넣어 N개를 이어 쌓을 수 있다(2.4).

**출구.** 블록을 다 지난 `(B, T, C)`는 `final_norm` → `out_head`를 지나 `(B, T, V)`가 된다. V칸 하나하나는 그 자리 다음에 올 token 후보마다의 점수다. Pre-LN이라 shortcut 큰길에는 LN이 지나는 곳이 없어서, `final_norm`이 없으면 블록을 쌓을수록 값이 커진다(Smoke 초기값 logits std, 2.4).

**loss·생성.** 학습에서는 자리마다 정답 token의 확률을 보고 `-log(정답 확률)`을 loss로 쓴다. 정답 확률이 1이면 0이고 작을수록 커지므로, W를 바꿔 정답 확률을 올리는 쪽으로 학습한다. 생성에서는 마지막 자리 점수만 보고 1등 token을 맨 뒤에 붙여 `idx`를 한 칸 늘린다. `idx`는 계속 길어지고, 모델에는 뒤에서 `context_size`개만 잘라 넣는다.

**분류.** `out_head`를 `C → V`에서 `C → 2`로 바꿔(Smoke 설정 64 → 300 대신 64 → 2) 긍정·부정 점수 2칸을 낸다. causal mask 때문에 첫 자리는 자기 자신만 보고, 마지막 자리는 과거와 자기 자신을 본다(마지막 token만 바꾸면 마지막 자리 logits만 바뀐다). 그래서 padding을 뺀 마지막 token 자리 한 곳의 점수만 꺼내 `(B, 2)`를 만든다(2.5).

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

**`get_pair_counts`**

`zip(ids, ids[1:])`으로 인접 쌍을 셌다. `zip`은 두 줄에서 같은 순번의 값을 하나씩 꺼내 묶는데, 두 번째 줄 `ids[1:]`가 한 칸 앞당겨져 있어서 k번째 쌍이 `(ids[k], ids[k+1])`, 즉 바로 옆 칸끼리가 된다. 그래서 쌍은 길이보다 하나 적은 n−1개다.

**`merge_pair`**

루프는 매번 쌍의 앞쪽 값 `id_pair[0]`만 넣는다. 맨 마지막 원소는 어떤 쌍에서도 앞쪽이 되지 못하므로, 마지막 쌍이 합쳐지지 않았으면 루프가 끝난 뒤 `id_pair[1]`을 따로 넣어야 한다. 처음에는 이걸 빠뜨려서 마지막 원소가 버려졌다.

처음에는 `id_pair is pair`로 비교해서 합칠 자리에 새 ID가 한 번도 나오지 않았다. `is`는 같은 객체인지를, `==`는 값이 같은지를 본다. `zip`은 쌍을 꺼낼 때마다 새 튜플을 만들기 때문에, 값이 같아도 `pair`와는 다른 객체라서 `is`는 항상 거짓이었다. 그래서 `==`로 바꿨다.

**`train`**

쌍이 없을 때 멈추는 조건을 처음에는 `if counts is {}: break`로 썼는데, 비어 있어도 멈추지 않고 다음 줄 `max(...)`에서 `ValueError`가 났다. `{}`를 쓰는 순간 새 빈 딕셔너리가 만들어져서 `counts`와 같은 객체가 될 수 없기 때문이다. `merge_pair`의 `is`와 같은 함정이라 `==`로 바꿨다.

새 ID는 등록 전에 `len(self.id_to_token)`으로 한 번만 구해서, 세 장부와 `merge_pair`에 같은 값을 쓴다 (5절 `KeyError: 264` 참고).

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

**`GPTDatasetV1`**

시작 위치를 `range(0, len(token_ids) - max_length, stride)`로 잡았다. target은 input보다 한 칸 더 뒤의 token까지 써야 하므로, 시작 위치는 `len(token_ids) - max_length - 1`까지만 가능하다. 예를 들어 token 9개(`0`~`8`), `max_length = 4`이면 시작 5의 input `[5, 6, 7, 8]`은 만들 수 있지만 target `[6, 7, 8, 9]`의 9가 없어서, 마지막 시작은 4다.

`stride`는 다음 input의 시작점을 정하고, target은 input을 한 칸 민 배열이다. 둘은 따로 움직여서 `stride`를 바꿔도 같은 input의 target은 그대로다. `stride`와 `max_length`가 둘 다 4이면 다음 input `[4, 5, 6, 7]`이 바로 옆에 붙어 나와서, 이것을 `[0, 1, 2, 3]`의 target으로 착각하기 쉽다(실제 target은 `[1, 2, 3, 4]`).

**Embedding (`tok_emb`, `pos_emb`)**

`nn.Embedding`은 표에서 id 번째 행을 꺼내 오는데, 이 꺼내기는 one-hot 줄과 표의 행렬곱과 같은 계산이다. 그래서 미분이 되고 학습된다. 역전파 때도 one-hot이 다시 곱해져서, 이번 입력에서 쓴 행만 기울기를 받고 나머지 행의 기울기는 0이다. 같은 id가 두 번 나오면 그 행의 기울기는 더해진다(`[[1, 4, 1]]`을 넣으면 1번 행 `[2, 2, 2]`, 4번 행 `[1, 1, 1]`).

`pos_ids`는 `torch.arange(T, device=in_idx.device)`로 입력과 같은 device에 만들었다. 연산하는 텐서가 같은 device의 메모리에 있어야 하기 때문이다. GPU에서 위치 번호를 CPU에 만들면 `RuntimeError: Expected all tensors to be on the same device`로 멈춘다.

`tok_emb(in_idx)`는 `(B, T, C)`, `pos_emb(pos_ids)`는 `(T, C)`다. 뒤의 `T, C`가 같은 shape이므로 `pos`는 B마다 똑같이 더해진다(브로드캐스팅). 그래서 문장이 달라도 같은 자리에는 같은 위치 벡터가 더해진다.

### 2.3 Attention (single-head, causal multi-head)

**head 나누기 (`W_query`, `view`, `transpose`)**

head마다 작은 W를 따로 두지 않고 `W_query` 하나를 썼다. head별 W는 이미 큰 W 안에 들어 있다. 행렬곱에서 출력 j번 칸은 W의 j번 행만으로 만들어지므로, head 1이 쓰는 16~31칸은 16~31행이 만든다(Smoke 설정 `C = 64`, `H = 4`, `D = 16`). 그래서 큰 W로 한 번 곱한 뒤 `view(B, T, H, D)`로 16칸씩 잘라 head에 나눠 줬다.

Day 4 함수 `scaled_dot_product_attention`은 마지막 두 축을 `(T, D)` 표로 보고 token끼리 섞는다. `view` 뒤의 `(B, T, H, D)`를 그대로 넣으면 마지막 두 축이 `(H, D)`라서 token 하나 안의 head끼리 섞게 된다. 그래서 `transpose(1, 2)`로 `(B, H, T, D)`를 만들어 (문장, head)마다 `(T, D)` 표 하나가 되게 했다. transpose 없이 넣으면 mask가 없을 때는 에러 없이 weights `(B, T, H, H)`가 나오고, mask를 넣으면 크기가 안 맞아 `RuntimeError`가 난다.

**causal mask**

미래 칸 점수는 softmax 전에 `-inf`로 채웠다. softmax 한 칸은 `exp(그 칸 점수) / 줄의 exp 합`이고 `exp(-inf) = 0`이라, 미래 칸 비율이 0이 되어 미래가 결과에 영향을 주지 못한다. 0으로 채우면 `exp(0) = 1`이라 미래 칸 비율이 0이 아니게 되어 미래가 섞인다(e^점수 `[1, 3, 1]`이면 미래 20%).

`self.mask`는 `context_length` 크기로 한 번 만들어 두고 `[:T, :T]`만 잘라 썼다. mask는 `(T, T)` 하나지만 뒤의 `(T, T)`가 scores `(B, H, T, T)`와 같아서 앞의 `(B, H)` 칸마다 똑같이 씌워진다(브로드캐스팅).

**head 합치기 (`transpose`, `reshape`, `out_proj`)**

transpose로 바꿨던 자리를 다시 돌리고, `reshape`로 head 4개의 16칸을 이어 붙여 `(B, T, C)`로 맞췄다. `view`는 숫자가 새 순서대로 놓여 있어야 하는데, transpose는 메모리를 바꾸지 않고 읽는 순서만 바꾼다. 그래서 transpose 뒤 `view`는 `RuntimeError: view size is not compatible with input tensor's size and stride`로 멈춘다. 이어 붙이기만 하면 head 결과가 칸만 나눠 나란히 놓여 있으므로, `out_proj`(Linear)를 지나 출력 칸 하나하나가 head 0~3의 결과를 모두 섞어서 받게 했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

**전체 흐름 (`GPTModel.forward`)**

`in_idx` `(B, T)`는 입구 `tok_emb + pos_emb`에서 `(B, T, C)`가 되고, 몸통 `trf_blocks`를 지나도 `(B, T, C)` 그대로이며, 출구 `final_norm` → `out_head`에서 `(B, T, V)` logits가 된다(Smoke 설정 `C = 64`, `V = 300`). shape가 바뀌는 곳은 입구(id → C칸)와 출구(C칸 → V칸) 두 군데뿐이다.

**TransformerBlock (Pre-LN, FeedForward)**

블록 하나는 `norm1 → att → + shortcut → norm2 → ff → + shortcut` 순서다. 먼저 token끼리 섞고(`att`), 그다음 token 하나씩 혼자 변환한다(`ff`). 각 단계는 정리(`norm`) → 작업 → 원래 값에 더하기 순서다.

`norm`을 `att`·`ff` 직전에 두는 Pre-LN이라 shortcut 큰길에는 `+`만 남는다. 큰길에 부품이 없어 기울기가 맨 아래 블록까지 그대로 내려간다는 것이 알려진 장점이다. 다만 12층 모델 초기값에서 블록별 기울기를 재 본 것으로는 Post-LN과의 차이가 뚜렷하게 보이지 않았다.

LayerNorm은 token 하나의 C칸끼리 평균·분산을 낸다. T 방향으로 묶으면 미래 token까지 영향이 가서 causal이 깨진다.

`ff`는 `Linear(C, 4C) → GELU → Linear(4C, C)`로 `(B, T, 4C)`까지 펼쳤다가 다시 `(B, T, C)`로 줄인다. 줄이지 않으면 `(B, T, 4C)`라서 shortcut을 더할 때 shape가 안 맞는다(`RuntimeError: The size of tensor a (256) must match the size of tensor b (64) at non-singleton dimension 2`). 블록 출구가 입구와 같은 `(B, T, C)`여야 다음 블록에 그대로 넣어 `n_layers`개를 이어 쌓을 수 있다.

**출구 (`final_norm`, `out_head`)와 loss (`calc_loss_batch`)**

Pre-LN은 큰길에 LN이 없어서, 마지막에 `final_norm`을 한 번 거친 뒤 `out_head`에 넣는다. Smoke 초기값에서 logits std는 `final_norm`이 있으면 블록 2개 0.575, 12개 0.585로 비슷했다. 없으면 0.834, 0.980으로 층이 쌓일수록 커졌다.

loss는 `(B, T, V)` logits와 `(B, T)` target을 `(B·T, V)`와 `(B·T,)`로 펼쳐 `F.cross_entropy`에 넘겼다. `(2, 4)`를 펼쳐 8개의 문제로 보고, 300은 문제마다의 답안지(보기) 개수다. `cross_entropy` 안에 softmax가 있어서 logits는 softmax 없이 그대로 넘겼다. softmax를 미리 걸면 안에서 한 번 더 걸려서, `V = 300`에서는 정답을 완벽히 맞혀도 loss가 4.71 아래로 내려가지 못한다(`ln 300 = 5.70`).

**생성 (`generate_text_simple`)**

한 바퀴는 이렇게 돈다. `idx[:, -context_size:]`로 뒤에서 `context_size`개만 자르고, `model`에 넣어 logits를 얻는다. 그다음 맨 마지막 token 자리 `[:, -1, :]`의 점수만 받아 `argmax`로 1등을 고르고, `torch.cat`으로 뒤에 붙인다. 한 바퀴마다 `idx`는 `(B, T)`에서 `(B, T + 1)`이 된다. softmax 전 점수지만 softmax는 크기 순서를 바꾸지 않으므로 1등은 같다. 자르지 않으면 33번째 token에서 인덱스 범위를 벗어나 `IndexError`로 멈춘다(`pos_emb`는 행 0~31인 표).

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

**`prepare_for_classification`**

`model.final_norm.requires_grad = True`는 에러 없이 실행되지만, 실제 가중치는 그대로 얼어 있었다. `requires_grad`는 `final_norm` 안에 있는 가중치마다 각각 풀어 줘야 하기 때문이다. 그래서 `final_norm.parameters()`를 for문으로 돌면서 하나씩 `True`로 바꿨다.

마지막 블록만 풀려고 처음에 `model.parameters(TransformerBlock)`이라고 썼는데, 모델 전체가 다시 풀렸다. 괄호에 넣는 건 영향이 없어서 가중치가 다 나왔기 때문이다. (괄호 자리는 필터가 아니라 하위 층까지 포함할지를 정하는 `recurse` 자리라서, 클래스를 넣으면 참으로 취급되어 전부 나온다.) 그래서 `model.trf_blocks[-1]`처럼 마지막 블록만 가리키도록 범위를 지정했다.

**`last_token_logits`**

교재의 `[:, -1, :]`는 맨 끝 자리를 읽기 때문에 padding이 포함된다. 그래서 같은 문장이어도 padding 길이에 따라 결과가 흔들릴 수 있다. 그래서 padding을 제외한 마지막 토큰을 기준점으로 삼았다.

확인: padding 개수만 다른 같은 문장 두 개를 넣어 비교했더니, 우리 방식은 결과가 그대로였고(`True`), 교재 방식은 달라졌다(`False`).

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed (5.29s)
- 초기 loss와 `ln(vocab_size)` 비교: 6.012 vs 5.704 (`ln(300)`, Smoke 모델, 무작위 input·target `(4, 16)`)
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - `MultiHeadAttention` (T=5, head 0): `causal_mask=True`이면 대각선 위쪽이 전부 0.0000, `causal_mask=False`이면 대각선 위쪽에도 값이 있음 (예: 0행 = 0.195, 0.249, 0.189, 0.214, 0.155)
  - 미래 token 변경: 길이 8 입력에서 위치 5~7만 바꿨을 때 과거(0~4) 출력이 동일한가 = `True`
- tiny-batch overfit: 초기 loss 5.674 -> 최종 loss 0.0030 (200 step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (67 × 1 epoch) | 전체 완료 (5,000자, BPE 직접 학습) | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (160 × 5 epoch) | 전체 완료 (100,000자, 제공 vocab) | 7.094 -> 5.459 | 7.063 -> 5.632 |
| Basic | 3000 | 128 | 2,954,112 | 784 (392 × 2 epoch) | 전체 완료 (1,500,000자, BPE 직접 학습) | 8.161 -> 6.742 | 8.162 -> 6.805 |

loss 변화는 첫 평가(step 0)와 마지막 평가(Smoke step 60, Light step 700, Basic step 600) 값입니다.

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 GPU (NVIDIA GeForce RTX 5060 Laptop GPU), Python 3.12.16, torch 2.11.0+cu128. Basic 은 BPE 학습 1242초, encode 338초. Light 사전 학습은 5 epoch 총 9초
- loss curve: `data/loss_smoke.png`, `data/loss_light.png`, `data/loss_basic.png` 에 저장됨

  | Smoke | Light | Basic |
  | --- | --- | --- |
  | ![Smoke loss curve](data/loss_smoke.png) | ![Light loss curve](data/loss_light.png) | ![Basic loss curve](data/loss_basic.png) |

- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `이 영화는`, greedy (`generate_text_simple`, 새 token 50개), 2 epoch 끝:
  ```text
  이 영화는 나은영화.. 이러지지 않는이 가는 드라마 내가 영화.. 이리의 미화가 나서 이리의 미화가 다가 나서 한 영화.. 이리는 드라마 내가 영화! 아야.. 너무 잘
  ```
  - 해석: Basic이 Light보다 단어다운 문장을 만든 건 학습 데이터가 많고(100,000자 → 1,500,000자) 파라미터 수가 커서(660,224 → 2,954,112)라고 본다. 다만 둘이 같이 늘어서, 무엇 덕분인지는 이 실험으로 나눌 수 없다. val loss는 Basic이 6.805로 가장 크다. 하지만 규모마다 몇 지선다인지(vocab)와 token 하나의 크기가 달라서, token당 loss를 그대로 비교 재료로 쓰면 안 된다. token 하나의 평균 글자 수(0.575 / 1.206 / 1.704)로 나눠 글자당 loss로 바꾸면 7.715 / 4.672 / 3.994로 Basic이 가장 작다. (글자 수 비율은 감성 val 리뷰 2,000개로 잰 근사값이다.)
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
  - Smoke backbone (`smoke_ckpt.pth`): train 2,000 / val 500, max_length 32, 2 epoch, lr 5e-4, batch 16. 학습 parameter 50,050 / 전체 121,090
  - Light backbone (`light_ckpt.pth`): train 4,000 / val 800, max_length 64, 3 epoch, lr 5e-4, batch 16. 학습 parameter 198,402 / 전체 532,482
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: train/val loss 0.700/0.732 -> 0.691/0.699, 정확도 train 55.00% / val 49.69%
  - Light: train/val loss 0.892/0.827 -> 0.552/0.711, 정확도 train 80.00% / val 59.38% (epoch 별 val 55.00% -> 56.88% -> 59.38%)
  - Light 학습 후 전체 평가 (`num_batches=None`): train 75.12% (4,000개) / val 60.00% (800개). 같은 seed로 다시 돌려 위 숫자(80.00% / 59.38%)를 그대로 재현한 뒤 잰 값이다. 같은 모델에서 train 무작위 80개 정확도를 10번 재면 66.25%~82.50%로 흔들렸다. val 긍정 비율은 386/800이라, 모두 부정으로 찍어도 51.75%가 나온다.
  - Light 예측 예시:

    | 정답 | 예측 | 리뷰 |
    |---|---|---|
    | 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 긍정 | 소주미라클을 만들어라 |
    | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 부정 | 블랙 코미디가 싫어요. |

  - 해석: Light 감성 분류에서 train 정확도는 80.00%까지 올랐지만 val 정확도는 59.38%에 머물렀다. train 묶음은 모델이 정답을 보며 3 epoch 반복 학습한 리뷰이고, val 묶음은 처음 보는 리뷰다. 학습 데이터(4,000개)만으로는 처음 보는 리뷰까지 커버하기에 모자랐던 것으로 보인다(과적합). (정확도는 train 80개, val 320개로만 잰 값이라 train 쪽이 더 흔들릴 수 있다.)

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| (Day 2 `BPETokenizer.train`) `KeyError: 264` | 재현: 장부 260칸(0~259)에 새 token 1개 등록 | 장부에 새로 생긴 번호는 260인데 `ids`에는 261이 적힘. 장부와 `ids`가 한 칸씩 어긋남. 불변조건: k번째 merge의 새 ID = 260 + k, 장부와 `ids`가 같은 번호를 써야 함 | 따로 저장해 둔 새 번호를 써야 하는데, 실수로 등록 뒤에 장부 길이를 센 값을 넣어서 한 칸씩 밀려 들어갔다 (등록하면 장부가 1 늘어나서, 그 뒤의 `len`은 새 번호보다 1 크다) | `new_id = len(self.id_to_token)`을 등록 전에 한 번 구해 두고 장부와 `merge_pair`에 같이 씀 → 이어서 짧은 입력 `IndexError`도 고친 뒤 `test_bpe.py` 17 passed |
| (Day 4 `masked_fill`, Day 7 `torch.cat`) Day 4: 미래 weight 테스트 3개 실패 (`mask가 True인 칸을 -inf로 채웠는지`). Day 7: `assert torch.Size([1, 40]) == (1, 43)` | 재현: `(2, 2)` tensor에 mask 1칸 → `masked_fill` 결과를 안 받으면 원본 `[[1, 2], [3, 4]]` 그대로. 길이 3 `idx`에 `cat` 결과를 안 받으면 shape `(1, 3)` 그대로 | `attn_scores`와 `idx`가 그대로 남음 (40 = 처음 길이 그대로, 43 = 새 token이 붙은 기대 길이). 불변조건: mask 칸의 weight가 0, 생성 뒤 길이 = 처음 길이 + 새 token 수 | `masked_fill`과 `cat`은 원본을 바꾸지 않고, 바뀐 복사본을 돌려준다. 받지 않으면 그 복사본은 버려진다 | `attn_scores = ...`, `idx = ...`로 받음 → Day 4는 5 failed에서 3 failed로 (남은 3개는 dropout 버그), Day 7은 `selfcheck 7` 28 passed |
| (Day 5 `MultiHeadAttention` 쪼개기) 에러 없음. shape `[2, 4, 6, 8]`이 나와 맞아 보였지만 print의 세 번째 숫자가 head 수 4가 아니라 token 수 6 | 재현: token 3개, head 2개, head당 2칸. `q = arange(12).view(1, 3, 4)` | 바로 `view(B, H, T, D)`한 head 0 = `[[0, 1], [2, 3], [4, 5]]`. `[2, 3]`은 token 0의 head 1 몫, `[4, 5]`는 token 1의 head 0 몫이 섞여 들어감 (올바른 head 0 = `[[0, 1], [4, 5], [8, 9]]`). 불변조건: head 하나에는 모든 token의 같은 head 몫만 들어가야 함 | 메모리에 쌓인 순서는 B, T, H, D인데, 바로 view로 하면 메모리에 쌓인 그대로인 채 쪼개서 데이터가 섞인다 | `view(B, T, H, D).transpose(1, 2)` → 이어서 합칠 때의 RuntimeError(다음 행)도 고친 뒤 MHA 테스트 12 passed |
| (Day 5 `MultiHeadAttention` 합치기) `RuntimeError: view size is not compatible with input tensor's size and stride ... Use .reshape(...) instead.` | 재현: `arange(12).view(1, 2, 3, 2).transpose(1, 2)` → `view(1, 3, 4)` | transpose 뒤 `is_contiguous` = False, stride `(12, 2, 6, 1)`. 메모리의 숫자는 그대로이고 읽는 규칙만 바뀐 상태 | transpose는 메모리는 그대로 두고 보는 방식만 바꾸는 거라, view로 보려 할 때 메모리가 그대로라 에러가 뜬다. reshape은 메모리 순서에 맞게 배치까지 해 줘서 가능하다 | `.reshape(B, T, H*D)` → MHA 테스트 12 passed |
| (Day 6 `LayerNorm`) `RuntimeError: The size of tensor a (16) must match the size of tensor b (5) at non-singleton dimension 2` | `x` shape `(3, 5, 16)` (테스트 입력) | `(x - mean)` = `(3, 5, 16)`, `sqrt(var + eps)` = `(3, 5)`. 오른쪽 끝에 맞추면 `3 5 16` / `3 5`라서 16 vs 5가 부딪힘. 불변조건: 평균·분산은 마지막 축만 1로 줄이고 나머지 축 자리는 유지 | `var`에 `keepdim`이 없어 축이 사라져서 오른쪽으로 밀림. 그래서 shape가 부딪혀서 에러 | `var(..., keepdim=True)`로 `(3, 5, 1)` → 이어서 `return` 빠짐도 고친 뒤 LayerNorm 테스트 4 passed |
| (Day 8 `last_token_logits`) 테스트 메시지 `모든 token이 pad인 샘플에서 위치 -1을 읽고 있습니다` | `torch.zeros(1, 4)`와 `torch.zeros(1, 7)` (pad id 0만, 길이만 다름) | T=4, `last`=4 → `T - last - 1` = -1. 불변조건: 모든 token이 pad이면 위치 0을 쓰고, 길이와 무관하게 결과가 같아야 함 | 위치가 -1이라 맨 뒷자리를 읽는다. 길이 4면 3번, 7이면 6번 자리라 서로 다른 pad 자리를 읽어 결과가 달라진다 | `.clamp(min=0)`로 0보다 작아지지 않게 함 → `test_finetune.py -k LastToken` 3 passed |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 1~6장 | 본인은 읽지 않음. 교재 내용은 Gemini와 Claude가 읽고 대화로 설명해 줌 (Claude는 영어판 pdf를 읽음) | 3B1B 영상과 Transformer Explainer (Day 1) | selfcheck 질문에 말로 답함 |
| AI (Gemini) | Day 1~2: 교재 1장, 2.1~2.5 내용을 Gemini가 설명하고 절마다 확인 질문 | 없음 | 확인 질문에 답함, BPE 손 계산 퍼즐 |
| AI (Gemini) | 교재 장별로 빠진 개념을 정리한 노트 4개 (`0x-보충`) | 없음 | 일부(`masked_fill_`, `eval_iter`)는 Claude가 실행해서 확인, 나머지는 아직 안 읽음 |
| AI (Gemini) | Day 2 `train`: 등록 단계, `KeyError: 264`, 짧은 입력 `IndexError` | 직접 짠 코드의 pytest 출력을 붙임 | 직접 고친 뒤 `test_bpe.py` 17 passed |
| AI (Claude) | Day마다 흐름 대화 (채팅으로 한 번에 한 조각) | 없음 (대화로 처음 접함) | selfcheck 말 질문 |
| AI (Claude) | 버그 위치 짚기와 torch 일반 예시 (`requires_grad`, `clamp`, 인덱싱, `keepdim`, `transpose`·`view` 등). 고치는 코드는 받지 않음 | 직접 짜서 pytest를 돌리고 `E` 줄을 붙임 | 직접 고친 뒤 pytest 재실행 (전체 84 passed) |
| AI (Claude) | 노트북 helper 셀의 cp949 에러 (Windows 인코딩). 과제 TODO가 아닌 실행 도구라 Claude가 고칠 내용을 줌 | 셀을 실행해서 에러를 확인함 | 고친 뒤 selfcheck 11 passed |
| AI (Claude) | REPORT 작성: 본인이 말로 먼저 하고 Claude는 문장만 정돈, 오류 재현 예시, 글자당 loss 측정, Light 분류 전체 평가 재측정은 Claude가 실행. 7절 '다시 구현할 때 확인할 것'은 Claude가 제안한 내용을 채택 | 본인이 먼저 말함 | Claude가 붙인 부분을 따로 듣고 확인한 뒤 넣음 |
| HINTS.md | 열지 않음 (0단계). 있는 줄도 몰랐음 | | |

---

## 7. 회고

- 이해한 개념: `transpose`는 보이는 위치 관계만 바꾸고, 메모리에 놓인 순서는 그대로 둔다.
  `view`는 실제 메모리 순서대로 자르기 때문에, `transpose` 바로 뒤에는 `view`를 쓸 수 없다.
  이럴 때는 메모리 순서에 맞게 다시 배치까지 해 주는 `reshape`를 써야 한다.
- 남은 질문: Light 감성분류에서 train 정확도는 80.00%인데 val은 59.38%로 차이가 컸다.
  훈련을 더 돌리면 train은 상승 폭이 줄면서도 계속 오를 것 같지만,
  val은 학습 데이터가 받쳐 주지 않으면 오르지 않을 것 같다.
  그렇다면 차이를 줄이는 건 훈련 횟수보다 데이터 양일 것 같은데,
  데이터를 늘렸을 때 실제로 차이가 줄어드는지 확인해 보고 싶다.
- 다시 구현할 때 확인할 것: 5절 오류표와 2.5절에서 겪은 함정 7개 중 5개는 에러 없이 조용히 틀렸다.
  그래서 한 단계를 끝낼 때마다, 에러가 안 나도 결과가 실제로 바뀌었는지 직접 찍어 보고 넘어간다.
  예를 들어 얼린 뒤 학습되는 파라미터 개수를 세 보고, 나눴다 합친 텐서가 원래와 같은지 비교하고,
  padding 개수만 바꿔서 결과가 그대로인지 본다.
