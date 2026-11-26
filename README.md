# DATA304 Final Project

Match each set of five reviews to a product in the course catalog. The evaluation metric is Recall@10.

## Local setup

Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download `project_release.zip` from the course LMS. Extract the files inside `project_release/` into `data/` so the catalog is at `data/catalog.json`. Keep the original filenames. The release also includes the course notebook `data/dummy_baseline.ipynb`.

```bash
python check_setup.py
```

The check imports the BM25 package, reads the local data, and prints the counts. The expected release contains 50,000 products, 20,000 training queries, 19,858 test queries, and 500 category paths.

## BM25 기준선

`bm25_baseline.py`는 먼저 카탈로그의 상품명, 스토어명, 특징, 설명을 합쳐 상품 하나를 문서 하나로 만든다. 그다음 리뷰 5개를 하나의 검색어 묶음으로 합치고 BM25 점수가 높은 상품부터 반환한다. 상품 50,000개 전체가 검색 대상이며 정답 라벨은 평가할 때만 사용한다.

P4b 멀티스테이지 랭킹 실습의 첫 번째 검색 단계와 동일한 BM25Okapi 점수식과 기본값(`k1=1.5`, `b=0.75`)을 사용한다. 이 구현은 scikit-learn의 영어 불용어 목록으로 흔한 단어를 걸러내고, 단어가 등장한 상품의 점수만 저장해 CPU에서 검색한다.

가상환경을 활성화한 뒤 저장소 루트에서 실행한다.

```bash
python bm25_baseline.py
```

`train_gold.json`에서 시드 42로 고른 질의 2,000개를 평가한다. Recall@10과 Recall@100은 각각 정답 상품이 상위 10개와 100개에 포함된 질의의 비율이다. `outputs/bm25_validation.csv`에는 질의별 정답 ID, 1위 예측 ID, 정답 순위가 담긴다. 정답 순위가 비어 있으면 100위 밖이다. 이후 학습형 모델을 비교할 때도 이 파일의 질의 ID는 검증용으로 남겨 둔다.

배포된 데이터에서 측정한 기준 점수는 Recall@10 **0.3955** (791/2,000), Recall@100 **0.7510** (1,502/2,000)이다.

검증과 함께 테스트 예측 CSV까지 만들려면 다음과 같이 실행한다. 테스트 질의 순서를 유지하고 행마다 상품 ID 10개를 점수순으로 기록한다.

```bash
python bm25_baseline.py --submission outputs/2023250160_final.csv
```

## SageMaker

Keep the project and data under `/home/ec2-user/SageMaker/`. After starting the course notebook, open JupyterLab and select the `conda_pytorch` kernel. To install the dependencies, run `%pip install -r requirements.txt` from a notebook in the repository root. From the same notebook, run `%run bm25_baseline.py` to validate the baseline. Save your work and stop the instance from the AWS console when finished.

## 단일 모델 GPU 실험

9강의 BM25를 기준으로 10강의 점별, 쌍별, 이진 리스트별 학습과 11강의 카테고리 보조 학습을 비교한다. P4b와 P4c에서 사용한 Contriever-MSMARCO를 SageMaker에서 실행하며 상품 50,000개 전체에 대해 코사인 유사도로 순위를 정한다. 원 저자가 명시한 이 체크포인트의 지도 미세조정 데이터는 MS MARCO다. [원 모델 설명](https://github.com/facebookresearch/contriever#pre-trained-models)

기존 BM25와 동일한 검증 질의 2,000개를 유지한다. 남은 18,000개 중 17,000개로 학습하고 별도 1,000개의 개발 질의로 체크포인트, 학습 방식, 입력 길이를 선택한다. 개발 Recall@10이 동점이면 먼저 평가한 설정을 유지한다.

1. `prepare_retrieval.py`가 상품 벡터, 리뷰 묶음 벡터, 학습용 오답 후보를 계산한다. 입력 토큰을 리뷰 5개에 고르게 배분하고 짧은 리뷰의 남은 몫은 다른 리뷰에 돌린다.
2. `train_retrieval.py`가 같은 초기값과 오답 16개(검색 상위 오답 8개와 배치 내 다른 상품 8개)로 세 손실을 비교한다. 점별 BCE는 후보별 관련성을, 쌍별 로지스틱 손실은 정답과 오답의 점수 차이를, 리스트별 교차엔트로피는 전체 후보 중 정답의 확률을 학습한다. 정답이 하나인 과제의 라벨에 맞춰 이진 리스트 손실을 사용한다.
3. `finetune_encoder.py`가 개발셋에서 선택한 손실로 리뷰 인코더의 마지막 4개 층과 리뷰 투영층을 미세조정한다. 상품 벡터는 고정한다. 별도 실험으로 500개 카테고리 분류를 학습 손실에 추가하고, 이전 밀집 검색기가 찾은 오답을 사용하는 효과를 비교한다. 카테고리 헤드는 학습에만 사용한다.
4. `tune_context.py`가 같은 체크포인트에서 리뷰 160, 256, 384, 512토큰과 상품 160, 256토큰의 조합을 비교한다. 최종 모델도 상품별 단일 코사인 점수를 사용한다.
5. `evaluate_ranking.py`가 검증 질의별 순위 변화, 테스트 질의 순서, 상품 ID 중복과 캐글 제출 파일 형식을 확인한다.

SageMaker의 프로젝트 폴더에서 실행한다. 검증에 사용한 GPU는 NVIDIA L4다.

```bash
.venv/bin/python -m pip install -r requirements-ranking.txt
bash run_ranking.sh
```

최종 CSV는 `outputs/ranking/selected/2023250160_final.csv`, 모델별 점수는 `outputs/ranking/results.json`, BM25 대비 질의별 순위는 `outputs/ranking/paired_validation.csv`에 저장한다. 사전학습 모델만 사용한 Dense Retrieval의 별도 제출 파일은 `outputs/ranking/dense_frozen/2023250160_final.csv`다.

### 고정 검증셋 결과

| 실험 | Recall@10 | Recall@100 |
|---|---:|---:|
| BM25 | 0.3955 | 0.7510 |
| Contriever 사전학습 가중치 | 0.4435 | 0.7785 |
| 투영층 점별 | 0.4365 | 0.7610 |
| 투영층 쌍별 | 0.4760 | 0.7855 |
| 투영층 리스트별 | 0.4540 | 0.7755 |
| 쌍별 + 리뷰 인코더 상위 4개 층 | 0.5140 | 0.8390 |
| 카테고리 보조 학습 비교 | 0.5080 | 0.8435 |
| 밀집 검색 오답 채굴 비교 | 0.5005 | 0.8195 |
| 같은 리뷰 인코더, 리뷰 512 / 상품 160토큰 | **0.5385** | **0.8435** |

마지막 모델은 개발셋 Recall@10 0.546으로 선택했다. 캐글에서 확인한 기존 BM25의 공개 점수는 0.42008이다.

## Kaggle 자동 제출

수업 대회 `big-data-analysis-final-project-1`에 검증을 통과한 최종 파일 `2023250160_final.csv`를 제출한다. 현재까지 직접 올린 제출 기록은 `kaggle_manual_scores.csv`에 있다. BM25의 공개 점수는 0.42008, 단일 검색 모델 v2의 공개 점수는 0.56340이다.

SageMaker 제출 환경은 Python 3.12와 Kaggle CLI 2.2.5를 사용한다. 새 환경에서 아래 명령으로 준비할 수 있다.

```bash
/usr/bin/python3.12 -m venv ~/SageMaker/.data304-kaggle
~/SageMaker/.data304-kaggle/bin/python -m pip install kaggle==2.2.5 six
```

프로젝트 폴더에서 `.venv/bin/python submit_kaggle.py --login`을 한 번 실행한다. 화면에 보이지 않는 입력란에 Kaggle API 토큰을 붙여넣으면 대회 접근을 확인하고 노트북의 개인 파일에 저장한다. 이후 `bash run_ranking.sh --submit`을 실행하면 학습, 검증, 제출, 공개 점수 조회가 순서대로 진행된다. 학습 결과가 이미 있으면 `.venv/bin/python submit_kaggle.py`로 제출 단계만 실행한다. Kaggle에 보내는 내용은 예측 ID CSV와 실험명 및 파일 해시다.

`outputs/kaggle/enabled`가 있으면 인자 없는 `bash run_ranking.sh`에도 자동 제출이 적용된다. `bash run_ranking.sh --no-submit`은 한 번의 실행에서 평가까지만 진행한다. 같은 SHA-256의 기존 제출은 건너뛴다. 새 제출의 상태와 점수는 `outputs/kaggle/<sha256>.json`에 저장된다.
