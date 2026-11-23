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

## SageMaker

Keep the project and data under `/home/ec2-user/SageMaker/`. After starting the course notebook, open JupyterLab and select the `conda_pytorch` kernel. To install the same BM25 dependency, run `%pip install -r requirements.txt` from a notebook in the repository root. Save your work and stop the instance from the AWS console when finished.
